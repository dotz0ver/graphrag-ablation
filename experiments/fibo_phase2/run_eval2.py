"""
Phase-2 evaluation — 9 modes × 180 cases.

Output:
  - ALL results appended to results/eval_results.jsonl  (resume safe)
  - After eval: top-5 judge_score per slice → Opik
  - Summary table printed to stdout

Resume: reads existing JSONL and skips (mode, arm, case_id) already done.
"""
from __future__ import annotations
import argparse, csv, json, logging, os, sys, time
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

if not os.environ.get("OPENAI_API_KEY"):
    raise EnvironmentError("OPENAI_API_KEY environment variable is not set")

from experiments.fibo_phase1.eval_metrics import score_answer
from experiments.fibo_phase1.opik_logger import (
    ExperimentTags, FiboPhase1Logger, prompt_hash,
)
from experiments.fibo_phase2.retrieval2 import (
    GENERATION_PROMPT_TEMPLATE, generate_answer,
    graph_retrieve_v2, hybrid_retrieve_v2, vector_retrieve,
)

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("eval2")

MANIFEST_PATH   = REPO_ROOT / "dataset" / "manifest.json"
DATASET_PATH    = REPO_ROOT / "dataset" / "all_slices.csv"
LANCEDB_DIR     = Path(__file__).resolve().parent / ".lancedb"
TABLE_NAME      = "finder_vector_p2"
RESULTS_JSONL   = Path(__file__).resolve().parent / "results" / "eval_results.jsonl"
CASES_PER_SLICE = 30
GRAPH_ARMS      = ["non-ontology", "small", "medium", "large"]
GEN_MODEL       = "gpt-4o-mini"
JUDGE_MODEL     = "gpt-4o-mini"
NEO4J_URI       = os.environ.get("NEO4J_URI",      "bolt://32.199.136.193")
NEO4J_USER      = os.environ.get("NEO4J_USERNAME", "neo4j")
NEO4J_PASS      = os.environ.get("NEO4J_PASSWORD")
GEN_PROMPT_H    = prompt_hash(GENERATION_PROMPT_TEMPLATE)
TOP_N_OPIK      = 5   # top-N per slice logged to Opik

# (mode_label, arm_tag, graph_arm)
EVAL_MODES = [
    ("vector", "vector",       ""),
    ("graph",  "non-ontology", "non-ontology"),
    ("graph",  "small",        "small"),
    ("graph",  "medium",       "medium"),
    ("graph",  "large",        "large"),
    ("hybrid", "non-ontology", "non-ontology"),
    ("hybrid", "small",        "small"),
    ("hybrid", "medium",       "medium"),
    ("hybrid", "large",        "large"),
]


def load_sample():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    ordered_ids = []
    for data in manifest["slices"].values():
        ordered_ids.extend(data["case_ids"][:CASES_PER_SLICE])
    id_set = set(ordered_ids)
    all_rows = {}
    with open(DATASET_PATH, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["_id"] in id_set:
                all_rows[row["_id"]] = row
    return [all_rows[i] for i in ordered_ids if i in all_rows]


def load_done() -> set:
    done = set()
    if RESULTS_JSONL.exists():
        with open(RESULTS_JSONL, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    done.add((r["mode"], r["arm"], r["case_id"]))
    return done


def append_result(result: dict) -> None:
    RESULTS_JSONL.parent.mkdir(exist_ok=True)
    with open(RESULTS_JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False) + "\n")


def log_top_n_to_opik(opik_logger: FiboPhase1Logger) -> None:
    """Read JSONL, pick top-5 judge_score per slice, log to Opik."""
    results = []
    with open(RESULTS_JSONL, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                results.append(json.loads(line))

    by_slice: dict[str, list] = defaultdict(list)
    for r in results:
        by_slice[r["slice"]].append(r)

    logged = 0
    for slice_id, rows in by_slice.items():
        top = sorted(
            [r for r in rows if r.get("judge_score") is not None],
            key=lambda x: x["judge_score"],
            reverse=True,
        )[:TOP_N_OPIK]
        for r in top:
            try:
                tags = ExperimentTags(
                    model=GEN_MODEL, arm=r["arm"],
                    slice_id=slice_id, prompt_h=GEN_PROMPT_H,
                    mode=r["mode"],
                )
                opik_logger.log_eval_trace(
                    case_id=r["case_id"], tags=tags,
                    query=r.get("query",""), retrieved_context=r.get("context","")[:3000],
                    generated_answer=r.get("answer",""),
                    score=r.get("judge_score",0),
                    score_rationale=r.get("judge_rationale",""),
                    latency_ms=r.get("latency_ms",0),
                    extra_metadata={
                        "number_overlap": r.get("number_overlap"),
                        "token_f1":       r.get("token_f1"),
                        "judge_verdict":  r.get("judge_verdict"),
                        "phase":          "2",
                    },
                )
                logged += 1
            except Exception as e:
                logger.warning("Opik log failed: %s", e)
    logger.info("Logged %d top-N traces to Opik", logged)


def print_summary(results: list) -> None:
    agg = defaultdict(lambda: {"n":0,"overlap":0.,"f1":0.,"judge":0.,"jn":0,
                                "correct":0,"partial":0,"incorrect":0})
    for r in results:
        mk = f"{r['mode']}_{r['arm']}" if r["mode"] != "vector" else "vector"
        k  = (mk, r["slice"])
        a  = agg[k]
        a["n"]       += 1
        a["overlap"] += r.get("number_overlap",0)
        a["f1"]      += r.get("token_f1",0)
        js = r.get("judge_score")
        if js is not None:
            a["judge"] += js; a["jn"] += 1
            a[r.get("judge_verdict","incorrect")] = a.get(r.get("judge_verdict","incorrect"),0)+1

    SLICES = ["S1_FIN_COMP","S2_FIN_NONQUANT_MULTI","S3_CO_COMP",
              "S4_CO_MULTI_NONQUANT","S5_FN_MULTI","S6_BASELINE_SINGLE"]
    MODE_ORDER = ["vector","graph_non-ontology","graph_small","graph_medium","graph_large",
                  "hybrid_non-ontology","hybrid_small","hybrid_medium","hybrid_large"]
    SHORT = {"vector":"vector","graph_non-ontology":"graph/non","graph_small":"graph/sm",
             "graph_medium":"graph/md","graph_large":"graph/lg",
             "hybrid_non-ontology":"hybrid/non","hybrid_small":"hybrid/sm",
             "hybrid_medium":"hybrid/md","hybrid_large":"hybrid/lg"}

    print("\n" + "="*88)
    print(f"  {'MODE':<14} {'SLICE':<26} {'OV':>6} {'F1':>6} {'JUDGE':>7}  C/P/I")
    print("-"*88)
    for sl in SLICES:
        for mk in MODE_ORDER:
            a = agg.get((mk, sl))
            if not a: continue
            n = a["n"] or 1
            jn = a["jn"] or 1
            js = f"{a['judge']/jn:.3f}" if a["jn"] else "  -  "
            cpi = f"{a.get('correct',0)}/{a.get('partial',0)}/{a.get('incorrect',0)}"
            print(f"  {SHORT[mk]:<14} {sl:<26} {a['overlap']/n:>6.3f} {a['f1']/n:>6.3f} {js:>7}  {cpi}")
        print()
    print("="*88)


def run(skip_judge=False):
    from neo4j import GraphDatabase
    from openai import OpenAI
    import lancedb

    openai_client = OpenAI()
    driver        = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASS))
    opik_logger   = FiboPhase1Logger()
    db            = lancedb.connect(str(LANCEDB_DIR))
    table         = db.open_table(TABLE_NAME)

    with driver.session(database="neo4j") as s:
        assert s.run("RETURN 1 AS ok").single()["ok"] == 1
    logger.info("Neo4j OK  LanceDB rows=%d  modes=%d", table.count_rows(), len(EVAL_MODES))

    rows = load_sample()
    done = load_done()
    logger.info("Cases=%d  already_done=%d", len(rows), len(done))

    grand_t0 = time.perf_counter()

    for mode_label, arm_tag, graph_arm in EVAL_MODES:
        logger.info("=== MODE: %s  ARM: %s ===", mode_label, arm_tag)
        for row in rows:
            case_id  = row["_id"]
            slice_id = row["slice"]
            query    = row["query"]
            gold     = row["answer"]

            if (mode_label, arm_tag, case_id) in done:
                continue

            t0 = time.perf_counter()
            error_msg = context = answer = ""
            scores: dict = {}
            keywords = []

            try:
                if mode_label == "vector":
                    context = vector_retrieve(query, table, openai_client)
                elif mode_label == "graph":
                    context, keywords = graph_retrieve_v2(query, graph_arm, driver, openai_client)
                else:
                    context, keywords = hybrid_retrieve_v2(query, graph_arm, table, driver, openai_client)

                answer, _ = generate_answer(query, context, openai_client)
                scores     = score_answer(query=query, gold=gold, candidate=answer,
                                          openai_client=openai_client, judge_model=JUDGE_MODEL,
                                          run_judge=not skip_judge)
            except Exception as exc:
                error_msg = f"{type(exc).__name__}: {exc}"
                logger.error("mode=%s arm=%s case=%s: %s", mode_label, arm_tag, case_id, error_msg)
                scores = {"number_overlap":0.,"token_f1":0.,"judge_score":0.,
                          "judge_verdict":"incorrect","judge_rationale":error_msg}

            latency_ms = (time.perf_counter()-t0)*1000

            result = {
                "mode": mode_label, "arm": arm_tag, "slice": slice_id, "case_id": case_id,
                "query": query, "context": context[:2000], "answer": answer,
                "latency_ms": round(latency_ms, 1),
                "keywords": keywords,
                **scores,
            }
            append_result(result)
            done.add((mode_label, arm_tag, case_id))

            v = scores.get("judge_verdict","-") or "-"
            logger.info("  %-8s %-15s %s  ov=%.2f f1=%.2f j=%s [%s]",
                mode_label, arm_tag, case_id,
                scores.get("number_overlap",0), scores.get("token_f1",0),
                f"{scores.get('judge_score',0):.1f}" if not skip_judge else "-", v)

    driver.close()
    logger.info("Eval done. %.1fs — logging top-%d/slice to Opik ...",
                time.perf_counter()-grand_t0, TOP_N_OPIK)

    # Load all results for Opik top-N + summary
    all_results = []
    with open(RESULTS_JSONL, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                all_results.append(json.loads(line))

    if not skip_judge:
        log_top_n_to_opik(opik_logger)

    print_summary(all_results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--skip-judge", action="store_true")
    run(skip_judge=p.parse_args().skip_judge)
