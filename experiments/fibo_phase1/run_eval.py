"""
fibo-phase1 evaluation runner — vector / graph / hybrid × 60 cases.

Modes evaluated (9 total):
  vector                    — LanceDB semantic search, no graph
  graph  × {non-ontology, small, medium, large}
  hybrid × {non-ontology, small, medium, large}

Per case per mode:
  1. Retrieve context
  2. Generate answer with gpt-4o-mini
  3. Score: number_overlap + token_f1 + judge_score (gpt-4o-mini judge)
  4. Log to Opik with 5 tags: model, arm, slice, prompt, mode

Results aggregated per (slice × mode) and printed as a summary table.

Ethics (CLAUDE.md §19):
  - answer column used ONLY for scoring, never in retrieval/generation prompts
  - references_joined is the LanceDB source; the LLM sees it only as retrieved context

Usage:
  python experiments/fibo_phase1/run_eval.py [--skip-judge]
  --skip-judge  Skip LLM judge calls (fast offline run with overlap+f1 only)
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

if not os.environ.get("OPENAI_API_KEY"):
    raise EnvironmentError("OPENAI_API_KEY environment variable is not set")

from experiments.fibo_phase1.eval_metrics import score_answer
from experiments.fibo_phase1.opik_logger import (
    ExperimentTags, FiboPhase1Logger, prompt_hash,
)
from experiments.fibo_phase1.retrieval import (
    GENERATION_PROMPT_TEMPLATE,
    generate_answer,
    graph_retrieve,
    hybrid_retrieve,
    vector_retrieve,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_eval")

DATASET_PATH      = REPO_ROOT / "dataset" / "all_slices.csv"
LANCEDB_DIR       = Path(__file__).resolve().parent / ".lancedb"
TABLE_NAME        = "finder_vector_0530"
SAMPLES_PER_SLICE = 10
GRAPH_ARMS        = ["non-ontology", "small", "medium", "large"]
GEN_MODEL         = "gpt-4o-mini"
JUDGE_MODEL       = "gpt-4o-mini"       # different prompt = reduced self-preference
NEO4J_URI         = os.environ.get("NEO4J_URI",      "bolt://32.199.136.193")
NEO4J_USER        = os.environ.get("NEO4J_USERNAME", "neo4j")
NEO4J_PASS        = os.environ.get("NEO4J_PASSWORD")

GEN_PROMPT_H = prompt_hash(GENERATION_PROMPT_TEMPLATE)

# 9 evaluation modes: (mode_label, arm_tag, arm_for_graph)
EVAL_MODES: List[Tuple[str, str, str]] = [
    ("vector", "vector",        ""),
    ("graph",  "non-ontology",  "non-ontology"),
    ("graph",  "small",         "small"),
    ("graph",  "medium",        "medium"),
    ("graph",  "large",         "large"),
    ("hybrid", "non-ontology",  "non-ontology"),
    ("hybrid", "small",         "small"),
    ("hybrid", "medium",        "medium"),
    ("hybrid", "large",         "large"),
]


def load_sample(path: Path, n: int = SAMPLES_PER_SLICE) -> List[dict]:
    slices: dict = {}
    rows: List[dict] = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            s = row["slice"]
            slices.setdefault(s, 0)
            if slices[s] < n:
                rows.append(row)
                slices[s] += 1
    return rows


def print_results(all_results: List[dict]) -> None:
    """Aggregate and print results by (slice x mode)."""
    # key: (slice, mode_label, arm)
    agg: Dict[Tuple, Dict] = defaultdict(lambda: {
        "n": 0, "overlap": 0.0, "f1": 0.0,
        "judge": 0.0, "correct": 0, "partial": 0, "incorrect": 0,
    })
    for r in all_results:
        key = (r["slice"], r["mode"], r["arm"])
        a = agg[key]
        a["n"] += 1
        a["overlap"] += r.get("number_overlap", 0.0)
        a["f1"]      += r.get("token_f1", 0.0)
        js = r.get("judge_score")
        if js is not None:
            a["judge"] += js
            v = r.get("judge_verdict", "incorrect")
            a[v] = a.get(v, 0) + 1

    print("\n" + "=" * 90)
    print(f"  {'MODE':<8} {'ARM':<16} {'SLICE':<26} "
          f"{'OVERLAP':>8} {'F1':>7} {'JUDGE':>7} {'C/P/I':>8}")
    print("-" * 90)

    # Sort: slice → mode → arm
    for key in sorted(agg.keys(), key=lambda k: (k[0], k[1], k[2])):
        slice_id, mode, arm = key
        a = agg[key]
        n = a["n"] or 1
        judge_str = f"{a['judge']/n:.3f}" if a["judge"] > 0 else "  -  "
        cpi = f"{a['correct']}/{a['partial']}/{a['incorrect']}"
        print(
            f"  {mode:<8} {arm:<16} {slice_id:<26} "
            f"{a['overlap']/n:>8.3f} {a['f1']/n:>7.3f} {judge_str:>7} {cpi:>8}"
        )
    print("=" * 90)

    # Summary by mode × arm (across all slices)
    print("\n--- Overall summary (all slices) ---")
    print(f"  {'MODE':<8} {'ARM':<16} {'CASES':>6} "
          f"{'OVERLAP':>8} {'F1':>7} {'JUDGE':>7} {'C/P/I':>8}")
    print("-" * 60)
    overall: Dict[Tuple, Dict] = defaultdict(lambda: {
        "n": 0, "overlap": 0.0, "f1": 0.0,
        "judge": 0.0, "correct": 0, "partial": 0, "incorrect": 0,
    })
    for r in all_results:
        key2 = (r["mode"], r["arm"])
        a = overall[key2]
        a["n"] += 1
        a["overlap"] += r.get("number_overlap", 0.0)
        a["f1"]      += r.get("token_f1", 0.0)
        js = r.get("judge_score")
        if js is not None:
            a["judge"] += js
            v = r.get("judge_verdict", "incorrect")
            a[v] = a.get(v, 0) + 1
    for key2 in sorted(overall.keys()):
        mode, arm = key2
        a = overall[key2]
        n = a["n"] or 1
        judge_str = f"{a['judge']/n:.3f}" if a["judge"] > 0 else "  -  "
        cpi = f"{a['correct']}/{a['partial']}/{a['incorrect']}"
        print(
            f"  {mode:<8} {arm:<16} {n:>6} "
            f"{a['overlap']/n:>8.3f} {a['f1']/n:>7.3f} {judge_str:>7} {cpi:>8}"
        )


def run(skip_judge: bool = False) -> None:
    from neo4j import GraphDatabase
    from openai import OpenAI
    import lancedb

    openai_client = OpenAI()
    neo4j_driver  = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASS))
    opik_logger   = FiboPhase1Logger()

    db    = lancedb.connect(str(LANCEDB_DIR))
    table = db.open_table(TABLE_NAME)

    # Verify
    with neo4j_driver.session(database="neo4j") as s:
        assert s.run("RETURN 1 AS ok").single()["ok"] == 1
    logger.info("Neo4j OK | LanceDB rows=%d | modes=%d", table.count_rows(), len(EVAL_MODES))

    rows = load_sample(DATASET_PATH)
    logger.info("Loaded %d cases", len(rows))

    all_results: List[dict] = []
    grand_t0 = time.perf_counter()

    for mode_label, arm_tag, graph_arm in EVAL_MODES:
        logger.info("=== MODE: %s  ARM: %s ===", mode_label, arm_tag)

        for row in rows:
            case_id  = row["_id"]
            slice_id = row["slice"]
            query    = row["query"]
            gold     = row["answer"]   # used ONLY for scoring, never in prompts

            tags = ExperimentTags(
                model    = GEN_MODEL,
                arm      = arm_tag,
                slice_id = slice_id,
                prompt_h = GEN_PROMPT_H,
                mode     = mode_label,
            )

            t0 = time.perf_counter()
            error_msg = ""
            context = retrieved_ctx = ""
            answer = ""
            scores: dict = {}

            try:
                # ── Retrieval ───────────────────────────────────────────
                if mode_label == "vector":
                    context = vector_retrieve(query, table, openai_client)
                elif mode_label == "graph":
                    context = graph_retrieve(case_id, graph_arm, neo4j_driver)
                else:  # hybrid
                    context = hybrid_retrieve(
                        query, case_id, graph_arm,
                        table, neo4j_driver, openai_client,
                    )
                retrieved_ctx = context

                # ── Generation ──────────────────────────────────────────
                answer, gen_ms = generate_answer(query, context, openai_client)

                # ── Scoring ─────────────────────────────────────────────
                scores = score_answer(
                    query          = query,
                    gold           = gold,
                    candidate      = answer,
                    openai_client  = openai_client,
                    judge_model    = JUDGE_MODEL,
                    run_judge      = not skip_judge,
                )

            except Exception as exc:
                error_msg = f"{type(exc).__name__}: {exc}"
                logger.error("mode=%s arm=%s case=%s: %s",
                             mode_label, arm_tag, case_id, error_msg)
                scores = {"number_overlap": 0.0, "token_f1": 0.0,
                          "judge_score": 0.0, "judge_verdict": "incorrect",
                          "judge_rationale": error_msg}

            latency_ms = (time.perf_counter() - t0) * 1000

            # ── Opik logging ────────────────────────────────────────────
            try:
                opik_logger.log_eval_trace(
                    case_id          = case_id,
                    tags             = tags,
                    query            = query,
                    retrieved_context= retrieved_ctx,
                    generated_answer = answer,
                    score            = scores.get("judge_score") or 0.0,
                    score_rationale  = scores.get("judge_rationale", ""),
                    latency_ms       = latency_ms,
                    extra_metadata   = {
                        "number_overlap": scores.get("number_overlap", 0.0),
                        "token_f1":       scores.get("token_f1", 0.0),
                        "judge_verdict":  scores.get("judge_verdict", ""),
                        "judge_model":    JUDGE_MODEL,
                        "judge_prompt":   scores.get("judge_prompt_ver", ""),
                        "error":          error_msg or None,
                    },
                )
            except Exception as opik_exc:
                logger.warning("Opik log failed (non-fatal): %s", opik_exc)

            result = {
                "mode":  mode_label, "arm": arm_tag,
                "slice": slice_id,   "case_id": case_id,
                **scores,
            }
            all_results.append(result)

            verdict = scores.get("judge_verdict", "-") or "-"
            logger.info(
                "  %-8s %-15s %s  overlap=%.2f f1=%.2f judge=%s [%s]",
                mode_label, arm_tag, case_id,
                scores.get("number_overlap", 0),
                scores.get("token_f1", 0),
                f"{scores.get('judge_score', 0):.1f}" if not skip_judge else "-",
                verdict if not skip_judge else "skip",
            )

    neo4j_driver.close()
    elapsed = time.perf_counter() - grand_t0
    logger.info("Total wall-clock: %.1f s  (%d evaluations)", elapsed, len(all_results))

    print_results(all_results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="fibo-phase1 evaluation runner")
    parser.add_argument("--skip-judge", action="store_true",
                        help="Skip LLM judge — compute overlap+f1 only")
    args = parser.parse_args()
    run(skip_judge=args.skip_judge)
