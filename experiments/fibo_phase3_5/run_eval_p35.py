"""
Phase-3.5 evaluation runner.

Same as Phase-3 (text2cypher) but uses v2 arm tags:
  non-ontology_v2 / small_v2 / medium_v2 / large_v2

9 modes:
  vector                     — LanceDB Phase-2 index (arm-agnostic)
  graph/non-ontology_v2      — text2cypher on v2 graph
  graph/small_v2             ...
  graph/medium_v2            ...
  graph/large_v2             ...
  hybrid/non-ontology_v2     — vector + text2cypher
  hybrid/small_v2            ...
  hybrid/medium_v2           ...
  hybrid/large_v2            ...

Run:
  python experiments/fibo_phase3_5/run_eval_p35.py
"""
from __future__ import annotations

import json, logging, os, sys, time
from pathlib import Path

_here = Path(__file__).resolve().parent
sys.path.insert(0, str(_here.parent / "fibo_phase3"))   # retrieval3, text2cypher
sys.path.insert(0, str(_here.parent / "fibo_phase1"))   # eval_metrics

import lancedb
import pandas as pd
from dotenv import load_dotenv
from neo4j import GraphDatabase
from openai import OpenAI

from eval_metrics import number_overlap, token_f1, judge_score
from text2cypher import text2cypher_retrieve

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

_results_dir = _here / "results"
_results_dir.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(_results_dir / "run_eval_p35.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

DATASET_PATH    = Path(__file__).resolve().parents[2] / "dataset" / "all_slices.csv"
LANCEDB_PATH    = Path(__file__).resolve().parents[1] / "fibo_phase2" / ".lancedb"
VECTOR_TABLE    = "finder_vector_p2"
CASES_PER_SLICE = 30
V2_ARMS         = ["non-ontology_v2", "small_v2", "medium_v2", "large_v2"]
SLICES          = ["S1_FIN_COMP", "S2_FIN_NONQUANT_MULTI", "S3_CO_COMP",
                   "S4_CO_MULTI_NONQUANT", "S5_FN_MULTI", "S6_BASELINE_SINGLE"]
OUTPUT_PATH     = _results_dir / "eval_results_p35.jsonl"
TOP_K           = 3

GENERATION_PROMPT = """\
You are a financial analyst assistant. Answer the question using ONLY the context provided.
Do not add any information not present in the context.
If the context is insufficient, respond: "Insufficient context to answer."

=== CONTEXT ===
{context}

=== QUESTION ===
{query}

Answer:"""


def _vector_retrieve(query: str, table, client: OpenAI) -> tuple[str, float]:
    t0 = time.perf_counter()
    vec = client.embeddings.create(input=query, model="text-embedding-3-small").data[0].embedding
    rows = table.search(vec).limit(TOP_K).to_list()
    lat  = (time.perf_counter() - t0) * 1000
    return "\n\n".join(f"[Passage {i+1}]\n{r.get('text','')}" for i, r in enumerate(rows)), lat


def generate_answer(query: str, context: str, client: OpenAI) -> tuple[str, float]:
    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": GENERATION_PROMPT.format(
            context=context, query=query,
        )}],
        temperature=0, seed=42,
    )
    return resp.choices[0].message.content.strip(), (time.perf_counter() - t0) * 1000


def main() -> None:
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    driver = GraphDatabase.driver(
        os.environ["NEO4J_URI"],
        auth=(os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"]),
    )
    db    = lancedb.connect(str(LANCEDB_PATH))
    table = db.open_table(VECTOR_TABLE)
    df    = pd.read_csv(DATASET_PATH)

    # 9 modes: vector(1) + graph×4 + hybrid×4
    modes_arms = [("vector", "vector")]
    for arm in V2_ARMS:
        modes_arms.append(("graph",  arm))
        modes_arms.append(("hybrid", arm))

    total = len(SLICES) * CASES_PER_SLICE * len(modes_arms)
    done  = 0

    with OUTPUT_PATH.open("w", encoding="utf-8") as fout:
        for slice_id in SLICES:
            cases = df[df["slice"] == slice_id].head(CASES_PER_SLICE)
            logger.info("Slice %s — %d cases", slice_id, len(cases))

            for _, row in cases.iterrows():
                query   = row["query"]
                gold    = str(row["answer"])
                case_id = str(row["_id"])

                for mode, arm in modes_arms:
                    try:
                        vec_ctx = graph_ctx = cypher = cypher_err = None
                        vec_lat = graph_lat = 0.0

                        if mode == "vector":
                            vec_ctx, vec_lat = _vector_retrieve(query, table, client)
                            context = vec_ctx

                        elif mode == "graph":
                            graph_ctx, cypher, cypher_err, graph_lat = text2cypher_retrieve(
                                query, arm, case_id, driver, client
                            )
                            context = graph_ctx

                        else:  # hybrid
                            vec_ctx, vec_lat = _vector_retrieve(query, table, client)
                            graph_ctx, cypher, cypher_err, graph_lat = text2cypher_retrieve(
                                query, arm, case_id, driver, client
                            )
                            context = vec_ctx + "\n\n" + graph_ctx

                        answer, gen_lat = generate_answer(query, context, client)
                        j = judge_score(query, gold, answer, client)

                        record = {
                            "mode": mode, "arm": arm, "slice": slice_id,
                            "case_id": case_id, "query": query,
                            "context_len": len(context),
                            "cypher": cypher,
                            "cypher_error": cypher_err,
                            "answer": answer,
                            "latency_vector_ms": vec_lat,
                            "latency_graph_ms":  graph_lat,
                            "latency_gen_ms":    gen_lat,
                            "number_overlap":    number_overlap(gold, answer),
                            "token_f1":          token_f1(gold, answer),
                            "judge_score":       j["judge_score"],
                            "judge_verdict":     j["judge_verdict"],
                            "judge_matched":     j["judge_matched"],
                            "judge_missing":     j["judge_missing"],
                            "judge_rationale":   j["judge_rationale"],
                        }
                        fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                        fout.flush()

                    except Exception as exc:
                        logger.error("FAILED mode=%s arm=%s case=%s: %s",
                                     mode, arm, case_id, exc)

                    done += 1
                    if done % 100 == 0:
                        logger.info("Progress: %d / %d", done, total)

    driver.close()
    logger.info("Done -> %s", OUTPUT_PATH)


if __name__ == "__main__":
    main()
