"""
Phase-3 evaluation runner.
Run from seocho repo root:
  python experiments/fibo_phase3/run_eval3.py
"""
from __future__ import annotations

import json, logging, os, sys, time
from pathlib import Path

_here = Path(__file__).resolve().parent
sys.path.insert(0, str(_here))                            # retrieval3, text2cypher
sys.path.insert(0, str(_here.parent / "fibo_phase1"))    # eval_metrics

import lancedb
import pandas as pd
from dotenv import load_dotenv
from neo4j import GraphDatabase
from openai import OpenAI

from eval_metrics import number_overlap, token_f1, judge_score
from retrieval3 import retrieve

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

_results_dir = _here / "results"
_results_dir.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(_results_dir / "run_eval3.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────

DATASET_PATH    = Path(__file__).resolve().parents[2] / "dataset" / "all_slices.csv"
LANCEDB_PATH    = Path(__file__).resolve().parents[1] / "fibo_phase2" / ".lancedb"
VECTOR_TABLE    = "finder_vector_p2"
CASES_PER_SLICE = 30
ARMS            = ["non-ontology", "small", "medium", "large"]
SLICES          = ["S1_FIN_COMP", "S2_FIN_NONQUANT_MULTI", "S3_CO_COMP",
                   "S4_CO_MULTI_NONQUANT", "S5_FN_MULTI", "S6_BASELINE_SINGLE"]
OUTPUT_PATH     = _results_dir / "eval_results_p3.jsonl"

GENERATION_PROMPT = """\
You are a financial analyst assistant. Answer the question using ONLY the context provided.
Do not add any information not present in the context.
If the context is insufficient, respond: "Insufficient context to answer."

=== CONTEXT ===
{context}

=== QUESTION ===
{query}

Answer:"""


def generate_answer(query: str, context: str, client: OpenAI) -> tuple[str, float]:
    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": GENERATION_PROMPT.format(
            context=context, query=query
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

    total = len(SLICES) * CASES_PER_SLICE * (1 + len(ARMS) * 2)
    done  = 0

    with OUTPUT_PATH.open("w", encoding="utf-8") as fout:
        for slice_id in SLICES:
            cases = df[df["slice"] == slice_id].head(CASES_PER_SLICE)
            logger.info("Slice %s — %d cases", slice_id, len(cases))

            for _, row in cases.iterrows():
                query   = row["query"]
                gold    = str(row["answer"])
                case_id = str(row["_id"])

                modes_arms = [("vector", "non-ontology")]
                for arm in ARMS:
                    modes_arms.append(("graph", arm))
                    modes_arms.append(("hybrid", arm))

                for mode, arm in modes_arms:
                    try:
                        ret = retrieve(
                            mode=mode, arm=arm, query=query,
                            case_id=case_id, lancedb_table=table,
                            neo4j_driver=driver, openai_client=client,
                        )
                        answer, gen_lat = generate_answer(query, ret["context"], client)
                        ov  = number_overlap(gold, answer)
                        tf1 = token_f1(gold, answer)
                        j   = judge_score(query, gold, answer, client)

                        record = {
                            "mode": mode, "arm": arm, "slice": slice_id,
                            "case_id": case_id, "query": query,
                            "context_len": len(ret["context"]),
                            "cypher": ret.get("cypher"),
                            "cypher_error": ret.get("cypher_error"),
                            "answer": answer,
                            "latency_vector_ms": ret.get("latency_vector_ms", 0),
                            "latency_graph_ms":  ret.get("latency_graph_ms", 0),
                            "latency_gen_ms": gen_lat,
                            "number_overlap": ov,
                            "token_f1": tf1,
                            "judge_score":    j["judge_score"],
                            "judge_verdict":  j["judge_verdict"],
                            "judge_matched":  j["judge_matched"],
                            "judge_missing":  j["judge_missing"],
                            "judge_rationale": j["judge_rationale"],
                        }
                        fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                        fout.flush()
                    except Exception as exc:
                        logger.error("FAILED mode=%s arm=%s case=%s: %s", mode, arm, case_id, exc)

                    done += 1
                    if done % 50 == 0:
                        logger.info("Progress: %d / %d", done, total)

    driver.close()
    logger.info("Done. Results -> %s", OUTPUT_PATH)


if __name__ == "__main__":
    main()
