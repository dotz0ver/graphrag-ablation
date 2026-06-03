"""
Phase-3.5 graph ingestion.

Identical to Phase-2 pipeline except:
  - Uses REPORTED-enforced prompt (ingest2.py with CRITICAL RULE block)
  - Arm tags: non-ontology_v2 / small_v2 / medium_v2 / large_v2
  - Does NOT touch existing Phase-2/3 nodes (different arm tags)

Run:
  python experiments/fibo_phase3_5/run_pipeline_p35.py
"""
from __future__ import annotations

import logging, os, sys, time
from pathlib import Path

_here = Path(__file__).resolve().parent
sys.path.insert(0, str(_here.parent / "fibo_phase2"))   # ingest2

from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parents[2] / ".env")

import pandas as pd
from neo4j import GraphDatabase
from openai import OpenAI

from ingest2 import extract_graph, ingest_to_neo4j, load_ontology_schema

_results_dir = _here / "results"
_results_dir.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(_results_dir / "pipeline_p35.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

DATASET_PATH    = Path(__file__).resolve().parents[2] / "dataset" / "all_slices.csv"
CASES_PER_SLICE = 30
SLICES          = ["S1_FIN_COMP", "S2_FIN_NONQUANT_MULTI", "S3_CO_COMP",
                   "S4_CO_MULTI_NONQUANT", "S5_FN_MULTI", "S6_BASELINE_SINGLE"]

# v2 tags → base arm name for ontology loading
ARM_MAP = {
    "non-ontology_v2": "non-ontology",
    "small_v2":        "small",
    "medium_v2":       "medium",
    "large_v2":        "large",
}


def main() -> None:
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    driver = GraphDatabase.driver(
        os.environ["NEO4J_URI"],
        auth=(os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"]),
    )
    df = pd.read_csv(DATASET_PATH)

    total_cases = len(SLICES) * CASES_PER_SLICE
    done = 0

    for slice_id in SLICES:
        cases = df[df["slice"] == slice_id].head(CASES_PER_SLICE)
        logger.info("Slice %s — %d cases", slice_id, len(cases))

        for _, row in cases.iterrows():
            case_id = str(row["_id"])
            text    = str(row["references_joined"])
            done   += 1

            for v2_arm, base_arm in ARM_MAP.items():
                _, allowed_labels, allowed_rels = load_ontology_schema(base_arm)
                try:
                    graph, _, _, lat = extract_graph(text, base_arm, client)
                    n_nodes, n_rels = ingest_to_neo4j(
                        graph,
                        arm=v2_arm,           # store with v2 tag
                        slice_id=slice_id,
                        case_id=case_id,
                        source_text=text,
                        driver=driver,
                        allowed_labels=allowed_labels,
                        allowed_rel_types=allowed_rels,
                    )
                    logger.info(
                        "[%d/%d] %s %s (%s) nodes=%d rels=%d lat=%.0fms",
                        done, total_cases, case_id, v2_arm, slice_id,
                        n_nodes, n_rels, lat,
                    )
                except Exception as exc:
                    logger.error("FAILED %s %s: %s", case_id, v2_arm, exc)

    driver.close()
    logger.info("Ingestion complete.")


if __name__ == "__main__":
    main()
