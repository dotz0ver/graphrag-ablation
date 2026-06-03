"""
Phase-3.5 v3 ingestion runner.

Uses ingest_v3.py (MERGE on {name, arm, case_id}) with v3 arm tags.
Does NOT touch _v2 nodes.

Run:
  python experiments/fibo_phase3_5/run_pipeline_v3.py
"""
from __future__ import annotations

import logging, os, sys
from pathlib import Path

_here = Path(__file__).resolve().parent
sys.path.insert(0, str(_here))
sys.path.insert(0, str(_here.parent / "fibo_phase2"))

from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parents[2] / ".env")

import pandas as pd
from neo4j import GraphDatabase
from openai import OpenAI

from ingest2 import extract_graph, load_ontology_schema
from ingest_v3 import ingest_to_neo4j_v3

_results_dir = _here / "results"
_results_dir.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(_results_dir / "pipeline_v3.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

DATASET_PATH    = Path(__file__).resolve().parents[2] / "dataset" / "all_slices.csv"
CASES_PER_SLICE = 30
SLICES          = ["S1_FIN_COMP", "S2_FIN_NONQUANT_MULTI", "S3_CO_COMP",
                   "S4_CO_MULTI_NONQUANT", "S5_FN_MULTI", "S6_BASELINE_SINGLE"]
ARM_MAP = {
    "non-ontology_v3": "non-ontology",
    "small_v3":        "small",
    "medium_v3":       "medium",
    "large_v3":        "large",
}


def main() -> None:
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    driver = GraphDatabase.driver(
        os.environ["NEO4J_URI"],
        auth=(os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"]),
    )
    df = pd.read_csv(DATASET_PATH)

    total = len(SLICES) * CASES_PER_SLICE
    done  = 0

    for slice_id in SLICES:
        cases = df[df["slice"] == slice_id].head(CASES_PER_SLICE)
        logger.info("Slice %s — %d cases", slice_id, len(cases))

        for _, row in cases.iterrows():
            case_id = str(row["_id"])
            text    = str(row["references_joined"])
            done   += 1

            for v3_arm, base_arm in ARM_MAP.items():
                _, allowed_labels, allowed_rels = load_ontology_schema(base_arm)
                try:
                    graph, _, _, lat = extract_graph(text, base_arm, client)
                    n_nodes, n_rels  = ingest_to_neo4j_v3(
                        graph,
                        arm=v3_arm,
                        slice_id=slice_id,
                        case_id=case_id,
                        source_text=text,
                        driver=driver,
                        allowed_labels=allowed_labels,
                        allowed_rel_types=allowed_rels,
                    )
                    logger.info("[%d/%d] %s %s nodes=%d rels=%d lat=%.0fms",
                                done, total, case_id, v3_arm, n_nodes, n_rels, lat)
                except Exception as exc:
                    logger.error("FAILED %s %s: %s", case_id, v3_arm, exc)

    driver.close()
    logger.info("v3 ingestion complete.")


if __name__ == "__main__":
    main()
