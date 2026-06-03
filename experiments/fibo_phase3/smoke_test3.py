"""
Phase-3 smoke test.
Run from seocho repo root:
  python experiments/fibo_phase3/smoke_test3.py
"""
from __future__ import annotations
import os, sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

_here = Path(__file__).resolve().parent
sys.path.insert(0, str(_here))

from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parents[2] / ".env")

from neo4j import GraphDatabase
from openai import OpenAI
from text2cypher import text2cypher_retrieve

SAMPLES = [
    {
        "query": "Analysis of revenue growth trends for CrowdStrike (CRWD) FY22-FY23 and FY23-FY24.",
        "case_id": "b703f322",
        "arm": "medium",
        "slice": "S1_FIN_COMP",
    },
    {
        "query": "Trend in accrued CapEx for investment pace at LULU.",
        "case_id": "07a24577",
        "arm": "non-ontology",
        "slice": "S5_FN_MULTI",
    },
]


def main() -> None:
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    driver = GraphDatabase.driver(
        os.environ["NEO4J_URI"],
        auth=(os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"]),
    )

    for s in SAMPLES:
        print(f"\n{'='*70}")
        print(f"Slice : {s['slice']}")
        print(f"Arm   : {s['arm']}")
        print(f"Query : {s['query']}")

        ctx, cypher, error, lat = text2cypher_retrieve(
            s["query"], s["arm"], s["case_id"], driver, client
        )

        print(f"\n-- Generated Cypher ({lat:.0f}ms) --")
        print(cypher)
        if error:
            print(f"\n-- Execution Error --")
            print(error)
        else:
            print(f"\n-- Graph Context --")
            print(ctx)

    driver.close()


if __name__ == "__main__":
    main()
