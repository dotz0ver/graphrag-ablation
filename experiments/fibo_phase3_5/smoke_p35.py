"""
Phase-3.5 smoke test: REPORTED link creation rate in v2 nodes.

Queries Neo4j directly — no LLM calls.

Run:
  python experiments/fibo_phase3_5/smoke_p35.py
"""
from __future__ import annotations

import os, sys
from pathlib import Path
from collections import defaultdict

sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parents[2] / ".env")

from neo4j import GraphDatabase

V2_ARMS = ["non-ontology_v2", "small_v2", "medium_v2", "large_v2"]
SLICES  = ["S1_FIN_COMP", "S2_FIN_NONQUANT_MULTI", "S3_CO_COMP",
           "S4_CO_MULTI_NONQUANT", "S5_FN_MULTI", "S6_BASELINE_SINGLE"]


def main() -> None:
    driver = GraphDatabase.driver(
        os.environ["NEO4J_URI"],
        auth=(os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"]),
    )

    with driver.session(database="neo4j") as s:

        # 1. 노드 수 확인
        print("=== v2 노드 수 ===")
        r = s.run("""
            MATCH (n)
            WHERE n.arm IN ['non-ontology_v2','small_v2','medium_v2','large_v2']
            WITH labels(n)[0] AS label, n.arm AS arm, count(*) AS cnt
            RETURN label, arm, cnt ORDER BY label, arm
        """)
        for rec in r:
            print(f"  {rec['label']:20s}  {rec['arm']:18s}  n={rec['cnt']}")

        # 2. TextChunk 수
        print("\n=== TextChunk (v2) ===")
        r = s.run("""
            MATCH (tc:TextChunk)
            WHERE tc.arm IN ['non-ontology_v2','small_v2','medium_v2','large_v2']
            RETURN tc.arm AS arm, count(*) AS cnt ORDER BY arm
        """)
        for rec in r:
            print(f"  {rec['arm']:18s}  n={rec['cnt']}")

        # 3. REPORTED 생성율 (arm별)
        print("\n=== REPORTED 생성율 (arm별) ===")
        total_metrics = total_reported = 0
        for arm in V2_ARMS:
            r_m = s.run(
                "MATCH (m:FinancialMetric) WHERE m.arm = $arm RETURN count(m) AS n",
                arm=arm,
            )
            n_metrics = r_m.single()["n"]

            r_r = s.run(
                "MATCH (:Company)-[:REPORTED]->(m:FinancialMetric) WHERE m.arm = $arm "
                "RETURN count(m) AS n",
                arm=arm,
            )
            n_reported = r_r.single()["n"]

            orphans = n_metrics - n_reported
            rate    = n_reported / n_metrics if n_metrics else 0
            status  = "OK" if orphans == 0 else f"ORPHAN={orphans}"
            print(f"  {arm:18s}  metrics={n_metrics:4d}  reported={n_reported:4d}"
                  f"  rate={rate:.3f}  {status}")
            total_metrics  += n_metrics
            total_reported += n_reported

        overall = total_reported / total_metrics if total_metrics else 0
        print(f"\n  TOTAL  metrics={total_metrics}  reported={total_reported}  "
              f"overall_rate={overall:.3f}")

        # 4. 슬라이스 × arm 교차 확인 (v2 coverage)
        print("\n=== 슬라이스 × arm TextChunk coverage ===")
        r = s.run("""
            MATCH (tc:TextChunk)
            WHERE tc.arm IN ['non-ontology_v2','small_v2','medium_v2','large_v2']
            RETURN tc.arm AS arm, tc.slice_id AS slice, count(*) AS cnt
            ORDER BY arm, slice
        """)
        grid: dict = defaultdict(dict)
        for rec in r:
            grid[rec['arm']][rec['slice']] = rec['cnt']

        header = "  " + f"{'arm':20s}" + "".join(f"  {s[-6:]:>6}" for s in SLICES)
        print(header)
        for arm in V2_ARMS:
            row = f"  {arm:20s}"
            for sl in SLICES:
                row += f"  {grid[arm].get(sl, 0):6d}"
            print(row)

    driver.close()


if __name__ == "__main__":
    main()
