"""
Phase-3.5 v3 smoke test — isolation 검증.

확인 항목:
  1. 동일 metric 노드에 여러 회사 REPORTED 연결 오염이 사라졌는가
  2. metric.case_id == REPORTED.case_id (소유권 일치)
  3. 고아 FinancialMetric (REPORTED 없는 노드) 수
  4. S1/S2/S5 대표 케이스 v2 vs v3 graph context 비교

Run:
  python experiments/fibo_phase3_5/smoke_v3.py
"""
from __future__ import annotations

import os, sys
from collections import defaultdict
sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
load_dotenv(__import__("pathlib").Path(__file__).resolve().parents[2] / ".env")
from neo4j import GraphDatabase

V3_ARMS = ["non-ontology_v3", "small_v3", "medium_v3", "large_v3"]
V2_ARMS = ["non-ontology_v2", "small_v2", "medium_v2", "large_v2"]


def run(driver):
    with driver.session(database="neo4j") as s:

        # ── 1. 노드 수 ────────────────────────────────────────────────────────
        print("=== v3 노드 수 ===")
        r = s.run("""
            MATCH (n) WHERE n.arm IN $arms
            WITH labels(n)[0] AS label, n.arm AS arm, count(*) AS cnt
            RETURN label, arm, cnt ORDER BY label, arm
        """, arms=V3_ARMS)
        for rec in r:
            print(f"  {rec['label']:20s}  {rec['arm']:20s}  n={rec['cnt']}")

        # ── 2. 고아 확인 ──────────────────────────────────────────────────────
        print("\n=== 실제 고아 FinancialMetric ===")
        for arm in V3_ARMS:
            r = s.run("""
                MATCH (m:FinancialMetric) WHERE m.arm = $arm
                AND NOT ()-[:REPORTED]->(m)
                RETURN count(m) AS orphans
            """, arm=arm)
            n = r.single()["orphans"]
            print(f"  {arm:20s}  orphans={n}  {'OK' if n==0 else 'WARN'}")

        # ── 3. 오염 검사: metric 1개에 여러 회사 연결 ────────────────────────
        print("\n=== MERGE 오염 검사: 동일 metric에 REPORTED 회사 수 분포 ===")
        print("  (v3에서 모든 metric이 1개 회사와만 연결되면 정상)")
        for arm in V3_ARMS:
            r = s.run("""
                MATCH (c:Company)-[:REPORTED]->(m:FinancialMetric)
                WHERE m.arm = $arm
                WITH m, count(DISTINCT c) AS co_count
                RETURN co_count, count(m) AS metric_cnt
                ORDER BY co_count DESC
            """, arm=arm)
            rows = list(r)
            contaminated = sum(rec["metric_cnt"] for rec in rows if rec["co_count"] > 1)
            total = sum(rec["metric_cnt"] for rec in rows)
            dist  = {rec["co_count"]: rec["metric_cnt"] for rec in rows}
            print(f"  {arm:20s}  total={total}  contaminated={contaminated}  dist={dict(sorted(dist.items()))}")

        # ── 4. case_id 일치 검사 ─────────────────────────────────────────────
        print("\n=== metric.case_id vs REPORTED.case_id 일치율 ===")
        for arm in V3_ARMS:
            r = s.run("""
                MATCH (c:Company)-[rel:REPORTED]->(m:FinancialMetric)
                WHERE m.arm = $arm
                RETURN
                  count(*) AS total,
                  sum(CASE WHEN m.case_id = rel.case_id THEN 1 ELSE 0 END) AS matched
            """, arm=arm)
            rec = r.single()
            total   = rec["total"]
            matched = rec["matched"]
            rate    = matched / total if total else 0
            print(f"  {arm:20s}  total={total}  matched={matched}  rate={rate:.3f}")

        # ── 5. v2 vs v3 대표 케이스 비교 ─────────────────────────────────────
        print("\n=== v2 vs v3: S1 CrowdStrike 'Total Revenue' REPORTED 소유 회사 수 ===")
        for arm_suffix, arms in [("v2", V2_ARMS[:1]), ("v3", V3_ARMS[:1])]:
            r = s.run("""
                MATCH (c:Company)-[:REPORTED]->(m:FinancialMetric)
                WHERE m.name = 'Total Revenue' AND m.arm = $arm
                  AND m.year IN ['2021','2022','2023','2024']
                RETURN m.year, m.value, count(DISTINCT c) AS co_count,
                       collect(DISTINCT c.name)[..3] AS sample_companies
                ORDER BY m.year
            """, arm=arms[0])
            rows = list(r)
            print(f"  [{arm_suffix}] arm={arms[0]}")
            for rec in rows:
                print(f"    year={rec['m.year']}  value={rec['m.value']}  "
                      f"co_count={rec['co_count']}  companies={rec['sample_companies']}")
            if not rows:
                print("    -> 0 rows")

        print("\n=== v2 vs v3: S2 LULU — lululemon REPORTED 메트릭 비교 ===")
        for arm_suffix, arm in [("v2", "non-ontology_v2"), ("v3", "non-ontology_v3")]:
            r = s.run("""
                MATCH (c:Company)-[:REPORTED]->(m:FinancialMetric)
                WHERE toLower(c.name) CONTAINS 'lulu' AND c.arm = $arm
                  AND c.case_id = 'a6960aa5'
                RETURN m.name, m.value, m.year, m.case_id
                LIMIT 5
            """, arm=arm)
            rows = list(r)
            print(f"  [{arm_suffix}] arm={arm}  LULU(a6960aa5) REPORTED metrics:")
            for rec in rows:
                print(f"    {rec['m.name']!r:40s}  value={rec['m.value']}  metric_case={rec['m.case_id']}")
            if not rows:
                print("    -> 0 rows")

        print("\n=== v2 vs v3: S5 CBOE case=a54fecf0 REPORTED 소유자 ===")
        for arm_suffix, arm in [("v2", "non-ontology_v2"), ("v3", "non-ontology_v3")]:
            r = s.run("""
                MATCH (c:Company)-[:REPORTED]->(m:FinancialMetric)
                WHERE m.case_id = 'a54fecf0' AND m.arm = $arm
                RETURN c.name AS company, c.case_id AS co_case,
                       m.name AS metric, m.case_id AS metric_case
                LIMIT 5
            """, arm=arm)
            rows = list(r)
            print(f"  [{arm_suffix}] arm={arm}:")
            for rec in rows:
                match = "OK" if rec["co_case"] == rec["metric_case"] else "MISMATCH"
                print(f"    company={rec['company']!r:30s}  co_case={rec['co_case']}  "
                      f"metric_case={rec['metric_case']}  [{match}]")
            if not rows:
                print("    -> 0 rows")

        # ── 6. cross-case 링크 단절 확인 ─────────────────────────────────────
        print("\n=== cross-case 엔티티 링크 단절 확인 (v3 설계상 의도된 동작) ===")
        print("  질문: v3에서 동일 회사명이 여러 case_id로 존재하는가?")
        r = s.run("""
            MATCH (c:Company) WHERE c.arm = 'non-ontology_v3'
              AND toLower(c.name) CONTAINS 'crowdstrike'
            RETURN c.name, c.case_id, c.slice_id
            LIMIT 10
        """)
        rows = list(r)
        print(f"  CrowdStrike 노드 수 (non-ontology_v3): {len(rows)}")
        for rec in rows:
            print(f"    name={rec['c.name']!r}  case={rec['c.case_id']}  slice={rec['c.slice_id']}")


def main():
    driver = GraphDatabase.driver(
        os.environ["NEO4J_URI"],
        auth=(os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"]),
    )
    run(driver)
    driver.close()


if __name__ == "__main__":
    main()
