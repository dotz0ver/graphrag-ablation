"""
Phase-2 smoke test — 5 cases (1 per slice S1-S5).

Verifies two fixes applied in this iteration:
  Fix 1 — TextChunk node: source text lives in (:TextChunk {case_id, arm})
           connected via (:Entity)-[:HAS_SOURCE]->(:TextChunk).
           Same company in multiple cases → multiple TextChunks, no overwrite.
  Fix 2 — Ticker expansion: keywords are expanded bidirectionally so
           "ROST" matches "Ross Stores" nodes and vice versa.

Output per case:
  Keywords extracted (after expansion)
  TextChunks linked to matched entities
  V1 answer (phase-1: case_id lookup, no source text)
  V2 answer (phase-2: keyword + TextChunk)
  Insufficient ctx: v1 / v2

Run:
  python experiments/fibo_phase2/smoke_test2.py
"""

from __future__ import annotations

import csv, os, sys, time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

if not os.environ.get("OPENAI_API_KEY"):
    raise EnvironmentError("OPENAI_API_KEY environment variable is not set")

from openai import OpenAI
from neo4j import GraphDatabase

from experiments.fibo_phase2.ingest2 import (
    extract_graph, ingest_to_neo4j, load_ontology_schema,
)
from experiments.fibo_phase2.retrieval2 import (
    extract_query_entities, graph_retrieve_v2, generate_answer,
)
from experiments.fibo_phase1.retrieval import graph_retrieve as graph_retrieve_v1

NEO4J_URI  = os.environ.get("NEO4J_URI",      "bolt://32.199.136.193")
NEO4J_USER = os.environ.get("NEO4J_USERNAME", "neo4j")
NEO4J_PASS = os.environ.get("NEO4J_PASSWORD")
if not NEO4J_PASS:
    raise EnvironmentError("NEO4J_PASSWORD environment variable is not set")
SMOKE_ARM  = "non-ontology"
INSUF      = "Insufficient context to answer"
PASS       = "[PASS]"
FAIL       = "[FAIL]"


def load_smoke_cases() -> list:
    target = ["S1_FIN_COMP","S2_FIN_NONQUANT_MULTI","S3_CO_COMP",
              "S4_CO_MULTI_NONQUANT","S5_FN_MULTI"]
    seen, cases = {}, []
    with open(REPO_ROOT / "dataset" / "all_slices.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            s = row["slice"]
            if s in target and s not in seen:
                seen[s] = True
                cases.append(row)
                if len(cases) == len(target):
                    break
    return cases


def step1_ingest(cases, driver, openai_client) -> None:
    print("\n=== Step 1: Ingest with TextChunk nodes ===")
    _, allowed_labels, allowed_rel_types = load_ontology_schema(SMOKE_ARM)

    for row in cases:
        case_id, slice_id, text = row["_id"], row["slice"], row["references_joined"]
        t0 = time.perf_counter()
        graph, _, _, _ = extract_graph(text, SMOKE_ARM, openai_client)
        nodes_n, rels_n = ingest_to_neo4j(
            graph,
            arm=SMOKE_ARM, slice_id=slice_id, case_id=case_id,
            source_text=text, driver=driver,
            allowed_labels=allowed_labels, allowed_rel_types=allowed_rel_types,
        )
        elapsed = (time.perf_counter() - t0) * 1000
        print(f"  {slice_id:28s} {case_id}  entities={nodes_n} rels={rels_n}  {elapsed:.0f}ms")

    with driver.session(database="neo4j") as s:
        tc_cnt = s.run("MATCH (tc:TextChunk {arm:$a}) RETURN count(tc) AS n",
                       a=SMOKE_ARM).single()["n"]
        hs_cnt = s.run("MATCH ()-[:HAS_SOURCE]->(tc:TextChunk {arm:$a}) RETURN count(*) AS n",
                       a=SMOKE_ARM).single()["n"]

    print(f"\n  TextChunk nodes: {tc_cnt}  (expected >= {len(cases)})")
    print(f"  HAS_SOURCE edges: {hs_cnt}")
    flag = PASS if tc_cnt >= len(cases) else FAIL
    print(f"  {flag} TextChunk creation {'OK' if flag==PASS else 'FAILED'}")


def step2_compare(cases, driver, openai_client) -> None:
    print("\n=== Step 2: Retrieval & generation comparison ===")
    insuf_v1 = insuf_v2 = 0

    for row in cases:
        case_id, slice_id, query = row["_id"], row["slice"], row["query"]

        print(f"\n{'─'*72}")
        print(f"[{slice_id}] {case_id}")
        print(f"Q: {query}")

        # Keyword extraction with expansion
        kw_data  = extract_query_entities(query, openai_client)
        keywords = kw_data.get("keywords", [])
        print(f"Keywords (expanded): {keywords[:8]}{'...' if len(keywords)>8 else ''}")

        # Phase-1: case_id lookup, no TextChunk
        ctx_v1 = graph_retrieve_v1(case_id, SMOKE_ARM, driver)
        ans_v1, _ = generate_answer(query, ctx_v1, openai_client)
        bad_v1 = INSUF.lower() in ans_v1.lower()
        insuf_v1 += int(bad_v1)

        # Phase-2: keyword search + TextChunk traversal
        ctx_v2, kw_used = graph_retrieve_v2(query, SMOKE_ARM, driver, openai_client)
        has_source = "=== Source Passages" in ctx_v2
        ans_v2, _ = generate_answer(query, ctx_v2, openai_client)
        bad_v2 = INSUF.lower() in ans_v2.lower()
        insuf_v2 += int(bad_v2)

        print(f"  TextChunk passages in v2 ctx: {'YES' if has_source else 'NO'}")
        print(f"  V1: {ans_v1[:180].strip()}")
        print(f"  V2: {ans_v2[:180].strip()}")
        print(f"  Insufficient  v1: {'YES' if bad_v1 else 'no'}  "
              f"v2: {'YES' if bad_v2 else 'no'}")

    n = len(cases)
    print(f"\n{'='*72}")
    print(f"  SMOKE TEST SUMMARY  (n={n}, arm={SMOKE_ARM})")
    print(f"  'Insufficient context' rate:")
    print(f"    Phase-1 (case_id, no TextChunk): {insuf_v1}/{n}  ({100*insuf_v1//n}%)")
    print(f"    Phase-2 (keyword + TextChunk):   {insuf_v2}/{n}  ({100*insuf_v2//n}%)")
    delta = insuf_v1 - insuf_v2
    if delta > 0:
        print(f"  {PASS} 'Insufficient context' reduced by {delta} case(s)")
    elif insuf_v2 == 0:
        print(f"  {PASS} No 'Insufficient context' in phase-2")
    else:
        print(f"  Remaining failures: {insuf_v2} — see per-case notes above")
    print(f"{'='*72}")


if __name__ == "__main__":
    print("=== Phase-2 smoke test (TextChunk + ticker expansion) ===")
    client = OpenAI()
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASS))
    with driver.session(database="neo4j") as s:
        assert s.run("RETURN 1 AS ok").single()["ok"] == 1
    print("Neo4j: OK")

    cases = load_smoke_cases()
    print(f"Cases: {[c['slice'] for c in cases]}")

    step1_ingest(cases, driver, client)
    step2_compare(cases, driver, client)
    driver.close()
