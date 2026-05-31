"""
Deep diagnosis: re-run graph_retrieve_v2 live for 3 S1 and 3 S5 cases
to see EXACTLY what keywords are extracted, which nodes match,
and whether the vector retrieved the correct company document.
"""
import csv, json, os, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

if not os.environ.get("OPENAI_API_KEY"):
    raise EnvironmentError("OPENAI_API_KEY environment variable is not set")

from openai import OpenAI
from neo4j import GraphDatabase
import lancedb

from experiments.fibo_phase2.retrieval2 import extract_query_entities, _embed

NEO4J_URI  = os.environ.get("NEO4J_URI",      "bolt://32.199.136.193")
NEO4J_USER = os.environ.get("NEO4J_USERNAME", "neo4j")
NEO4J_PASS = os.environ.get("NEO4J_PASSWORD")
if not NEO4J_PASS:
    raise EnvironmentError("NEO4J_PASSWORD environment variable is not set")
LANCEDB_DIR = Path(__file__).resolve().parent / ".lancedb"
ARM = "medium"

# Target cases (3 S1 + 3 S5 lowest-scoring from diagnose_hybrid.py)
TARGET = [
    ("S1_FIN_COMP",  "ea48df6d", "Diluted EPS trend for PANW from 2022-24 and impact on shareholder returns amid dilution."),
    ("S1_FIN_COMP",  "4af93b03", "Net profit margins trend for ROST over the past 3 fiscal yrs."),
    ("S1_FIN_COMP",  "9045943c", "OI growth drivers for 2022-2024 include trends in R&D & intangible amort for The Cooper Companies (COO)."),
    ("S5_FN_MULTI",  "a54fecf0", "Cboe (CBOE) allocates capital primarily towards dividends/share buybacks vs growth investments."),
    ("S5_FN_MULTI",  "828fb2d1", "ROST's margin impact from growth drivers in the product mix segments."),
    ("S5_FN_MULTI",  "de4cb7cb", "Net sales & OI correlation with segments, global exposure risk for COO EU/US ticker."),
]

# Load gold answers
gold = {}
dataset = REPO_ROOT / "dataset" / "all_slices.csv"
with open(dataset, encoding="utf-8") as f:
    for row in csv.DictReader(f):
        gold[row["_id"]] = {"answer": row["answer"],
                            "ref_preview": row["references_joined"][:200]}


def diag_case(client, driver, table, slice_id, case_id, query):
    print(f"\n{'='*72}")
    print(f"[{slice_id}] {case_id}")
    print(f"Q: {query}")
    print(f"Ref doc preview: {gold[case_id]['ref_preview'].replace(chr(10),' ')[:150]}")

    # 1. Keyword extraction
    kw_data  = extract_query_entities(query, client)
    keywords = kw_data.get("keywords", [])
    print(f"\n[1] Keywords extracted: {keywords}")

    # 2. Neo4j: count matching nodes before retrieval
    with driver.session(database="neo4j") as s:
        r = s.run(
            "MATCH (n) WHERE n.arm=$arm "
            "AND any(kw IN $kw WHERE toLower(n.name) CONTAINS toLower(kw)) "
            "RETURN labels(n)[0] AS label, n.name AS name, "
            "       n.case_id AS cid, (n.source_text IS NOT NULL) AS has_st LIMIT 20",
            arm=ARM, kw=keywords
        )
        nodes = [dict(rec) for rec in r]

        # Also check TextChunk for THIS case specifically
        r2 = s.run(
            "MATCH (tc:TextChunk {case_id:$cid, arm:$arm}) "
            "RETURN tc.text IS NOT NULL AS has_text, left(tc.text,100) AS preview",
            cid=case_id, arm=ARM
        )
        chunk = r2.single()

    print(f"[2] Graph nodes matching keywords (arm={ARM}): {len(nodes)}")
    for n in nodes[:6]:
        st_flag = "src_text=Y" if n.get("has_st") else "src_text=N"
        same_case = "(THIS CASE)" if n.get("cid") == case_id else f"(case {n.get('cid','')})"
        print(f"    {n['label']:18s} {n['name'][:40]:40s} {st_flag} {same_case}")
    if len(nodes) > 6:
        print(f"    ... +{len(nodes)-6} more")

    if chunk:
        print(f"[2b] TextChunk for THIS case exists: {chunk['has_text']} | preview: {chunk['preview']}")
    else:
        print(f"[2b] TextChunk for THIS case (arm={ARM}): NOT FOUND")

    # 3. Check TextChunk reachability via HAS_SOURCE
    with driver.session(database="neo4j") as s:
        r3 = s.run(
            "MATCH (n)-[:HAS_SOURCE]->(tc:TextChunk {arm:$arm}) "
            "WHERE n.arm=$arm "
            "AND any(kw IN $kw WHERE toLower(n.name) CONTAINS toLower(kw)) "
            "RETURN n.name AS entity, tc.case_id AS chunk_cid, left(tc.text,80) AS chunk_preview "
            "LIMIT 5",
            arm=ARM, kw=keywords
        )
        chunks_via_hs = [dict(rec) for rec in r3]
    print(f"[3] TextChunks reachable via HAS_SOURCE for keyword-matched nodes: {len(chunks_via_hs)}")
    for c in chunks_via_hs:
        same = "(THIS CASE)" if c["chunk_cid"] == case_id else f"(case {c['chunk_cid']})"
        print(f"    {c['entity'][:30]:30s} -> chunk {c['chunk_cid']} {same}")
        print(f"      text: {c['chunk_preview'].replace(chr(10),' ')}")

    # 4. Vector: what company did top-3 passages come from?
    vec = _embed(query, client)
    results = table.search(vec).limit(3).to_list()
    print(f"[4] Vector top-3 retrieved:")
    for i, r in enumerate(results, 1):
        doc_case = r.get("_id","?")
        doc_slice = r.get("slice","?")
        txt_preview = r.get("text","")[:120].replace("\n"," ")
        same = "(THIS CASE)" if doc_case == case_id else "(DIFFERENT CASE)"
        print(f"    [{i}] {doc_case} {doc_slice} {same}")
        print(f"         {txt_preview}...")

    # 5. Verdict
    print(f"\n[VERDICT]")
    if not nodes:
        print("  CAUSE A: Keyword search returned 0 nodes -> graph ctx = empty noise message")
        print(f"  Root: keywords {keywords[:4]} don't match any {ARM}-arm node names")
    elif not chunks_via_hs:
        print("  CAUSE B: Nodes found but NO TextChunks via HAS_SOURCE -> no source passages")
        print("  Root: TextChunk missing or HAS_SOURCE edge not created for these nodes")
    else:
        wrong_case_chunks = [c for c in chunks_via_hs if c["chunk_cid"] != case_id]
        if wrong_case_chunks:
            print(f"  CAUSE C: TextChunks found but from WRONG cases ({[c['chunk_cid'] for c in wrong_case_chunks]})")
            print("  Root: Keyword matched a node shared with another case's TextChunk")

    vec_correct = sum(1 for r in results if r.get("_id")==case_id)
    if vec_correct == 0:
        print(f"  CAUSE D: Vector retrieved 0 passages from the correct document ({case_id})")
        print("  Root: Cross-case semantic contamination in 180-case index")
    elif vec_correct < 3:
        print(f"  CAUSE D (partial): Vector got {vec_correct}/3 passages from correct document")


if __name__ == "__main__":
    client = OpenAI()
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASS))
    db = lancedb.connect(str(LANCEDB_DIR))
    table = db.open_table("finder_vector_p2")

    print(f"LanceDB rows: {table.count_rows()}  ARM: {ARM}")

    for slice_id, case_id, query in TARGET:
        diag_case(client, driver, table, slice_id, case_id, query)

    driver.close()
