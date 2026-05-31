"""
Phase-2 graph ingestion.

Key difference from phase-1 (ingest.py):
  Source text is stored in a SEPARATE TextChunk node, NOT as a node property.

  (:Entity)-[:HAS_SOURCE]->(:TextChunk {case_id, arm, slice_id, text})

  TextChunk is MERGE'd on (case_id, arm) — one chunk per case per arm.
  Multiple entities from the same case all link to the SAME TextChunk.
  When the same company (e.g. Cboe) appears in 5 different cases, each case
  gets its own TextChunk, and the Cboe entity node has 5 HAS_SOURCE edges
  pointing to 5 different TextChunks.  No overwriting.

Cypher safety (CLAUDE.md §8):
  - labels/rel-types validated with LABEL_RE before interpolation
  - all values are parameters
  - elementId() used throughout
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, FrozenSet, Optional, Tuple

REPO_ROOT    = Path(__file__).resolve().parents[2]
ONTOLOGY_DIR = REPO_ROOT / "examples" / "datasets"

ONTOLOGY_FILES: Dict[str, Path] = {
    "small":  ONTOLOGY_DIR / "fibo_minus.jsonld",
    "medium": ONTOLOGY_DIR / "fibo_base.jsonld",
    "large":  ONTOLOGY_DIR / "fibo_plus.jsonld",
}

LABEL_RE         = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
TEXT_CHUNK_LIMIT = 5000   # chars per TextChunk node

logger = logging.getLogger(__name__)


# ── Extraction prompt (same as phase-1) ──────────────────────────────────────

EXTRACTION_PROMPT_TEMPLATE = """\
You are a knowledge graph engineer specialising in financial document analysis. \
Extract a structured knowledge graph from the financial document text below.

=== ONTOLOGY SCHEMA ===
{ontology}

=== RAW DOCUMENT TEXT ===
{text}

=== EXTRACTION RULES ===
1. Extract every entity matching a node type in the ontology schema.
2. Extract every relationship matching a relationship type in the schema.
3. If schema says "no ontology constraint", use clear financial-domain labels \
(Company, FinancialMetric, Person …) and SCREAMING_SNAKE_CASE relationship types.
4. Every node MUST have a "name" property.
5. Node labels MUST exactly match ontology node type names (if provided).
6. Relationship types MUST exactly match ontology relationship type names (if provided).
7. Return ONLY valid JSON — no markdown, no explanation.

Required JSON structure:
{{
  "nodes": [
    {{"id": "n1", "label": "NodeType", "properties": {{"name": "EntityName", "value": "..."}}}}
  ],
  "relationships": [
    {{"source_id": "n1", "target_id": "n2", "type": "RELATIONSHIP_TYPE"}}
  ]
}}"""


def load_ontology_schema(arm: str) -> Tuple[str, Optional[FrozenSet[str]], Optional[FrozenSet[str]]]:
    if arm == "non-ontology":
        block = (
            "No ontology constraint. Extract financial entities freely. "
            "Suggested node types: Company, FinancialMetric, Person, Segment, Product, Risk. "
            "Suggested relationship types: REPORTED, EMPLOYS, HAS_SEGMENT, PRODUCES, FACES."
        )
        return block, None, None
    path  = ONTOLOGY_FILES[arm]
    data  = json.loads(path.read_text(encoding="utf-8"))
    nodes = {n: list(s.get("properties", {}).keys()) for n, s in data.get("nodes", {}).items()}
    rels  = {r: f"{s['source']} -> {s['target']}" for r, s in data.get("relationships", {}).items()}
    return json.dumps({"node_types": nodes, "relationship_types": rels}, indent=2), \
           frozenset(nodes.keys()), frozenset(rels.keys())


def build_prompt(text: str, arm: str) -> Tuple[str, str]:
    ontology_block, _, _ = load_ontology_schema(arm)
    return EXTRACTION_PROMPT_TEMPLATE.format(ontology=ontology_block, text=text[:6000]), ontology_block


def extract_graph(text: str, arm: str, openai_client: Any) -> Tuple[Dict, str, str, float]:
    filled, onto = build_prompt(text, arm)
    t0 = time.perf_counter()
    resp = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": filled}],
        temperature=0,
        response_format={"type": "json_object"},
        seed=42,
    )
    latency_ms = (time.perf_counter() - t0) * 1000
    raw = resp.choices[0].message.content or "{}"
    try:
        graph = json.loads(raw)
    except json.JSONDecodeError as exc:
        logger.warning("JSON parse failed arm=%s: %s", arm, exc)
        graph = {"nodes": [], "relationships": [], "_parse_error": str(exc)}
    graph.setdefault("nodes", [])
    graph.setdefault("relationships", [])
    return graph, filled, onto, latency_ms


def ingest_to_neo4j(
    graph: Dict,
    *,
    arm: str,
    slice_id: str,
    case_id: str,
    source_text: str,
    driver: Any,
    allowed_labels: Optional[FrozenSet[str]] = None,
    allowed_rel_types: Optional[FrozenSet[str]] = None,
) -> Tuple[int, int]:
    """
    Write nodes + relationships to DozerDB.

    For every case a :TextChunk node is MERGE'd on (case_id, arm).
    Every extracted entity node gets a [:HAS_SOURCE] edge to that TextChunk.
    This way:
      - Same company in 10 cases → 1 Company node + 10 TextChunk nodes
      - No source text is ever lost or overwritten
    """
    nodes_ingested = rels_ingested = 0
    local_id_to_eid: Dict[str, str] = {}
    chunk_text = source_text[:TEXT_CHUNK_LIMIT]

    with driver.session(database="neo4j") as session:

        # ── 1. Upsert the TextChunk for this case ─────────────────────────────
        r = session.run(
            "MERGE (tc:TextChunk {case_id: $cid, arm: $arm}) "
            "SET tc.text = $text, tc.slice_id = $sid "
            "RETURN elementId(tc) AS eid",
            cid=case_id, arm=arm, text=chunk_text, sid=slice_id,
        )
        chunk_eid = r.single()["eid"]

        # ── 2. Upsert entity nodes ─────────────────────────────────────────────
        for node in graph.get("nodes", []):
            label = str(node.get("label", "Entity")).strip()
            if not LABEL_RE.match(label):
                logger.warning("Skipping unsafe label %r", label)
                continue
            if allowed_labels is not None and label not in allowed_labels:
                continue

            props = {k: str(v) for k, v in node.get("properties", {}).items()}
            name  = props.get("name") or node.get("id") or "unknown"
            props.update({"name": name, "arm": arm, "slice_id": slice_id, "case_id": case_id})
            # source_text is NOT stored on the entity node — it lives in TextChunk

            r2 = session.run(
                f"MERGE (n:{label} {{name: $name, arm: $arm}}) "
                "SET n += $props "
                "RETURN elementId(n) AS eid",
                name=name, arm=arm, props=props,
            )
            rec = r2.single()
            if not rec:
                continue
            entity_eid = rec["eid"]
            local_id_to_eid[node.get("id", "")] = entity_eid
            nodes_ingested += 1

            # ── 3. Link entity → TextChunk ─────────────────────────────────────
            session.run(
                "MATCH (n) WHERE elementId(n) = $eid "
                "MATCH (tc) WHERE elementId(tc) = $ceid "
                "MERGE (n)-[:HAS_SOURCE]->(tc)",
                eid=entity_eid, ceid=chunk_eid,
            )

        # ── 4. Upsert relationships between entities ───────────────────────────
        for rel in graph.get("relationships", []):
            rel_type = str(rel.get("type", "RELATED")).strip().upper()
            if not LABEL_RE.match(rel_type):
                continue
            if allowed_rel_types is not None and rel_type not in allowed_rel_types:
                continue
            src = local_id_to_eid.get(rel.get("source_id", ""))
            tgt = local_id_to_eid.get(rel.get("target_id", ""))
            if not src or not tgt:
                continue
            session.run(
                "MATCH (a) WHERE elementId(a) = $src "
                "MATCH (b) WHERE elementId(b) = $tgt "
                f"MERGE (a)-[r:{rel_type} {{arm: $arm, case_id: $case_id}}]->(b) "
                "RETURN elementId(r) AS eid",
                src=src, tgt=tgt, arm=arm, case_id=case_id,
            )
            rels_ingested += 1

    return nodes_ingested, rels_ingested
