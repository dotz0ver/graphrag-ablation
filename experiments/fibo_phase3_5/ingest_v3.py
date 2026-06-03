"""
Phase-3.5 v3 ingestion — case-isolated node graph.

Key difference from ingest2.py (v2):
  MERGE key: {name, arm, case_id}  ← was {name, arm}

This means every (entity-name, arm, case_id) triple gets its own node.
No cross-case node sharing → no MERGE contamination.

Trade-off: cross-case entity linking (same company in multiple cases)
is intentionally broken. Each case is a self-contained subgraph.

Arm tags: non-ontology_v3, small_v3, medium_v3, large_v3
"""
from __future__ import annotations

import json, logging, re, time
from pathlib import Path
from typing import Any, Dict, FrozenSet, Optional, Tuple

# ── reuse ontology loading + extraction from ingest2 ─────────────────────────
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fibo_phase2"))
from ingest2 import (
    load_ontology_schema,
    extract_graph,
    EXTRACTION_PROMPT_TEMPLATE,
    TEXT_CHUNK_LIMIT,
)

LABEL_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
logger   = logging.getLogger(__name__)


def ingest_to_neo4j_v3(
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
    Write nodes + relationships with case-isolated MERGE key {name, arm, case_id}.

    Every entity node is unique per (name, arm, case_id).
    No cross-case contamination possible.
    """
    nodes_ingested = rels_ingested = 0
    local_id_to_eid: Dict[str, str] = {}
    chunk_text = source_text[:TEXT_CHUNK_LIMIT]

    with driver.session(database="neo4j") as session:

        # ── 1. TextChunk (unchanged — already keyed by case_id+arm) ──────────
        r = session.run(
            "MERGE (tc:TextChunk {case_id: $cid, arm: $arm}) "
            "SET tc.text = $text, tc.slice_id = $sid "
            "RETURN elementId(tc) AS eid",
            cid=case_id, arm=arm, text=chunk_text, sid=slice_id,
        )
        chunk_eid = r.single()["eid"]

        # ── 2. Upsert entity nodes — MERGE on {name, arm, case_id} ───────────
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

            # KEY CHANGE: MERGE on {name, arm, case_id} — case-isolated
            r2 = session.run(
                f"MERGE (n:{label} {{name: $name, arm: $arm, case_id: $case_id}}) "
                "SET n += $props "
                "RETURN elementId(n) AS eid",
                name=name, arm=arm, case_id=case_id, props=props,
            )
            rec = r2.single()
            if not rec:
                continue
            entity_eid = rec["eid"]
            local_id_to_eid[node.get("id", "")] = entity_eid
            nodes_ingested += 1

            # ── 3. Link entity → TextChunk ────────────────────────────────────
            session.run(
                "MATCH (n) WHERE elementId(n) = $eid "
                "MATCH (tc) WHERE elementId(tc) = $ceid "
                "MERGE (n)-[:HAS_SOURCE]->(tc)",
                eid=entity_eid, ceid=chunk_eid,
            )

        # ── 4. Upsert relationships ───────────────────────────────────────────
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
