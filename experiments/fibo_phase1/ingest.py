"""
LLM-driven knowledge graph extraction and Neo4j ingestion for fibo-phase1.

Prompt contract (3 mandatory elements per CLAUDE.md §19):
  1. {{ontology}}  — FIBO schema block (or free-form note for non-ontology arm)
  2. Knowledge graph engineer role declared in the system instruction
  3. {{text}}      — raw document text (references_joined column)

Neo4j safety (CLAUDE.md §8):
  - Node labels and relationship types validated with LABEL_RE before
    interpolation into Cypher strings
  - For ontology arms, labels are also checked against the ontology whitelist
  - All node/rel properties passed as Cypher parameters (never interpolated)
  - elementId() used throughout; id() is never called
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, FrozenSet, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
ONTOLOGY_DIR = REPO_ROOT / "examples" / "datasets"

ONTOLOGY_FILES: Dict[str, Path] = {
    "small":  ONTOLOGY_DIR / "fibo_minus.jsonld",
    "medium": ONTOLOGY_DIR / "fibo_base.jsonld",
    "large":  ONTOLOGY_DIR / "fibo_plus.jsonld",
}

# Safe identifier: starts with letter, only letters/digits/underscore
LABEL_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")

logger = logging.getLogger(__name__)

# ── Extraction prompt ─────────────────────────────────────────────────────────
# Three mandatory placeholders (filled via .format()):
#   {ontology}  — ontology schema block (or free-form guidance)
#   {text}      — raw document text
# The role "knowledge graph engineer" is declared in the opening line.

EXTRACTION_PROMPT_TEMPLATE = """\
You are a knowledge graph engineer specialising in financial document analysis. \
Extract a structured knowledge graph from the financial document text below.

=== ONTOLOGY SCHEMA ===
{ontology}

=== RAW DOCUMENT TEXT ===
{text}

=== EXTRACTION RULES ===
1. Extract every entity that matches a node type in the ontology schema.
2. Extract every relationship between entities that matches a relationship type in the schema.
3. If the schema says "no ontology constraint", use clear financial-domain labels \
(e.g. Company, FinancialMetric, Person) and SCREAMING_SNAKE_CASE relationship types.
4. Every node MUST have a "name" property (the entity's primary identifier).
5. Node labels MUST exactly match the ontology node type names (if an ontology is provided).
6. Relationship types MUST exactly match the ontology relationship type names (if provided).
7. Return ONLY valid JSON — no markdown fences, no explanation.

Required JSON structure:
{{
  "nodes": [
    {{"id": "n1", "label": "NodeType", "properties": {{"name": "EntityName", "year": "2023"}}}}
  ],
  "relationships": [
    {{"source_id": "n1", "target_id": "n2", "type": "RELATIONSHIP_TYPE"}}
  ]
}}"""


def load_ontology_schema(arm: str) -> Tuple[str, Optional[FrozenSet[str]], Optional[FrozenSet[str]]]:
    """Load the ontology schema for an arm.

    Returns:
        (ontology_block, allowed_labels, allowed_rel_types)
        For non-ontology arm, allowed sets are None (no restriction).
    """
    if arm == "non-ontology":
        block = (
            "No ontology constraint. Extract financial entities freely. "
            "Suggested node types: Company, FinancialMetric, Person, Segment, Product, Risk. "
            "Suggested relationship types: REPORTED, EMPLOYS, HAS_SEGMENT, PRODUCES, FACES."
        )
        return block, None, None

    path = ONTOLOGY_FILES[arm]
    data = json.loads(path.read_text(encoding="utf-8"))

    nodes_info = {
        name: list(spec.get("properties", {}).keys())
        for name, spec in data.get("nodes", {}).items()
    }
    rels_info = {
        name: f"{spec['source']} -> {spec['target']}"
        for name, spec in data.get("relationships", {}).items()
    }
    block = json.dumps({"node_types": nodes_info, "relationship_types": rels_info}, indent=2)

    allowed_labels = frozenset(nodes_info.keys())
    allowed_rel_types = frozenset(rels_info.keys())
    return block, allowed_labels, allowed_rel_types


def build_prompt(text: str, arm: str) -> Tuple[str, str]:
    """Fill the extraction prompt template for a given arm.

    Returns:
        (filled_prompt, ontology_block)
        ontology_block is logged separately to Opik metadata.
    """
    ontology_block, _, _ = load_ontology_schema(arm)
    filled = EXTRACTION_PROMPT_TEMPLATE.format(
        ontology=ontology_block,
        text=text[:6000],   # guard against very long documents
    )
    return filled, ontology_block


def extract_graph(
    text: str,
    arm: str,
    openai_client: Any,
) -> Tuple[Dict[str, Any], str, str, float]:
    """Call gpt-4o-mini to extract a knowledge graph from document text.

    Returns:
        (graph_json, filled_prompt, ontology_block, latency_ms)
        graph_json always has 'nodes' and 'relationships' keys.
    """
    filled_prompt, ontology_block = build_prompt(text, arm)
    t0 = time.perf_counter()

    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": filled_prompt}],
        temperature=0,
        response_format={"type": "json_object"},
        seed=42,
    )

    latency_ms = (time.perf_counter() - t0) * 1000
    raw = response.choices[0].message.content or "{}"

    try:
        graph = json.loads(raw)
    except json.JSONDecodeError as exc:
        logger.warning("JSON parse failed arm=%s: %s | raw[:200]=%s", arm, exc, raw[:200])
        graph = {"nodes": [], "relationships": [], "_parse_error": str(exc)}

    graph.setdefault("nodes", [])
    graph.setdefault("relationships", [])
    return graph, filled_prompt, ontology_block, latency_ms


def ingest_to_neo4j(
    graph: Dict[str, Any],
    *,
    arm: str,
    slice_id: str,
    case_id: str,
    driver: Any,
    allowed_labels: Optional[FrozenSet[str]] = None,
    allowed_rel_types: Optional[FrozenSet[str]] = None,
) -> Tuple[int, int]:
    """Write extracted nodes and relationships into DozerDB.

    Nodes are MERGE'd on (name, arm) so different arms never collide.
    Mandatory tracking properties (arm, slice_id, case_id) are written
    on every node and relationship.

    Returns:
        (nodes_ingested, rels_ingested)

    Safety:
        Labels and relationship types are validated with LABEL_RE before
        any Cypher string interpolation.  Properties are always parameters.
    """
    nodes_ingested = 0
    rels_ingested = 0
    local_id_to_eid: Dict[str, str] = {}

    with driver.session(database="neo4j") as session:
        # ── Nodes ──────────────────────────────────────────────────────────
        for node in graph.get("nodes", []):
            label = str(node.get("label", "Entity")).strip()

            if not LABEL_RE.match(label):
                logger.warning("Skipping node: unsafe label %r (arm=%s)", label, arm)
                continue
            if allowed_labels is not None and label not in allowed_labels:
                logger.debug("Skipping node: label %r not in ontology for arm=%s", label, arm)
                continue

            props = {k: str(v) for k, v in node.get("properties", {}).items()}
            name = props.get("name") or node.get("id") or "unknown"
            props.update({"name": name, "arm": arm, "slice_id": slice_id, "case_id": case_id})

            result = session.run(
                f"MERGE (n:{label} {{name: $name, arm: $arm}}) "
                "SET n += $props "
                "RETURN elementId(n) AS eid",
                name=name,
                arm=arm,
                props=props,
            )
            record = result.single()
            if record:
                local_id_to_eid[node.get("id", "")] = record["eid"]
                nodes_ingested += 1

        # ── Relationships ──────────────────────────────────────────────────
        for rel in graph.get("relationships", []):
            rel_type = str(rel.get("type", "RELATED")).strip().upper()

            if not LABEL_RE.match(rel_type):
                logger.warning("Skipping rel: unsafe type %r (arm=%s)", rel_type, arm)
                continue
            if allowed_rel_types is not None and rel_type not in allowed_rel_types:
                logger.debug("Skipping rel: type %r not in ontology for arm=%s", rel_type, arm)
                continue

            src_eid = local_id_to_eid.get(rel.get("source_id", ""))
            tgt_eid = local_id_to_eid.get(rel.get("target_id", ""))
            if not src_eid or not tgt_eid:
                continue

            session.run(
                "MATCH (a) WHERE elementId(a) = $src "
                "MATCH (b) WHERE elementId(b) = $tgt "
                f"MERGE (a)-[r:{rel_type} {{arm: $arm, case_id: $case_id}}]->(b) "
                "RETURN elementId(r) AS eid",
                src=src_eid,
                tgt=tgt_eid,
                arm=arm,
                case_id=case_id,
            )
            rels_ingested += 1

    return nodes_ingested, rels_ingested
