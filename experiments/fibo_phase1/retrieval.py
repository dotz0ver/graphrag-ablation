"""
Retrieval functions for fibo-phase1 vector-vs-graph evaluation.

Three modes:
  vector  — embed query, ANN search in LanceDB finder_vector_0530, return top-k passages
  graph   — case_id lookup in Neo4j for the given arm, return structured entity context
  hybrid  — vector context + graph context concatenated

Ethics (CLAUDE.md §19):
  - query column is the retrieval input
  - references_joined is stored in LanceDB but the LLM sees it ONLY as retrieved context,
    never as a direct pass-through
  - answer column is NEVER passed to retrieval or generation
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

# ── Generation prompt ─────────────────────────────────────────────────────────
# Used by all three modes.  The only variable is {context}.
# Prompt hash is computed from this template for ExperimentTags.

GENERATION_PROMPT_TEMPLATE = """\
You are a financial analyst assistant. Answer the question using ONLY the context provided.
Do not add any information not present in the context.
If the context is insufficient, respond: "Insufficient context to answer."

=== CONTEXT ===
{context}

=== QUESTION ===
{query}

Answer:"""


def _embed(text: str, openai_client: Any) -> List[float]:
    resp = openai_client.embeddings.create(
        model="text-embedding-3-small", input=[text]
    )
    return resp.data[0].embedding


# ── Vector retrieval ──────────────────────────────────────────────────────────

def vector_retrieve(
    query: str,
    table: Any,
    openai_client: Any,
    k: int = 3,
) -> str:
    """Semantic search in LanceDB, return top-k passages as plain text context."""
    vec = _embed(query, openai_client)
    results = table.search(vec).limit(k).to_list()
    if not results:
        return "No relevant passages found."
    parts = []
    for i, row in enumerate(results, 1):
        parts.append(f"[Passage {i}]\n{row['text']}")
    return "\n\n".join(parts)


# ── Graph retrieval ───────────────────────────────────────────────────────────

def _format_graph_context(records: List[Dict], arm: str) -> str:
    """Format Neo4j records into a readable context string."""
    if not records:
        return f"No knowledge graph data found for this case (arm={arm})."

    # Group by entity
    entities: Dict[str, Dict] = {}
    edges: List[Tuple[str, str, str]] = []

    for r in records:
        eid = r.get("entity_id", "")
        if eid and eid not in entities:
            props = dict(r.get("props", {}) or {})
            props.pop("arm", None)
            props.pop("case_id", None)
            props.pop("slice_id", None)
            entities[eid] = {
                "label": r.get("label", "Entity"),
                "name":  r.get("name", ""),
                "props": props,
            }
        rel  = r.get("rel_type")
        nbr  = r.get("neighbor_name")
        nlbl = r.get("neighbor_label")
        if rel and nbr:
            edges.append((r.get("name", "?"), rel, f"{nlbl}:{nbr}" if nlbl else nbr))

    lines = [f"[Knowledge Graph — ontology arm: {arm}]"]
    for info in entities.values():
        prop_str = ", ".join(
            f"{k}={v}" for k, v in info["props"].items()
            if v and k != "name"
        )
        lines.append(f"  {info['label']}: {info['name']}" +
                     (f"  ({prop_str})" if prop_str else ""))

    if edges:
        lines.append("  Relationships:")
        for src, rel, tgt in edges:
            lines.append(f"    {src} --[{rel}]--> {tgt}")

    return "\n".join(lines)


def graph_retrieve(
    case_id: str,
    arm: str,
    driver: Any,
) -> str:
    """Retrieve the knowledge graph subgraph for this case_id + arm from Neo4j.

    Uses case_id as the lookup key (stored on every node during ingestion).
    Returns a formatted text representation of the subgraph.
    """
    with driver.session(database="neo4j") as session:
        result = session.run(
            """
            MATCH (n {arm: $arm, case_id: $case_id})
            OPTIONAL MATCH (n)-[r]-(m {arm: $arm, case_id: $case_id})
            RETURN
                elementId(n)        AS entity_id,
                labels(n)[0]        AS label,
                n.name              AS name,
                properties(n)       AS props,
                type(r)             AS rel_type,
                m.name              AS neighbor_name,
                labels(m)[0]        AS neighbor_label
            LIMIT 200
            """,
            arm=arm,
            case_id=case_id,
        )
        records = [dict(r) for r in result]

    return _format_graph_context(records, arm)


# ── Hybrid retrieval ──────────────────────────────────────────────────────────

def hybrid_retrieve(
    query: str,
    case_id: str,
    arm: str,
    table: Any,
    driver: Any,
    openai_client: Any,
    k: int = 3,
) -> str:
    """Combine vector passage retrieval + graph subgraph as joint context."""
    vec_ctx   = vector_retrieve(query, table, openai_client, k=k)
    graph_ctx = graph_retrieve(case_id, arm, driver)
    return (
        f"=== VECTOR CONTEXT ===\n{vec_ctx}\n\n"
        f"=== GRAPH CONTEXT ===\n{graph_ctx}"
    )


# ── Answer generation ─────────────────────────────────────────────────────────

def generate_answer(
    query: str,
    context: str,
    openai_client: Any,
    model: str = "gpt-4o-mini",
) -> Tuple[str, float]:
    """Generate an answer from retrieved context. Returns (answer, latency_ms)."""
    import time
    prompt = GENERATION_PROMPT_TEMPLATE.format(context=context, query=query)
    t0 = time.perf_counter()
    resp = openai_client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        seed=42,
    )
    latency_ms = (time.perf_counter() - t0) * 1000
    return resp.choices[0].message.content or "", latency_ms
