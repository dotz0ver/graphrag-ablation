"""
Phase-3 retrieval functions.

9 modes — identical to Phase 2 except graph search uses text2cypher instead of keyword CONTAINS.

  vector            LanceDB top-3 semantic search
  graph/<arm>       text2cypher only (no vector)
  hybrid/<arm>      vector top-3 + text2cypher, context concatenated
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Optional

import lancedb

from text2cypher import text2cypher_retrieve

logger = logging.getLogger(__name__)

LANCEDB_PATH  = str(Path(__file__).resolve().parents[1] / "fibo_phase2" / ".lancedb")
VECTOR_TABLE  = "finder_vector_p2"
TOP_K         = 3


def _vector_retrieve(
    query: str,
    table: lancedb.table.Table,
    openai_client: Any,
    model: str = "text-embedding-3-small",
) -> tuple[str, float]:
    t0 = time.perf_counter()
    resp = openai_client.embeddings.create(input=query, model=model)
    q_vec = resp.data[0].embedding
    results = table.search(q_vec).limit(TOP_K).to_list()
    latency_ms = (time.perf_counter() - t0) * 1000
    passages = []
    for i, row in enumerate(results, 1):
        passages.append(f"[Passage {i}]\n{row.get('text', '')}")
    return "\n\n".join(passages), latency_ms


def retrieve(
    *,
    mode: str,
    arm: str,
    query: str,
    case_id: str,
    lancedb_table: lancedb.table.Table,
    neo4j_driver: Any,
    openai_client: Any,
) -> dict:
    """
    Dispatch to the right retrieval function based on mode.

    mode: "vector" | "graph" | "hybrid"
    arm:  "non-ontology" | "small" | "medium" | "large"

    Returns a dict with context, latency, and audit fields.
    """
    result: dict = {"mode": mode, "arm": arm, "case_id": case_id}

    if mode == "vector":
        ctx, lat = _vector_retrieve(query, lancedb_table, openai_client)
        result["context"] = ctx
        result["latency_vector_ms"] = lat
        result["latency_graph_ms"] = 0.0
        result["cypher"] = None
        result["cypher_error"] = None

    elif mode == "graph":
        ctx, cypher, error, lat = text2cypher_retrieve(
            query, arm, case_id, neo4j_driver, openai_client
        )
        result["context"] = ctx
        result["latency_vector_ms"] = 0.0
        result["latency_graph_ms"] = lat
        result["cypher"] = cypher
        result["cypher_error"] = error

    elif mode == "hybrid":
        vec_ctx, vec_lat = _vector_retrieve(query, lancedb_table, openai_client)
        graph_ctx, cypher, error, graph_lat = text2cypher_retrieve(
            query, arm, case_id, neo4j_driver, openai_client
        )
        result["context"] = vec_ctx + "\n\n" + graph_ctx
        result["latency_vector_ms"] = vec_lat
        result["latency_graph_ms"] = graph_lat
        result["cypher"] = cypher
        result["cypher_error"] = error

    else:
        raise ValueError(f"Unknown mode: {mode!r}")

    return result
