"""
Phase-3 text2cypher module.

Flow:
  query (NL) → LLM generates Cypher → execute on DozerDB → format results → LLM context string

Key constraints from graph inspection (2026-05-31):
  - Company.name is full name, not ticker → LLM must use CONTAINS search
  - FinancialMetric.value is stored as string → toFloat() required for arithmetic
  - FinancialMetric.year may be "2022" or "FY2022" → use CONTAINS / ENDS WITH
  - arm filter is mandatory to prevent cross-arm data mixing
  - TextChunk exists per (case_id, arm) — 180 per arm
"""

from __future__ import annotations

import logging
import time
from typing import Any, Optional

logger = logging.getLogger(__name__)

SCHEMA_CONTEXT = """\
Graph schema (DozerDB/Neo4j):

Node labels and key properties:
  :Company          {name (full company name, may be lowercase), arm, case_id}
  :FinancialMetric  {name, value (string, may be null → use toFloat(m.value)), year (plain 4-digit string e.g. "2022"), arm, case_id}
  :TextChunk        {case_id, arm, slice_id, text (source passage)}
  :Person           {name, title, arm, case_id}           -- medium/large arm only
  :Risk             {name, category, severity, arm}        -- large arm only
  :Product          {name, category, arm}                  -- large arm only
  :Regulation       {name, arm}                            -- medium/large arm only

Key relationships:
  (Company)-[:REPORTED]->(FinancialMetric)
  (Entity)-[:HAS_SOURCE]->(TextChunk)
  (Company)-[:EMPLOYS]->(Person)
  (Company)-[:FACES]->(Risk)
  (Company)-[:PRODUCES]->(Product)
  (Company)-[:FOLLOWS]->(Regulation)

IMPORTANT constraints:
  1. Company.name stores full names in any case (e.g. "lululemon athletica inc.", "CrowdStrike Holdings, Inc.")
     — ALWAYS use toLower(c.name) CONTAINS toLower('keyword') for name matching
  2. FinancialMetric.year is a plain 4-digit string: "2022", "2023" — NEVER use "FY2022" format
  3. FinancialMetric.value is a STRING and may be null — use toFloat(m.value) only when not null
  4. ALWAYS filter by arm = $arm on EVERY node to avoid cross-arm data mixing
  5. Do NOT filter by case_id — query across the full arm for best recall
  6. Use elementId() not id() for node identity
  7. Return at most 20 rows
"""

CYPHER_GEN_PROMPT = """\
You are a Cypher query expert for a financial knowledge graph.
Given a financial question and the graph schema below, write a Cypher query to retrieve relevant data.

{schema}

Rules:
- ALWAYS use toLower(n.name) CONTAINS toLower('keyword') for ALL name/metric matching — never exact equality (=) for names
- Year values are plain strings like "2022", "2023" — never "FY2022"
- ALWAYS filter arm = $arm on EVERY node in the pattern (both Company AND FinancialMetric)
- Do NOT filter by case_id — query the full arm
- Use toFloat(m.value) only when value is not null; otherwise return m.value as-is
- Return PROPERTY VALUES (c.name, m.name, m.value) — NEVER return elementId() as a column
- Return column aliases in English (e.g. AS company, AS metric, AS value, AS year)
- LIMIT results to 20 rows maximum
- Return ONLY the Cypher query, no explanation, no markdown fences

Question: {query}
Cypher:"""


def generate_cypher(
    query: str,
    arm: str,
    openai_client: Any,
    model: str = "gpt-4o-mini",
) -> tuple[str, float]:
    prompt = CYPHER_GEN_PROMPT.format(schema=SCHEMA_CONTEXT, query=query)
    t0 = time.perf_counter()
    resp = openai_client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        seed=42,
    )
    latency_ms = (time.perf_counter() - t0) * 1000
    cypher = resp.choices[0].message.content.strip()
    # Strip markdown fences if LLM added them anyway
    if cypher.startswith("```"):
        cypher = "\n".join(
            line for line in cypher.splitlines()
            if not line.startswith("```")
        ).strip()
    return cypher, latency_ms


def execute_cypher(
    cypher: str,
    arm: str,
    case_id: str,
    driver: Any,
    database: str = "neo4j",
) -> tuple[list[dict], Optional[str]]:
    """
    Run Cypher on DozerDB. Returns (rows, error_message).
    Passes arm and case_id as parameters so the LLM-generated query can use $arm / $case_id.
    """
    try:
        with driver.session(database=database) as session:
            result = session.run(cypher, arm=arm, case_id=case_id)
            rows = [dict(r) for r in result]
            return rows, None
    except Exception as exc:
        logger.warning("Cypher execution failed arm=%s case_id=%s: %s", arm, case_id, exc)
        return [], str(exc)


def format_results(rows: list[dict], max_rows: int = 15) -> str:
    """Convert query result rows to a compact context string for the generation LLM."""
    if not rows:
        return "[Graph query returned no results]"
    lines = []
    for row in rows[:max_rows]:
        parts = [f"{k}={v!r}" for k, v in row.items() if v is not None]
        lines.append("  " + " | ".join(parts))
    if len(rows) > max_rows:
        lines.append(f"  ... ({len(rows) - max_rows} more rows truncated)")
    return "[Knowledge Graph - text2cypher]\n" + "\n".join(lines)


def text2cypher_retrieve(
    query: str,
    arm: str,
    case_id: str,
    driver: Any,
    openai_client: Any,
    model: str = "gpt-4o-mini",
) -> tuple[str, str, Optional[str], float]:
    """
    Full text2cypher pipeline for one query.

    Returns:
      context_str   — formatted graph result (for LLM generation prompt)
      cypher        — generated Cypher (for logging/audit)
      error         — error message if execution failed, else None
      latency_ms    — Cypher generation latency
    """
    cypher, latency_ms = generate_cypher(query, arm, openai_client, model)
    rows, error = execute_cypher(cypher, arm, case_id, driver)
    context = format_results(rows)
    return context, cypher, error, latency_ms
