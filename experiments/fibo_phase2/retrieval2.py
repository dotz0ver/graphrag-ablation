"""
Phase-2 retrieval — keyword/entity-based graph search with TextChunk traversal.

Two key improvements over phase-1 retrieval.py:
  1. Keyword expansion — tickers and full company names are expanded
     bidirectionally so "ROST" matches "Ross Stores" nodes and vice versa.
  2. TextChunk traversal — graph_retrieve_v2 walks (:Entity)-[:HAS_SOURCE]->
     (:TextChunk) to collect actual source passages per matched entity.
     Multiple TextChunks per entity are each preserved (no overwrite).

Cypher safety (CLAUDE.md §8):
  - keyword list is a $keywords parameter (no interpolation)
  - elementId() used, id() never called
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional, Tuple

# ── Ticker <-> Full name lookup ───────────────────────────────────────────────
# Built from manifest unique_companies_sampled + dataset observation.
# Bidirectional: TICKER → full name AND full_name.lower() → TICKER.

_TICKER_TO_FULL: Dict[str, List[str]] = {
    "AAPL":  ["Apple"],
    "CRWD":  ["CrowdStrike", "CrowdStrike Holdings"],
    "ROST":  ["Ross Stores"],
    "ULTA":  ["Ulta Beauty"],
    "AMAT":  ["Applied Materials"],
    "CSCO":  ["Cisco"],
    "VTRS":  ["Viatris"],
    "EQIX":  ["Equinix"],
    "CEG":   ["Constellation Energy"],
    "WLTW":  ["Willis Towers Watson"],
    "AMGN":  ["Amgen"],
    "MDLZ":  ["Mondelez"],
    "CSX":   ["CSX", "CSX Corporation"],
    "ODFL":  ["Old Dominion Freight"],
    "LULU":  ["Lululemon", "lululemon athletica"],
    "ADI":   ["Analog Devices"],
    "NTAP":  ["NetApp"],
    "DXCM":  ["DexCom"],
    "IR":    ["Ingersoll Rand"],
    "WBD":   ["Warner Bros", "Warner Bros Discovery"],
    "AMD":   ["Advanced Micro Devices"],
    "CMCSA": ["Comcast"],
    "CBOE":  ["Cboe", "Cboe Global Markets"],
    "PANW":  ["Palo Alto Networks"],
    "CPB":   ["Campbell Soup"],
    "NDAQ":  ["Nasdaq"],
    "AEP":   ["American Electric Power"],
    "FAST":  ["Fastenal"],
    "IDEXX": ["IDEXX Laboratories"],
    "JBHT":  ["J.B. Hunt"],
    "EA":    ["Electronic Arts"],
    "MSFT":  ["Microsoft"],
    "PFG":   ["Principal Financial"],
    "SWKS":  ["Skyworks"],
    "STX":   ["Seagate"],
    "INTC":  ["Intel"],
    "PCAR":  ["PACCAR"],
    "CME":   ["CME Group"],
    "HON":   ["Honeywell"],
    "WDC":   ["Western Digital"],
    "BIIB":  ["Biogen"],
    "INTU":  ["Intuit"],
    "NDSN":  ["Nordson"],
    "OI":    ["Olin", "Olin Corporation"],
    "GE":    ["General Electric"],
    "GEHC":  ["GE HealthCare"],
    "AMZN":  ["Amazon"],
    "CINF":  ["Cincinnati Financial"],
    "EPS":   ["EPS"],
    "AZO":   ["AutoZone"],
    "SYY":   ["Sysco"],
    "MMC":   ["Marsh McLennan"],
    "CAT":   ["Caterpillar"],
    "VRTX":  ["Vertex Pharmaceuticals"],
    "MKTX":  ["MarketAxess"],
    "PAYX":  ["Paychex"],
    "CNP":   ["CenterPoint Energy"],
    "SYF":   ["Synchrony"],
    "TSN":   ["Tyson Foods"],
    "AXON":  ["Axon Enterprise"],
}

# Build reverse lookup: full_name_lower -> ticker
_FULL_TO_TICKER: Dict[str, str] = {}
for _tk, _names in _TICKER_TO_FULL.items():
    for _n in _names:
        _FULL_TO_TICKER[_n.lower()] = _tk


def expand_keywords(raw_keywords: List[str]) -> List[str]:
    """Expand tickers to full names and full names to tickers.

    Input : ["ROST", "revenue", "FY22"]
    Output: ["ROST", "Ross Stores", "revenue", "FY22"]  (deduped, order preserved)
    """
    expanded: List[str] = []
    seen = set()

    def _add(kw: str) -> None:
        if kw and kw not in seen:
            seen.add(kw)
            expanded.append(kw)

    for kw in raw_keywords:
        _add(kw)
        kw_upper = kw.upper()
        kw_lower = kw.lower()

        # Ticker → full name(s)
        if kw_upper in _TICKER_TO_FULL:
            for full in _TICKER_TO_FULL[kw_upper]:
                _add(full)

        # Full name → ticker
        for fn_lower, ticker in _FULL_TO_TICKER.items():
            if kw_lower == fn_lower or kw_lower in fn_lower or fn_lower in kw_lower:
                _add(ticker)
                for full in _TICKER_TO_FULL.get(ticker, []):
                    _add(full)

    return expanded


# ── Generation prompt (same as phase-1) ──────────────────────────────────────

GENERATION_PROMPT_TEMPLATE = """\
You are a financial analyst assistant. Answer the question using ONLY the context provided.
Do not add any information not present in the context.
If the context is insufficient, respond: "Insufficient context to answer."

=== CONTEXT ===
{context}

=== QUESTION ===
{query}

Answer:"""

# ── Keyword extraction prompt ─────────────────────────────────────────────────

_KW_PROMPT = """\
Extract search terms from this financial query for knowledge graph lookup.
Include BOTH the ticker symbol AND the full company name when you know them.
Return JSON only.

Fields:
  "company"  : primary company full name (string, null if not mentioned)
  "ticker"   : company ticker symbol if known (e.g. "ROST", "CRWD")
  "metrics"  : list of financial metric names (revenue, EPS, CapEx, margin …)
  "years"    : list of fiscal periods (FY22, FY2023, 2024 …)
  "keywords" : flat de-duped list of ALL above terms

Query: {query}"""


def extract_query_entities(query: str, openai_client: Any) -> Dict[str, Any]:
    """Extract company/metric/year keywords, then expand tickers↔full names."""
    try:
        resp = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": _KW_PROMPT.format(query=query)}],
            temperature=0,
            response_format={"type": "json_object"},
            seed=42,
        )
        data = json.loads(resp.choices[0].message.content or "{}")
    except Exception:
        data = {}

    raw_kw: List[str] = list(data.get("keywords") or [])
    if data.get("ticker"):
        raw_kw.insert(0, data["ticker"])
    if data.get("company"):
        raw_kw.insert(0, data["company"])

    # Fallback: tokenise the query
    if not raw_kw:
        stop = {"the","and","for","with","from","that","this","into","what","how",
                "was","were","did","has","have","its","are","our","via","may","vs"}
        raw_kw = [t for t in query.split() if len(t) >= 3 and t.lower() not in stop]

    expanded = expand_keywords(raw_kw)
    data["keywords"] = expanded
    return data


# ── Vector retrieval (unchanged from phase-1) ────────────────────────────────

def _embed(text: str, openai_client: Any) -> List[float]:
    resp = openai_client.embeddings.create(model="text-embedding-3-small", input=[text])
    return resp.data[0].embedding


def vector_retrieve(query: str, table: Any, openai_client: Any, k: int = 3) -> str:
    vec = _embed(query, openai_client)
    results = table.search(vec).limit(k).to_list()
    if not results:
        return "No relevant passages found."
    return "\n\n".join(f"[Passage {i}]\n{r['text']}" for i, r in enumerate(results, 1))


# ── Graph retrieval v2 — keyword search + TextChunk traversal ─────────────────

def graph_retrieve_v2(
    query: str,
    arm: str,
    driver: Any,
    openai_client: Any,
    k_entities: int = 20,
    k_chunks: int = 5,
) -> Tuple[str, List[str]]:
    """
    Keyword/entity-based graph retrieval with TextChunk source passages.

    Steps:
      1. LLM extracts keywords; tickers and full names are expanded bidirectionally.
      2. Neo4j finds entity nodes where any keyword is a substring of n.name.
      3. For matched entities, traverse [:HAS_SOURCE]->(TextChunk) to collect
         source passages (one per case_id, so no overwriting).
      4. Return entity list + deduplicated source passages as context.

    Returns:
        (context_str, keywords_used)
    """
    kw_data  = extract_query_entities(query, openai_client)
    keywords = [str(k) for k in (kw_data.get("keywords") or []) if k]
    if not keywords:
        keywords = query.split()[:5]

    with driver.session(database="neo4j") as session:

        # ── Query 1: entity nodes + relationships ─────────────────────────────
        r1 = session.run(
            """
            MATCH (n)
            WHERE n.arm = $arm
              AND any(kw IN $kw WHERE toLower(n.name) CONTAINS toLower(kw))
            WITH n LIMIT $ke
            OPTIONAL MATCH (n)-[r]-(m {arm: $arm})
            RETURN
                n.name          AS name,
                labels(n)[0]    AS label,
                properties(n)   AS props,
                type(r)         AS rel_type,
                m.name          AS neighbor_name,
                labels(m)[0]    AS neighbor_label
            """,
            arm=arm, kw=keywords, ke=k_entities,
        )
        entity_rows = [dict(row) for row in r1]

        # ── Query 2: TextChunk source passages for matched entities ───────────
        r2 = session.run(
            """
            MATCH (n)
            WHERE n.arm = $arm
              AND any(kw IN $kw WHERE toLower(n.name) CONTAINS toLower(kw))
            WITH n LIMIT $ke
            MATCH (n)-[:HAS_SOURCE]->(tc:TextChunk {arm: $arm})
            RETURN
                n.name          AS entity_name,
                tc.case_id      AS case_id,
                tc.text         AS text
            ORDER BY tc.case_id
            LIMIT $kc
            """,
            arm=arm, kw=keywords, ke=k_entities, kc=k_chunks,
        )
        chunk_rows = [dict(row) for row in r2]

    ctx = _format_graph_context_v2(entity_rows, chunk_rows, arm, keywords)
    return ctx, keywords


def _format_graph_context_v2(
    entity_rows: List[Dict],
    chunk_rows: List[Dict],
    arm: str,
    keywords: List[str],
) -> str:
    if not entity_rows and not chunk_rows:
        return (
            f"[Knowledge Graph — arm: {arm}]\n"
            f"No entities found matching keywords: {keywords}."
        )

    # ── Entities ──────────────────────────────────────────────────────────────
    seen_nodes: Dict[str, str] = {}   # label:name -> prop_str
    edges: List[str] = []
    for r in entity_rows:
        name  = r.get("name", "")
        label = r.get("label", "Entity")
        props = dict(r.get("props") or {})
        for k in ("arm", "case_id", "slice_id", "source_text"):
            props.pop(k, None)
        prop_str = ", ".join(f"{k}={v}" for k, v in props.items() if v and k != "name")
        key = f"{label}:{name}"
        if key not in seen_nodes:
            seen_nodes[key] = f"  {label}: {name}" + (f"  ({prop_str})" if prop_str else "")
        rel  = r.get("rel_type")
        nbr  = r.get("neighbor_name")
        nlbl = r.get("neighbor_label", "")
        if rel and nbr:
            edge = f"  {name} --[{rel}]--> {nlbl}:{nbr}"
            if edge not in edges:
                edges.append(edge)

    # ── Source passages from TextChunk nodes ──────────────────────────────────
    seen_texts: Dict[str, str] = {}   # case_id -> text  (deduped by case)
    for c in chunk_rows:
        cid  = c.get("case_id", "?")
        text = (c.get("text") or "").strip()
        if text and cid not in seen_texts:
            seen_texts[cid] = text

    lines = [f"[Knowledge Graph — arm: {arm}  keywords: {keywords}]", ""]

    if seen_nodes:
        lines.append("=== Entities ===")
        lines.extend(seen_nodes.values())

    if edges:
        lines.append("\n=== Relationships ===")
        lines.extend(edges[:30])

    if seen_texts:
        lines.append("\n=== Source Passages (from TextChunk nodes) ===")
        for i, (cid, text) in enumerate(list(seen_texts.items())[:3], 1):
            lines.append(f"[Source {i} — case {cid}]\n{text[:1800]}")

    return "\n".join(lines)


# ── Hybrid retrieval v2 ───────────────────────────────────────────────────────

def hybrid_retrieve_v2(
    query: str,
    arm: str,
    table: Any,
    driver: Any,
    openai_client: Any,
    k: int = 3,
) -> Tuple[str, List[str]]:
    vec_ctx   = vector_retrieve(query, table, openai_client, k=k)
    graph_ctx, keywords = graph_retrieve_v2(query, arm, driver, openai_client)
    combined = (
        f"=== VECTOR CONTEXT ===\n{vec_ctx}\n\n"
        f"=== GRAPH CONTEXT ===\n{graph_ctx}"
    )
    return combined, keywords


# ── Answer generation (same as phase-1) ──────────────────────────────────────

def generate_answer(
    query: str,
    context: str,
    openai_client: Any,
    model: str = "gpt-4o-mini",
) -> Tuple[str, float]:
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
