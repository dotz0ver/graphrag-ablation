"""
fibo-phase1 graph ingestion pipeline — 4 arms × 60 cases.

Scope:
  - 6 slices × 10 cases each = 60 cases (first 10 from manifest order per slice)
  - 4 ontology arms: non-ontology, small, medium, large
  - Total LLM calls: 240  (60 cases × 4 arms)

Each case per arm:
  1. Build extraction prompt ({ontology} + {text})
  2. Call gpt-4o-mini (temperature=0, seed=42)
  3. Write extracted nodes/rels to DozerDB
  4. Log extraction trace to Opik with 4 mandatory tags

Usage:
  python experiments/fibo_phase1/run_pipeline.py [--dry-run]

  --dry-run  Parse CSV + build prompts but skip LLM calls and Neo4j writes.
             Useful to verify data sampling and prompt rendering.
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

# ── path setup ────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

# ── env defaults (override via environment or .env) ──────────────────────────
for _key in ("OPENAI_API_KEY", "OPIK_API_KEY", "OPIK_WORKSPACE", "OPIK_PROJECT_NAME"):
    if not os.environ.get(_key):
        raise EnvironmentError(f"{_key} environment variable is not set")

from experiments.fibo_phase1.ingest import (   # noqa: E402
    EXTRACTION_PROMPT_TEMPLATE,
    build_prompt,
    extract_graph,
    ingest_to_neo4j,
    load_ontology_schema,
)
from experiments.fibo_phase1.opik_logger import (  # noqa: E402
    ExperimentTags,
    FiboPhase1Logger,
    prompt_hash,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_pipeline")

# ── constants ─────────────────────────────────────────────────────────────────
DATASET_PATH = REPO_ROOT / "dataset" / "all_slices.csv"
SAMPLES_PER_SLICE = 10
ARMS = ["non-ontology", "small", "medium", "large"]
MODEL = "gpt-4o-mini"
NEO4J_URI  = os.environ.get("NEO4J_URI",      "bolt://32.199.136.193")
NEO4J_USER = os.environ.get("NEO4J_USERNAME", "neo4j")
NEO4J_PASS = os.environ.get("NEO4J_PASSWORD")

# Stable prompt hash — derived from the template, not the filled prompt.
# Changes only when the template itself is modified.
PROMPT_H = prompt_hash(EXTRACTION_PROMPT_TEMPLATE)


# ── helpers ───────────────────────────────────────────────────────────────────

def load_sample(path: Path, n: int = SAMPLES_PER_SLICE) -> Dict[str, List[dict]]:
    """Load CSV and return first n rows per slice (deterministic from file order)."""
    slices: Dict[str, List[dict]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            s = row["slice"]
            slices.setdefault(s, [])
            if len(slices[s]) < n:
                slices[s].append(row)
    return slices


def is_already_ingested(driver: Any, arm: str, case_id: str) -> bool:
    """Return True if this arm+case_id already has nodes in Neo4j (resume support)."""
    try:
        with driver.session(database="neo4j") as s:
            result = s.run(
                "MATCH (n {arm: $arm, case_id: $case_id}) RETURN count(n) AS cnt LIMIT 1",
                arm=arm, case_id=case_id,
            )
            return (result.single() or {}).get("cnt", 0) > 0
    except Exception:
        return False


def reconnect_neo4j() -> Any:
    """Create a fresh Neo4j driver."""
    from neo4j import GraphDatabase  # noqa: PLC0415
    return GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASS))


def print_summary(counters: Dict[str, Dict]) -> None:
    total_nodes = sum(v["nodes"] for v in counters.values())
    total_rels  = sum(v["rels"]  for v in counters.values())
    total_err   = sum(v["errors"] for v in counters.values())
    total_cases = sum(v["cases"] for v in counters.values())

    print("\n" + "=" * 62)
    print(f"  Pipeline complete: {total_cases} cases, {total_nodes} nodes, "
          f"{total_rels} rels, {total_err} errors")
    print("-" * 62)
    print(f"  {'ARM':<18} {'CASES':>6} {'NODES':>7} {'RELS':>6} {'ERR':>5}")
    print("-" * 62)
    for arm, v in counters.items():
        print(f"  {arm:<18} {v['cases']:>6} {v['nodes']:>7} {v['rels']:>6} {v['errors']:>5}")
    print("=" * 62)
    print(f"  Prompt hash: {PROMPT_H}")


# ── main ──────────────────────────────────────────────────────────────────────

def run(dry_run: bool = False) -> None:
    logger.info("Loading dataset from %s", DATASET_PATH)
    slices = load_sample(DATASET_PATH, SAMPLES_PER_SLICE)
    total_cases = sum(len(v) for v in slices.values())
    logger.info(
        "Sampled %d cases across %d slices (prompt_hash=%s)",
        total_cases, len(slices), PROMPT_H,
    )
    for s, rows in slices.items():
        logger.info("  %s: %d cases", s, len(rows))

    if dry_run:
        # Verify prompt rendering only
        logger.info("[dry-run] Rendering one prompt per arm — no LLM/Neo4j calls")
        sample_text = list(slices.values())[0][0]["references_joined"]
        for arm in ARMS:
            filled, onto = build_prompt(sample_text, arm)
            logger.info("[dry-run] arm=%-15s prompt_len=%d", arm, len(filled))
        logger.info("[dry-run] Dataset and prompt OK. Re-run without --dry-run to execute.")
        return

    # ── live run ──────────────────────────────────────────────────────────
    from neo4j import GraphDatabase  # noqa: PLC0415
    from openai import OpenAI         # noqa: PLC0415

    openai_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    neo4j_driver  = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASS))
    opik_logger   = FiboPhase1Logger()

    # Verify Neo4j connectivity
    with neo4j_driver.session(database="neo4j") as s:
        result = s.run("RETURN 1 AS ok")
        assert result.single()["ok"] == 1
    logger.info("Neo4j connection OK")

    counters: Dict[str, Dict] = {
        arm: {"cases": 0, "nodes": 0, "rels": 0, "errors": 0}
        for arm in ARMS
    }

    grand_t0 = time.perf_counter()

    for arm in ARMS:
        _, allowed_labels, allowed_rel_types = load_ontology_schema(arm)
        logger.info("=== ARM: %s ===", arm)

        for slice_id, rows in slices.items():
            for row in rows:
                case_id = row["_id"]
                text    = row["references_joined"]

                # Resume: skip cases already in Neo4j for this arm
                if is_already_ingested(neo4j_driver, arm, case_id):
                    logger.info(
                        "  arm=%-15s slice=%-22s case=%s  [SKIP - already ingested]",
                        arm, slice_id, case_id,
                    )
                    counters[arm]["cases"] += 1
                    counters[arm]["skipped"] = counters[arm].get("skipped", 0) + 1
                    continue

                tags = ExperimentTags(
                    model=MODEL,
                    arm=arm,
                    slice_id=slice_id,
                    prompt_h=PROMPT_H,
                )

                t0 = time.perf_counter()
                error_msg: str = ""
                nodes_ex = rels_ex = nodes_in = rels_in = 0
                ontology_block = ""

                try:
                    graph, _, ontology_block, llm_ms = extract_graph(
                        text, arm, openai_client
                    )
                    nodes_ex = len(graph.get("nodes", []))
                    rels_ex  = len(graph.get("relationships", []))

                    if "_parse_error" in graph:
                        error_msg = graph["_parse_error"]
                    else:
                        # Retry once on Neo4j connection drop
                        for attempt in range(2):
                            try:
                                nodes_in, rels_in = ingest_to_neo4j(
                                    graph,
                                    arm=arm,
                                    slice_id=slice_id,
                                    case_id=case_id,
                                    driver=neo4j_driver,
                                    allowed_labels=allowed_labels,
                                    allowed_rel_types=allowed_rel_types,
                                )
                                break
                            except Exception as neo4j_exc:
                                if attempt == 0:
                                    logger.warning(
                                        "Neo4j error (attempt 1), reconnecting: %s", neo4j_exc
                                    )
                                    neo4j_driver.close()
                                    neo4j_driver = reconnect_neo4j()
                                else:
                                    raise

                except Exception as exc:  # noqa: BLE001
                    error_msg = f"{type(exc).__name__}: {exc}"
                    logger.error("arm=%s case=%s: %s", arm, case_id, error_msg)

                latency_ms = (time.perf_counter() - t0) * 1000

                # Log to Opik — non-fatal: network blips must not crash the pipeline
                try:
                    opik_logger.log_extraction_trace(
                        case_id=case_id,
                        tags=tags,
                        text_snippet=text[:500],
                        ontology_block=ontology_block,
                        nodes_extracted=nodes_ex,
                        rels_extracted=rels_ex,
                        nodes_ingested=nodes_in,
                        rels_ingested=rels_in,
                        latency_ms=latency_ms,
                        error=error_msg or None,
                    )
                except Exception as opik_exc:
                    logger.warning("Opik log failed (non-fatal): %s", opik_exc)

                counters[arm]["cases"]  += 1
                counters[arm]["nodes"]  += nodes_in
                counters[arm]["rels"]   += rels_in
                counters[arm]["errors"] += 1 if error_msg else 0

                status = "ERR" if error_msg else "ok"
                logger.info(
                    "  arm=%-15s slice=%-22s case=%s  "
                    "nodes=%d rels=%d latency=%.0fms [%s]",
                    arm, slice_id, case_id,
                    nodes_in, rels_in, latency_ms, status,
                )

    neo4j_driver.close()
    elapsed = time.perf_counter() - grand_t0
    logger.info("Total wall-clock time: %.1f s", elapsed)
    print_summary(counters)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="fibo-phase1 graph ingestion pipeline")
    parser.add_argument("--dry-run", action="store_true",
                        help="Parse data and render prompts only; skip LLM and Neo4j")
    args = parser.parse_args()
    run(dry_run=args.dry_run)
