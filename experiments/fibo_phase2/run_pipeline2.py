"""
Phase-2 graph ingestion pipeline — 30 cases/slice × 4 arms = 720 operations.

Changes from phase-1:
  - TextChunk node per (case_id, arm): source text preserved per case, no overwrite
  - Resume: skips cases where TextChunk already exists for that (case_id, arm)

Usage:
  python experiments/fibo_phase2/run_pipeline2.py [--dry-run]
"""
from __future__ import annotations
import argparse, csv, json, logging, os, sys, time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

if not os.environ.get("OPENAI_API_KEY"):
    raise EnvironmentError("OPENAI_API_KEY environment variable is not set")

from experiments.fibo_phase2.ingest2 import (
    extract_graph, ingest_to_neo4j, load_ontology_schema, EXTRACTION_PROMPT_TEMPLATE
)

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("pipeline2")

DATASET_PATH = REPO_ROOT / "dataset" / "all_slices.csv"
MANIFEST_PATH = REPO_ROOT / "dataset" / "manifest.json"
CASES_PER_SLICE = 30
ARMS = ["non-ontology", "small", "medium", "large"]
NEO4J_URI  = os.environ.get("NEO4J_URI",      "bolt://32.199.136.193")
NEO4J_USER = os.environ.get("NEO4J_USERNAME", "neo4j")
NEO4J_PASS = os.environ.get("NEO4J_PASSWORD")


def load_sample(n: int = CASES_PER_SLICE) -> dict[str, list[dict]]:
    """Load first n cases per slice using manifest case_id order."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    # Build ordered case_id list per slice (first n from manifest)
    slice_ids: dict[str, list[str]] = {
        s: data["case_ids"][:n]
        for s, data in manifest["slices"].items()
    }

    # Load CSV rows keyed by _id
    all_rows: dict[str, dict] = {}
    with open(DATASET_PATH, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            all_rows[row["_id"]] = row

    result: dict[str, list[dict]] = {}
    for slice_name, ids in slice_ids.items():
        result[slice_name] = [all_rows[i] for i in ids if i in all_rows]
    return result


def is_done(driver, arm: str, case_id: str) -> bool:
    with driver.session(database="neo4j") as s:
        r = s.run("MATCH (tc:TextChunk {case_id:$c,arm:$a}) RETURN count(tc) AS n",
                  c=case_id, a=arm)
        return r.single()["n"] > 0


def reconnect():
    from neo4j import GraphDatabase
    return GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASS))


def print_summary(counters):
    total_n = sum(v["n"] for v in counters.values())
    total_skip = sum(v["skip"] for v in counters.values())
    total_nodes = sum(v["nodes"] for v in counters.values())
    total_err = sum(v["errors"] for v in counters.values())
    print("\n" + "="*62)
    print(f"  Pipeline2 complete: {total_n} processed ({total_skip} skipped) "
          f"{total_nodes} nodes  {total_err} errors")
    print("-"*62)
    print(f"  {'ARM':<20} {'N':>5} {'SKIP':>6} {'NODES':>7} {'ERR':>5}")
    print("-"*62)
    for arm, v in counters.items():
        print(f"  {arm:<20} {v['n']:>5} {v['skip']:>6} {v['nodes']:>7} {v['errors']:>5}")
    print("="*62)


def run(dry_run=False):
    from openai import OpenAI
    slices = load_sample()
    total = sum(len(v) for v in slices.values())
    logger.info("Loaded %d cases across %d slices (%d/slice)", total, len(slices), CASES_PER_SLICE)
    for s, rows in slices.items():
        logger.info("  %s: %d cases", s, len(rows))

    if dry_run:
        logger.info("[dry-run] Schema OK. Re-run without --dry-run to execute.")
        return

    openai_client = OpenAI()
    driver = reconnect()
    with driver.session(database="neo4j") as s:
        assert s.run("RETURN 1 AS ok").single()["ok"] == 1
    logger.info("Neo4j OK")

    counters = {arm: {"n":0,"skip":0,"nodes":0,"rels":0,"errors":0} for arm in ARMS}
    grand_t0 = time.perf_counter()

    for arm in ARMS:
        _, allowed_labels, allowed_rels = load_ontology_schema(arm)
        logger.info("=== ARM: %s ===", arm)

        for slice_name, rows in slices.items():
            for row in rows:
                case_id, slice_id, text = row["_id"], row["slice"], row["references_joined"]

                if is_done(driver, arm, case_id):
                    counters[arm]["n"] += 1
                    counters[arm]["skip"] += 1
                    logger.info("  SKIP arm=%-15s %s %s", arm, slice_id, case_id)
                    continue

                error_msg = ""
                nodes_n = rels_n = 0
                t0 = time.perf_counter()
                try:
                    graph, _, _, _ = extract_graph(text, arm, openai_client)
                    if "_parse_error" not in graph:
                        for attempt in range(2):
                            try:
                                nodes_n, rels_n = ingest_to_neo4j(
                                    graph, arm=arm, slice_id=slice_id,
                                    case_id=case_id, source_text=text,
                                    driver=driver,
                                    allowed_labels=allowed_labels,
                                    allowed_rel_types=allowed_rels,
                                )
                                break
                            except Exception as e:
                                if attempt == 0:
                                    logger.warning("Neo4j reconnect: %s", e)
                                    driver.close(); driver = reconnect()
                                else:
                                    raise
                    else:
                        error_msg = graph["_parse_error"]
                except Exception as exc:
                    error_msg = f"{type(exc).__name__}: {exc}"
                    logger.error("arm=%s case=%s: %s", arm, case_id, error_msg)

                elapsed = (time.perf_counter() - t0) * 1000
                counters[arm]["n"] += 1
                counters[arm]["nodes"] += nodes_n
                counters[arm]["rels"] += rels_n
                counters[arm]["errors"] += 1 if error_msg else 0
                status = "ERR" if error_msg else "ok"
                logger.info("  arm=%-15s %s %s nodes=%d rels=%d %.0fms [%s]",
                            arm, slice_id, case_id, nodes_n, rels_n, elapsed, status)

    driver.close()
    elapsed_total = time.perf_counter() - grand_t0
    logger.info("Total wall-clock: %.1f s", elapsed_total)
    print_summary(counters)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true")
    run(dry_run=p.parse_args().dry_run)
