"""
Build LanceDB vector index for fibo-phase1 evaluation.

Table : finder_vector_0530
Model : text-embedding-3-small  (dim=1536)
Source: references_joined column — same 60 cases used for graph ingestion
Store : experiments/fibo_phase1/.lancedb/

Schema (one row per case):
  _id            str   — dataset case identifier
  slice          str   — S1_FIN_COMP .. S6_BASELINE_SINGLE
  category       str   — Financials / Company overview / Footnotes
  text           str   — full references_joined text (stored for retrieval)
  vector         list[float]  — 1536-dim embedding of text

Usage:
  python experiments/fibo_phase1/build_vector_index.py
"""

from __future__ import annotations

import csv
import os
import sys
import time
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

if not os.environ.get("OPENAI_API_KEY"):
    raise EnvironmentError("OPENAI_API_KEY environment variable is not set")

DATASET_PATH  = REPO_ROOT / "dataset" / "all_slices.csv"
LANCEDB_DIR   = Path(__file__).resolve().parent / ".lancedb"
TABLE_NAME    = "finder_vector_0530"
EMBED_MODEL   = "text-embedding-3-small"
SAMPLES_PER_SLICE = 10
BATCH_SIZE    = 20   # OpenAI batch embed


def load_sample(path: Path, n: int = SAMPLES_PER_SLICE) -> List[dict]:
    """Return first n rows per slice in CSV order (same sampling as pipeline)."""
    slices: dict = {}
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            s = row["slice"]
            slices.setdefault(s, 0)
            if slices[s] < n:
                rows.append(row)
                slices[s] += 1
    return rows


def embed_batch(texts: List[str], client) -> List[List[float]]:
    """Embed a batch of texts with text-embedding-3-small."""
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [item.embedding for item in resp.data]


def build_index() -> None:
    from openai import OpenAI
    import lancedb
    import pyarrow as pa

    client = OpenAI()
    rows = load_sample(DATASET_PATH)
    print(f"Loaded {len(rows)} cases across {len(set(r['slice'] for r in rows))} slices")

    # Embed in batches
    all_records = []
    for i in range(0, len(rows), BATCH_SIZE):
        batch = rows[i: i + BATCH_SIZE]
        texts = [r["references_joined"] for r in batch]

        t0 = time.perf_counter()
        vectors = embed_batch(texts, client)
        elapsed = (time.perf_counter() - t0) * 1000

        for row, vec in zip(batch, vectors):
            all_records.append({
                "_id":      row["_id"],
                "slice":    row["slice"],
                "category": row["category"],
                "query":    row["query"],       # stored for convenience
                "text":     row["references_joined"],
                "vector":   vec,
            })

        print(
            f"  [{i + len(batch):3d}/{len(rows)}] embedded {len(batch)} texts "
            f"in {elapsed:.0f}ms"
        )

    # Write to LanceDB
    LANCEDB_DIR.mkdir(parents=True, exist_ok=True)
    db = lancedb.connect(str(LANCEDB_DIR))

    # Drop existing table if present (clean rebuild)
    if TABLE_NAME in db.table_names():
        db.drop_table(TABLE_NAME)
        print(f"Dropped existing table '{TABLE_NAME}'")

    schema = pa.schema([
        pa.field("_id",      pa.utf8()),
        pa.field("slice",    pa.utf8()),
        pa.field("category", pa.utf8()),
        pa.field("query",    pa.utf8()),
        pa.field("text",     pa.utf8()),
        pa.field("vector",   pa.list_(pa.float32(), 1536)),
    ])

    table = db.create_table(TABLE_NAME, schema=schema)
    table.add(all_records)
    print(f"\nCreated table '{TABLE_NAME}' with {table.count_rows()} rows")

    # Sample row
    print("\n=== Sample row ===")
    sample = table.search(all_records[0]["vector"]).limit(1).to_list()[0]
    for k, v in sample.items():
        if k == "vector":
            print(f"  vector: [{v[0]:.6f}, {v[1]:.6f}, ... dim={len(v)}]")
        elif k == "text":
            print(f"  text:   {str(v)[:120]}...")
        else:
            print(f"  {k}: {v}")

    print(f"\nLanceDB path: {LANCEDB_DIR}")
    print(f"Table: {TABLE_NAME}  rows={table.count_rows()}  embed_model={EMBED_MODEL}")


if __name__ == "__main__":
    build_index()
