"""Build LanceDB vector index for phase-2 (30 cases/slice = 180 rows).
Table: finder_vector_p2   Model: text-embedding-3-small
"""
from __future__ import annotations
import csv, json, os, sys, time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

if not os.environ.get("OPENAI_API_KEY"):
    raise EnvironmentError("OPENAI_API_KEY environment variable is not set")

MANIFEST_PATH = REPO_ROOT / "dataset" / "manifest.json"
DATASET_PATH  = REPO_ROOT / "dataset" / "all_slices.csv"
LANCEDB_DIR   = Path(__file__).resolve().parent / ".lancedb"
TABLE_NAME    = "finder_vector_p2"
EMBED_MODEL   = "text-embedding-3-small"
CASES_PER_SLICE = 30
BATCH_SIZE    = 20


def load_sample():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    ordered_ids = []
    for data in manifest["slices"].values():
        ordered_ids.extend(data["case_ids"][:CASES_PER_SLICE])
    id_set = set(ordered_ids)

    all_rows = {}
    with open(DATASET_PATH, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["_id"] in id_set:
                all_rows[row["_id"]] = row
    return [all_rows[i] for i in ordered_ids if i in all_rows]


def build():
    from openai import OpenAI
    import lancedb, pyarrow as pa
    client = OpenAI()
    rows = load_sample()
    print(f"Building {TABLE_NAME}: {len(rows)} cases")

    records = []
    for i in range(0, len(rows), BATCH_SIZE):
        batch = rows[i:i+BATCH_SIZE]
        texts = [r["references_joined"] for r in batch]
        t0 = time.perf_counter()
        resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
        vecs = [item.embedding for item in resp.data]
        ms = (time.perf_counter()-t0)*1000
        for row, vec in zip(batch, vecs):
            records.append({"_id": row["_id"], "slice": row["slice"],
                             "category": row["category"], "query": row["query"],
                             "text": row["references_joined"], "vector": vec})
        print(f"  [{i+len(batch):3d}/{len(rows)}] {ms:.0f}ms")

    LANCEDB_DIR.mkdir(exist_ok=True)
    db = lancedb.connect(str(LANCEDB_DIR))
    if TABLE_NAME in db.list_tables():
        db.drop_table(TABLE_NAME); print(f"Dropped existing '{TABLE_NAME}'")

    schema = pa.schema([
        pa.field("_id", pa.utf8()), pa.field("slice", pa.utf8()),
        pa.field("category", pa.utf8()), pa.field("query", pa.utf8()),
        pa.field("text", pa.utf8()), pa.field("vector", pa.list_(pa.float32(), 1536)),
    ])
    tbl = db.create_table(TABLE_NAME, schema=schema)
    tbl.add(records)
    print(f"Created '{TABLE_NAME}' with {tbl.count_rows()} rows")


if __name__ == "__main__":
    build()
