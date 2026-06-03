"""
Phase-3.5 full pipeline.

Steps:
  1. Ingest 180 cases × 4 v2 arms
  2. Smoke test: verify REPORTED rate in Neo4j
  3. Run evaluation (9 modes × 180 cases = 1,620 records)

Run:
  python experiments/fibo_phase3_5/run_all_p35.py
"""
import subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY   = sys.executable

steps = [
    ("Ingestion",   HERE / "run_pipeline_p35.py"),
    ("Smoke test",  HERE / "smoke_p35.py"),
    ("Evaluation",  HERE / "run_eval_p35.py"),
]

for name, script in steps:
    print(f"\n{'='*60}")
    print(f"STEP: {name}")
    print(f"{'='*60}")
    result = subprocess.run([PY, str(script)], check=True)
    if result.returncode != 0:
        print(f"FAILED at {name}")
        sys.exit(1)

print("\nPhase-3.5 complete.")
