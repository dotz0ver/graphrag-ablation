"""
Phase-2 orchestrator — runs all steps in sequence.

Steps:
  1. run_pipeline2   graph ingestion (30/slice x 4 arms, resume-safe)
  2. build_vector2   LanceDB finder_vector_p2 (180 cases)
  3. run_eval2       9-mode evaluation, JSONL + top-5/slice Opik
  4. finalize_report REPORT.md with phase-1 comparison

Usage:
  python experiments/fibo_phase2/run_all2.py
"""
from __future__ import annotations
import sys, time, logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
logging.basicConfig(level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("run_all2")


def step(name: str, fn):
    logger.info("━━━ START %s ━━━", name)
    t0 = time.perf_counter()
    fn()
    elapsed = (time.perf_counter() - t0) / 60
    logger.info("━━━ DONE  %s  (%.1f min) ━━━", name, elapsed)


if __name__ == "__main__":
    grand = time.perf_counter()

    from experiments.fibo_phase2.run_pipeline2 import run as pipeline_run
    step("pipeline2 (ingestion)", pipeline_run)

    from experiments.fibo_phase2.build_vector_index2 import build as vector_build
    step("build_vector_index2", vector_build)

    from experiments.fibo_phase2.run_eval2 import run as eval_run
    step("run_eval2 (evaluation)", eval_run)

    from experiments.fibo_phase2.finalize_report import write_report
    step("finalize_report", write_report)

    total = (time.perf_counter() - grand) / 3600
    logger.info("All steps complete. Total: %.2f hours", total)
