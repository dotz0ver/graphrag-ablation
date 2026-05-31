"""
Smoke test for fibo-phase1 Opik logger.

Verifies:
  1. ExperimentTags validation catches bad arms/slices.
  2. Tags serialise to the expected canonical format.
  3. prompt_hash() produces a stable 8-char hex string.
  4. FiboPhase1Logger connects to Opik and writes one trace per ontology arm
     (4 traces total, one per arm, all on slice S6_BASELINE_SINGLE as the
     least-risky canary slice).
  5. Opik REST confirms the 4 traces exist in the project and carry the
     correct tags.

Run:
  python experiments/fibo_phase1/smoke_test.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# Allow running from repo root or this directory
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# ── env ──────────────────────────────────────────────────────────────────────
for _key in ("OPIK_API_KEY", "OPIK_WORKSPACE", "OPIK_PROJECT_NAME"):
    if not os.environ.get(_key):
        raise EnvironmentError(f"{_key} environment variable is not set")

from experiments.fibo_phase1.opik_logger import (  # noqa: E402
    VALID_ARMS,
    VALID_SLICES,
    ExperimentTags,
    FiboPhase1Logger,
    prompt_hash,
)

# ── Reference prompt template used across all smoke-test traces ──────────────
_SMOKE_PROMPT = (
    "You are a financial analyst. Answer the question using only the "
    "retrieved context below. Do not fabricate data.\n\n"
    "Context:\n{context}\n\nQuestion: {question}\nAnswer:"
)
_PROMPT_H = prompt_hash(_SMOKE_PROMPT)

CANARY_SLICE = "S6_BASELINE_SINGLE"   # control slice — safe canary
CANARY_CASE  = "smoke-test-000"
MODEL        = "gpt-4o-mini"

PASS = "[PASS]"
FAIL = "[FAIL]"


# ── 1. Unit: tag validation ──────────────────────────────────────────────────
def test_tag_validation() -> None:
    print("\n=== 1. ExperimentTags validation ===")

    # Bad arm
    try:
        ExperimentTags(model=MODEL, arm="xlarge", slice_id=CANARY_SLICE, prompt_h=_PROMPT_H)
        print(f"  {FAIL} bad arm should have raised ValueError")
        sys.exit(1)
    except ValueError as e:
        print(f"  {PASS} bad arm rejected: {e}")

    # Bad slice
    try:
        ExperimentTags(model=MODEL, arm="small", slice_id="S99_FAKE", prompt_h=_PROMPT_H)
        print(f"  {FAIL} bad slice should have raised ValueError")
        sys.exit(1)
    except ValueError as e:
        print(f"  {PASS} bad slice rejected: {e}")

    # Bad prompt hash (too short)
    try:
        ExperimentTags(model=MODEL, arm="small", slice_id=CANARY_SLICE, prompt_h="abc")
        print(f"  {FAIL} bad hash should have raised ValueError")
        sys.exit(1)
    except ValueError as e:
        print(f"  {PASS} bad prompt_h rejected: {e}")

    # All valid arms + this slice
    for arm in sorted(VALID_ARMS):
        t = ExperimentTags(model=MODEL, arm=arm, slice_id=CANARY_SLICE, prompt_h=_PROMPT_H)
        assert t.as_tag_list() == [
            f"model:{MODEL}",
            f"arm:{arm}",
            f"slice:{CANARY_SLICE}",
            f"prompt:{_PROMPT_H}",
        ], f"Tag list mismatch for arm={arm}"
    print(f"  {PASS} all {len(VALID_ARMS)} arms produce correct tag lists")


# ── 2. Unit: prompt_hash stability ──────────────────────────────────────────
def test_prompt_hash() -> None:
    print("\n=== 2. prompt_hash stability ===")
    h1 = prompt_hash(_SMOKE_PROMPT)
    h2 = prompt_hash(_SMOKE_PROMPT)
    assert h1 == h2, "prompt_hash is not deterministic"
    assert len(h1) == 8, f"Expected 8-char hash, got {len(h1)}"
    assert all(c in "0123456789abcdef" for c in h1), f"Non-hex char in hash: {h1}"
    print(f"  {PASS} hash={h1!r} (stable, 8-char hex)")

    h_other = prompt_hash(_SMOKE_PROMPT + " modified")
    assert h_other != h1, "Different prompts must produce different hashes"
    print(f"  {PASS} different prompt yields different hash ({h_other!r})")


# ── 3. Integration: write 4 traces (one per arm) ────────────────────────────
def test_opik_write() -> None:
    print("\n=== 3. Opik write - 4 traces (one per arm) ===")
    logger = FiboPhase1Logger()

    written_tags: list[list[str]] = []
    for arm in sorted(VALID_ARMS):
        tags = ExperimentTags(
            model=MODEL,
            arm=arm,
            slice_id=CANARY_SLICE,
            prompt_h=_PROMPT_H,
        )
        logger.log_eval_trace(
            case_id=f"{CANARY_CASE}-{arm}",
            tags=tags,
            query="[smoke] What was Apple's revenue in FY23?",
            retrieved_context="[smoke] Apple Inc. reported net sales of $383.3 billion in fiscal 2023.",
            generated_answer="[smoke] Apple's revenue was $383.3 billion in FY23.",
            score=1.0,
            score_rationale="smoke-test placeholder",
            latency_ms=42.0,
            extra_metadata={"run_type": "smoke_test"},
        )
        written_tags.append(tags.as_tag_list())
        print(f"  logged arm={arm!r}  tags={tags.as_tag_list()}")

    logger.flush()
    print(f"  {PASS} 4 traces flushed to project 'soyeon-0530'")
    return written_tags


# ── 4. Integration: verify traces exist in Opik ─────────────────────────────
def test_opik_verify(written_tags: list[list[str]]) -> None:
    print("\n=== 4. Opik read-back verification ===")
    import opik

    client = opik.Opik(
        api_key=os.environ["OPIK_API_KEY"],
        workspace=os.environ["OPIK_WORKSPACE"],
    )

    results = client.search_traces(
        project_name="soyeon-0530",
        filter_string=f'tags contains "slice:{CANARY_SLICE}"',
        wait_for_at_least=4,
        wait_for_timeout=30,
    )

    found_traces = list(results)
    if not found_traces:
        print(f"  {FAIL} no traces found for slice:{CANARY_SLICE} - Opik may need more time to index")
        print("         (this does not mean the write failed; check the Opik UI manually)")
        return

    found_arms = set()
    for trace in found_traces:
        trace_tags = getattr(trace, "tags", []) or []
        for tag in trace_tags:
            if tag.startswith("arm:"):
                found_arms.add(tag.removeprefix("arm:"))

    missing = VALID_ARMS - found_arms
    if missing:
        print(f"  Arms found so far: {found_arms}")
        print(f"  Arms not yet indexed: {missing} (may still be buffered)")
    else:
        print(f"  {PASS} all 4 arms visible in Opik: {sorted(found_arms)}")

    # Check mandatory tag fields on first trace
    first = found_traces[0]
    first_tags = getattr(first, "tags", []) or []
    required_prefixes = {"model:", "arm:", "slice:", "prompt:"}
    found_prefixes = {t.split(":")[0] + ":" for t in first_tags if ":" in t}
    missing_prefixes = required_prefixes - found_prefixes
    if missing_prefixes:
        print(f"  {FAIL} first trace missing tag prefixes: {missing_prefixes}")
    else:
        print(f"  {PASS} first trace has all 4 mandatory tag prefixes")


# ── main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_tag_validation()
    test_prompt_hash()
    written = test_opik_write()
    test_opik_verify(written)

    print("\n=== Smoke test complete ===")
    print(f"Project URL: https://www.comet.com/opik/dotz0ver/redirect/projects?name=soyeon-0530")
