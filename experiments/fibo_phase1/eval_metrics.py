"""
Evaluation metrics for fibo-phase1 vector-vs-graph study.

Three tiers (cheap → expensive), as specified in EVALUATION_METRICS.md:
  1. number_overlap  — numeric recall, deterministic, free
  2. token_f1        — lexical SQuAD-style F1, deterministic, free
  3. judge_score     — LLM-as-judge factual correctness (gpt-4o-mini)

Judge model: gpt-4o-mini
  Deliberately different from the answer-generation model to reduce
  self-preference bias.  The generator in this experiment is also
  gpt-4o-mini, but the judge prompt is strict and rubric-grounded;
  swapping to a cross-vendor judge (e.g. GPT-4o) is a drop-in change.

All three metrics compare the candidate answer against the dataset gold
`answer` column.  The gold is NEVER shown to the retrieval or generation
step (experimental ethics, CLAUDE.md §19).

Usage — standalone scoring:
    from experiments.fibo_phase1.eval_metrics import score_answer
    result = score_answer(
        query="Revenue growth for CRWD FY22-FY24?",
        gold="Revenue grew 66% in FY22, 53% in FY23, and 33% in FY24...",
        candidate="CRWD revenue CAGR was approximately 50% over 3 years...",
        openai_client=client,
    )
    # result: {number_overlap, token_f1, judge_verdict, judge_score, judge_rationale, ...}
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any, Dict, Optional

# ── 1. number_overlap ─────────────────────────────────────────────────────────

_NUM_RE = re.compile(
    r"-?\$?\d[\d,]*\.?\d*"
    r"(?:\s*(?:%|million|billion|thousand|trillion))?",
    re.IGNORECASE,
)


def _extract_nums(text: str) -> set:
    """Extract normalised numeric tokens from text."""
    return {n.replace(",", "").strip().lower() for n in _NUM_RE.findall(str(text))}


def number_overlap(gold: str, candidate: str) -> float:
    """Numeric recall: fraction of gold numbers reproduced in the candidate.

    Returns 0.0 when gold contains no numbers (avoids divide-by-zero).
    """
    gold_nums = _extract_nums(gold)
    if not gold_nums:
        return 0.0
    cand_nums = _extract_nums(candidate)
    return len(gold_nums & cand_nums) / len(gold_nums)


# ── 2. token_f1 ───────────────────────────────────────────────────────────────

def _normalise(text: str):
    return re.sub(r"[^a-z0-9 ]", " ", str(text).lower()).split()


def token_f1(gold: str, candidate: str) -> float:
    """SQuAD-style token-level F1 between candidate and gold."""
    gold_toks = _normalise(gold)
    cand_toks = _normalise(candidate)
    if not gold_toks or not cand_toks:
        return 0.0
    common = Counter(cand_toks) & Counter(gold_toks)
    ns = sum(common.values())
    if ns == 0:
        return 0.0
    prec = ns / len(cand_toks)
    rec  = ns / len(gold_toks)
    return 2 * prec * rec / (prec + rec)


# ── 3. judge_score ────────────────────────────────────────────────────────────

# Prompt version tag — used in Opik metadata for reproducibility audit
JUDGE_PROMPT_VERSION = "finder_judge@v1"

_JUDGE_SYSTEM = """\
You are a strict evaluator for financial question answering. You receive a
QUESTION, a GOLD answer (ground truth), and a CANDIDATE answer from a system.
Judge ONLY the factual correctness of CANDIDATE relative to GOLD — ignore
writing style, verbosity, and formatting.

Rules:
- GOLD is the ground truth; judge CANDIDATE against it.
- Weigh: (1) the final answer/conclusion, (2) the key financial figures with
  units and period, (3) the direction/trend (increase/decrease) when asked.
- Numbers match if equal after removing thousand separators and within normal
  rounding (54.4% ~= 54%). Wrong scale (thousands vs millions) or sign = mismatch.
- A CANDIDATE that says "no data"/"not in context"/refuses, or fabricates
  figures not in GOLD, is INCORRECT.
- Do NOT credit coincidental numbers (e.g., years) when the answer is wrong.
- Strict partial credit: only when core figures are right but the final answer
  is incomplete or a secondary part is wrong.

Output STRICT JSON only:
{"verdict":"correct|partial|incorrect","score":1.0,
 "matched":["..."],"missing_or_wrong":["..."],"rationale":"1-2 sentences"}"""

_VERDICT_TO_SCORE = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}


def judge_score(
    query: str,
    gold: str,
    candidate: str,
    openai_client: Any,
    model: str = "gpt-4o-mini",
) -> Dict[str, Any]:
    """LLM-as-judge correctness scoring.

    Returns a dict with:
        judge_verdict     str        correct | partial | incorrect
        judge_score       float      1.0 | 0.5 | 0.0
        judge_matched     list[str]  items the judge found correct
        judge_missing     list[str]  items wrong or absent
        judge_rationale   str        1-2 sentence explanation
        judge_model       str        model used
        judge_prompt_ver  str        prompt version tag (for audit)
    """
    user_msg = (
        f"QUESTION:         {query}\n"
        f"GOLD ANSWER:      {gold}\n"
        f"CANDIDATE ANSWER: {candidate}"
    )
    try:
        resp = openai_client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": _JUDGE_SYSTEM},
                {"role": "user",   "content": user_msg},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        raw = resp.choices[0].message.content or "{}"
        data = json.loads(raw)
    except (json.JSONDecodeError, Exception):
        # Parse failure defaults to incorrect — no silent skips
        data = {
            "verdict": "incorrect",
            "score": 0.0,
            "matched": [],
            "missing_or_wrong": ["judge_parse_error"],
            "rationale": "JSON parse error from judge model.",
        }

    verdict = data.get("verdict", "incorrect")
    return {
        "judge_verdict":    verdict,
        "judge_score":      _VERDICT_TO_SCORE.get(verdict, 0.0),
        "judge_matched":    data.get("matched", []),
        "judge_missing":    data.get("missing_or_wrong", []),
        "judge_rationale":  data.get("rationale", ""),
        "judge_model":      model,
        "judge_prompt_ver": JUDGE_PROMPT_VERSION,
    }


# ── Combined scorer ───────────────────────────────────────────────────────────

def score_answer(
    *,
    query: str,
    gold: str,
    candidate: str,
    openai_client: Any,
    judge_model: str = "gpt-4o-mini",
    run_judge: bool = True,
) -> Dict[str, Any]:
    """Compute all three metrics for one candidate answer.

    Args:
        query:          The question from the dataset (used by the judge).
        gold:           Ground truth answer (answer column) — never shown at
                        retrieval/generation time.
        candidate:      The system's generated answer.
        openai_client:  OpenAI client instance.
        judge_model:    LLM used for judge_score (default: gpt-4o-mini).
        run_judge:      Set False to skip the LLM call (fast offline scoring).

    Returns dict with keys:
        number_overlap, token_f1,
        judge_verdict, judge_score, judge_matched, judge_missing,
        judge_rationale, judge_model, judge_prompt_ver
    """
    result: Dict[str, Any] = {
        "number_overlap": round(number_overlap(gold, candidate), 4),
        "token_f1":       round(token_f1(gold, candidate), 4),
    }

    if run_judge:
        result.update(
            judge_score(
                query=query,
                gold=gold,
                candidate=candidate,
                openai_client=openai_client,
                model=judge_model,
            )
        )
    else:
        result.update({
            "judge_verdict":    None,
            "judge_score":      None,
            "judge_matched":    [],
            "judge_missing":    [],
            "judge_rationale":  "judge skipped",
            "judge_model":      judge_model,
            "judge_prompt_ver": JUDGE_PROMPT_VERSION,
        })

    return result


# ── Quick self-test ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Deterministic metrics only (no API key needed)
    gold  = "Revenue grew 66% in FY22, from $1.45B to $1.92B."
    cand1 = "Revenue grew 66% in FY22, from $1.45B to $1.92B."   # perfect
    cand2 = "Revenue increased significantly across FY22-FY24."   # correct trend, no numbers
    cand3 = "Revenue declined to $0.8B in FY22."                 # wrong

    for label, cand in [("perfect", cand1), ("no_nums", cand2), ("wrong", cand3)]:
        ov = round(number_overlap(gold, cand), 3)
        f1 = round(token_f1(gold, cand), 3)
        print(f"  [{label:9s}] overlap={ov:.3f}  token_f1={f1:.3f}")

    print("\nDeterministic metrics OK. Add OPENAI_API_KEY to test judge_score.")
