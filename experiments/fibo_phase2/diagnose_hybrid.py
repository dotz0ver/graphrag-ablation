"""
Diagnose why hybrid/medium dropped from phase-1 in S1 and S5.
For each target case: show keywords, graph nodes retrieved,
vector passages, the combined context, and the generated answer.
"""
import json, sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

JSONL   = Path(__file__).resolve().parent / "results" / "eval_results.jsonl"
DATASET = REPO_ROOT / "dataset" / "all_slices.csv"
import csv

# Load gold answers
gold = {}
with open(DATASET, encoding="utf-8") as f:
    for row in csv.DictReader(f):
        gold[row["_id"]] = row["answer"]

# Load all results
all_results = []
with open(JSONL, encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            all_results.append(json.loads(line))

def pick(mode, arm, slice_id, n=3):
    """Pick n cases sorted by judge_score ascending (worst cases = most informative)."""
    rows = [r for r in all_results
            if r["mode"]==mode and r["arm"]==arm and r["slice"]==slice_id
            and r.get("judge_score") is not None]
    rows.sort(key=lambda r: r.get("judge_score", 0))
    return rows[:n]

def show_case(r, label=""):
    cid = r["case_id"]
    print(f"\n{'━'*72}")
    print(f"[{label}] case_id={cid}  judge={r.get('judge_score',0):.1f} [{r.get('judge_verdict','')}]")
    print(f"Q: {r['query']}")
    print(f"Gold (first 200): {gold.get(cid,'')[:200]}")

    ctx = r.get("context","")

    # Split context into vector and graph sections
    if "=== VECTOR CONTEXT ===" in ctx and "=== GRAPH CONTEXT ===" in ctx:
        parts = ctx.split("=== GRAPH CONTEXT ===")
        vec_part   = parts[0].replace("=== VECTOR CONTEXT ===","").strip()
        graph_part = parts[1].strip() if len(parts)>1 else ""
    else:
        vec_part   = ctx
        graph_part = ""

    # Keywords from graph context header
    kw_line = ""
    for line in graph_part.splitlines():
        if "keywords:" in line.lower():
            kw_line = line.strip(); break
    print(f"\nKeywords extracted: {kw_line or '(not found in context)'}")

    # Graph entities
    in_entities = False
    entities = []
    for line in graph_part.splitlines():
        if "=== Entities ===" in line: in_entities = True; continue
        if "===" in line and in_entities: in_entities = False
        if in_entities and line.strip().startswith(("Company","FinancialMetric","Person",
                                                     "Risk","Regulation","Product","Event",
                                                     "AccountingPolicy","Segment")):
            entities.append(line.strip())
    print(f"\nGraph entities retrieved ({len(entities)}):")
    for e in entities[:12]:
        print(f"  {e}")
    if len(entities) > 12:
        print(f"  ... (+{len(entities)-12} more)")

    # Source passages count
    n_sources = graph_part.count("[Source ")
    print(f"Source passages in graph ctx: {n_sources}")

    # Vector passages (first 300 chars each)
    passages = [p.strip() for p in vec_part.split("[Passage ") if p.strip()]
    print(f"\nVector passages ({len(passages)}):")
    for i, p in enumerate(passages[:3], 1):
        preview = p[:250].replace("\n"," ")
        print(f"  [{i}] {preview}...")

    # Conflict diagnosis
    graph_has_source = n_sources > 0
    vec_has_content = len(passages) > 0
    entity_names = [e.split("(")[0].split(":")[1].strip() if ":" in e else "" for e in entities[:5]]

    print(f"\nAnswer (first 250): {r.get('answer','')[:250]}")
    print(f"\nDIAGNOSIS:")
    if not graph_has_source and not entities:
        print("  ISSUE: Graph returned NO entities and NO source passages.")
        print("         Keywords did not match any nodes -> graph ctx is empty noise.")
    elif not graph_has_source and entities:
        print("  ISSUE: Graph found entities but NO source passages (TextChunk missing).")
        print("         Entity properties alone are insufficient for generation.")
    elif graph_has_source and vec_has_content:
        # Check for length inflation
        ctx_len = len(ctx)
        vec_len = len(vec_part)
        graph_len = len(graph_part)
        print(f"  Both vector+graph have content.")
        print(f"  ctx total={ctx_len} chars  vector={vec_len}  graph={graph_len}")
        if graph_len > vec_len * 1.5:
            print("  ISSUE: Graph context is >1.5x longer than vector -> may dilute signal.")
        if n_sources >= 3:
            print("  ISSUE: 3 source passages from different cases -> cross-case contamination.")
    else:
        print("  Context looks OK — poor score may be due to question difficulty.")


# ── S1 FIN_COMP — hybrid/medium (3 worst cases) ──────────────────────────────
print("\n" + "="*72)
print("HYBRID/MEDIUM × S1_FIN_COMP  — 3 lowest judge_score cases")
print("="*72)
for i, r in enumerate(pick("hybrid","medium","S1_FIN_COMP"), 1):
    show_case(r, f"S1 #{i}")

# ── S5 FN_MULTI — hybrid/medium (3 worst cases) ──────────────────────────────
print("\n\n" + "="*72)
print("HYBRID/MEDIUM × S5_FN_MULTI  — 3 lowest judge_score cases")
print("="*72)
for i, r in enumerate(pick("hybrid","medium","S5_FN_MULTI"), 1):
    show_case(r, f"S5 #{i}")

# ── Phase-level comparison: hybrid/medium overall ────────────────────────────
print("\n\n" + "="*72)
print("PATTERN SUMMARY: why hybrid/medium dropped in S5")
print("="*72)

p1_s5 = 0.350   # known from phase-1

s5_rows = [r for r in all_results
           if r["mode"]=="hybrid" and r["arm"]=="medium" and r["slice"]=="S5_FN_MULTI"]
p2_s5_judge = sum(r.get("judge_score",0) for r in s5_rows if r.get("judge_score") is not None)
p2_s5_n    = sum(1 for r in s5_rows if r.get("judge_score") is not None)
p2_s5_avg  = p2_s5_judge / p2_s5_n if p2_s5_n else 0

print(f"\nPhase-1  hybrid/md  S5: {p1_s5:.3f} (n=10)")
print(f"Phase-2  hybrid/md  S5: {p2_s5_avg:.3f} (n={p2_s5_n})")
print(f"Delta: {p2_s5_avg - p1_s5:+.3f}")

# Breakdown: how many had graph source passages?
has_src   = sum(1 for r in s5_rows if "=== Source Passages" in r.get("context",""))
no_src    = len(s5_rows) - has_src
insuf     = sum(1 for r in s5_rows if "Insufficient context" in (r.get("answer","") or ""))

print(f"\nContext breakdown (n={len(s5_rows)}):")
print(f"  Has graph source passages: {has_src}")
print(f"  No graph source passages:  {no_src}")
print(f"  'Insufficient context' answers: {insuf}")

# Correct/partial/incorrect
verdict_cnt = defaultdict(int)
for r in s5_rows:
    verdict_cnt[r.get("judge_verdict","incorrect")] += 1
print(f"  Verdicts: {dict(verdict_cnt)}")
