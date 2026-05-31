"""
Parse the run_eval.py log, build comparison tables + charts,
and show per-slice winner analysis with case examples.

Usage:
    python experiments/fibo_phase1/analyze_results.py --log <path_to_output_file>
    python experiments/fibo_phase1/analyze_results.py --log <path> --examples
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

DATASET_PATH = REPO_ROOT / "dataset" / "all_slices.csv"
RESULTS_DIR  = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

SLICES_ORDER = [
    "S1_FIN_COMP",
    "S2_FIN_NONQUANT_MULTI",
    "S3_CO_COMP",
    "S4_CO_MULTI_NONQUANT",
    "S5_FN_MULTI",
    "S6_BASELINE_SINGLE",
]
SLICE_LABELS = {
    "S1_FIN_COMP":            "S1\nFIN_COMP",
    "S2_FIN_NONQUANT_MULTI":  "S2\nFIN_NONQUANT",
    "S3_CO_COMP":             "S3\nCO_COMP",
    "S4_CO_MULTI_NONQUANT":   "S4\nCO_MULTI",
    "S5_FN_MULTI":            "S5\nFN_MULTI",
    "S6_BASELINE_SINGLE":     "S6\nBASELINE",
}

MODE_COLORS = {
    "vector":          "#2196F3",
    "graph_non-ontology": "#FF7043",
    "graph_small":     "#EF5350",
    "graph_medium":    "#E53935",
    "graph_large":     "#B71C1C",
    "hybrid_non-ontology": "#66BB6A",
    "hybrid_small":    "#43A047",
    "hybrid_medium":   "#2E7D32",
    "hybrid_large":    "#1B5E20",
}


# ── 1. Parse log ──────────────────────────────────────────────────────────────

def parse_log(log_path: Path) -> List[Dict]:
    """Parse run_eval.py log file (handles PowerShell line-wrap).
    Returns list of dicts with: mode, arm, case_id, number_overlap, token_f1,
    judge_score, judge_verdict.
    """
    text = log_path.read_text(encoding="utf-8", errors="replace")
    # Join wrapped lines: a line that starts with whitespace + "judge=" is a continuation
    lines = text.split("\n")
    joined = []
    for line in lines:
        if re.match(r"^\s*judge=", line) and joined:
            joined[-1] = joined[-1].rstrip() + " " + line.strip()
        else:
            joined.append(line)

    results = []
    pat = re.compile(
        r"\d+:\d+:\d+ INFO\s+run_eval:\s+"
        r"(\S+)\s+(\S+)\s+(\w+)\s+"
        r"overlap=([\d.]+)\s+f1=([\d.]+)"
        r"(?:\s+judge=([\d.]+)\s+\[(\w+)\])?"
    )
    for line in joined:
        m = pat.search(line)
        if not m:
            continue
        mode, arm, case_id, ov, f1, judge, verdict = m.groups()
        results.append({
            "mode":           mode.strip(),
            "arm":            arm.strip(),
            "case_id":        case_id.strip(),
            "number_overlap": float(ov),
            "token_f1":       float(f1),
            "judge_score":    float(judge) if judge else None,
            "judge_verdict":  verdict or None,
        })
    return results


# ── 2. Load dataset meta ──────────────────────────────────────────────────────

def load_dataset_meta(path: Path) -> Dict[str, Dict]:
    """Return {case_id: {slice, query, answer}} for the 60 sampled cases."""
    slices: dict = {}
    meta: Dict[str, Dict] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            s = row["slice"]
            slices.setdefault(s, 0)
            if slices[s] < 10:
                meta[row["_id"]] = {
                    "slice":    row["slice"],
                    "query":    row["query"],
                    "answer":   row["answer"],
                    "category": row["category"],
                }
                slices[s] += 1
    return meta


# ── 3. Aggregate ──────────────────────────────────────────────────────────────

def mode_key(r: Dict) -> str:
    m, a = r["mode"], r["arm"]
    return f"{m}_{a}" if m != "vector" else "vector"


def aggregate(results: List[Dict], meta: Dict[str, Dict]) -> Dict[str, Dict]:
    """Return {(mode_key, slice): {n, overlap, f1, judge, correct, partial, incorrect}}."""
    agg: Dict[Tuple, Dict] = defaultdict(lambda: {
        "n": 0, "overlap": 0.0, "f1": 0.0,
        "judge": 0.0, "judge_n": 0,
        "correct": 0, "partial": 0, "incorrect": 0,
    })
    for r in results:
        info = meta.get(r["case_id"])
        if not info:
            continue
        r["slice"] = info["slice"]
        key = (mode_key(r), info["slice"])
        a = agg[key]
        a["n"]       += 1
        a["overlap"] += r["number_overlap"]
        a["f1"]      += r["token_f1"]
        if r["judge_score"] is not None:
            a["judge"]   += r["judge_score"]
            a["judge_n"] += 1
            v = r["judge_verdict"] or "incorrect"
            a[v] = a.get(v, 0) + 1
    return {k: v for k, v in agg.items()}


# ── 4. Build pivot tables ─────────────────────────────────────────────────────

MODE_ORDER = [
    "vector",
    "graph_non-ontology", "graph_small", "graph_medium", "graph_large",
    "hybrid_non-ontology", "hybrid_small", "hybrid_medium", "hybrid_large",
]
MODE_SHORT = {
    "vector":              "vector",
    "graph_non-ontology":  "graph/non",
    "graph_small":         "graph/sm",
    "graph_medium":        "graph/md",
    "graph_large":         "graph/lg",
    "hybrid_non-ontology": "hybrid/non",
    "hybrid_small":        "hybrid/sm",
    "hybrid_medium":       "hybrid/md",
    "hybrid_large":        "hybrid/lg",
}


def pivot(agg: Dict, metric: str) -> np.ndarray:
    arr = np.zeros((len(MODE_ORDER), len(SLICES_ORDER)))
    for i, mk in enumerate(MODE_ORDER):
        for j, sl in enumerate(SLICES_ORDER):
            a = agg.get((mk, sl), {})
            n = a.get("n", 0) or 1
            if metric == "judge":
                jn = a.get("judge_n", 0) or 1
                arr[i, j] = a.get("judge", 0.0) / jn
            else:
                arr[i, j] = a.get(metric, 0.0) / n
    return arr


# ── 5. Charts ─────────────────────────────────────────────────────────────────

def heatmap(mat: np.ndarray, title: str, fname: str, vmax: float = 0.5) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    im = ax.imshow(mat, aspect="auto", cmap="YlOrRd", vmin=0, vmax=vmax)
    ax.set_xticks(range(len(SLICES_ORDER)))
    ax.set_xticklabels([SLICE_LABELS[s] for s in SLICES_ORDER], fontsize=9)
    ax.set_yticks(range(len(MODE_ORDER)))
    ax.set_yticklabels([MODE_SHORT[m] for m in MODE_ORDER], fontsize=9)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center",
                    fontsize=7, color="black" if mat[i, j] < vmax * 0.7 else "white")
    plt.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(title, fontsize=12, pad=10)
    ax.axhline(0.5, color="gray", lw=0.5, ls="--")
    ax.axhline(4.5, color="gray", lw=0.5, ls="--")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved: {RESULTS_DIR / fname}")


def grouped_bar(agg: Dict, fname: str) -> None:
    metrics = [("overlap", "number_overlap"), ("f1", "token_f1"), ("judge", "judge_score")]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    x = np.arange(len(SLICES_ORDER))
    width = 0.085
    offsets = np.linspace(-(len(MODE_ORDER) - 1) / 2, (len(MODE_ORDER) - 1) / 2, len(MODE_ORDER)) * width

    for ax, (label, metric_key) in zip(axes, metrics):
        for idx, mk in enumerate(MODE_ORDER):
            vals = []
            for sl in SLICES_ORDER:
                a = agg.get((mk, sl), {})
                n = a.get("n", 0) or 1
                if metric_key == "judge_score":
                    jn = a.get("judge_n", 0) or 1
                    vals.append(a.get("judge", 0) / jn)
                else:
                    vals.append(a.get(label, 0) / n)
            col = MODE_COLORS.get(mk, "#999")
            ls = "-" if "vector" in mk else ("--" if "graph" in mk else "-")
            ax.bar(x + offsets[idx], vals, width=width,
                   color=col, alpha=0.85, label=MODE_SHORT[mk])
        ax.set_xticks(x)
        ax.set_xticklabels([SLICE_LABELS[s] for s in SLICES_ORDER], fontsize=8)
        ax.set_ylim(0, max(0.5, ax.get_ylim()[1] * 1.1))
        ax.set_title(metric_key, fontsize=10)
        ax.axhline(0, color="black", lw=0.5)
        ax.grid(axis="y", alpha=0.3)
        if ax == axes[0]:
            ax.legend(fontsize=6.5, ncol=2, loc="upper right")

    plt.suptitle("Vector vs Graph vs Hybrid — fibo-phase1 (60 cases)", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved: {RESULTS_DIR / fname}")


def slice_radar(agg: Dict, fname: str) -> None:
    """Per-slice: judge_score comparison for the 3 retrieval families."""
    families = {
        "vector":  ["vector"],
        "graph":   ["graph_non-ontology", "graph_small", "graph_medium", "graph_large"],
        "hybrid":  ["hybrid_non-ontology", "hybrid_small", "hybrid_medium", "hybrid_large"],
    }
    fam_colors = {"vector": "#2196F3", "graph": "#E53935", "hybrid": "#2E7D32"}

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()

    for ax, sl in zip(axes, SLICES_ORDER):
        for fam_name, modes in families.items():
            scores = []
            for mk in modes:
                a = agg.get((mk, sl), {})
                jn = a.get("judge_n", 0) or 1
                scores.append(a.get("judge", 0) / jn)
            bar_val = max(scores)
            ax.bar(fam_name, bar_val, color=fam_colors[fam_name], alpha=0.8)
            ax.text(list(families.keys()).index(fam_name),
                    bar_val + 0.005, f"{bar_val:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_ylim(0, 0.45)
        ax.set_title(SLICE_LABELS[sl].replace("\n", " "), fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        ax.tick_params(axis="x", labelsize=8)

    handles = [mpatches.Patch(color=c, label=n) for n, c in fam_colors.items()]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9)
    plt.suptitle("Best judge_score per retrieval family (vector / graph / hybrid)", fontsize=12)
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    plt.savefig(RESULTS_DIR / fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved: {RESULTS_DIR / fname}")


# ── 6. Text summary table ─────────────────────────────────────────────────────

def text_table(agg: Dict) -> str:
    header = (
        f"\n{'MODE':<18} {'SLICE':<24} "
        f"{'OVERLAP':>8} {'F1':>8} {'JUDGE':>8}  C/P/I"
    )
    sep = "-" * 75
    lines = [header, sep]
    prev_slice = ""
    for sl in SLICES_ORDER:
        for mk in MODE_ORDER:
            a = agg.get((mk, sl), {})
            n  = a.get("n", 0) or 1
            jn = a.get("judge_n", 0) or 1
            ov = a.get("overlap", 0) / n
            f1 = a.get("f1", 0) / n
            js = a.get("judge", 0) / jn if a.get("judge_n", 0) else None
            cpi = f"{a.get('correct',0)}/{a.get('partial',0)}/{a.get('incorrect',0)}"
            js_s = f"{js:.3f}" if js is not None else "  — "
            if sl != prev_slice:
                lines.append("")
                prev_slice = sl
            lines.append(
                f"{MODE_SHORT[mk]:<18} {sl:<24} "
                f"{ov:>8.3f} {f1:>8.3f} {js_s:>8}  {cpi}"
            )
    lines.append(sep)
    return "\n".join(lines)


# ── 7. Per-slice winner + case examples ──────────────────────────────────────

def winner_analysis(results: List[Dict], meta: Dict[str, Dict]) -> None:
    """Print per-slice winner and show best/worst case examples."""
    # Attach slice to results
    for r in results:
        info = meta.get(r["case_id"])
        if info:
            r["slice"] = info["slice"]
            r["query"] = info["query"]
            r["answer"] = info["answer"]

    print("\n" + "=" * 72)
    print("  PER-SLICE WINNER ANALYSIS")
    print("=" * 72)

    for sl in SLICES_ORDER:
        sl_rows = [r for r in results if r.get("slice") == sl and r["judge_score"] is not None]
        if not sl_rows:
            continue

        # Best average judge per mode-key in this slice
        mode_scores: Dict[str, List[float]] = defaultdict(list)
        for r in sl_rows:
            mode_scores[mode_key(r)].append(r["judge_score"])
        mode_avg = {mk: sum(v) / len(v) for mk, v in mode_scores.items()}
        winner_mk  = max(mode_avg, key=mode_avg.get)
        winner_avg = mode_avg[winner_mk]

        # Best single case in winner mode
        best_case = max(
            [r for r in sl_rows if mode_key(r) == winner_mk],
            key=lambda r: r["judge_score"],
        )

        print(f"\n[{sl}]")
        print(f"  Winner : {winner_mk:<22} avg judge={winner_avg:.3f}")
        print(f"  Runner : {sorted(mode_avg, key=mode_avg.get)[-2]:<22} "
              f"avg judge={sorted(mode_avg.values())[-2]:.3f}")
        print(f"  n cases with judge data: {len([r for r in sl_rows if mode_key(r)==winner_mk])}")

        # Show best case
        case_info = meta.get(best_case["case_id"], {})
        print(f"\n  -- Best case: {best_case['case_id']} "
              f"(overlap={best_case['number_overlap']:.2f} "
              f"f1={best_case['token_f1']:.2f} "
              f"judge={best_case['judge_score']:.1f} [{best_case['judge_verdict']}])")
        print(f"  Q: {case_info.get('query','')[:120]}")
        gold = case_info.get("answer", "")
        print(f"  Gold (first 200 chars): {gold[:200].encode('ascii','replace').decode()}")

        # Compare modes on this case_id
        case_modes = {
            mode_key(r): r for r in results
            if r["case_id"] == best_case["case_id"] and r["judge_score"] is not None
        }
        print(f"  Scores across modes on this case:")
        for mk in MODE_ORDER:
            r = case_modes.get(mk)
            if r:
                print(f"    {MODE_SHORT[mk]:<18} overlap={r['number_overlap']:.2f} "
                      f"f1={r['token_f1']:.2f} judge={r['judge_score']:.1f} "
                      f"[{r['judge_verdict']}]")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True, help="Path to run_eval.py output file")
    args = parser.parse_args()

    log_path = Path(args.log)
    print(f"Parsing {log_path} ...")
    results = parse_log(log_path)
    print(f"  parsed {len(results)} result rows")

    meta = load_dataset_meta(DATASET_PATH)
    print(f"  loaded meta for {len(meta)} cases")

    agg = aggregate(results, meta)
    print(f"  aggregated {len(agg)} (mode, slice) cells")

    # Text table
    print(text_table(agg))

    # Charts
    print("\nGenerating charts...")
    ov_mat    = pivot(agg, "overlap")
    f1_mat    = pivot(agg, "f1")
    judge_mat = pivot(agg, "judge")

    heatmap(ov_mat,    "number_overlap — all modes × slices", "heatmap_overlap.png",    vmax=0.35)
    heatmap(f1_mat,    "token_F1 — all modes × slices",       "heatmap_f1.png",         vmax=0.35)
    heatmap(judge_mat, "judge_score — all modes × slices",    "heatmap_judge.png",      vmax=0.40)
    grouped_bar(agg, "grouped_bar_all_metrics.png")
    slice_radar(agg, "slice_family_comparison.png")

    # Winner analysis
    winner_analysis(results, meta)

    print(f"\nAll outputs saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
