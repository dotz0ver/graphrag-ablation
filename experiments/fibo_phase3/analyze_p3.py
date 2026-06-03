"""
Phase-3 chart generator.
Output -> experiments/fibo_phase3/results/

Run:
  python experiments/fibo_phase3/analyze_p3.py
"""
from __future__ import annotations

import json, sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE        = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
JSONL       = RESULTS_DIR / "eval_results_p3.jsonl"

SLICES = [
    "S1_FIN_COMP","S2_FIN_NONQUANT_MULTI","S3_CO_COMP",
    "S4_CO_MULTI_NONQUANT","S5_FN_MULTI","S6_BASELINE_SINGLE",
]
SLICE_SHORT = ["S1\nFIN","S2\nNONQ","S3\nCO","S4\nMULT","S5\nFN","S6\nBASE"]

ORDER = [
    ("vector",  "non-ontology"),
    ("graph",   "non-ontology"),("graph",  "small"),("graph",  "medium"),("graph",  "large"),
    ("hybrid",  "non-ontology"),("hybrid", "small"),("hybrid", "medium"),("hybrid", "large"),
]
LABELS = [
    "vector",
    "graph/non","graph/sm","graph/md","graph/lg",
    "hybrid/non","hybrid/sm","hybrid/md","hybrid/lg",
]
COLORS = ["#2196F3",
          "#FF7043","#EF5350","#E53935","#B71C1C",
          "#66BB6A","#43A047","#2E7D32","#1B5E20"]


def load():
    return [json.loads(l) for l in JSONL.open(encoding="utf-8")]

def matrices(records):
    j = defaultdict(list); ov = defaultdict(list); f1 = defaultdict(list)
    for r in records:
        k = ((r["mode"], r["arm"]), r["slice"])
        j[k].append(r["judge_score"])
        ov[k].append(r.get("number_overlap") or 0)
        f1[k].append(r.get("token_f1") or 0)
    mk = lambda d: [[mean(d.get((o, sl), [0])) for sl in SLICES] for o in ORDER]
    return mk(j), mk(ov), mk(f1)


def save_heatmap(mat, title, fname, vmax):
    arr = np.array(mat)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    im = ax.imshow(arr, aspect="auto", cmap="YlOrRd", vmin=0, vmax=vmax)
    ax.set_xticks(range(len(SLICES))); ax.set_xticklabels(SLICE_SHORT, fontsize=9)
    ax.set_yticks(range(len(LABELS))); ax.set_yticklabels(LABELS, fontsize=9)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(j, i, f"{arr[i,j]:.2f}", ha="center", va="center",
                    fontsize=8, color="white" if arr[i,j] > vmax*0.6 else "black")
    plt.colorbar(im, ax=ax, fraction=0.03)
    ax.set_title(title, fontsize=11, pad=8)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / fname, dpi=150)
    plt.close()
    print(f"  {fname}")


def save_grouped_bar(j_mat, ov_mat, f1_mat):
    x = np.arange(len(SLICES))
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=False)
    for ax, mat, metric in zip(axes, [j_mat, ov_mat, f1_mat],
                                ["judge_score","number_overlap","token_f1"]):
        w = 0.08
        for i, (row, color) in enumerate(zip(mat, COLORS)):
            ax.bar(x + (i - 4) * w, row, w, label=LABELS[i], color=color, alpha=0.85)
        ax.set_title(metric, fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels([s.split("\n")[0] for s in SLICE_SHORT], fontsize=9)
        ax.set_ylim(0, max(max(r) for r in mat)*1.3 + 0.01)
    axes[0].legend(fontsize=6.5, ncol=2)
    fig.suptitle("Phase 3 (text2cypher) — all metrics", fontsize=11)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "grouped_bar_all_metrics.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  grouped_bar_all_metrics.png")


def save_slice_family(j_mat):
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(SLICES))
    for row, lbl, color in zip(j_mat, LABELS, COLORS):
        ls = "-" if "vector" in lbl else ("--" if "graph" in lbl else "-.")
        mk = "o" if "vector" in lbl else ("s" if "graph" in lbl else "^")
        ax.plot(x, row, ls=ls, marker=mk, color=color, linewidth=1.6,
                markersize=5, label=lbl)
    ax.set_xticks(x); ax.set_xticklabels(SLICE_SHORT, fontsize=9)
    ax.set_ylabel("judge_score"); ax.set_ylim(0, max(max(r) for r in j_mat)*1.3+0.01)
    ax.legend(fontsize=7.5, ncol=3); ax.grid(True, alpha=0.3)
    ax.set_title("Phase 3 — judge_score per slice", fontsize=11)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "slice_family_comparison.png", dpi=150)
    plt.close()
    print("  slice_family_comparison.png")


def main():
    print("Phase 3 charts ->", RESULTS_DIR)
    records = load()
    print(f"  {len(records)} records loaded")
    j, ov, f1 = matrices(records)
    save_heatmap(j,  "Phase 3 — judge_score",    "heatmap_judge.png",   0.40)
    save_heatmap(ov, "Phase 3 — number_overlap", "heatmap_overlap.png", 0.30)
    save_heatmap(f1, "Phase 3 — token_f1",       "heatmap_f1.png",      0.25)
    save_grouped_bar(j, ov, f1)
    save_slice_family(j)
    print("Done.")

if __name__ == "__main__":
    main()
