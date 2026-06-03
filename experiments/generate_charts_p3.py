"""
Cross-phase comparison chart generator: P2 / P3 / P3.5
Output -> experiments/results_compare/

Run:
  python experiments/generate_charts_p3.py
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO    = Path(__file__).resolve().parent
OUT_DIR = REPO / "results_compare"
OUT_DIR.mkdir(exist_ok=True)

SLICES = [
    "S1_FIN_COMP","S2_FIN_NONQUANT_MULTI","S3_CO_COMP",
    "S4_CO_MULTI_NONQUANT","S5_FN_MULTI","S6_BASELINE_SINGLE",
]
SLICE_SHORT = ["S1\nFIN","S2\nNONQ","S3\nCO","S4\nMULT","S5\nFN","S6\nBASE"]
CANONICAL   = ["vector","graph/non","graph/sm","graph/md","graph/lg",
               "hybrid/non","hybrid/sm","hybrid/md","hybrid/lg"]

PHASES = {
    "P2\nkeyword": (
        REPO/"fibo_phase2"/"results"/"eval_results.jsonl",
        [("vector","vector"),
         ("graph","non-ontology"),("graph","small"),("graph","medium"),("graph","large"),
         ("hybrid","non-ontology"),("hybrid","small"),("hybrid","medium"),("hybrid","large")],
    ),
    "P3\ntext2cypher": (
        REPO/"fibo_phase3"/"results"/"eval_results_p3.jsonl",
        [("vector","non-ontology"),
         ("graph","non-ontology"),("graph","small"),("graph","medium"),("graph","large"),
         ("hybrid","non-ontology"),("hybrid","small"),("hybrid","medium"),("hybrid","large")],
    ),
    "P3.5\nt2c+v2": (
        REPO/"fibo_phase3_5"/"results"/"eval_results_p35.jsonl",
        [("vector","vector"),
         ("graph","non-ontology_v2"),("graph","small_v2"),("graph","medium_v2"),("graph","large_v2"),
         ("hybrid","non-ontology_v2"),("hybrid","small_v2"),("hybrid","medium_v2"),("hybrid","large_v2")],
    ),
}


def load_matrix(path, order):
    recs = [json.loads(l) for l in path.open(encoding="utf-8")]
    d    = defaultdict(list)
    for r in recs:
        d[((r["mode"], r["arm"]), r["slice"])].append(r["judge_score"])
    return [[mean(d.get((o, sl), [0])) for sl in SLICES] for o in order]


def chart_heatmaps(mats):
    n = len(PHASES)
    fig, axes = plt.subplots(1, n, figsize=(7*n, 6))
    for ax, (tag, arr) in zip(axes, ((t, np.array(m)) for t, m in mats.items())):
        im = ax.imshow(arr, aspect="auto", cmap="YlOrRd", vmin=0, vmax=0.40)
        ax.set_xticks(range(len(SLICES)));   ax.set_xticklabels(SLICE_SHORT, fontsize=8)
        ax.set_yticks(range(len(CANONICAL))); ax.set_yticklabels(CANONICAL, fontsize=8)
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                v = arr[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        fontsize=7, color="white" if v > 0.24 else "black")
        plt.colorbar(im, ax=ax, fraction=0.03)
        ax.set_title(tag, fontsize=10)
    fig.suptitle("Phase 2 vs Phase 3 vs Phase 3.5 — judge_score", fontsize=12)
    plt.tight_layout()
    p = OUT_DIR / "compare_judge_heatmaps_p3.png"
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  {p.name}")


def chart_graph_arms(mats):
    graph_idx = [1, 2, 3, 4]
    colors    = {"P2\nkeyword":"#42A5F5","P3\ntext2cypher":"#EF5350","P3.5\nt2c+v2":"#66BB6A"}
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for si, sl in enumerate(SLICES):
        ax = axes[si//3][si%3]
        x  = np.arange(4)
        w  = 0.25
        for pi, (tag, color) in enumerate(colors.items()):
            vals = [mats[tag][gi][si] for gi in graph_idx]
            ax.bar(x + (pi-1)*w, vals, w, label=tag.replace("\n"," "),
                   color=color, alpha=0.85)
        ax.set_title(SLICE_SHORT[si].replace("\n"," "), fontsize=9)
        ax.set_xticks(x); ax.set_xticklabels(["non","sm","md","lg"], fontsize=8)
        ax.set_ylim(0, 0.12)
    axes[0][0].legend(fontsize=7)
    fig.suptitle("Graph-only arm: P2 keyword vs P3 text2cypher vs P3.5 t2c-v2", fontsize=11)
    plt.tight_layout()
    p = OUT_DIR / "compare_graph_arms_p3.png"
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  {p.name}")


def chart_slice_winners(mats):
    rows = []
    for si, sl in enumerate(SLICES):
        row = [sl]
        for tag in PHASES:
            best_i = max(range(9), key=lambda i: mats[tag][i][si])
            row += [CANONICAL[best_i], f"{mats[tag][best_i][si]:.3f}"]
        rows.append(row)
    headers = ["Slice","P2 winner","P2","P3 winner","P3","P3.5 winner","P3.5"]

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.axis("off")
    t = ax.table(cellText=rows, colLabels=headers,
                 cellLoc="center", loc="center", colColours=["#37474F"]*7)
    t.auto_set_font_size(False); t.set_fontsize(8); t.scale(1.2, 1.9)
    for j in range(7):
        t[0,j].set_text_props(color="white", fontweight="bold")
    for i in range(1, len(rows)+1):
        for j in range(7):
            t[i,j].set_facecolor("#ECEFF1" if i%2==0 else "white")
    ax.set_title("Per-slice winner: P2 / P3 / P3.5 (judge_score)", fontsize=11, pad=15)
    plt.tight_layout()
    p = OUT_DIR / "compare_slice_winners_p3.png"
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  {p.name}")


if __name__ == "__main__":
    print(f"Cross-phase charts -> {OUT_DIR}")
    mats = {tag: load_matrix(path, order) for tag, (path, order) in PHASES.items()}
    chart_heatmaps(mats)
    chart_graph_arms(mats)
    chart_slice_winners(mats)
    print("Done.")
