"""
Unified chart generator for phase-1 and phase-2 results.

Outputs:
  experiments/fibo_phase2/results/
    heatmap_judge.png        — phase-2 judge_score (9 modes x 6 slices)
    heatmap_overlap.png
    heatmap_f1.png
    grouped_bar_all_metrics.png
    slice_family_comparison.png

  experiments/results_compare/
    compare_judge_heatmaps.png   — P1 vs P2 side-by-side judge heatmaps
    compare_graph_arms.png       — graph-only arm performance change (bar)
    compare_slice_winners.png    — per-slice winner table (P1 vs P2)

Usage:
  python experiments/generate_charts.py
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

HERE        = Path(__file__).resolve().parent
P2_JSONL    = HERE / "fibo_phase2" / "results" / "eval_results.jsonl"
P2_RESULTS  = HERE / "fibo_phase2" / "results"
CMP_DIR     = HERE / "results_compare"
P2_RESULTS.mkdir(exist_ok=True)
CMP_DIR.mkdir(exist_ok=True)

SLICES = ["S1_FIN_COMP","S2_FIN_NONQUANT_MULTI","S3_CO_COMP",
          "S4_CO_MULTI_NONQUANT","S5_FN_MULTI","S6_BASELINE_SINGLE"]
SLICE_SHORT = {
    "S1_FIN_COMP":           "S1\nFIN_COMP",
    "S2_FIN_NONQUANT_MULTI": "S2\nFIN_NONQUANT",
    "S3_CO_COMP":            "S3\nCO_COMP",
    "S4_CO_MULTI_NONQUANT":  "S4\nCO_MULTI",
    "S5_FN_MULTI":           "S5\nFN_MULTI",
    "S6_BASELINE_SINGLE":    "S6\nBASELINE",
}
MODE_ORDER = [
    "vector",
    "graph_non-ontology","graph_small","graph_medium","graph_large",
    "hybrid_non-ontology","hybrid_small","hybrid_medium","hybrid_large",
]
SHORT = {
    "vector":             "vector",
    "graph_non-ontology": "graph/non", "graph_small": "graph/sm",
    "graph_medium":       "graph/md",  "graph_large": "graph/lg",
    "hybrid_non-ontology":"hybrid/non","hybrid_small": "hybrid/sm",
    "hybrid_medium":      "hybrid/md", "hybrid_large": "hybrid/lg",
}
MODE_COLORS = {
    "vector":             "#2196F3",
    "graph_non-ontology": "#FF7043", "graph_small":  "#EF5350",
    "graph_medium":       "#E53935", "graph_large":  "#B71C1C",
    "hybrid_non-ontology":"#66BB6A", "hybrid_small": "#43A047",
    "hybrid_medium":      "#2E7D32", "hybrid_large": "#1B5E20",
}

# ── Phase-1 hardcoded data (from analyze_results.py run on 60-case data) ─────
# Format: (mode_key, slice) -> (overlap, f1, judge)
P1 = {
  ("vector","S1_FIN_COMP"):(0.046,0.072,0.100),("graph_non-ontology","S1_FIN_COMP"):(0.000,0.011,0.000),
  ("graph_small","S1_FIN_COMP"):(0.000,0.011,0.000),("graph_medium","S1_FIN_COMP"):(0.000,0.011,0.000),
  ("graph_large","S1_FIN_COMP"):(0.000,0.011,0.000),("hybrid_non-ontology","S1_FIN_COMP"):(0.043,0.086,0.100),
  ("hybrid_small","S1_FIN_COMP"):(0.028,0.077,0.100),("hybrid_medium","S1_FIN_COMP"):(0.031,0.076,0.100),
  ("hybrid_large","S1_FIN_COMP"):(0.006,0.044,0.050),
  ("vector","S2_FIN_NONQUANT_MULTI"):(0.058,0.085,0.000),("graph_non-ontology","S2_FIN_NONQUANT_MULTI"):(0.000,0.012,0.000),
  ("graph_small","S2_FIN_NONQUANT_MULTI"):(0.000,0.012,0.000),("graph_medium","S2_FIN_NONQUANT_MULTI"):(0.000,0.012,0.000),
  ("graph_large","S2_FIN_NONQUANT_MULTI"):(0.000,0.012,0.000),("hybrid_non-ontology","S2_FIN_NONQUANT_MULTI"):(0.050,0.072,0.000),
  ("hybrid_small","S2_FIN_NONQUANT_MULTI"):(0.058,0.087,0.000),("hybrid_medium","S2_FIN_NONQUANT_MULTI"):(0.058,0.084,0.000),
  ("hybrid_large","S2_FIN_NONQUANT_MULTI"):(0.058,0.073,0.000),
  ("vector","S3_CO_COMP"):(0.000,0.019,0.000),("graph_non-ontology","S3_CO_COMP"):(0.000,0.019,0.000),
  ("graph_small","S3_CO_COMP"):(0.000,0.019,0.000),("graph_medium","S3_CO_COMP"):(0.000,0.019,0.000),
  ("graph_large","S3_CO_COMP"):(0.000,0.019,0.000),("hybrid_non-ontology","S3_CO_COMP"):(0.060,0.056,0.050),
  ("hybrid_small","S3_CO_COMP"):(0.000,0.019,0.000),("hybrid_medium","S3_CO_COMP"):(0.080,0.058,0.100),
  ("hybrid_large","S3_CO_COMP"):(0.080,0.058,0.100),
  ("vector","S4_CO_MULTI_NONQUANT"):(0.000,0.061,0.050),("graph_non-ontology","S4_CO_MULTI_NONQUANT"):(0.000,0.038,0.050),
  ("graph_small","S4_CO_MULTI_NONQUANT"):(0.000,0.012,0.000),("graph_medium","S4_CO_MULTI_NONQUANT"):(0.000,0.012,0.000),
  ("graph_large","S4_CO_MULTI_NONQUANT"):(0.000,0.012,0.000),("hybrid_non-ontology","S4_CO_MULTI_NONQUANT"):(0.040,0.065,0.050),
  ("hybrid_small","S4_CO_MULTI_NONQUANT"):(0.000,0.059,0.050),("hybrid_medium","S4_CO_MULTI_NONQUANT"):(0.040,0.064,0.050),
  ("hybrid_large","S4_CO_MULTI_NONQUANT"):(0.040,0.064,0.050),
  ("vector","S5_FN_MULTI"):(0.188,0.159,0.300),("graph_non-ontology","S5_FN_MULTI"):(0.000,0.012,0.000),
  ("graph_small","S5_FN_MULTI"):(0.000,0.012,0.000),("graph_medium","S5_FN_MULTI"):(0.009,0.030,0.100),
  ("graph_large","S5_FN_MULTI"):(0.018,0.031,0.000),("hybrid_non-ontology","S5_FN_MULTI"):(0.225,0.174,0.350),
  ("hybrid_small","S5_FN_MULTI"):(0.229,0.162,0.300),("hybrid_medium","S5_FN_MULTI"):(0.192,0.159,0.350),
  ("hybrid_large","S5_FN_MULTI"):(0.201,0.163,0.300),
  ("vector","S6_BASELINE_SINGLE"):(0.143,0.158,0.200),("graph_non-ontology","S6_BASELINE_SINGLE"):(0.000,0.016,0.000),
  ("graph_small","S6_BASELINE_SINGLE"):(0.000,0.016,0.000),("graph_medium","S6_BASELINE_SINGLE"):(0.000,0.016,0.000),
  ("graph_large","S6_BASELINE_SINGLE"):(0.000,0.016,0.000),("hybrid_non-ontology","S6_BASELINE_SINGLE"):(0.054,0.109,0.150),
  ("hybrid_small","S6_BASELINE_SINGLE"):(0.114,0.152,0.200),("hybrid_medium","S6_BASELINE_SINGLE"):(0.054,0.101,0.150),
  ("hybrid_large","S6_BASELINE_SINGLE"):(0.083,0.113,0.150),
}


# ── Load phase-2 JSONL ────────────────────────────────────────────────────────

def load_p2() -> dict:
    """Return {(mode_key, slice): (overlap, f1, judge)} from eval_results.jsonl."""
    agg = defaultdict(lambda: {"n":0,"ov":0.,"f1":0.,"j":0.,"jn":0})
    with open(P2_JSONL, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            r = json.loads(line)
            mk = f"{r['mode']}_{r['arm']}" if r["mode"]!="vector" else "vector"
            k = (mk, r["slice"])
            a = agg[k]
            a["n"]  += 1
            a["ov"] += r.get("number_overlap",0)
            a["f1"] += r.get("token_f1",0)
            js = r.get("judge_score")
            if js is not None:
                a["j"] += js; a["jn"] += 1
    result = {}
    for (mk,sl), a in agg.items():
        n  = a["n"] or 1
        jn = a["jn"] or 1
        result[(mk,sl)] = (a["ov"]/n, a["f1"]/n, a["j"]/jn if a["jn"] else 0.0)
    return result


# ── Pivot helper ──────────────────────────────────────────────────────────────

def make_pivot(data: dict, metric_idx: int) -> np.ndarray:
    """metric_idx: 0=overlap, 1=f1, 2=judge"""
    mat = np.zeros((len(MODE_ORDER), len(SLICES)))
    for i, mk in enumerate(MODE_ORDER):
        for j, sl in enumerate(SLICES):
            tup = data.get((mk, sl))
            mat[i,j] = tup[metric_idx] if tup else 0.0
    return mat


# ── Individual heatmap ────────────────────────────────────────────────────────

def heatmap(mat, title, path, vmax=0.40):
    fig, ax = plt.subplots(figsize=(9,5))
    im = ax.imshow(mat, aspect="auto", cmap="YlOrRd", vmin=0, vmax=vmax)
    ax.set_xticks(range(len(SLICES)))
    ax.set_xticklabels([SLICE_SHORT[s] for s in SLICES], fontsize=9)
    ax.set_yticks(range(len(MODE_ORDER)))
    ax.set_yticklabels([SHORT[m] for m in MODE_ORDER], fontsize=9)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            col = "white" if mat[i,j] > vmax*0.7 else "black"
            ax.text(j,i,f"{mat[i,j]:.2f}",ha="center",va="center",fontsize=7,color=col)
    plt.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(title, fontsize=11, pad=8)
    ax.axhline(0.5, color="gray", lw=0.5, ls="--")
    ax.axhline(4.5, color="gray", lw=0.5, ls="--")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved: {path}")


# ── Grouped bar ───────────────────────────────────────────────────────────────

def grouped_bar(data, path, title_suffix=""):
    metrics = [("ov","number_overlap",0), ("f1","token_f1",1), ("j","judge_score",2)]
    fig, axes = plt.subplots(1,3, figsize=(18,5))
    x = np.arange(len(SLICES))
    w = 0.085
    offsets = np.linspace(-(len(MODE_ORDER)-1)/2,(len(MODE_ORDER)-1)/2,len(MODE_ORDER))*w
    for ax, (_, label, idx) in zip(axes, metrics):
        for ki, mk in enumerate(MODE_ORDER):
            vals = [data.get((mk,sl),(0,0,0))[idx] for sl in SLICES]
            ax.bar(x+offsets[ki], vals, width=w, color=MODE_COLORS.get(mk,"#999"), alpha=0.85,
                   label=SHORT[mk])
        ax.set_xticks(x)
        ax.set_xticklabels([SLICE_SHORT[s] for s in SLICES], fontsize=8)
        ax.set_title(label, fontsize=10)
        ax.set_ylim(0, 0.5)
        ax.grid(axis="y", alpha=0.3)
        if ax is axes[0]:
            ax.legend(fontsize=6.5, ncol=2, loc="upper right")
    plt.suptitle(f"Vector vs Graph vs Hybrid {title_suffix}", fontsize=12, y=1.01)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved: {path}")


# ── Slice family comparison ───────────────────────────────────────────────────

def slice_family(data, path, title_suffix=""):
    fam = {"vector":["vector"], "graph":["graph_non-ontology","graph_small","graph_medium","graph_large"],
           "hybrid":["hybrid_non-ontology","hybrid_small","hybrid_medium","hybrid_large"]}
    fam_c = {"vector":"#2196F3","graph":"#E53935","hybrid":"#2E7D32"}
    fig, axes = plt.subplots(2,3,figsize=(14,8)); axes=axes.flatten()
    for ax, sl in zip(axes, SLICES):
        for fn, modes in fam.items():
            best = max(data.get((mk,sl),(0,0,0))[2] for mk in modes)
            ax.bar(fn, best, color=fam_c[fn], alpha=0.8)
            ax.text(list(fam.keys()).index(fn), best+0.005, f"{best:.3f}",
                    ha="center", va="bottom", fontsize=8)
        ax.set_ylim(0,0.45); ax.set_title(SLICE_SHORT[sl].replace("\n"," "), fontsize=9)
        ax.grid(axis="y", alpha=0.3); ax.tick_params(axis="x",labelsize=8)
    handles = [mpatches.Patch(color=c,label=n) for n,c in fam_c.items()]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9)
    plt.suptitle(f"Best judge_score per family {title_suffix}", fontsize=11)
    plt.tight_layout(rect=[0,0.05,1,1])
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved: {path}")


# ── Comparison: side-by-side heatmaps ────────────────────────────────────────

def compare_heatmaps_judge(p1_data, p2_data, path):
    p1_mat = make_pivot(p1_data, 2)
    p2_mat = make_pivot(p2_data, 2)
    vmax = 0.40

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 5))
    for ax, mat, title in [
        (ax1, p1_mat, "Phase-1  judge_score\n(10 cases/slice, case_id search)"),
        (ax2, p2_mat, "Phase-2  judge_score\n(30 cases/slice, keyword+TextChunk)"),
    ]:
        im = ax.imshow(mat, aspect="auto", cmap="YlOrRd", vmin=0, vmax=vmax)
        ax.set_xticks(range(len(SLICES)))
        ax.set_xticklabels([SLICE_SHORT[s] for s in SLICES], fontsize=9)
        ax.set_yticks(range(len(MODE_ORDER)))
        ax.set_yticklabels([SHORT[m] for m in MODE_ORDER], fontsize=9)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                col = "white" if mat[i,j] > vmax*0.7 else "black"
                # Show delta on p2 heatmap
                if ax is ax2:
                    p1v = p1_mat[i,j]
                    delta = mat[i,j] - p1v
                    arrow = "+" if delta > 0.005 else ("-" if delta < -0.005 else "=")
                    txt = f"{mat[i,j]:.2f}\n{arrow}{abs(delta):.2f}"
                    ax.text(j,i,txt,ha="center",va="center",fontsize=6,color=col)
                else:
                    ax.text(j,i,f"{mat[i,j]:.2f}",ha="center",va="center",fontsize=7,color=col)
        plt.colorbar(im, ax=ax, shrink=0.8)
        ax.set_title(title, fontsize=10, pad=8)
        ax.axhline(0.5, color="gray", lw=0.5, ls="--")
        ax.axhline(4.5, color="gray", lw=0.5, ls="--")

    plt.suptitle("Phase-1 vs Phase-2: judge_score comparison\n"
                 "(P2 cells show value + delta vs P1)", fontsize=12, y=1.02)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved: {path}")


# ── Comparison: graph-only arm bar chart ─────────────────────────────────────

def compare_graph_arms(p1_data, p2_data, path):
    graph_arms = ["graph_non-ontology","graph_small","graph_medium","graph_large"]
    arm_labels = ["non-ontology","small","medium","large"]
    x = np.arange(len(SLICES))
    w = 0.10
    n_arms = len(graph_arms)
    offsets_p1 = np.arange(n_arms) * w - (n_arms * w / 2) - w/4
    offsets_p2 = offsets_p1 + w/2 + 0.01

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()
    for ax, sl in zip(axes, SLICES):
        for ki, (mk, label) in enumerate(zip(graph_arms, arm_labels)):
            p1v = p1_data.get((mk,sl),(0,0,0))[2]
            p2v = p2_data.get((mk,sl),(0,0,0))[2]
            base_x = ki
            ax.bar(base_x - 0.15, p1v, width=0.25, color="#90A4AE", label="P1" if ki==0 else "")
            ax.bar(base_x + 0.15, p2v, width=0.25, color="#E53935", alpha=0.85,
                   label="P2" if ki==0 else "")
            # Delta annotation
            delta = p2v - p1v
            if abs(delta) > 0.005:
                arrow = "+" if delta > 0 else ""
                ax.text(base_x+0.15, p2v+0.005, f"{arrow}{delta:.2f}",
                        ha="center", va="bottom", fontsize=6,
                        color="#1B5E20" if delta>0 else "#B71C1C")
        ax.set_xticks(range(n_arms))
        ax.set_xticklabels(arm_labels, fontsize=8)
        ax.set_ylim(0, 0.30)
        ax.set_title(SLICE_SHORT[sl].replace("\n"," "), fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        if ax is axes[0]:
            ax.legend(fontsize=8)
        ax.set_ylabel("judge_score", fontsize=8)

    plt.suptitle("Graph-only arm performance: Phase-1 (grey) vs Phase-2 (red)\n"
                 "Numbers show P2 delta vs P1", fontsize=12, y=1.01)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved: {path}")


# ── Comparison: slice winner table image ─────────────────────────────────────

def compare_winner_table(p1_data, p2_data, path):
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.axis("off")

    col_labels = ["Slice","P1 winner","P1 judge","P2 winner","P2 judge","Delta","Verdict"]
    rows = []
    for sl in SLICES:
        p1_best = max(MODE_ORDER, key=lambda mk: p1_data.get((mk,sl),(0,0,0))[2])
        p2_best = max(MODE_ORDER, key=lambda mk: p2_data.get((mk,sl),(0,0,0))[2])
        p1j = p1_data.get((p1_best,sl),(0,0,0))[2]
        p2j = p2_data.get((p2_best,sl),(0,0,0))[2]
        delta = p2j - p1j
        if delta > 0.01:   verdict = "P2 improved"
        elif delta < -0.01: verdict = "P2 worse"
        else:               verdict = "No change"
        rows.append([sl, SHORT[p1_best], f"{p1j:.3f}",
                     SHORT[p2_best], f"{p2j:.3f}",
                     f"{'+' if delta>=0 else ''}{delta:.3f}", verdict])

    tbl = ax.table(cellText=rows, colLabels=col_labels,
                   cellLoc="center", loc="center", bbox=[0,0,1,1])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)

    # Color header
    for j in range(len(col_labels)):
        tbl[(0,j)].set_facecolor("#37474F")
        tbl[(0,j)].set_text_props(color="white", fontweight="bold")

    # Color verdict cells
    for i, row in enumerate(rows, 1):
        v = row[-1]
        if v == "P2 improved":
            tbl[(i,6)].set_facecolor("#C8E6C9")
        elif v == "P2 worse":
            tbl[(i,6)].set_facecolor("#FFCDD2")
        else:
            tbl[(i,6)].set_facecolor("#ECEFF1")

    plt.title("Per-slice winner: Phase-1 vs Phase-2 (judge_score)", fontsize=12, pad=12)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved: {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Loading phase-2 results...")
    p2 = load_p2()
    print(f"  {len(p2)} (mode, slice) cells loaded")

    print("\n--- Phase-2 charts ---")
    p2_judge = make_pivot(p2, 2)
    p2_ov    = make_pivot(p2, 0)
    p2_f1    = make_pivot(p2, 1)
    heatmap(p2_judge, "Phase-2  judge_score — 9 modes x 6 slices",
            P2_RESULTS/"heatmap_judge.png", vmax=0.40)
    heatmap(p2_ov,    "Phase-2  number_overlap — 9 modes x 6 slices",
            P2_RESULTS/"heatmap_overlap.png", vmax=0.35)
    heatmap(p2_f1,    "Phase-2  token_F1 — 9 modes x 6 slices",
            P2_RESULTS/"heatmap_f1.png", vmax=0.35)
    grouped_bar(p2, P2_RESULTS/"grouped_bar_all_metrics.png",
                title_suffix="— Phase-2 (30 cases/slice)")
    slice_family(p2, P2_RESULTS/"slice_family_comparison.png",
                 title_suffix="— Phase-2")

    print("\n--- Comparison charts ---")
    compare_heatmaps_judge(P1, p2, CMP_DIR/"compare_judge_heatmaps.png")
    compare_graph_arms(P1, p2, CMP_DIR/"compare_graph_arms.png")
    compare_winner_table(P1, p2, CMP_DIR/"compare_slice_winners.png")

    print("\nAll done.")
    print(f"  Phase-2 charts: {P2_RESULTS}")
    print(f"  Comparison:     {CMP_DIR}")
