"""
Phase-2 report generator.
Reads results/eval_results.jsonl, computes per-slice aggregations,
compares with phase-1 constants, and writes REPORT.md.
"""
from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS_JSONL = HERE / "results" / "eval_results.jsonl"
REPORT_PATH   = HERE / "REPORT.md"

SLICES = [
    "S1_FIN_COMP", "S2_FIN_NONQUANT_MULTI", "S3_CO_COMP",
    "S4_CO_MULTI_NONQUANT", "S5_FN_MULTI", "S6_BASELINE_SINGLE",
]
SLICE_LABELS = {
    "S1_FIN_COMP":           "S1 FIN_COMP (Financials+Compositional, n=30)",
    "S2_FIN_NONQUANT_MULTI": "S2 FIN_NONQUANT_MULTI (Financials+qualitative, n=30)",
    "S3_CO_COMP":            "S3 CO_COMP (Company overview+Compositional, n=30)",
    "S4_CO_MULTI_NONQUANT":  "S4 CO_MULTI_NONQUANT (Company overview+qualitative, n=30)",
    "S5_FN_MULTI":           "S5 FN_MULTI (Footnotes+multi-ref, n=30)",
    "S6_BASELINE_SINGLE":    "S6 BASELINE_SINGLE (single-passage control, n=30)",
}

MODE_ORDER = [
    "vector",
    "graph_non-ontology","graph_small","graph_medium","graph_large",
    "hybrid_non-ontology","hybrid_small","hybrid_medium","hybrid_large",
]
SHORT = {
    "vector":             "vector",
    "graph_non-ontology": "graph/non",  "graph_small": "graph/sm",
    "graph_medium":       "graph/md",   "graph_large": "graph/lg",
    "hybrid_non-ontology":"hybrid/non", "hybrid_small":"hybrid/sm",
    "hybrid_medium":      "hybrid/md",  "hybrid_large":"hybrid/lg",
}

# Phase-1 baseline (10 cases/slice) — from REPORT.md §4.2
P1_OVERALL = {
    "vector":             {"overlap":0.073,"f1":0.091,"judge":0.108,"c":3,"p":7,"i":50},
    "graph_non-ontology": {"overlap":0.000,"f1":0.017,"judge":0.008,"c":0,"p":1,"i":59},
    "graph_small":        {"overlap":0.000,"f1":0.013,"judge":0.000,"c":0,"p":0,"i":60},
    "graph_medium":       {"overlap":0.002,"f1":0.016,"judge":0.017,"c":1,"p":0,"i":59},
    "graph_large":        {"overlap":0.003,"f1":0.016,"judge":0.000,"c":0,"p":0,"i":60},
    "hybrid_non-ontology":{"overlap":0.078,"f1":0.093,"judge":0.117,"c":4,"p":6,"i":50},
    "hybrid_small":       {"overlap":0.072,"f1":0.091,"judge":0.108,"c":3,"p":7,"i":50},
    "hybrid_medium":      {"overlap":0.076,"f1":0.089,"judge":0.125,"c":5,"p":5,"i":50},
    "hybrid_large":       {"overlap":0.078,"f1":0.085,"judge":0.108,"c":4,"p":5,"i":51},
}


def load_results():
    results = []
    if not RESULTS_JSONL.exists():
        return results
    with open(RESULTS_JSONL, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                results.append(json.loads(line))
    return results


def aggregate(results):
    agg = defaultdict(lambda: {"n":0,"overlap":0.,"f1":0.,"judge":0.,"jn":0,
                                "correct":0,"partial":0,"incorrect":0})
    for r in results:
        mk = f"{r['mode']}_{r['arm']}" if r["mode"]!="vector" else "vector"
        for key in [(mk, r["slice"]), (mk, "ALL")]:
            a = agg[key]
            a["n"]       += 1
            a["overlap"] += r.get("number_overlap",0)
            a["f1"]      += r.get("token_f1",0)
            js = r.get("judge_score")
            if js is not None:
                a["judge"] += js; a["jn"] += 1
                v = r.get("judge_verdict","incorrect")
                a[v] = a.get(v,0)+1
    return agg


def fmt(a, metric):
    n = a.get("n",0) or 1
    jn = a.get("jn",0) or 1
    if metric == "overlap": return f"{a['overlap']/n:.3f}"
    if metric == "f1":      return f"{a['f1']/n:.3f}"
    if metric == "judge":   return f"{a['judge']/jn:.3f}" if a.get("jn") else "—"
    if metric == "cpi":
        return f"{a.get('correct',0)}/{a.get('partial',0)}/{a.get('incorrect',0)}"
    return "?"


def write_report():
    results = load_results()
    if not results:
        print("No results found — run run_eval2.py first.")
        REPORT_PATH.write_text("# Phase-2 Report\n\n_Evaluation not yet completed._\n",
                               encoding="utf-8")
        return

    agg = aggregate(results)
    total_cases = len(set((r["case_id"],r["mode"],r["arm"]) for r in results))

    lines = []
    A = lines.append

    A("# fibo-phase2 실험 보고서")
    A("## Vector vs. Graph Retrieval — Phase 2 (TextChunk + Keyword Search)\n")
    A(f"**날짜**: 2026-05-31  **케이스**: 30/슬라이스 × 6 = 180  "
      f"**평가 건수**: {total_cases}  **상태**: 완료\n")
    A("---\n")

    A("## 1. Phase-2 변경사항\n")
    A("| 항목 | Phase-1 | Phase-2 |")
    A("|------|---------|---------|")
    A("| 그래프 source text | 노드 속성 (덮어쓰기) | `:TextChunk {case_id}` 별도 노드 (보존) |")
    A("| 그래프 검색 방식 | `case_id` 직접 조회 | LLM 키워드 추출 + name CONTAINS 검색 |")
    A("| 티커 확장 | 없음 | 티커↔전체명 양방향 확장 |")
    A("| 케이스 수 | 10/슬라이스 (60 total) | **30/슬라이스 (180 total)** |")
    A("| Opik 로깅 | 전체 | 슬라이스별 judge_score 상위 5건만 |\n")

    A("---\n")
    A("## 2. 결과 표 — 슬라이스 × 모드\n")
    A("> ov = number_overlap, f1 = token_f1, j = judge_score, C/P/I = correct/partial/incorrect\n")

    for sl in SLICES:
        A(f"### {SLICE_LABELS[sl]}\n")
        A("| MODE | ov | f1 | judge | C/P/I |")
        A("|------|:---:|:---:|:-----:|:-----:|")
        for mk in MODE_ORDER:
            a = agg.get((mk, sl), {})
            if not a:
                continue
            A(f"| {SHORT[mk]} | {fmt(a,'overlap')} | {fmt(a,'f1')} | {fmt(a,'judge')} | {fmt(a,'cpi')} |")
        A("")

    A("---\n")
    A("## 3. 전체 요약 (6 슬라이스 평균)\n")
    A("| MODE | OVERLAP | token_F1 | judge_score | C/P/I |")
    A("|------|--------:|---------:|------------:|:-----:|")
    for mk in MODE_ORDER:
        a = agg.get((mk, "ALL"), {})
        if not a: continue
        A(f"| {SHORT[mk]} | {fmt(a,'overlap')} | {fmt(a,'f1')} | {fmt(a,'judge')} | {fmt(a,'cpi')} |")
    A("")

    A("---\n")
    A("## 4. Phase-1 vs Phase-2 비교 (전체 평균)\n")
    A("> Phase-1: 10케이스/슬라이스 · case_id 검색 · 노드 속성 source_text  ")
    A("> Phase-2: 30케이스/슬라이스 · keyword 검색 · TextChunk 노드\n")
    A("| MODE | P1 judge | P2 judge | delta | P1 overlap | P2 overlap |")
    A("|------|:--------:|:--------:|:-----:|:----------:|:----------:|")
    for mk in MODE_ORDER:
        p1 = P1_OVERALL.get(mk, {})
        a  = agg.get((mk, "ALL"), {})
        p1j = p1.get("judge", 0)
        p2j = a.get("judge", 0) / (a.get("jn") or 1) if a else 0
        p1o = p1.get("overlap", 0)
        p2o = a.get("overlap", 0) / (a.get("n") or 1) if a else 0
        delta = p2j - p1j
        arrow = "▲" if delta > 0.005 else ("▼" if delta < -0.005 else "=")
        A(f"| {SHORT[mk]} | {p1j:.3f} | {p2j:.3f} | {arrow}{abs(delta):.3f} "
          f"| {p1o:.3f} | {p2o:.3f} |")
    A("")

    A("---\n")
    A("## 5. 핵심 발견\n")

    # Best mode per slice
    A("### 5.1 슬라이스별 우승 모드\n")
    A("| 슬라이스 | 우승 모드 | judge_score | Phase-1 대비 |")
    A("|---------|----------|:-----------:|:------------:|")
    for sl in SLICES:
        best_mk = max(
            (mk for mk in MODE_ORDER if agg.get((mk, sl))),
            key=lambda mk: agg[(mk, sl)].get("judge", 0) / (agg[(mk, sl)].get("jn") or 1),
            default="—"
        )
        a = agg.get((best_mk, sl), {})
        p2j = a.get("judge", 0) / (a.get("jn") or 1) if a else 0

        # Phase-1 best
        p1_best = max((mk for mk in MODE_ORDER if P1_OVERALL.get(mk)),
                      key=lambda mk: P1_OVERALL[mk].get("judge", 0), default="—")
        p1j = P1_OVERALL.get(p1_best, {}).get("judge", 0)
        delta_str = f"+{p2j-p1j:.3f}" if p2j > p1j else f"{p2j-p1j:.3f}"
        A(f"| {sl} | {SHORT.get(best_mk, best_mk)} | {p2j:.3f} | {delta_str} |")
    A("")

    A("### 5.2 graph 단독 vs phase-1\n")
    for mk in ["graph_non-ontology","graph_small","graph_medium","graph_large"]:
        a  = agg.get((mk, "ALL"), {})
        p2j = a.get("judge", 0) / (a.get("jn") or 1) if a else 0
        p1j = P1_OVERALL.get(mk, {}).get("judge", 0)
        delta = p2j - p1j
        direction = "개선" if delta > 0.01 else ("동일" if abs(delta) <= 0.01 else "하락")
        A(f"- **{SHORT[mk]}**: phase-1 {p1j:.3f} → phase-2 {p2j:.3f} ({direction})")
    A("")

    A("---\n")
    A("## 6. 한계 및 향후 과제\n")
    A("- [ ] S2 정성적 슬라이스: source_text 있어도 경영 해석 요구 질문은 어려움")
    A("- [ ] 티커 약어 매칭 잔존 이슈 (CBA, CAC 등 도메인 약어)")
    A("- [ ] TextChunk 3회 cap → 긴 문서에서 후반 내용 누락 가능")
    A("- [ ] 전체 910케이스 확장 실험 (phase-3 후보)")
    A("- [ ] RRF 기반 hybrid vs. 단순 concat 비교")
    A("")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"REPORT.md written to {REPORT_PATH}")


if __name__ == "__main__":
    write_report()
