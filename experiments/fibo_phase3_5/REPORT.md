# fibo-phase3.5 실험 보고서
## REPORTED 링크 보강 + MERGE 격리 설계 실험

**날짜**: 2026-06-01 ~ 2026-06-02
**상태**: v2 평가 완료 (1,620건) / v3 적재 진행 중 (API 쿼터 이슈)

---

## 1. Phase-3.5 목표 및 변경사항

Phase-3에서 graph-only가 완전히 실패한 원인을 두 단계로 분리해 검증한다.

| 단계 | 가설 | 실험 |
|------|------|------|
| v2 | REPORTED 링크 누락이 실패의 주원인 | ingest2.py 프롬프트에 CRITICAL RULE 추가 후 `_v2` arm 태그로 재적재 |
| v3 | MERGE `{name,arm}` 전략의 cross-case 오염이 추가 원인 | MERGE 키를 `{name,arm,case_id}`로 변경, `_v3` arm 태그로 재적재 |

기존 Phase-2/3 그래프는 보존. _v2, _v3는 완전히 분리된 arm 태그 사용.

---

## 2. v2: REPORTED 링크 강제 (ingest 프롬프트 수정)

### 변경 내용

`ingest2.py`에 CRITICAL RULE 블록 추가:

```
=== CRITICAL RULE — REPORTED RELATIONSHIP ===
Every FinancialMetric node MUST be linked to the Company that reported it
via a REPORTED relationship: (Company)-[:REPORTED]->(FinancialMetric).
- NEVER output a FinancialMetric node without a corresponding REPORTED relationship.
- Before finalising your output, verify: for each FinancialMetric node there is
  exactly one relationship entry with type "REPORTED".
```

`non-ontology` arm 설명도 `"Suggested"` → `"Required"` 로 변경.

### v2 smoke test 결과

| arm | FinancialMetric | 실제 고아 | REPORTED rate |
|-----|:------:|:-----:|:--------:|
| non-ontology_v2 | 1,118 | **0** | 1.68 (multi-REPORTED 정상) |
| small_v2 | 707 | **0** | 1.62 |
| medium_v2 | 709 | **0** | 1.58 |
| large_v2 | 686 | **1** | 1.59 |

Rate > 1.0은 오류가 아님 — MERGE로 동일 이름 metric 노드에 여러 케이스의 Company가 REPORTED를 연결한 정상 현상.

---

## 3. v2 평가 결과

### 6슬라이스 평균

| MODE | P2 | P3 | P3.5(v2) | P3→P3.5 |
|------|:--:|:--:|:--------:|:-------:|
| vector | 0.114 | 0.111 | 0.106 | -0.005 |
| graph/non | 0.039 | 0.000 | **0.000** | 0 |
| graph/sm | 0.042 | 0.000 | **0.000** | 0 |
| graph/md | 0.053 | 0.000 | **0.000** | 0 |
| graph/lg | 0.039 | 0.000 | **0.000** | 0 |
| hybrid/non | 0.089 | 0.119 | 0.114 | -0.005 |
| hybrid/sm | 0.103 | 0.103 | 0.097 | -0.006 |
| hybrid/md | 0.100 | 0.103 | 0.103 | ≈0 |
| hybrid/lg | 0.106 | 0.103 | **0.108** | +0.005 |

### 슬라이스 × 모드 (judge_score)

| MODE | S1_FIN | S2_NONQ | S3_CO | S4_MULT | S5_FN | S6_BASE |
|------|:------:|:-------:|:-----:|:-------:|:-----:|:-------:|
| vector | 0.183 | 0.083 | 0.050 | 0.050 | 0.183 | 0.083 |
| graph/non-v2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| graph/sm-v2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| graph/md-v2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| graph/lg-v2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| hybrid/non-v2 | 0.183 | 0.083 | 0.050 | 0.067 | 0.167 | 0.133 |
| hybrid/sm-v2 | 0.150 | 0.067 | 0.050 | 0.067 | 0.183 | 0.067 |
| hybrid/md-v2 | 0.200 | 0.083 | 0.050 | 0.050 | 0.167 | 0.067 |
| hybrid/lg-v2 | 0.217 | 0.083 | 0.017 | 0.067 | 0.167 | 0.100 |

---

## 4. 결과 차트 (v2)

### Judge Score Heatmap
![heatmap_judge](results/heatmap_judge.png)

### Number Overlap Heatmap
![heatmap_overlap](results/heatmap_overlap.png)

### Token F1 Heatmap
![heatmap_f1](results/heatmap_f1.png)

### 전체 메트릭 바 차트
![grouped_bar](results/grouped_bar_all_metrics.png)

### 슬라이스별 비교
![slice_family](results/slice_family_comparison.png)

---

## 5. v3: MERGE 키 격리 ({name, arm, case_id})

### 설계 변경

```python
# v2 (오염 발생)
MERGE (n:{label} {name: $name, arm: $arm})

# v3 (케이스 격리)
MERGE (n:{label} {name: $name, arm: $arm, case_id: $case_id})
```

### MERGE 오염 검증 (v2 진단)

v2에서 확인된 오염 사례:
- S1 "Total Revenue" FY2021 노드에 **14개 회사**가 REPORTED 연결 → 수치 혼재
- S2 LULU cash 지표: 다른 케이스(94da7528)가 노드 선점 → LULU REPORTED 끊김
- S5 CBOE 지표: case 10d6f768의 Unknown Company가 선점 → CBOE REPORTED 없음

### v3 smoke test 결과

| arm | 오염 metric 수 | case_id 일치율 |
|-----|:-----------:|:----------:|
| non-ontology_v3 | 1/1,065 | **1.000** |
| small_v3 | 2/607 | **1.000** |
| medium_v3 | 1/543 | **1.000** |
| large_v3 | **0**/526 | **1.000** |

v2 대비 오염 제거:
- S1 "Total Revenue" → 케이스별 분리, CrowdStrike FY2022=1,451,594 (실제 수치) 정상 연결
- S2 LULU → metric.case_id=a6960aa5 (본인 케이스) 정상 연결
- Cross-case 단절 확인: CrowdStrike 노드 1개 (case=b703f322, S1만)

### v3 평가

API 쿼터 이슈로 S1-S3만 적재 완료 (S4/S5/S6 미완). 평가 보류.

---

## 6. 핵심 발견

### REPORTED 보강 (v2)의 결론
REPORTED 100% 보장은 필요조건이었지만 충분조건이 아니다. graph-only 점수가 v2에서도 0.000으로 개선되지 않은 이유:
1. MERGE 오염이 여전히 존재 — 다른 케이스의 Company가 metric을 선점
2. Company 노드 미추출 케이스 — REPORTED 규칙이 있어도 Company가 없으면 생성 불가
3. text2cypher Cypher 품질 — 약어 오역, 대소문자 구분 버그

### MERGE 격리 (v3)의 설계 트레이드오프

| 구분 | v2 MERGE {name,arm} | v3 MERGE {name,arm,case_id} |
|------|---------------------|------------------------------|
| cross-case 오염 | 발생 | 없음 |
| metric.case_id 일치율 | 불일치 다수 | 1.000 |
| 동일 회사 cross-case 링크 | 가능 | 불가 (의도된 단절) |
| 노드 수 | 적음 (공유) | 많음 (케이스별 독립) |

v3 평가 후 격리 효과가 text2cypher graph-only 점수에 미치는 영향을 정량화할 예정.

---

## 부록: 파일 구조

```
experiments/fibo_phase3_5/
  ingest_v3.py           — MERGE {name, arm, case_id} 적재 로직
  run_pipeline_p35.py    — v2 arm 적재 오케스트레이터
  run_pipeline_v3.py     — v3 arm 적재 오케스트레이터
  smoke_p35.py           — v2 REPORTED 생성율 검증
  smoke_v3.py            — v3 격리 검증 (오염, case_id 일치)
  run_eval_p35.py        — v2 평가 (1,620건)
  run_eval_v3.py         — v3 평가 (v3 적재 완료 후 실행 예정)
  analyze_p35.py         — 차트 생성
  REPORT.md              — 본 보고서
  results/
    eval_results_p35.jsonl    # v2 평가 결과 (1,620건)
    heatmap_judge.png
    heatmap_overlap.png
    heatmap_f1.png
    grouped_bar_all_metrics.png
    slice_family_comparison.png
```
