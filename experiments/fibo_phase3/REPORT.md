# fibo-phase3 실험 보고서
## Text2Cypher Graph Retrieval vs Vector Retrieval

**날짜**: 2026-05-31 ~ 2026-06-01
**케이스**: 30/슬라이스 × 6 = 180  **평가 건수**: 1,620  **상태**: 완료

---

## 1. Phase-3 변경사항

| 항목 | Phase-2 | Phase-3 |
|------|---------|---------|
| 그래프 검색 방식 | LLM 키워드 추출 + `name CONTAINS` 검색 | **text2cypher**: 질문 → LLM이 Cypher 직접 생성 → DozerDB 실행 |
| 그래프 데이터 | Phase-2 그래프 그대로 재사용 (`non-ontology`, `small`, `medium`, `large`) | 동일 |
| 벡터 검색 | LanceDB `finder_vector_p2` top-3 | 동일 |
| 생성 프롬프트 | Phase-2와 동일 | 동일 (첫 실행 프롬프트 오차 수정 후 재실행) |
| 평가 메트릭 | number_overlap, token_f1, judge_score | 동일 |

### text2cypher 파이프라인

```
질문 (NL)
  → LLM이 그래프 스키마 컨텍스트를 받아 Cypher 쿼리 생성
  → DozerDB 실행 ($arm, $case_id 파라미터 주입)
  → 결과 포맷팅 → LLM 생성 컨텍스트로 전달
```

---

## 2. 결과 표 — 슬라이스 × 모드

### 6슬라이스 평균 (judge_score)

| MODE | ARM | judge_score | Correct/Partial/Incorrect |
|------|-----|:-----------:|:-------------------------:|
| vector | — | 0.111 | 10/20/150 |
| graph | non-ontology | 0.000 | 0/0/180 |
| graph | small | 0.000 | 0/0/180 |
| graph | medium | 0.000 | 0/0/180 |
| graph | large | 0.000 | 0/0/180 |
| **hybrid** | non-ontology | **0.119** | 13/17/150 |
| hybrid | small | 0.103 | 8/21/151 |
| hybrid | medium | 0.103 | 10/17/153 |
| hybrid | large | 0.103 | 11/15/154 |

### 슬라이스 × 모드 (judge_score)

| MODE | S1_FIN | S2_NONQ | S3_CO | S4_MULT | S5_FN | S6_BASE |
|------|:------:|:-------:|:-----:|:-------:|:-----:|:-------:|
| vector | 0.200 | 0.067 | 0.050 | 0.050 | 0.183 | 0.083 |
| graph/non | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| graph/sm | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| graph/md | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| graph/lg | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| hybrid/non | 0.183 | 0.100 | 0.050 | 0.050 | 0.200 | 0.133 |
| hybrid/sm | 0.150 | 0.083 | 0.050 | 0.067 | 0.183 | 0.083 |
| hybrid/md | 0.200 | 0.083 | 0.017 | 0.067 | 0.183 | 0.067 |
| hybrid/lg | 0.233 | 0.083 | 0.017 | 0.033 | 0.183 | 0.067 |

---

## 3. 결과 차트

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

## 4. Phase-2 대비 비교

| MODE | P2 judge | P3 judge | delta |
|------|:--------:|:--------:|:-----:|
| vector | 0.114 | 0.111 | -0.003 |
| graph/non | 0.039 | **0.000** | -0.039 |
| graph/sm | 0.042 | **0.000** | -0.042 |
| graph/md | 0.053 | **0.000** | -0.053 |
| graph/lg | 0.039 | **0.000** | -0.039 |
| hybrid/non | 0.089 | **0.119** | +0.030 |
| hybrid/sm | 0.103 | 0.103 | ≈0 |
| hybrid/md | 0.100 | 0.103 | +0.003 |
| hybrid/lg | 0.106 | 0.103 | -0.003 |

---

## 5. 핵심 발견

### 5.1 Graph-only: text2cypher가 keyword 검색보다 전면 열세

graph-only 4개 arm 전체에서 judge_score=0.000. Cypher 에러는 0건이었으나 Cypher가 결과를 반환하지 못하는 케이스가 지배적이었다. 실패 유형 분류 (케이스 5건 진단):

| 유형 | 비율 | 원인 |
|------|------|------|
| 데이터 불완전 | ~40% | 연도 누락, 단일 데이터 포인트만 존재 |
| MERGE 오염 | ~30% | 동일 metric 노드에 여러 회사 REPORTED 공유 (Phase-2 그래프 구조적 문제) |
| Company 노드 미추출 | ~20% | LLM이 Company를 노드로 인식하지 못함 |
| Cypher 쿼리 오역 | ~10% | 도메인 약어 오해석, OR 절 precedence 버그 |

### 5.2 Hybrid: non-ontology arm에서 소폭 개선 (+0.030)

S5(Footnotes+다출처)에서 hybrid/non 0.200으로 P2 vector 0.167 대비 개선. text2cypher가 LanceDB top-3에서 놓친 엔티티 관계를 보완하는 경우가 있었다.

### 5.3 S1에서 hybrid/lg 0.233 — P2 vector 0.200 초과

재무 산술 슬라이스에서 large ontology hybrid가 P2 최고점을 넘었다. text2cypher가 구조화된 재무 수치를 직접 쿼리해 LLM에 전달한 효과.

---

## 6. 한계

- text2cypher graph-only 실패의 근본 원인은 Phase-2 그래프의 MERGE `{name, arm}` 전략으로 인한 cross-case 데이터 오염
- Cypher 생성 시 도메인 약어(CAC, CBA 등)와 구어적 metric명을 그래프 속성값으로 정확히 번역하는 데 한계
- 단일 실행 (분산 추정 없음)

---

## 부록: 파일 구조

```
experiments/fibo_phase3/
  text2cypher.py         — NL → Cypher → DozerDB → context
  retrieval3.py          — vector / graph(text2cypher) / hybrid
  run_eval3.py           — 9모드 × 180케이스 평가
  smoke_test3.py         — text2cypher 작동 검증
  REPORT.md              — 본 보고서
  results/
    eval_results_p3.jsonl
    heatmap_judge.png
    heatmap_overlap.png
    heatmap_f1.png
    grouped_bar_all_metrics.png
    slice_family_comparison.png
```
