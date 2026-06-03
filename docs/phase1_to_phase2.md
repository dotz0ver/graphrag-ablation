# Financial Document QA: GraphRAG vs VectorRAG

---

## 실험 목적

금융 문서(SEC 10-K) QA 태스크에서 **지식 그래프 기반 검색(GraphRAG)과 벡터 기반 검색(VectorRAG)의 성능 차이를 질문 유형별로 측정**한다. 아울러 그래프 구축에 사용하는 **FIBO 온톨로지 규모**를 독립변수로 설정해, 스키마 제약의 복잡도가 검색 성능에 어떤 영향을 주는지 함께 분석한다.

**데이터셋 — FinDER** (ICLR 2025 Workshop on Advances in Financial AI):
- 출처: S&P 500 기업 SEC Form 10-K, EDGAR 수집
- 질문 출처: 헤지펀드 애널리스트의 실제 질문 기반 구성
- 원본 규모: 5,703건
- 추출 방법: `category × reasoning type × n_refs` 조건으로 6개 층화 추출 → **910건**

**독립변수:**
1. **검색 방식** — Vector / Graph / Hybrid × 4 ontology arms = 9 conditions
2. **FIBO 온톨로지 규모** — non-ontology / small / medium / large (스키마 제약 복잡도)

온톨로지 규모는 LLM 추출기에 제공하는 스키마의 크기다. 스키마가 크면 더 많은 관계 유형이 추출되지만 노드가 희소해진다. 스키마가 작으면 노드 밀도는 높지만 표현 가능한 관계가 제한된다.

본 실험은 **seocho 프레임워크** 위에서 실행됐다. DozerDB 그래프 엔진, LanceDB 벡터 인덱스, gpt-4o-mini API 직접 호출 기반 추출·생성·채점 파이프라인, Opik 트레이스 로깅을 포함한다.

---

## TL;DR — 핵심 결론

### 슬라이스별 승자 (judge_score 기준)

![Slice winners: Phase 1 vs Phase 2](../experiments/results_compare/compare_slice_winners.png)

| Slice | 질문 유형 | P1 승자 | P1 score | P2 승자 | P2 score | 분석 |
|-------|---------|:-------:|:--------:|:-------:|:--------:|------|
| **S1_FIN_COMP** | 재무+산술 (다년) | vector | 0.10 | vector | 0.20 | 다년 재무 수치는 passage 원문에 이미 표 형태로 존재 → 그래프 엔티티 링크가 추가 기여 없음. vector top-3이 필요한 수치를 직접 회수 |
| **S2_FIN_NONQUANT** | 재무+정성 (다출처) | 전 모드 0.00 | 0.00 | hybrid/lg | 0.13 | P1에서 9개 모드 전부 judge=0.00. P2에서 TextChunk+keyword 검색 도입 후 large arm hybrid가 0.13으로 처음 신호 |
| **S3_CO_COMP** | 기업개요+산술 | hybrid/md | 0.10 | vector | 0.05 | P1 hybrid/md 0.10, P2에서 케이스 확장(10→30) 시 vector 0.05로 수렴. 부분-전체 산술은 segment 원문 passage가 충분하면 vector로 해결 가능 |
| **S4_CO_MULTI** | 기업개요+정성 | vector | 0.05 | hybrid/md | 0.07 | P1→P2 hybrid/md 0.05→0.07 (+0.02). 전체 슬라이스 원본이 n=39로 작아 통계적 해석 제한 |
| **S5_FN_MULTI** | 각주+다출처 통합 | **hybrid/non** | **0.35** | vector | 0.17 | P1에서 hybrid/non 0.35 vs vector 0.30 — 여러 10-K Item에 걸친 엔티티 링크가 LLM의 교차 문서 추론을 보강. P2에서 vector 0.17로 역전 — keyword 검색 방식에서 도메인 티커 약어 매칭 오류 및 TextChunk 3회 cap으로 인한 문서 후반 내용 누락이 graph 컨텍스트 품질을 저하시킨 영향 |
| **S6_BASELINE** | 단일 passage (대조군) | vector | 0.20 | hybrid/non | 0.15 | 단일 passage 조회는 semantic similarity로 충분. P1 graph-only 전 arm judge=0.00 — 구조화 엔티티만으로 답변 생성 불가 |

**검색 방식별 유·불리 분석:**

| 검색 방식 | 유리한 조건 | 불리한 조건 |
|----------|-----------|-----------|
| **Vector** | 단일 passage 조회, 원문 표현에 답이 있는 수치 계산 (S1, S6) | 여러 섹션에 걸친 엔티티 추적이 필요한 경우 |
| **Graph-only** | P1: 구조화 속성만 저장 → judge 전 arm 평균 0.006으로 실질적 기여 없음. P2: TextChunk 도입 후 0.043으로 개선됐지만 단독으로 vector를 넘지 못함 | 노드에 서술 텍스트 없이 엔티티 속성만 있을 경우 LLM이 답변 생성 불가 |
| **Hybrid** | 여러 10-K Item에 걸친 다출처 통합 (S5), 정성 해석이 필요한 정보 결합 (S2 P2) | 단일 passage 태스크에서는 vector 대비 추가 이득 없음 (S6) |

**온톨로지 규모별 분석:**
- P1: hybrid arm 간 judge_score 범위 0.108~0.125 — 규모 효과 통계적으로 유의미하지 않음 (샘플 n=10/슬라이스)
- P2: S2 슬라이스 기준으로 hybrid/lg 0.133 vs hybrid/md 0.117 — large arm이 소폭 우세. 6슬라이스 전체 평균은 hybrid/lg 0.106 vs hybrid/md 0.100으로 차이 0.006. 나머지 슬라이스에서 arm 간 차이 0.01~0.02 수준

### 4-arm 온톨로지 규모 효과

![Graph arm performance: Phase 1 vs Phase 2](../experiments/results_compare/compare_graph_arms.png)

- **Phase 1**: 온톨로지 규모 간 차이 통계적으로 유의미하지 않음 (hybrid 0.108~0.125)
- **Phase 2**: TextChunk + keyword 검색 도입 후 graph-only가 3~5× 개선 — 하지만 온톨로지 규모 간 차이는 여전히 작음
- **예외**: S2에서 large arm(hybrid/lg 0.133)이 medium(hybrid/md 0.117)보다 높음 — S2 슬라이스 기준 수치이며 전체 평균(0.106 vs 0.100)에서는 차이 0.006

---

## 실험 구조

### 독립변수 1: 검색 방식 (9 conditions)

```
vector                    LanceDB top-3 시맨틱 검색 (그래프 없음)
graph / non-ontology      DozerDB 조회, 스키마 없는 LLM 자유 추출
graph / small             DozerDB 조회, small 온톨로지
graph / medium            DozerDB 조회, medium 온톨로지
graph / large             DozerDB 조회, large 온톨로지
hybrid / non-ontology     vector top-3 + graph/non 컨텍스트 결합
hybrid / small            vector top-3 + graph/small
hybrid / medium           vector top-3 + graph/medium
hybrid / large            vector top-3 + graph/large
```

### 독립변수 2: FIBO 온톨로지 규모 (4 conditions)

온톨로지 파일은 JSON-LD 형식의 프로퍼티 그래프 스키마로, LLM 추출기에 "이런 노드/관계만 만들어라"는 제약으로 전달된다.

| Condition | 노드 타입 | 관계 타입 |
|-----------|----------|----------|
| **non-ontology** | LLM 자유형 (스키마 없음) | LLM 자유형 |
| **small** | `Company`, `FinancialMetric` | `REPORTED` |
| **medium** | + `Person`, `Regulation` | + `EMPLOYS`, `FOLLOWS` |
| **large** | + `Risk`, `LegalIssue`, `Product`, `Event`, `AccountingPolicy` | + `FACES`, `INVOLVED_IN`, `PRODUCES`, `ATTENDED`, `APPLIES` |

모든 조건에서 **추출 프롬프트 템플릿은 동일** — 달라지는 것은 온톨로지 스키마 블록뿐이다 (Ontology Condition Parity).

### 슬라이스 설계 (6 strata)

910 케이스를 질문 유형별로 6개 슬라이스로 층화 추출. S1~S5는 그래프 우호 가설, S6는 vector 대조군.

| Slice | N | 정의 | 검색 가설 |
|-------|---|------|---------|
| S1_FIN_COMP | 277 | Financials + Compositional | Graph — 다년 재무 산술 |
| S2_FIN_NONQUANT_MULTI | 165 | Financials + 정성 + n_refs≥2 | Graph — IS+BS 교차 링크 |
| S3_CO_COMP | 163 | Company overview + Compositional | Graph — HAS_SEGMENT 부분-전체 |
| S4_CO_MULTI_NONQUANT | 39 | Company overview + 정성 + n_refs≥2 | Mixed |
| S5_FN_MULTI | 116 | Footnotes + n_refs≥2 | Graph — 10-K Item 통합 |
| S6_BASELINE_SINGLE | 150 | 단일 passage, n_refs=1 | Vector — 대조군 |

---

## Phase 1 vs Phase 2: 무엇을 바꿨나

두 페이즈의 핵심 차이는 **그래프에서 노드를 어떻게 조회하느냐**와 **노드에 무엇을 저장하느냐**다.

### Phase 1 — case_id 기반 직접 조회

```
그래프 저장:
  LLM이 passage에서 엔티티 추출 → 속성만 노드에 저장
  예) FinancialMetric {name: "Total Revenue FY2022", value: 1451700, year: "FY2022"}

그래프 검색:
  MATCH (n) WHERE n.case_id = $case_id RETURN n
  → 해당 케이스 ID의 노드 전체를 가져옴
```

**문제**: 노드에 원문 텍스트가 없어 LLM이 엔티티 속성만 보고 답변 생성 → "Insufficient context" 응답 다수.
case_id 기반 조회라 쿼리 키워드와 무관하게 노드를 가져오는 구조적 한계도 있었음.

### Phase 2 — keyword 기반 + TextChunk 노드 분리

```
그래프 저장:
  원문 passage를 :TextChunk 노드로 별도 저장 (source_text 보존)
  LLM 추출 엔티티는 TextChunk와 연결
  예) (TextChunk {case_id, text}) -[:HAS_ENTITY]-> (FinancialMetric {...})

그래프 검색:
  1. LLM이 query에서 키워드 추출 (+ 티커 약어 → 전체명 양방향 확장)
  2. MATCH (n) WHERE n.name CONTAINS $keyword RETURN n
  3. 관련 TextChunk까지 함께 반환 → 서술 맥락 확보
```

**결과**: Graph-only judge_score 3~5× 개선. TextChunk 덕분에 LLM이 맥락 있는 답변 생성 가능.

| 항목 | Phase 1 | Phase 2 |
|------|---------|---------|
| 그래프 source text | 노드 속성 (덮어쓰기) | `:TextChunk` 별도 노드 (보존) |
| 그래프 검색 방식 | `case_id` 직접 조회 | LLM 키워드 추출 + `name CONTAINS` |
| 티커 확장 | 없음 | CRWD ↔ CrowdStrike 양방향 |
| 케이스 수 | 10/슬라이스 (60 total) | 30/슬라이스 (180 total) |
| Opik 로깅 | 전체 540건 | 슬라이스별 judge_score 상위 5건만 |

---

## 상세 결과

### Phase 1 vs Phase 2 judge_score 비교 히트맵

![Judge score heatmap comparison](../experiments/results_compare/compare_judge_heatmaps.png)

왼쪽이 Phase 1 (10케이스/슬라이스, case_id 검색), 오른쪽이 Phase 2 (30케이스/슬라이스, keyword+TextChunk).
P2 셀은 `P2값 + Δ` 표시. 전반적으로 graph arm이 붉게 변하고(개선), hybrid의 S5 우위는 축소됨.

### Phase 1 전체 점수표 (judge_score, 6슬라이스 평균)

| MODE | ARM | judge_score | Correct / Partial / Incorrect |
|------|-----|:-----------:|:-----------------------------:|
| vector | — | 0.108 | 3/7/50 |
| graph | non-ontology | 0.008 | 0/1/59 |
| graph | small | 0.000 | 0/0/60 |
| graph | medium | 0.017 | 1/0/59 |
| graph | large | 0.000 | 0/0/60 |
| hybrid | non-ontology | 0.117 | 4/6/50 |
| hybrid | small | 0.108 | 3/7/50 |
| **hybrid** | **medium** | **0.125** | **5**/5/50 |
| hybrid | large | 0.108 | 4/5/51 |

### Phase 2 전체 점수표 (judge_score, 6슬라이스 평균)

| MODE | ARM | judge_score | Correct / Partial / Incorrect |
|------|-----|:-----------:|:-----------------------------:|
| **vector** | — | **0.114** | 10/21/149 |
| graph | non-ontology | 0.039 | 3/8/169 |
| graph | small | 0.042 | 4/7/169 |
| graph | medium | 0.053 | 4/11/165 |
| graph | large | 0.039 | 2/10/168 |
| hybrid | non-ontology | 0.089 | 6/20/154 |
| hybrid | small | 0.103 | 10/17/153 |
| hybrid | medium | 0.100 | 9/18/153 |
| **hybrid** | **large** | **0.106** | 8/22/150 |

### P1 → P2 델타 (judge_score)

| MODE | P1 | P2 | Δ |
|------|:--:|:--:|:---:|
| vector | 0.108 | 0.114 | +0.006 |
| graph/non | 0.008 | 0.039 | **+0.031** |
| graph/sm | 0.000 | 0.042 | **+0.042** |
| graph/md | 0.017 | 0.053 | **+0.036** |
| graph/lg | 0.000 | 0.039 | **+0.039** |
| hybrid/non | 0.117 | 0.089 | −0.028 |
| hybrid/sm | 0.108 | 0.103 | −0.005 |
| hybrid/md | 0.125 | 0.100 | −0.025 |
| hybrid/lg | 0.108 | 0.106 | ≈0 |

Graph-only는 TextChunk 도입으로 3~5× 개선됐지만, hybrid의 우위 폭은 줄었다.
이는 P2에서 graph standalone 품질이 올라가면서 hybrid의 추가 기여가 상대적으로 작아졌기 때문.

---

## 재현 방법

### 환경 설치

```bash
pip install openai lancedb opik neo4j numpy pandas matplotlib seaborn
```

### Phase 1

```bash
# 1. 그래프 구축 (4arm × 60케이스, ~60분)
python experiments/fibo_phase1/run_pipeline.py

# 2. 벡터 인덱스 구축 (LanceDB, ~2분)
python experiments/fibo_phase1/build_vector_index.py

# 3. 평가 실행 (9모드 × 60케이스 = 540 LLM 호출)
python experiments/fibo_phase1/run_eval.py

# 4. 결과 분석 + 시각화
python experiments/fibo_phase1/analyze_results.py --log <output.log>
```

### Phase 2

```bash
# 전체 파이프라인 한 번에
python experiments/fibo_phase2/run_all2.py

# 또는 단계별
python experiments/fibo_phase2/run_pipeline2.py       # TextChunk 포함 그래프 구축
python experiments/fibo_phase2/build_vector_index2.py
python experiments/fibo_phase2/run_eval2.py
python experiments/fibo_phase2/finalize_report.py     # P1 vs P2 비교 리포트
```

### 비교 차트 생성

```bash
python experiments/generate_charts.py
```

### 재현성 상수

| 상수 | 값 |
|------|-----|
| 추출 프롬프트 해시 | `e96951bc` |
| Judge 프롬프트 버전 | `finder_judge@v1` |
| 임베딩 모델 | `text-embedding-3-small` (dim=1536) |
| 생성/Judge 모델 | `gpt-4o-mini` (temperature=0, seed=42) |
| LanceDB 테이블 (P1) | `finder_vector_0530` |
| LanceDB 테이블 (P2) | `finder_vector_p2` |

> `.lancedb/` 디렉토리는 바이너리 크기로 인해 레포에서 제외됨. `build_vector_index.py` / `build_vector_index2.py`로 재구축 가능.

---

## 실험 윤리 원칙

아래 중 하나라도 위반 시 해당 실험 런의 결과는 무효:

1. `answer` 컬럼은 채점에만 사용 — 검색·생성 프롬프트에 절대 포함 금지
2. `references_joined`는 인덱싱 전용 — 쿼리 타임에 LLM에 직접 주입 금지
3. 모든 9개 조건은 슬라이스별 동일한 쿼리셋으로 평가 (대칭 평가)
4. 결과 관측 전 메트릭 정의·고정
5. 전체 케이스 평가 — 사후 필터링 없음
6. 검색 파라미터는 평가 전 고정 — 테스트셋 답변을 보고 튜닝 금지
7. 기대와 다른 결과도 그대로 보고 (null result is a result)

---

## 한계

| 한계 | 영향 | 해결 방향 |
|------|------|----------|
| P1 샘플 크기 (10/슬라이스) | 온톨로지 규모 효과 탐지 어려움 | P3: 전체 910케이스 확장 |
| 생성 모델 = Judge 모델 (`gpt-4o-mini`) | 자기 선호 편향 (레인 간 균일 → 상대 비교는 공정) | `--judge-model` 파라미터로 교체 가능 |
| P1 그래프: 서술 텍스트 없음 | Graph-only가 현실적 하한 수준 | TextChunk 노드 → P2에서 해결 |
| P1 case_id 기반 검색 | 실제 검색 시나리오와 괴리 | Keyword/entity 검색 → P2에서 해결 |
| 단일 실행 | 분산 추정 불가 | P3: 3회 반복 후 평균 |

---

## 환경 정보

| | |
|---|---|
| **Dataset** | FinDER — 910 cases, 6 slices (5,703개 10-K QA pairs에서 추출) |
| **LLM / Judge** | `gpt-4o-mini` |
| **Embedding** | `text-embedding-3-small` (dim=1536) |
| **Vector DB** | LanceDB |
| **Graph DB** | DozerDB (Neo4j-compatible) |
| **Observability** | Opik (`dotz0ver/soyeon-0530`) |
| **기간** | 2026-05-30 ~ 2026-05-31 |

**`.env` 파일 (필수):**

```env
OPENAI_API_KEY=sk-...
NEO4J_URI=bolt://your-dozerdb-host:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=...
OPIK_API_KEY=...           # 선택 — 없으면 Opik 로깅 스킵
OPIK_WORKSPACE=...
OPIK_PROJECT_NAME=...
```
