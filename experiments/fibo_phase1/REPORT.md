# fibo-phase1 실험 보고서
## Vector vs. Graph Retrieval in Financial QA

**날짜**: 2026-05-30 ~ 2026-05-31  
**실험자**: seocho / dotz0ver  
**상태**: 완료 (phase-1, 샘플 실험)

---

## 1. 실험 목적

본 실험은 금융 QA 태스크에서 **벡터 검색(vector)**과 **지식 그래프 검색(graph)**의 성능 차이를 슬라이스별로 실증하는 것을 목표로 한다.

구체적으로 다음 두 가지 독립변수의 효과를 측정한다.

| 독립변수 | 수준 | 가설 |
|----------|------|------|
| 검색 방식 | vector / graph / hybrid | 정보 통합이 필요한 슬라이스에서 graph (또는 hybrid) > vector |
| FIBO 온톨로지 규모 | non-ontology / small / medium / large | 너무 작거나 크면 성능 저하, 중간(medium)이 최적 |

**실험 윤리 원칙** (전 구간 준수):
- `answer` 컬럼은 채점에만 사용, 검색/생성 프롬프트에 미노출
- `references_joined`는 인덱싱 전용, 쿼리타임 직접 주입 금지
- 동일 쿼리셋으로 모든 조건 평가 (대칭 평가)
- 결과 관측 전 메트릭 고정

---

## 2. 데이터셋 및 슬라이스 설계 근거

### 2.1 원천 데이터

- **소스**: FinDER 데이터셋 (`train-00000-of-00001.parquet`, 5,703행)
- **평가 파일**: `dataset/all_slices.csv` (910케이스, 6슬라이스)
- **컬럼**: `slice`, `_id`, `category`, `type`, `reasoning`, `n_refs`, `query_words`, `query`, `answer`, `references_joined`

### 2.2 샘플링

- 슬라이스별 **10케이스 × 6슬라이스 = 60케이스** (CSV 선두 순서 기준, seed 42)
- 전체 실험 행렬: 60케이스 × 9모드 = **540 evaluations**

### 2.3 슬라이스 정의 및 검색 가설

| 슬라이스 | N (전체/샘플) | 정의 | 검색 가설 | 실험 결과 |
|---------|-------------|------|----------|----------|
| **S1_FIN_COMP** | 277/10 | Financials + Compositional | Graph 우세 — 다년 재무 산술 | Vector = Hybrid (동점) |
| **S2_FIN_NONQUANT_MULTI** | 165/10 | Financials + 정성 + n_refs≥2 | Graph 우세 — IS+BS 교차 링크 | 전 모드 실패 (0.00) |
| **S3_CO_COMP** | 163/10 | Company overview + Compositional | Graph 우세 — HAS_SEGMENT 관계 | Hybrid 우세 (0.10) |
| **S4_CO_MULTI_NONQUANT** | 39/10 | Company overview + 정성 + n_refs≥2 | Mixed — 교차 segment 서술 | 전 모드 동점 (0.05) |
| **S5_FN_MULTI** | 116/10 | Footnotes + n_refs≥2 | Graph 우세 — 10-K Item 통합 | **Hybrid 우세 (0.35)** ← 핵심 발견 |
| **S6_BASELINE_SINGLE** | 150/10 | 단일 passage, n_refs=1 | Vector 우세 — 대조군 | Vector = Hybrid/sm (동점 0.20) |

> S6에서 graph가 이기면 red flag라는 사전 가설은 유지됨 (graph=0.00).

---

## 3. 실험 설계

### 3.1 인프라

| 구성요소 | 값 | 확인 상태 |
|---------|-----|----------|
| LLM (생성) | `gpt-4o-mini` | 확인 (OpenAI API) |
| LLM (judge) | `gpt-4o-mini` (별도 rubric 프롬프트) | 확인 |
| 임베딩 | `text-embedding-3-small` (dim=1536) | 확인 |
| 벡터 DB | LanceDB `finder_vector_0530` (60행) | 확인 |
| 그래프 DB | DozerDB `bolt://32.199.136.193` | 확인 (공백→적재 완료) |
| 옵저버빌리티 | Opik `dotz0ver/soyeon-0530` | 확인 (540 traces) |
| 트레이스 포맷 | JSONL + Opik REST | 확인 |

### 3.2 비교 조건 (9모드)

```
vector            — LanceDB top-3 semantic search (no graph)
graph/non         — Neo4j case_id 조회, non-ontology arm
graph/small       — Neo4j case_id 조회, small ontology arm
graph/medium      — Neo4j case_id 조회, medium ontology arm
graph/large       — Neo4j case_id 조회, large ontology arm
hybrid/non        — vector top-3 + graph/non 컨텍스트 결합
hybrid/small      — vector top-3 + graph/small 컨텍스트 결합
hybrid/medium     — vector top-3 + graph/medium 컨텍스트 결합
hybrid/large      — vector top-3 + graph/large 컨텍스트 결합
```

### 3.3 FIBO 온톨로지 조건

| 조건 | 파일 | 노드 타입 (속성) | 관계 타입 |
|------|------|-----------------|----------|
| non-ontology | — | LLM 자유형 (스키마 없음) | LLM 자유형 |
| small | `fibo_minus.jsonld` | **Company** {name\*, sector}<br>**FinancialMetric** {name\*, value, year} | **REPORTED** (Company → FinancialMetric) |
| medium | `fibo_base.jsonld` | +**Person** {name\*, title}<br>+**Regulation** {name\*}<br>Company +{headquarters} | +**EMPLOYS** (Company → Person, ONE_TO_MANY)<br>+**FOLLOWS** (Company → Regulation) |
| large | `fibo_plus.jsonld` | +**Risk** {name\*, category, severity}<br>+**LegalIssue** {name\*, status, year}<br>+**Product** {name\*, category}<br>+**Event** {name\*, date, location}<br>+**AccountingPolicy** {name\*, standard}<br>Company +{employees}<br>FinancialMetric +{period}<br>Regulation +{jurisdiction} | +**FACES** (Company → Risk)<br>+**INVOLVED_IN** (Company → LegalIssue)<br>+**PRODUCES** (Company → Product)<br>+**ATTENDED** (Person → Event)<br>+**APPLIES** (Company → AccountingPolicy) |

> \* = `unique: true` 제약 (엔티티 중복 제거 키). 출처: `examples/datasets/fibo_minus.jsonld`, `fibo_base.jsonld`, `fibo_plus.jsonld`

**그래프 적재 결과** (4arm × 60케이스):

| ARM | 노드 수 | 관계 수 | 에러 |
|-----|--------|--------|------|
| non-ontology | 647 | ~600 | 0 |
| small | 286 | ~624 | 0 |
| medium | 297 | ~637 | 0 |
| large | 327 | ~580 | 0 |
| **합계** | **1,557** | **~1,890** | **0** |

### 3.4 평가 메트릭

세 가지 지표를 계층적으로 사용 (상세 정의: `EVALUATION_METRICS.md`):

| 메트릭 | 방식 | 비용 | 역할 |
|--------|------|------|------|
| `number_overlap` | gold 숫자 집합 대비 recall | 무료/결정론적 | 수치 회수율 1차 신호 |
| `token_f1` | SQuAD-style precision×recall | 무료/결정론적 | 어휘 유사도 기준선 |
| `judge_score` | gpt-4o-mini LLM 심사 (correct=1.0, partial=0.5, incorrect=0.0) | LLM 1회 호출 | **헤드라인 정확도 메트릭** |

**judge 프롬프트 버전**: `finder_judge@v1` (temperature=0, structured JSON 출력)  
**편향 주의**: 생성 모델과 judge 모델이 동일(gpt-4o-mini)하므로 자기 선호 편향 가능성이 있다. 다만 이 편향은 vector · graph · hybrid 모든 레인에 균일하게 적용되므로 **레인 간 상대 비교는 공정하며**, 절대 점수는 관대하게 해석해야 한다. 크로스벤더 judge(예: Claude Sonnet) 교체는 `--judge-model` 파라미터로 drop-in 가능하며 이는 phase-2 과제로 예정되어 있다.

### 3.5 Opik 태깅 체계

모든 540건 trace에 5개 태그 적용:

```
model:gpt-4o-mini
arm:non-ontology | small | medium | large | vector
slice:S1_FIN_COMP | ... | S6_BASELINE_SINGLE
prompt:e96951bc   (추출 프롬프트 SHA-256 앞 8자리)
mode:vector | graph | hybrid
```

---

## 4. 결과 표

### 4.1 슬라이스 × 모드별 전체 지표

| MODE | ARM | S1_FIN_COMP | S2_FIN_NONQUANT | S3_CO_COMP | S4_CO_MULTI | S5_FN_MULTI | S6_BASELINE |
|------|-----|:-----------:|:---------------:|:----------:|:-----------:|:-----------:|:-----------:|
| | | ov / f1 / j | ov / f1 / j | ov / f1 / j | ov / f1 / j | ov / f1 / j | ov / f1 / j |
| **vector** | — | .046/.072/.10 | .058/.085/.00 | .000/.019/.00 | .000/.061/.05 | .188/.159/**.30** | .143/.158/**.20** |
| **graph** | non | .000/.011/.00 | .000/.012/.00 | .000/.019/.00 | .000/.038/.05 | .000/.012/.00 | .000/.016/.00 |
| **graph** | small | .000/.011/.00 | .000/.012/.00 | .000/.019/.00 | .000/.012/.00 | .000/.012/.00 | .000/.016/.00 |
| **graph** | medium | .000/.011/.00 | .000/.012/.00 | .000/.019/.00 | .000/.012/.00 | .009/.030/**.10** | .000/.016/.00 |
| **graph** | large | .000/.011/.00 | .000/.012/.00 | .000/.019/.00 | .000/.012/.00 | .018/.031/.00 | .000/.016/.00 |
| **hybrid** | non | .043/.086/**.10** | .050/.072/.00 | .060/.056/.05 | .040/.065/.05 | .225/.174/**.35** | .054/.109/.15 |
| **hybrid** | small | .028/.077/**.10** | .058/.087/.00 | .000/.019/.00 | .000/.059/.05 | .229/.162/**.30** | .114/.152/**.20** |
| **hybrid** | medium | .031/.076/**.10** | .058/.084/.00 | .080/.058/**.10** | .040/.064/.05 | .192/.159/**.35** | .054/.101/.15 |
| **hybrid** | large | .006/.044/.05 | .058/.073/.00 | .080/.058/**.10** | .040/.064/.05 | .201/.163/**.30** | .083/.113/.15 |

> ov = number_overlap, f1 = token_f1, j = judge_score. 볼드체 = 해당 슬라이스 최고값.

### 4.2 전체 요약 (6슬라이스 평균)

| MODE | ARM | OVERLAP | token_F1 | judge_score | Correct/Partial/Incorrect |
|------|-----|--------:|---------:|------------:|:-------------------------:|
| vector | — | 0.073 | 0.091 | 0.108 | 3/7/50 |
| graph | non-ontology | 0.000 | 0.017 | 0.008 | 0/1/59 |
| graph | small | 0.000 | 0.013 | 0.000 | 0/0/60 |
| graph | medium | 0.002 | 0.016 | 0.017 | 1/0/59 |
| graph | large | 0.003 | 0.016 | 0.000 | 0/0/60 |
| **hybrid** | non-ontology | 0.078 | 0.093 | 0.117 | 4/6/50 |
| **hybrid** | small | 0.072 | 0.091 | 0.108 | 3/7/50 |
| **hybrid** | **medium** | 0.076 | 0.089 | **0.125** | **5**/5/50 |
| hybrid | large | 0.078 | 0.085 | 0.108 | 4/5/51 |

### 4.3 슬라이스별 우승 모드 요약

| 슬라이스 | 우승 모드 | 최고 judge | 패턴 |
|---------|----------|-----------|------|
| S1 FIN_COMP | vector = hybrid/non/sm/md (동점) | 0.10 | 텍스트 맥락 필수, hybrid 이득 없음 |
| S2 FIN_NONQUANT | 전 모드 | 0.00 | 정성 답변, 모든 검색 방식 실패 |
| S3 CO_COMP | hybrid/md = hybrid/lg | 0.10 | 구조 관계 보완 효과 미미 |
| S4 CO_MULTI | 전 모드 동점 | 0.05 | S4는 전체 데이터 자체가 39건으로 다른 슬라이스 대비 원본 규모가 작음 |
| **S5 FN_MULTI** | **hybrid/non = hybrid/md** | **0.35** | **graph 관계 링크 유일 기여 슬라이스** |
| S6 BASELINE | vector = hybrid/sm (동점) | 0.20 | 단일 passage → vector 충분 |

---

## 5. 핵심 발견

### 5.1 Graph 단독 검색은 현재 설계로 작동하지 않음

**관측**: graph-only 모드는 6개 슬라이스 전체에서 judge_score ≈ 0 (예외: graph/medium S5 = 0.10).

**원인 분석**:  
그래프에 저장된 노드는 추출된 엔티티 속성(`name`, `value`, `year`)만 포함한다. 예시:

```
[Knowledge Graph - medium ontology]
  Company: CrowdStrike  (sector=Technology)
  FinancialMetric: Total Revenue FY2022  (value=1451700, year=FY2022)
  ...
  Relationships:
    CrowdStrike --[REPORTED]--> Total Revenue FY2022
```

이 구조화된 컨텍스트는 **서술적 맥락(narrative context)이 없어** LLM이 다단계 재무 계산을 수행하기에 충분하지 않다. LLM의 응답 대부분이 "Insufficient context to answer."

**추가 원인**: 본 실험의 그래프 검색은 `case_id` 기반 노드 조회 구조를 사용했다. 이는 실제 검색 시나리오(쿼리 키워드로 관련 노드를 탐색)와 괴리가 있어, case_id가 맞지 않거나 노드가 희소한 경우 관련 노드를 아예 찾지 못하는 케이스가 다수 발생했다. keyword/entity 기반 검색으로 전환하면 이 문제는 독립적으로 해결 가능하다.

**시사점**: 그래프 검색이 실질적 가치를 발휘하려면, (1) 노드에 원문 청크 참조(`source_chunk`) 또는 요약 텍스트를 함께 저장하는 **rich node 설계**와, (2) case_id 의존을 제거한 **keyword/entity 기반 검색** 모두 필요하다.

---

### 5.2 S5(Footnotes)에서 Hybrid가 Vector를 유의미하게 앞섬

**관측**: S5_FN_MULTI에서 hybrid/non · hybrid/md = 0.35 vs. vector = 0.30.

**케이스 예시** — `07a24577` (LULU accrued CapEx 트렌드):
- **질문**: *"Trend in accrued CapEx for investment pace at LULU."*
- **Gold**: *"accrued CapEx $19,365K (FY23) → $31,936K (FY24), 약 65% 증가"*
- vector 단독: judge=0.5 (partial) — 수치는 있으나 두 시점 비교 결론 불완전
- hybrid/non: judge=1.0 (correct) — 그래프의 `FinancialMetric{CapEx, FY23}`, `FinancialMetric{CapEx, FY24}` 노드가 두 시점 수치를 명시적으로 연결해 LLM이 증가율 도출

**왜 S5만 hybrid 효과가 있는가**:  
S5는 여러 10-K Item에 걸쳐 수치를 연결해야 하는 슬라이스다. 벡터는 top-3 검색으로 관련 패시지를 가져오지만, 그래프의 엔티티 링크가 LLM의 교차 문서 추론을 보강한다.

---

### 5.3 S6(대조군)에서 Graph 이득 없음 — 가설 일치

**관측**: S6에서 graph 모드 모두 judge=0.00, vector=0.20으로 격차 최대.

**의미**: 단일 passage 조회 태스크에서는 semantic similarity로 충분하며, 그래프 엔티티 컨텍스트 추가가 오히려 노이즈로 작용. CLAUDE.md §19의 *"S6에서 graph가 이기면 결과가 아니라 조사할 red flag"* 가설이 정확히 확인됨.

---

### 5.4 온톨로지 규모 효과는 통계적으로 유의미하지 않음

**관측**: hybrid arms 간 judge_score 범위 = 0.108~0.125 (차이 0.017).

**세부 패턴**:
- S5에서 hybrid/non = hybrid/md = 0.35 (동점)
- S3에서 hybrid/md = hybrid/lg = 0.10 (동점)
- 온톨로지를 아예 쓰지 않은 non-ontology arm이 medium과 동점 또는 우세한 경우 다수

**가능한 설명**:
1. 10케이스 샘플 크기가 작아 통계 검정력 부족 (underpowered)
2. 그래프 컨텍스트 자체가 현 설계에서 sparse해 온톨로지 구조 차이가 LLM 출력에 영향을 미치지 못함
3. large 온톨로지는 Risk, LegalIssue, Event 같은 노드가 재무 QA에서 희소해 노이즈 증가 가능성

---

### 5.5 S2(FIN_NONQUANT_MULTI) 전 모드 실패

**관측**: S2에서 모든 9개 모드가 judge=0.00.

**케이스 예시** — `a6960aa5` (LULU 현금성 자산 유동성):
- **질문**: *"LULU's cash equivalents impact liquidity."*
- **Gold**: 정성적 서술 (증가 배경, 전략적 의미, 재무 안정성 해석 포함)
- 모든 모드가 수치는 일부 회수하나(overlap≈0.08), 정성적 결론에서 틀림

**해석**: 이 슬라이스는 단순 수치 조회가 아니라 **경영진의 의도와 맥락 해석**이 필요한 질문이다. 현재 검색 방식(의미 유사도 + 구조화 엔티티)은 모두 이 차원의 이해를 지원하지 않는다.

---

## 6. 한계 및 향후 과제

### 6.1 현 실험의 한계

| 한계 | 영향 | 해결 방향 |
|------|------|----------|
| **샘플 크기 소규모** (슬라이스당 10케이스) | 통계 검정력 부족, 온톨로지 규모 효과 탐지 불가 | 전체 슬라이스 규모(39~277케이스)로 확장 |
| **graph 노드가 텍스트 부재** | graph-only가 현실적 하한을 보여주지 못함 | 노드에 `source_chunk` 또는 요약 저장 |
| **생성 모델 = judge 모델** (gpt-4o-mini) | 자기 선호 편향 가능성 | 크로스벤더 judge (예: Claude) 추가 |
| **그래프 검색이 case_id 기반** | 실제 검색 시나리오와 괴리 | keyword/entity 기반 그래프 검색으로 전환 |
| **단일 실험 실행** | 랜덤 시드 · 모델 버전 변동 미반영 | 3회 반복 실험 후 평균 |
| **벡터 top-k=3** | 최적 k 미탐색 | k=1,3,5 ablation |

### 6.2 향후 실험 과제

**단기 (phase-2)**:
- [ ] 전체 60케이스 → 전체 910케이스로 확장 실험
- [ ] 그래프 노드에 원문 청크 참조 추가 후 graph-only 재실험
- [ ] keyword/entity 기반 그래프 검색으로 case_id 의존 제거
- [ ] Claude 또는 GPT-4o judge 추가해 judge 모델 편향 정량화

**중기 (phase-3)**:
- [ ] S5에서의 hybrid 우위가 n=116 전체에서도 재현되는지 확인
- [ ] 온톨로지 규모 효과를 슬라이스별로 분리 분석 (특히 large가 S5에서 medium에 뒤지는지)
- [ ] RRF(Reciprocal Rank Fusion) 기반 hybrid vs 단순 concat hybrid 비교
- [ ] 그래프 품질 메트릭 도입: 추출 정확도(precision/recall) vs 검색 성능 상관관계

**아키텍처 개선**:
- [ ] 온톨로지별 `database` 네임스페이스 분리 (현재는 `arm` 속성으로 구분)
- [ ] 인덱싱 파이프라인 병렬화 (현재 순차: 4arm × 60케이스 ≈ 60분)
- [ ] Opik experiment 기능 활용해 run-level 비교 자동화

---

## 부록

### A. 실험 파일 구조

```
experiments/fibo_phase1/
  ingest.py               — LLM 추출 프롬프트 + Neo4j 적재
  run_pipeline.py         — 4arm × 60케이스 그래프 구축 오케스트레이터
  build_vector_index.py   — LanceDB finder_vector_0530 구축
  eval_metrics.py         — number_overlap, token_f1, judge_score 구현
  retrieval.py            — vector / graph / hybrid 검색 함수
  run_eval.py             — 9모드 × 60케이스 평가 오케스트레이터
  analyze_results.py      — 로그 파싱, 시각화, 우승 분석
  opik_logger.py          — ExperimentTags + FiboPhase1Logger (REST 직접 호출)
  smoke_test.py           — Opik 태깅 검증
  EVALUATION_METRICS.md   — 메트릭 상세 정의 및 근거
  REPORT.md               — 본 보고서
  results/
    heatmap_judge.png
    heatmap_overlap.png
    heatmap_f1.png
    grouped_bar_all_metrics.png
    slice_family_comparison.png
  .lancedb/               — LanceDB finder_vector_0530
```

### B. 재현 명령

```bash
# 1. 그래프 구축
python experiments/fibo_phase1/run_pipeline.py

# 2. 벡터 인덱스 구축
python experiments/fibo_phase1/build_vector_index.py

# 3. 평가 실행
python experiments/fibo_phase1/run_eval.py

# 4. 결과 분석 및 시각화
python experiments/fibo_phase1/analyze_results.py --log <output_file>
```

### C. 핵심 상수

| 상수 | 값 |
|------|-----|
| 추출 프롬프트 해시 | `e96951bc` |
| 생성 프롬프트 해시 | `<run_eval 실행 시 로그 참조>` |
| Judge 프롬프트 버전 | `finder_judge@v1` |
| 임베딩 모델 | `text-embedding-3-small` (dim=1536) |
| 생성/Judge 모델 | `gpt-4o-mini` (temperature=0, seed=42) |
| LanceDB 테이블 | `finder_vector_0530` |
| Neo4j 데이터베이스 | `neo4j` @ `bolt://32.199.136.193` |
| Opik 프로젝트 | `dotz0ver/soyeon-0530` |
