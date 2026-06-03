# Phase 3 Graph Schema Reference

Phase 2 그래프를 그대로 사용. 재적재 불필요.

## 확인된 노드 구조 (2026-05-31 기준)

### :Company
```
{name, arm, slice_id, case_id}
```
- `name`: 전체 사명 (예: "CrowdStrike Holdings, Inc.", "Apple Inc.")
- 티커 심볼 없음 — Cypher에서 CONTAINS 검색 필요

### :FinancialMetric
```
{name, value, year, arm, slice_id, case_id}
{name, value, year, period, arm, slice_id, case_id}  ← large arm 일부
```
- `value`: 문자열로 저장 → Cypher에서 `toFloat(m.value)` 캐스팅 필요
- `year`: 문자열 (예: "2022", "2023", "FY2022")
- `period`: large arm 일부만 존재, non-ontology는 null

### :TextChunk
```
{case_id, arm, slice_id, text}
```
- `text`: 원문 passage (최대 5,000자)
- arm별 180개 (30케이스 × 6슬라이스)

### :Person, :Regulation, :Risk, :LegalIssue, :Product, :Event, :AccountingPolicy
- arm에 따라 존재 여부 다름 (small: 없음, medium: Person/Regulation, large: 전체)

## 관계 구조

| 관계 | 방향 | 건수 |
|------|------|------|
| `HAS_SOURCE` | (Entity) → (TextChunk) | 6,439 |
| `REPORTED` | (Company) → (FinancialMetric) | 5,147 |
| `PRODUCES` | (Company) → (Product) | 361 |
| `HAS_SEGMENT` | (Company) → (Segment) | 338 |
| `FACES` | (Company) → (Risk) | 303 |
| `EMPLOYS` | (Company) → (Person) | 199 |
| `FOLLOWS` | (Company) → (Regulation) | 91 |

## text2cypher 쿼리 작성 가이드

### 패턴 1: 특정 회사의 특정 지표 조회
```cypher
MATCH (c:Company)-[:REPORTED]->(m:FinancialMetric)
WHERE c.name CONTAINS $company_keyword
  AND m.name CONTAINS $metric_keyword
  AND m.year IN [$year1, $year2]
  AND m.arm = $arm
RETURN c.name, m.name, toFloat(m.value) AS value, m.year
ORDER BY m.year
```

### 패턴 2: 원문 TextChunk 포함 조회 (hybrid용)
```cypher
MATCH (m:FinancialMetric)-[:HAS_SOURCE]->(tc:TextChunk)
WHERE m.name CONTAINS $metric_keyword
  AND m.arm = $arm
  AND tc.case_id = $case_id
RETURN m.name, m.value, m.year, tc.text
```

### 패턴 3: 관계 탐색 (각주 다출처)
```cypher
MATCH (c:Company)-[:REPORTED]->(m:FinancialMetric)-[:HAS_SOURCE]->(tc:TextChunk)
WHERE c.name CONTAINS $company_keyword
  AND tc.case_id = $case_id
  AND m.arm = $arm
RETURN m.name, m.value, m.year, tc.text
ORDER BY m.year
```

## 주의사항
- `arm` 파라미터는 항상 필터에 포함해야 arm 간 데이터 혼합 방지
- `value` 비교 시 반드시 `toFloat()` 사용
- 티커 심볼(예: AAPL)은 그래프에 없으므로 LLM이 Cypher 생성 시 회사명 전체 또는 일부로 변환해야 함
- `year` 값이 "FY2022" 형태일 수 있으므로 CONTAINS 또는 ENDS WITH 사용 권장
