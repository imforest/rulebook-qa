# Rulebook RAG QA (8h Benchmark Kit)

규정집 QA를 빠르게 구축하고, 아래 조합을 비교하기 위한 실험 프로젝트입니다.

- 임베딩: Qwen 0.6B, BGE-M3
- 벡터 DB: Qdrant, OpenSearch(Nori)
- LLM: gpt-oss-120b, Llama 8b

## 요구사항 분석 및 의견

1. 정확한 답변 + 근거 링크
- 현재 구현은 검색 결과를 문맥으로 전달하고 응답에 출처를 포함하도록 강제합니다.
- 개선 의견: source_link를 실제 문서 URL 또는 사내 위키 deep-link로 바꾸면 운영 가치가 높아집니다.

2. 관련 문서가 없으면 모른다고 답변
- min_score 임계치 미만이면 즉시 "관련 문서를 찾지 못했습니다."를 반환합니다.
- 개선 의견: 임계치는 모델/DB 조합마다 최적값이 달라서, 조합별 calibration을 권장합니다.

3. 작업 분류 반영
- 문서 준비: data/rulebooks/*.md 배치
- 텍스트 추출/검수: Docling Markdown 입력을 가정, 품질은 사람이 확인
- 청킹/인덱싱: app/ingestion, app/retrieval
- 질문/응답: /ask API
- 품질 검사/피드백: /evaluate API + scripts/run_eval_matrix.py

4. 8시간 내 현실적 범위
- 3개 규정집 x 8개 조합(2x2x2) 비교는 충분히 가능
- 권장 시간 배분
  - 1h: 문서 정리 및 evalset 작성
  - 2h: 인덱싱 안정화(청킹/토크나이징/스코어 임계치)
  - 3h: 8개 조합 일괄 평가
  - 1h: 오류 케이스 수동 리뷰
  - 1h: 최종 보고서 작성

## 구조

- app/main.py: FastAPI 진입점
- app/ingestion: 로딩/청킹
- app/retrieval: 임베딩/벡터DB 인덱싱 및 검색
- app/generation: LLM 호출 및 답변 생성
- app/evaluation: Recall/Precision 평가
- streamlit_app.py: 비교 UI
- scripts/run_eval_matrix.py: 8개 조합 일괄 평가

## 실행

1. 의존성 설치

```bash
pip install -r requirements.txt
```

2. 환경 변수 설정

```bash
copy .env.example .env
```

3. 규정집 Markdown 준비
- data/rulebooks/ 아래에 3개 Markdown 파일 배치

4. API 실행

```bash
uvicorn app.main:app --reload --port 8000
```

5. UI 실행(선택)

```bash
streamlit run streamlit_app.py
```

6. 전체 조합 평가
- evalset 파일 준비: data/eval/evalset.jsonl

```bash
python scripts/run_eval_matrix.py
```

결과: data/eval/results.json

## 품질 지표 정의

- Recall@K: 기대 규정집이 top-k 소스에 1회 이상 포함된 비율
- Precision@K: top-k 소스 중 기대 규정집 비율의 평균
- Answered Rate: "자료 없음"이 아닌 응답 비율
- Grounded Rate: 답변 내 출처 표기([Sx]) 포함 비율

## 다음 개선 포인트

- 하이브리드 검색(BM25 + 벡터) 가중치 실험
- reranker(BGE-reranker 등) 추가
- 섹션/페이지 메타데이터 정밀화
- 질문 유형별(정의/절차/예외) 세분 평가
