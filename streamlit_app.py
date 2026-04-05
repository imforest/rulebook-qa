from __future__ import annotations

import json

import requests
import streamlit as st

API_BASE = "http://localhost:8000"

st.set_page_config(page_title="Rulebook RAG QA", layout="wide")
st.title("RAG 규정집 QA 비교 실험")

col1, col2, col3 = st.columns(3)
with col1:
    embedding = st.selectbox("임베딩", ["qwen", "bge"])
with col2:
    store = st.selectbox("벡터 DB", ["qdrant", "opensearch"])
with col3:
    llm = st.selectbox("LLM", ["gpt-oss", "llama"])

st.subheader("1) 인덱싱")
chunk_size = st.number_input("chunk_size", min_value=200, max_value=2000, value=900, step=50)
chunk_overlap = st.number_input("chunk_overlap", min_value=0, max_value=400, value=150, step=10)

if st.button("문서 인덱싱 실행"):
    payload = {
        "embedding": embedding,
        "store": store,
        "chunk_size": int(chunk_size),
        "chunk_overlap": int(chunk_overlap),
    }
    resp = requests.post(f"{API_BASE}/ingest", json=payload, timeout=300)
    if resp.ok:
        st.success(resp.json())
    else:
        st.error(resp.text)

st.subheader("2) 질문")
question = st.text_input("질문", "휴가 신청은 언제까지 해야 하나요?")
if st.button("질문 실행"):
    payload = {
        "question": question,
        "embedding": embedding,
        "store": store,
        "llm": llm,
    }
    resp = requests.post(f"{API_BASE}/ask", json=payload, timeout=300)
    if resp.ok:
        data = resp.json()
        st.markdown("### 답변")
        st.write(data["answer"])
        st.markdown("### 근거")
        st.json(data["sources"])
    else:
        st.error(resp.text)

st.subheader("3) 평가")
raw_eval = st.text_area(
    "평가셋(JSON 배열)",
    value='[{"question": "연차 사용 기준", "expected_rulebook": "규정집1", "expected_keyword": "연차"}]',
    height=120,
)
if st.button("평가 실행"):
    try:
        items = json.loads(raw_eval)
    except json.JSONDecodeError as exc:
        st.error(f"JSON 파싱 오류: {exc}")
    else:
        payload = {
            "embedding": embedding,
            "store": store,
            "llm": llm,
            "items": items,
        }
        resp = requests.post(f"{API_BASE}/evaluate", json=payload, timeout=600)
        if resp.ok:
            st.json(resp.json())
        else:
            st.error(resp.text)
