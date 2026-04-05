from __future__ import annotations

import httpx

from app.core.schemas import LlmName
from app.core.settings import get_settings


def _endpoint_for(llm: LlmName) -> tuple[str, str, str]:
    settings = get_settings()
    if llm == "gpt-oss":
        return settings.gpt_oss_base_url, settings.gpt_oss_api_key, "gpt-oss-120b"
    return settings.llama_base_url, settings.llama_api_key, "llama-8b"


def generate_answer(llm: LlmName, user_prompt: str) -> str:
    base_url, api_key, model = _endpoint_for(llm)
    url = f"{base_url}/chat/completions"

    payload = {
        "model": model,
        "temperature": 0.1,
        "messages": [
            {
                "role": "system",
                "content": (
                    "당신은 규정집 QA 어시스턴트다. 반드시 제공된 문서 조각만 근거로 답하라. "
                    "근거가 부족하면 '관련 문서를 찾지 못했습니다.'라고 답하고 추측하지 마라."
                ),
            },
            {"role": "user", "content": user_prompt},
        ],
    }

    headers = {"Authorization": f"Bearer {api_key}"}
    with httpx.Client(timeout=120.0) as client:
        resp = client.post(url, json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()

    return data["choices"][0]["message"]["content"].strip()
