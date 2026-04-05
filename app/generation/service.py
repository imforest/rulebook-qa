from __future__ import annotations

from app.core.schemas import AskRequest, AskResponse, SourceItem
from app.core.settings import get_settings
from app.generation.llm_client import generate_answer
from app.retrieval.service import search_chunks


def ask_rulebook(req: AskRequest) -> AskResponse:
    settings = get_settings()
    top_k = req.top_k or settings.top_k

    hits = search_chunks(req.question, req.embedding, req.store, top_k)
    filtered = [h for h in hits if h.score >= settings.min_score]

    if not filtered:
        return AskResponse(answer="관련 문서를 찾지 못했습니다.", found=False, sources=[])

    context_lines = []
    source_items = []
    for idx, hit in enumerate(filtered, start=1):
        context_lines.append(
            f"[S{idx}] 제목={hit.chunk.rulebook_title}; 섹션={hit.chunk.section}; 링크={hit.chunk.source_link}\n"
            f"본문: {hit.chunk.text}"
        )
        source_items.append(
            SourceItem(
                chunk_id=hit.chunk.chunk_id,
                rulebook_title=hit.chunk.rulebook_title,
                source_link=hit.chunk.source_link,
                score=hit.score,
            )
        )

    prompt = (
        "질문에 대해 아래 근거 문서만 사용해 한국어로 간결하게 답하라.\n"
        "답변 마지막에 근거 번호를 표기하라. 예: [S1], [S2]\n\n"
        f"질문: {req.question}\n\n"
        "근거 문서:\n"
        + "\n\n".join(context_lines)
    )

    answer = generate_answer(req.llm, prompt)
    return AskResponse(answer=answer, found=True, sources=source_items)
