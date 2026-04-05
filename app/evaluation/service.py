from __future__ import annotations

from datetime import datetime

from app.core.schemas import AskRequest, EvalRequest, EvalResult
from app.generation.service import ask_rulebook


def evaluate(req: EvalRequest) -> EvalResult:
    recall_hits = 0
    precision_sum = 0.0
    answered = 0
    grounded = 0
    detail: list[dict] = []

    for item in req.items:
        ask_req = AskRequest(
            question=item.question,
            embedding=req.embedding,
            store=req.store,
            llm=req.llm,
            top_k=req.top_k,
        )
        resp = ask_rulebook(ask_req)

        if resp.found:
            answered += 1

        relevant = 0
        if item.expected_rulebook:
            relevant = sum(1 for s in resp.sources if s.rulebook_title == item.expected_rulebook)
            if relevant > 0:
                recall_hits += 1

        if resp.sources:
            precision_sum += relevant / len(resp.sources)

        if resp.found and "[S" in resp.answer:
            grounded += 1

        keyword_hit = True
        if item.expected_keyword:
            keyword_hit = item.expected_keyword in resp.answer

        detail.append(
            {
                "question": item.question,
                "found": resp.found,
                "source_count": len(resp.sources),
                "relevant_count": relevant,
                "keyword_hit": keyword_hit,
                "answer": resp.answer,
            }
        )

    total = len(req.items) if req.items else 1
    answered_rate = answered / total
    grounded_rate = grounded / total
    recall_at_k = recall_hits / total
    precision_at_k = precision_sum / total

    return EvalResult(
        recall_at_k=recall_at_k,
        precision_at_k=precision_at_k,
        answered_rate=answered_rate,
        grounded_rate=grounded_rate,
        created_at=datetime.utcnow(),
        detail=detail,
    )
