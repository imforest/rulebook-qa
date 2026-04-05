from __future__ import annotations

from fastapi import FastAPI

from app.core.schemas import AskRequest, AskResponse, EvalRequest, EvalResult, IngestRequest, IngestResponse
from app.core.settings import get_settings
from app.evaluation.service import evaluate
from app.generation.service import ask_rulebook
from app.retrieval.service import ingest_rulebooks

settings = get_settings()
app = FastAPI(title=settings.app_name)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "app": settings.app_name}


@app.post("/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest) -> IngestResponse:
    return ingest_rulebooks(req)


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    return ask_rulebook(req)


@app.post("/evaluate", response_model=EvalResult)
def run_evaluation(req: EvalRequest) -> EvalResult:
    return evaluate(req)
