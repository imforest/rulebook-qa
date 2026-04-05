from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "rulebook-rag-qa"
    log_level: str = "INFO"

    qwen_embedding_model: str = "Qwen/Qwen3-Embedding-0.6B"
    bge_embedding_model: str = "BAAI/bge-m3"

    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None

    opensearch_host: str = "localhost"
    opensearch_port: int = 9200
    opensearch_user: str = "admin"
    opensearch_password: str = "admin"

    gpt_oss_base_url: str = "http://localhost:8001/v1"
    gpt_oss_api_key: str = "local-key"
    llama_base_url: str = "http://localhost:8002/v1"
    llama_api_key: str = "local-key"

    top_k: int = 6
    min_score: float = 0.35

    rulebook_dir: Path = Path("./data/rulebooks")
    evalset_path: Path = Path("./data/eval/evalset.jsonl")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
