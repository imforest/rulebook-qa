from __future__ import annotations

import json
from pathlib import Path

import requests

API_BASE = "http://localhost:8000"
EMBEDDINGS = ["qwen", "bge"]
STORES = ["qdrant", "opensearch"]
LLMS = ["gpt-oss", "llama"]


def load_evalset(path: Path) -> list[dict]:
    items = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def post(path: str, payload: dict, timeout: int = 300) -> dict:
    resp = requests.post(f"{API_BASE}{path}", json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def main() -> None:
    evalset_path = Path("data/eval/evalset.jsonl")
    items = load_evalset(evalset_path)

    results = []
    for emb in EMBEDDINGS:
        for store in STORES:
            print(f"[INGEST] embedding={emb}, store={store}")
            post("/ingest", {"embedding": emb, "store": store})

            for llm in LLMS:
                print(f"[EVAL] embedding={emb}, store={store}, llm={llm}")
                result = post(
                    "/evaluate",
                    {
                        "embedding": emb,
                        "store": store,
                        "llm": llm,
                        "items": items,
                    },
                    timeout=1200,
                )
                result["embedding"] = emb
                result["store"] = store
                result["llm"] = llm
                results.append(result)

    out_path = Path("data/eval/results.json")
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
