"""Embeddings: local (fastembed/ONNX, no quota) or Google (Gemini API, free tier).

Model ids stored on every chunk:  "local:<fastembed model>"  |  "google:<model name>".
Google vectors are requested at `embed_dim` (384) so all models share one Atlas vector index;
a query is embedded once per model present in the workspace and results are fused.
"""
import asyncio
import os
import time
from functools import lru_cache

import httpx

from app.core.config import get_settings
from app.core.security import decrypt_secret

GOOGLE = "https://generativelanguage.googleapis.com/v1beta"


class EmbedError(Exception):
    pass


GOOGLE_DEFAULT = "google:gemini-embedding-001"


def local_id() -> str:
    return f"local:{get_settings().embed_model}"


# Curated local models (fastembed/ONNX). dim is read from fastembed at runtime.
LOCAL_CHOICES = [
    ("BAAI/bge-small-en-v1.5", "English · fast · 70 MB (default)"),
    ("sentence-transformers/all-MiniLM-L6-v2", "English · small · 90 MB"),
    ("BAAI/bge-base-en-v1.5", "English · better quality · 210 MB"),
    ("nomic-ai/nomic-embed-text-v1.5", "English · long text · 520 MB"),
    ("BAAI/bge-large-en-v1.5", "English · best quality · 1.2 GB"),
    ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "50+ languages · 220 MB"),
    ("intfloat/multilingual-e5-large", "100+ languages · best multilingual · 2.2 GB"),
]


def local_models() -> list[dict]:
    from fastembed import TextEmbedding
    dims = {m["model"]: m["dim"] for m in TextEmbedding.list_supported_models()}
    return [{"id": f"local:{n}", "label": f"Local · {n.split('/')[-1]} · {d}", "dim": dims[n]}
            for n, d in LOCAL_CHOICES if n in dims]


@lru_cache(maxsize=4)
def _local_model(name: str):
    from fastembed import TextEmbedding
    return TextEmbedding(model_name=name)


def _local_sync(texts: list[str], name: str) -> list[list[float]]:
    return [v.tolist() for v in _local_model(name).embed(texts)]


async def google_key(ws: str | None) -> str | None:
    """Key from the workspace's Gemini provider (Settings -> Providers), else GOOGLE_API_KEY env."""
    if ws:
        from app.database.mongo import col
        p = await col("ai_providers").find_one({"workspace_id": ws, "kind": "gemini", "enabled": True,
                                                 "api_key_enc": {"$ne": None}})
        if p:
            return decrypt_secret(p["api_key_enc"])
    return os.environ.get("GOOGLE_API_KEY") or None


async def default_model(ws: str | None) -> str:
    """Gemini Embedding 001 when a Google key is available, else the local model."""
    return GOOGLE_DEFAULT if await google_key(ws) else local_id()


async def google_models(ws: str | None) -> list[dict]:
    """Live list of Google models that can embed. [] if no key."""
    key = await google_key(ws)
    if not key:
        return []
    try:
        async with httpx.AsyncClient(timeout=15) as c:
            r = await c.get(f"{GOOGLE}/models", params={"pageSize": 200}, headers={"x-goog-api-key": key})
        r.raise_for_status()
    except httpx.HTTPError as e:
        raise EmbedError(f"Google models list failed ({type(e).__name__}). Check the API key.") from e
    return [{"id": "google:" + m["name"].removeprefix("models/"), "label": m.get("displayName", m["name"])}
            for m in r.json().get("models", [])
            if {"embedContent", "batchEmbedContents"} & set(m.get("supportedGenerationMethods", []))]


async def _google(texts: list[str], model: str, ws: str | None, task: str) -> list[list[float]]:
    key = await google_key(ws)
    if not key:
        raise EmbedError("No Google API key. Add a Gemini provider in Settings (or set GOOGLE_API_KEY).")
    dim = get_settings().embed_dim
    out: list[list[float]] = []
    async with httpx.AsyncClient(timeout=60) as c:
        for i in range(0, len(texts), 100):
            reqs = [{"model": f"models/{model}", "content": {"parts": [{"text": t}]},
                     "taskType": "RETRIEVAL_QUERY" if task == "query" else "RETRIEVAL_DOCUMENT",
                     "outputDimensionality": dim} for t in texts[i:i + 100]]
            try:
                r = await c.post(f"{GOOGLE}/models/{model}:batchEmbedContents", json={"requests": reqs},
                                 headers={"x-goog-api-key": key})
            except httpx.HTTPError as e:
                raise EmbedError(f"Google embedding unreachable ({type(e).__name__}).") from e
            if r.status_code == 429:
                raise EmbedError("Google free-tier rate limit reached. Wait a minute or use the local model.")
            if r.status_code >= 400:
                raise EmbedError(f"Google embedding error {r.status_code}: {r.text[:160]}")
            out += [e["values"] for e in r.json()["embeddings"]]
    return out


async def embed(texts: list[str], model: str | None = None, ws: str | None = None, task: str = "doc") -> list[list[float]]:
    from app.ai import tracker
    model = model or local_id()
    t0, ok = time.perf_counter(), True
    try:
        return await _embed(texts, model, ws, task)
    except Exception:
        ok = False
        raise
    finally:
        if (tr := tracker.current()):
            tr.embed_call(model, len(texts), (time.perf_counter() - t0) * 1000, ok, task)


async def _embed(texts: list[str], model: str, ws: str | None, task: str) -> list[list[float]]:
    if model.startswith("google:"):
        return await _google(texts, model.removeprefix("google:"), ws, task)
    name = model.removeprefix("local:")
    if name not in {n for n, _ in LOCAL_CHOICES}:
        raise EmbedError("Unknown embedding model.")
    return await asyncio.to_thread(_local_sync, texts, name)
