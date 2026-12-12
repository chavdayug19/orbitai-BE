"""MongoDB store for RAG chunks + hybrid retrieval (vector + BM25 fused with RRF).

Atlas / mongodb-atlas-local: uses $vectorSearch + $search indexes.
Plain mongod (no search indexes): falls back to in-process cosine + BM25 over the workspace's chunks.
Every query is scoped by workspace_id.
"""
import logging
import math
import re
import uuid
from collections import Counter
from datetime import datetime, timezone

import numpy as np
from motor.motor_asyncio import AsyncIOMotorClient
from pymongo.errors import PyMongoError
from pymongo.operations import SearchIndexModel

from app.ai.embed import EmbedError, default_model, embed
from app.core.config import get_settings

log = logging.getLogger("syntra.rag")
VEC_INDEX, TXT_INDEX = "rag_vec", "rag_text"  # vector index per dimension: rag_vec_<dim>
_indexed: set[int] = set()


class RagError(Exception):
    pass


def _client():
    from app.database.mongo import client
    return client()


def chunks():
    return _client()[get_settings().mongo_db]["rag_chunks"]


def docs():
    return _client()[get_settings().mongo_db]["rag_documents"]


async def ensure_indexes(dim: int | None = None) -> dict:
    """Create regular + (if supported) Atlas search indexes. One vector index per embedding dimension."""
    dim = dim or get_settings().embed_dim
    res = {"vector_index": False, "text_index": False}
    try:
        await chunks().create_index([("workspace_id", 1), ("doc_id", 1)])
        existing = {i["name"] async for i in chunks().list_search_indexes()}
        if f"{VEC_INDEX}_{dim}" not in existing:
            await chunks().create_search_index(SearchIndexModel(
                name=f"{VEC_INDEX}_{dim}", type="vectorSearch",
                definition={"fields": [
                    {"type": "vector", "path": "embedding", "numDimensions": dim, "similarity": "cosine"},
                    {"type": "filter", "path": "workspace_id"},
                    {"type": "filter", "path": "embed_model"}]}))
        if TXT_INDEX not in existing:
            await chunks().create_search_index(SearchIndexModel(
                name=TXT_INDEX, type="search",
                definition={"mappings": {"dynamic": False, "fields": {
                    "text": {"type": "string"}, "title": {"type": "string"},
                    "workspace_id": {"type": "token"}}}}))
        res = {"vector_index": True, "text_index": True}
    except Exception as e:  # noqa: BLE001
        log.warning("Atlas search indexes unavailable (%s); using in-process fallback.", type(e).__name__)
    _indexed.add(dim)
    return res


async def ingest(ws: str, title: str, text: str, source: str = "text", strategy: str = "paragraph",
                 size: int = 900, overlap: int = 120, embed_model: str | None = None) -> dict:
    from app.rag.chunking import STRATEGIES, chunk
    if strategy not in STRATEGIES:
        raise RagError(f"Unknown strategy. Use one of: {', '.join(STRATEGIES)}")
    size = max(200, min(size, 4000)); overlap = max(0, min(overlap, size // 2))
    embed_model = embed_model or await default_model(ws)
    parts = await chunk(text, strategy, size, overlap, lambda t: embed(t, embed_model, ws, "doc"))
    if not parts:
        raise RagError("Document is empty.")
    vecs = await embed(parts, embed_model, ws, "doc")
    doc_id = uuid.uuid4().hex
    now = datetime.now(timezone.utc)
    await docs().insert_one({"_id": doc_id, "workspace_id": ws, "title": title, "source": source,
                             "chunks": len(parts), "chars": len(text), "strategy": strategy,
                             "chunk_size": size, "overlap": overlap, "embed_model": embed_model, "created_at": now})
    await chunks().insert_many([
        {"workspace_id": ws, "doc_id": doc_id, "title": title, "idx": i, "text": t, "embedding": v, "embed_model": embed_model, "created_at": now}
        for i, (t, v) in enumerate(zip(parts, vecs))])
    if len(vecs[0]) not in _indexed:
        await ensure_indexes(len(vecs[0]))
    return {"id": doc_id, "title": title, "chunks": len(parts), "strategy": strategy, "embed_model": embed_model}


async def list_docs(ws: str) -> list[dict]:
    return [{"id": d["_id"], "title": d["title"], "source": d.get("source"), "chunks": d["chunks"],
             "chars": d["chars"], "strategy": d.get("strategy", "paragraph"),
             "embed_model": d.get("embed_model"), "created_at": d["created_at"]}
            async for d in docs().find({"workspace_id": ws}).sort("created_at", -1).limit(500)]


async def delete_doc(ws: str, doc_id: str) -> bool:
    r = await docs().delete_one({"_id": doc_id, "workspace_id": ws})
    if r.deleted_count:
        await chunks().delete_many({"workspace_id": ws, "doc_id": doc_id})
    return bool(r.deleted_count)


_w = re.compile(r"[a-z0-9]+")


class _tok:
    @staticmethod
    def findall(t: str) -> list[str]:
        return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in _w.findall(t)]


def _bm25(query: str, rows: list[dict], k1=1.5, b=0.75) -> list[tuple[str, float]]:
    q = set(_tok.findall(query.lower()))
    toks = [_tok.findall(r["text"].lower()) for r in rows]
    n = len(rows) or 1
    avg = sum(len(t) for t in toks) / n or 1
    df = Counter(w for t in toks for w in set(t) if w in q)
    out = []
    for r, t in zip(rows, toks):
        tf = Counter(t)
        sc = sum(math.log(1 + (n - df[w] + .5) / (df[w] + .5)) * tf[w] * (k1 + 1) /
                 (tf[w] + k1 * (1 - b + b * len(t) / avg)) for w in q if tf[w])
        if sc > 0:
            out.append((str(r["_id"]), sc))
    return sorted(out, key=lambda x: -x[1])


async def _vector(ws: str, qv: list[float], limit: int, model: str) -> list[dict]:
    try:
        cur = chunks().aggregate([
            {"$vectorSearch": {"index": f"{VEC_INDEX}_{len(qv)}", "path": "embedding", "queryVector": qv,
                               "numCandidates": max(limit * 10, 100), "limit": limit,
                               "filter": {"$and": [{"workspace_id": ws}, {"embed_model": model}]}}},
            {"$project": {"embedding": 0}}])
        rows = [r async for r in cur]
        if rows:
            return rows
    except Exception:  # noqa: BLE001 - no search-index support -> fallback
        pass
    # fallback: brute-force cosine within workspace
    rows = [r async for r in chunks().find({"workspace_id": ws, "embed_model": model}).limit(5000)]
    if not rows:
        return []
    m = np.array([r["embedding"] for r in rows], dtype=np.float32)
    q = np.array(qv, dtype=np.float32)
    sc = (m @ q) / (np.linalg.norm(m, axis=1) * np.linalg.norm(q) + 1e-9)
    order = np.argsort(-sc)[:limit]
    for r in rows:
        r.pop("embedding", None)
    return [rows[i] for i in order]


async def _lexical(ws: str, query: str, limit: int) -> list[dict]:
    try:
        cur = chunks().aggregate([
            {"$search": {"index": TXT_INDEX, "compound": {
                "must": [{"text": {"query": query, "path": ["text", "title"]}}],
                "filter": [{"equals": {"path": "workspace_id", "value": ws}}]}}},
            {"$limit": limit}, {"$project": {"embedding": 0}}])
        rows = [r async for r in cur]
        if rows:
            return rows
    except Exception:  # noqa: BLE001 - no search-index support -> fallback
        pass
    rows = [r async for r in chunks().find({"workspace_id": ws}, {"embedding": 0}).limit(5000)]
    by = {str(r["_id"]): r for r in rows}
    return [by[i] for i, _ in _bm25(query, rows)[:limit]]


def rrf(lists: list[list[dict]], k: int = 60) -> list[dict]:
    """Reciprocal Rank Fusion."""
    score: dict[str, float] = {}
    keep: dict[str, dict] = {}
    for lst in lists:
        for rank, r in enumerate(lst):
            i = str(r["_id"])
            score[i] = score.get(i, 0) + 1 / (k + rank + 1)
            keep[i] = r
    return [dict(keep[i], score=round(s, 5)) for i, s in sorted(score.items(), key=lambda x: -x[1])]


async def hybrid_search(ws: str, query: str, k: int = 5) -> list[dict]:
    import asyncio
    pool = max(k * 4, 20)
    models = await chunks().distinct("embed_model", {"workspace_id": ws}) or [await default_model(ws)]

    async def one(m: str) -> list[dict]:
        try:
            return await _vector(ws, (await embed([query], m, ws, "query"))[0], pool, m)
        except EmbedError as e:  # e.g. Google key removed: other models + keyword search still answer
            log.warning("Skipping %s for search: %s", m, e)
            return []

    res = await asyncio.gather(_lexical(ws, query, pool), *[one(m) for m in models])
    return [{"id": str(r["_id"]), "doc_id": r["doc_id"], "title": r["title"], "idx": r["idx"],
             "text": r["text"], "score": r["score"], "embed_model": r.get("embed_model")} for r in rrf(list(res))[:k]]


async def doc_chunks(ws: str, doc_id: str) -> list[dict]:
    return [{"idx": c["idx"], "text": c["text"], "chars": len(c["text"])}
            async for c in chunks().find({"workspace_id": ws, "doc_id": doc_id}, {"embedding": 0}).sort("idx", 1)]
