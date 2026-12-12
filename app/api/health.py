import time

from fastapi import APIRouter

from app.database.mongo import db
from app.rag import store

router = APIRouter(tags=["health"])


@router.get("/api/health")
async def health():
    """Real checks: Mongo reachability + Atlas vector/text search indexes."""
    out = {"backend": {"status": "operational"}}
    t = time.perf_counter()
    try:
        await db().command("ping")
        out["database"] = {"status": "operational", "ms": round((time.perf_counter() - t) * 1000, 1)}
        try:
            names = {i["name"] async for i in store.chunks().list_search_indexes()}
            out["vector"] = {"status": "operational" if any(n.startswith(store.VEC_INDEX) for n in names) else "fallback",
                             "hybrid": any(n.startswith(store.VEC_INDEX) for n in names) and store.TXT_INDEX in names}
        except Exception:  # noqa: BLE001 - plain mongod: no search indexes
            out["vector"] = {"status": "fallback", "hybrid": False}
    except Exception as e:  # noqa: BLE001
        out["database"] = {"status": "disconnected", "error": type(e).__name__}
        out["vector"] = {"status": "disconnected"}
    return out
