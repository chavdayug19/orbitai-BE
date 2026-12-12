from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, Query
from app.api.deps import current_workspace
from app.database.mongo import col

router = APIRouter(prefix="/api/dashboard", tags=["dashboard"])


def _day(d):
    return d  # already 'YYYY-MM-DD' (UTC)


def _r1(v):
    return round(v, 1) if v else None


@router.get("/overview")
async def overview(days: int = Query(7, ge=1, le=365), model: str | None = None,
                   ws: str = Depends(current_workspace)):
    now = datetime.now(timezone.utc)
    since = now - timedelta(days=days)
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)

    async def agg(c, pipe):
        return [r async for r in col(c).aggregate(pipe)]

    cfilter = {"workspace_id": ws, "deleted_at": None, "created_at": {"$gte": since}}
    convs = await col("conversations").count_documents(cfilter)
    mfilter = {"workspace_id": ws, "created_at": {"$gte": since}}
    m_total = await col("messages").count_documents(mfilter)
    m_user = await col("messages").count_documents({**mfilter, "role": "user"})
    m_asst = await col("messages").count_documents({**mfilter, "role": "assistant"})

    ulog = {"workspace_id": ws, "created_at": {"$gte": since}}
    if model:
        ulog["model"] = model
    ur = await agg("ai_usage_logs", [{"$match": ulog}, {"$group": {
        "_id": None, "n": {"$sum": 1},
        "ok": {"$sum": {"$cond": [{"$eq": ["$status", "success"]}, 1, 0]}},
        "err": {"$sum": {"$cond": [{"$eq": ["$status", "error"]}, 1, 0]}},
        "lat": {"$avg": {"$cond": [{"$eq": ["$status", "success"]}, "$latency_ms", None]}},
        "pt": {"$sum": {"$ifNull": ["$prompt_tokens", 0]}},
        "ct": {"$sum": {"$ifNull": ["$completion_tokens", 0]}}}}])
    u = ur[0] if ur else {"n": 0, "ok": 0, "err": 0, "lat": None, "pt": 0, "ct": 0}
    today_reqs = await col("ai_usage_logs").count_documents({"workspace_id": ws, "created_at": {"$gte": today}})

    req_rows = await agg("ai_usage_logs", [{"$match": ulog}, {"$group": {
        "_id": {"$dateToString": {"format": "%Y-%m-%d", "date": "$created_at"}}, "n": {"$sum": 1},
        "err": {"$sum": {"$cond": [{"$eq": ["$status", "error"]}, 1, 0]}},
        "lat": {"$avg": "$latency_ms"}}}, {"$sort": {"_id": 1}}])
    conv_rows = await agg("conversations", [{"$match": cfilter}, {"$group": {
        "_id": {"$dateToString": {"format": "%Y-%m-%d", "date": "$created_at"}}, "n": {"$sum": 1}}}, {"$sort": {"_id": 1}}])
    model_rows = await agg("ai_usage_logs", [{"$match": ulog}, {"$group": {
        "_id": {"p": "$provider", "m": "$model"}, "n": {"$sum": 1}, "lat": {"$avg": "$latency_ms"}}},
        {"$sort": {"n": -1}}])
    recent = [c async for c in col("conversations").find(
        {"workspace_id": ws, "deleted_at": None}).sort("updated_at", -1).limit(6)]

    return {
        "range_days": days,
        "totals": {
            "conversations": convs, "messages": m_total, "user_messages": m_user, "assistant_messages": m_asst,
            "ai_requests": u["n"], "ai_requests_today": today_reqs, "successful": u["ok"], "failed": u["err"],
            "avg_latency_ms": round(u["lat"], 1) if u["lat"] is not None else None,
            "prompt_tokens": int(u["pt"]), "completion_tokens": int(u["ct"]),
        },
        "requests_by_day": [{"date": _day(r["_id"]), "requests": r["n"], "errors": r["err"],
                             "avg_latency_ms": _r1(r["lat"])} for r in req_rows],
        "conversations_by_day": [{"date": _day(r["_id"]), "count": r["n"]} for r in conv_rows],
        "models": [{"provider": r["_id"]["p"], "model": r["_id"]["m"], "requests": r["n"],
                    "avg_latency_ms": _r1(r["lat"])} for r in model_rows],
        "recent_conversations": [{"id": c["_id"], "title": c.get("title"), "updated_at": c.get("updated_at")} for c in recent],
    }
