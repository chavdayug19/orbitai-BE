"""MongoDB access (single source of truth; replaces SQLAlchemy/Postgres).

Collections hold plain dicts with a string `_id` (uuid4). Use `out()` to convert to API shape
(`_id` -> `id`). Datetimes are tz-aware UTC. Always filter by workspace_id for tenant data.
"""
import uuid
from datetime import datetime, timezone
from functools import lru_cache

from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorCollection, AsyncIOMotorDatabase

from app.core.config import get_settings


class MongoNotConfigured(RuntimeError):
    pass


@lru_cache
def client() -> AsyncIOMotorClient:
    s = get_settings()
    if not s.mongo_url:
        raise MongoNotConfigured("mongo_url not set in .env")
    return AsyncIOMotorClient(s.mongo_url, serverSelectionTimeoutMS=8000, tz_aware=True)


def db() -> AsyncIOMotorDatabase:
    return client()[get_settings().mongo_db]


def col(name: str) -> AsyncIOMotorCollection:
    return db()[name]


def new_id() -> str:
    return str(uuid.uuid4())


def now() -> datetime:
    return datetime.now(timezone.utc)


def doc(**fields) -> dict:
    """New document with _id, created_at, updated_at filled in."""
    t = now()
    return {"_id": new_id(), "created_at": t, "updated_at": t, **fields}


def out(d: dict | None) -> dict | None:
    if d is None:
        return None
    r = {k: v for k, v in d.items() if k != "_id"}
    r["id"] = d["_id"]
    return r


async def ensure_indexes() -> None:
    await col("users").create_index("email", unique=True)
    await col("workspace_members").create_index([("workspace_id", 1), ("user_id", 1)], unique=True)
    await col("workspace_members").create_index("user_id")
    await col("conversations").create_index([("workspace_id", 1), ("updated_at", -1)])
    await col("messages").create_index([("conversation_id", 1), ("created_at", 1)])
    for c in ("ai_providers", "workspace_secrets", "research_reports", "mcp_servers", "mcp_tools",
              "mcp_executions", "ai_usage_logs"):
        await col(c).create_index("workspace_id")
    await col("mcp_approvals").create_index("expires_at", expireAfterSeconds=0)
