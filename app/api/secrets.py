import os

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.api.deps import current_workspace
from app.core.security import decrypt_secret, encrypt_secret, mask_secret
from app.database.mongo import col, doc, now
from app.providers import tavily

router = APIRouter(tags=["settings"])
ALLOWED = {"tavily_api_key"}


class SecretIn(BaseModel):
    value: str = Field(min_length=4, max_length=500)


async def get_secret(ws: str, name: str) -> str | None:
    row = await col("workspace_secrets").find_one({"workspace_id": ws, "name": name})
    if row:
        return decrypt_secret(row["value_enc"])
    return os.environ.get(name.upper()) or None


@router.get("/api/settings/secrets")
async def list_secrets(ws: str = Depends(current_workspace)):
    return {n: (lambda v: {"set": bool(v), "masked": mask_secret(v)})(await get_secret(ws, n)) for n in ALLOWED}


@router.get("/api/settings/secrets/{name}/reveal")
async def reveal_secret(name: str, ws: str = Depends(current_workspace)):
    """Full key for the workspace member who owns it (needed for the 'show key' button)."""
    if name not in ALLOWED:
        raise HTTPException(404, "Unknown secret.")
    v = await get_secret(ws, name)
    if not v:
        raise HTTPException(404, "No key set.")
    return {"value": v}


@router.put("/api/settings/secrets/{name}")
async def set_secret(name: str, body: SecretIn, ws: str = Depends(current_workspace)):
    if name not in ALLOWED:
        raise HTTPException(404, "Unknown secret.")
    enc = encrypt_secret(body.value.strip())
    r = await col("workspace_secrets").update_one({"workspace_id": ws, "name": name},
                                                  {"$set": {"value_enc": enc, "updated_at": now()}})
    if not r.matched_count:
        await col("workspace_secrets").insert_one(doc(workspace_id=ws, name=name, value_enc=enc))
    return {"ok": True}


@router.delete("/api/settings/secrets/{name}")
async def del_secret(name: str, ws: str = Depends(current_workspace)):
    await col("workspace_secrets").delete_many({"workspace_id": ws, "name": name})
    return {"ok": True}


class WebSearchIn(BaseModel):
    query: str = Field(min_length=1, max_length=400)
    max_results: int = Field(5, ge=1, le=10)


@router.post("/api/web-search")
async def web_search(body: WebSearchIn, ws: str = Depends(current_workspace)):
    key = await get_secret(ws, "tavily_api_key")
    if not key:
        raise HTTPException(400, "Tavily key not set. Add it in Settings → Web search.")
    try:
        return {"results": await tavily.search(key, body.query, body.max_results)}
    except tavily.SearchError as e:
        raise HTTPException(502, str(e))
