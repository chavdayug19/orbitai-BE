from types import SimpleNamespace

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.api.deps import current_user, current_workspace
from app.database.mongo import col, doc, now

router = APIRouter(prefix="/api/conversations", tags=["conversations"])


class ConvIn(BaseModel):
    title: str = Field(default="New conversation", max_length=200)
    mode: str = Field(default="general", pattern="^(general|knowledge|web|agent|hybrid)$")


class ConvPatch(BaseModel):
    title: str | None = Field(default=None, max_length=200)
    pinned: bool | None = None
    archived: bool | None = None


class MsgIn(BaseModel):
    role: str = Field(default="user", pattern="^(user)$")
    content: str = Field(min_length=1, max_length=50000)


def _c(c: dict):
    return {"id": c["_id"], "title": c["title"], "mode": c["mode"], "pinned": c["pinned"], "archived": c["archived"],
            "created_at": c["created_at"], "updated_at": c["updated_at"]}


async def _get(ws: str, cid: str) -> dict:
    c = await col("conversations").find_one({"_id": cid, "workspace_id": ws, "deleted_at": None})
    if not c:
        raise HTTPException(404, "Conversation not found.")
    return c


@router.get("")
async def list_convs(ws: str = Depends(current_workspace)):
    cur = col("conversations").find({"workspace_id": ws, "deleted_at": None}).sort([("pinned", -1), ("updated_at", -1)])
    return [_c(c) async for c in cur]


@router.post("", status_code=201)
async def create_conv(body: ConvIn, ws: str = Depends(current_workspace), user: SimpleNamespace = Depends(current_user)):
    c = doc(workspace_id=ws, user_id=user.id, title=body.title, mode=body.mode, pinned=False, archived=False, deleted_at=None)
    await col("conversations").insert_one(c)
    return _c(c)


@router.get("/{cid}")
async def get_conv(cid: str, ws: str = Depends(current_workspace)):
    return _c(await _get(ws, cid))


@router.patch("/{cid}")
async def patch_conv(cid: str, body: ConvPatch, ws: str = Depends(current_workspace)):
    c = await _get(ws, cid)
    upd = {**body.model_dump(exclude_none=True), "updated_at": now()}
    await col("conversations").update_one({"_id": cid, "workspace_id": ws}, {"$set": upd})
    return _c({**c, **upd})


@router.delete("/{cid}")
async def delete_conv(cid: str, ws: str = Depends(current_workspace)):
    await _get(ws, cid)
    await col("conversations").update_one({"_id": cid, "workspace_id": ws}, {"$set": {"deleted_at": now()}})
    return {"ok": True}


@router.get("/{cid}/messages")
async def list_msgs(cid: str, ws: str = Depends(current_workspace)):
    await _get(ws, cid)
    cur = col("messages").find({"conversation_id": cid, "workspace_id": ws}).sort("created_at", 1)
    return [{"id": m["_id"], "role": m["role"], "content": m["content"], "model": m.get("model"),
             "stats": (m.get("meta") or {}).get("stats"), "files": (m.get("meta") or {}).get("files") or [],
             "created_at": m["created_at"]} async for m in cur]


@router.post("/{cid}/messages", status_code=201)
async def add_msg(cid: str, body: MsgIn, ws: str = Depends(current_workspace)):
    await _get(ws, cid)
    m = doc(conversation_id=cid, workspace_id=ws, role=body.role, content=body.content, model=None, meta={})
    await col("messages").insert_one(m)
    return {"id": m["_id"], "role": m["role"], "content": m["content"], "created_at": m["created_at"]}
