import asyncio
import json
import time
from types import SimpleNamespace

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.api.deps import current_workspace
from app.core.security import decrypt_secret, encrypt_secret
from app.database.mongo import col, doc, now, out as mout
from app.mcp import manager as mgr

router = APIRouter(prefix="/api/mcp", tags=["mcp"])


class ServerIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    description: str | None = None
    transport: str = Field(pattern="^(auto|streamable_http|sse|stdio)$")
    url: str | None = None
    command: str | None = None
    args: list[str] = []
    bearer_token: str | None = None
    headers: dict[str, str] = {}
    timeout_s: int = Field(60, ge=5, le=300)
    mode_only: bool = False


class ServerPatch(BaseModel):
    name: str | None = None
    description: str | None = None
    url: str | None = None
    transport: str | None = Field(None, pattern="^(auto|streamable_http|sse)$")
    bearer_token: str | None = None
    headers: dict[str, str] | None = None
    timeout_s: int | None = Field(None, ge=5, le=300)
    enabled: bool | None = None
    mode_only: bool | None = None


class ToolPatch(BaseModel):
    enabled: bool | None = None
    requires_approval: bool | None = None


class BulkToolPatch(BaseModel):
    enabled: bool | None = None
    requires_approval: bool | None = None


class ImportIn(BaseModel):
    config: dict


class ExecIn(BaseModel):
    arguments: dict = {}


def _ns(d: dict | None):
    if d is None:
        return None
    return SimpleNamespace(**mout(d))


def _headers(s) -> dict:
    return json.loads(decrypt_secret(s.headers_enc)) if s.headers_enc else {}


def _enc_headers(bearer, headers) -> str | None:
    h = {str(k).strip(): str(v).strip() for k, v in (headers or {}).items() if str(k).strip() and str(v).strip()}
    if bearer and str(bearer).strip():
        h["Authorization"] = f"Bearer {str(bearer).strip()}"
    return encrypt_secret(json.dumps(h)) if h else None


def out(s, tools: int = 0, enabled_tools: int = 0) -> dict:
    hdrs = _headers(s) if getattr(s, "headers_enc", None) else {}
    return {"id": s.id, "name": s.name, "description": s.description, "transport": s.transport, "url": s.url,
            "command": s.command, "args": s.args, "enabled": s.enabled, "timeout_s": s.timeout_s,
            "status": "connected" if mgr.is_connected(s.id) else ("failed" if s.last_error else "disconnected"),
            "last_error": s.last_error, "last_connected_at": s.last_connected_at, "mode_only": s.mode_only,
            "has_auth": bool(hdrs), "header_keys": sorted(hdrs.keys()), "tools": tools, "enabled_tools": enabled_tools}


async def _srv(ws, sid):
    s = await col("mcp_servers").find_one({"_id": sid, "workspace_id": ws})
    if not s:
        raise HTTPException(404, "MCP server not found.")
    return _ns(s)


def _validate(transport, url, command, args):
    try:
        mgr.check_stdio(command, args) if transport == "stdio" else mgr.check_http(url)
    except mgr.McpError as e:
        raise HTTPException(422, str(e))


async def _save(s, **fields) -> None:
    for k, v in fields.items():
        setattr(s, k, v)
    await col("mcp_servers").update_one({"_id": s.id}, {"$set": {**fields, "updated_at": now()}})


@router.get("/servers")
async def list_servers(ws: str = Depends(current_workspace)):
    counts: dict = {}
    async for t in col("mcp_tools").find({"workspace_id": ws}, {"server_id": 1, "enabled": 1}):
        c = counts.setdefault(t["server_id"], [0, 0])
        c[0] += 1
        c[1] += 1 if t.get("enabled") else 0
    rows = await col("mcp_servers").find({"workspace_id": ws}).sort("created_at", 1).to_list(None)
    return [out(_ns(s), *counts.get(s["_id"], (0, 0))) for s in rows]


@router.post("/servers", status_code=201)
async def create_server(b: ServerIn, ws: str = Depends(current_workspace)):
    url = b.url.strip() if b.url else None
    _validate(b.transport, url, b.command, b.args)
    d = doc(workspace_id=ws, name=b.name.strip(), description=b.description, transport=b.transport, url=url,
            command=b.command, args=b.args, headers_enc=_enc_headers(b.bearer_token, b.headers),
            enabled=True, timeout_s=b.timeout_s, status="disconnected", last_error=None,
            last_connected_at=None, mode_only=b.mode_only)
    await col("mcp_servers").insert_one(d)
    return out(_ns(d))


@router.post("/import", status_code=201)
async def import_servers(b: ImportIn, ws: str = Depends(current_workspace)):
    """Import standard mcpServers JSON (Cursor / Claude / Antigravity format) for remote MCP servers."""
    raw = b.config.get("mcpServers") or b.config.get("servers") or b.config
    if not isinstance(raw, dict) or not raw:
        raise HTTPException(422, "Provide JSON with an 'mcpServers' object.")
    created, skipped = [], []
    for name, entry in raw.items():
        if not isinstance(entry, dict):
            continue
        url = (entry.get("url") or entry.get("serverUrl") or "").strip()
        if not url:
            skipped.append({"name": str(name), "reason": "No remote url/serverUrl (local stdio commands are not imported)."})
            continue
        t_raw = str(entry.get("transport") or entry.get("type") or "auto").lower()
        transport = "sse" if t_raw == "sse" else ("streamable_http" if t_raw in ("http", "streamable_http", "streamable-http") else "auto")
        hdrs = entry.get("headers") if isinstance(entry.get("headers"), dict) else {}
        try:
            _validate(transport, url, None, [])
        except HTTPException as e:
            skipped.append({"name": str(name), "reason": e.detail})
            continue
        d = doc(workspace_id=ws, name=str(name)[:80], description=entry.get("description"), transport=transport, url=url,
                command=None, args=[], headers_enc=_enc_headers(None, hdrs),
                enabled=True, timeout_s=int(entry.get("timeout_s") or 60), status="disconnected",
                last_error=None, last_connected_at=None, mode_only=False)
        await col("mcp_servers").insert_one(d)
        created.append(out(_ns(d)))
    return {"created": created, "skipped": skipped}


@router.patch("/servers/{sid}")
async def patch_server(sid: str, b: ServerPatch, ws: str = Depends(current_workspace)):
    s = await _srv(ws, sid)
    d = b.model_dump(exclude_unset=True)
    reconnect = any(k in d for k in ("url", "transport", "bearer_token", "headers", "enabled", "timeout_s"))
    if "transport" in d and s.transport == "stdio":
        raise HTTPException(422, "Cannot change transport of a stdio server.")
    if "url" in d and s.transport != "stdio":
        _validate(d.get("transport", s.transport), d["url"], None, [])
    bearer, hdrs = d.pop("bearer_token", None), d.pop("headers", None)
    if bearer is not None or hdrs is not None:
        base_hdrs = hdrs if hdrs is not None else {k: v for k, v in _headers(s).items() if k != "Authorization"}
        existing_auth = _headers(s).get("Authorization") if bearer is None else None
        if existing_auth and "Authorization" not in base_hdrs:
            base_hdrs["Authorization"] = existing_auth
        d["headers_enc"] = _enc_headers(bearer, base_hdrs)
    await _save(s, **d)
    if reconnect:
        await mgr.disconnect(s.id)
    return out(s)


@router.delete("/servers/{sid}")
async def delete_server(sid: str, ws: str = Depends(current_workspace)):
    await _srv(ws, sid)
    await mgr.disconnect(sid)
    await col("mcp_tools").delete_many({"server_id": sid})
    await col("mcp_executions").delete_many({"server_id": sid})
    await col("mcp_servers").delete_one({"_id": sid, "workspace_id": ws})
    return {"ok": True}


async def _connect_and_discover(s) -> int:
    try:
        session = await mgr.connect(s.id, s.transport, s.url, s.command, s.args, _headers(s), s.timeout_s)
        res = await asyncio.wait_for(session.list_tools(), s.timeout_s)
    except mgr.McpError as e:
        await _save(s, last_error=str(e))
        raise HTTPException(502, f"MCP connection failed: {e}")
    except Exception as e:  # noqa: BLE001
        await _save(s, last_error=f"{type(e).__name__}: {e}"[:300])
        await mgr.disconnect(s.id)
        raise HTTPException(502, f"MCP connection failed: {s.last_error}")
    await _save(s, last_error=None, last_connected_at=now())
    existing = {t["name"]: t async for t in col("mcp_tools").find({"server_id": s.id})}
    for t in res.tools:
        row = existing.get(t.name)
        if row:
            await col("mcp_tools").update_one({"_id": row["_id"]}, {"$set": {
                "description": t.description, "input_schema": t.inputSchema, "updated_at": now()}})
        else:  # new tools start disabled + approval required (opt-in)
            await col("mcp_tools").insert_one(doc(
                server_id=s.id, workspace_id=s.workspace_id, name=t.name, description=t.description,
                input_schema=t.inputSchema, enabled=False, requires_approval=True))
    return len(res.tools)


@router.post("/servers/{sid}/connect")
async def connect(sid: str, ws: str = Depends(current_workspace)):
    s = await _srv(ws, sid)
    if not s.enabled:
        raise HTTPException(400, "Server is disabled.")
    n = await _connect_and_discover(s)
    return {"ok": True, "tools": n}


@router.post("/servers/{sid}/disconnect")
async def disconnect(sid: str, ws: str = Depends(current_workspace)):
    await _srv(ws, sid)
    await mgr.disconnect(sid)
    return {"ok": True}


@router.post("/servers/{sid}/test")
async def test(sid: str, ws: str = Depends(current_workspace)):
    s = await _srv(ws, sid)
    try:
        n = await _connect_and_discover(s)
        return {"ok": True, "tools": n}
    except HTTPException as e:
        return {"ok": False, "error": e.detail}


@router.post("/servers/{sid}/discover-tools")
async def discover(sid: str, ws: str = Depends(current_workspace)):
    return await connect(sid, ws)


@router.get("/servers/{sid}/tools")
async def list_tools(sid: str, ws: str = Depends(current_workspace)):
    await _srv(ws, sid)
    rows = await col("mcp_tools").find({"server_id": sid, "workspace_id": ws}).sort("name", 1).to_list(None)
    return [{"id": t["_id"], "name": t["name"], "description": t.get("description"), "input_schema": t.get("input_schema") or {},
             "enabled": t.get("enabled", False), "requires_approval": t.get("requires_approval", True)} for t in rows]


@router.post("/servers/{sid}/tools/bulk")
async def bulk_patch_tools(sid: str, b: BulkToolPatch, ws: str = Depends(current_workspace)):
    await _srv(ws, sid)
    upd = b.model_dump(exclude_none=True)
    if not upd:
        return {"updated": 0}
    res = await col("mcp_tools").update_many(
        {"server_id": sid, "workspace_id": ws},
        {"$set": {**upd, "updated_at": now()}},
    )
    return {"updated": res.modified_count}


@router.patch("/tools/{tid}")
async def patch_tool(tid: str, b: ToolPatch, ws: str = Depends(current_workspace)):
    t = await col("mcp_tools").find_one({"_id": tid, "workspace_id": ws})
    if not t:
        raise HTTPException(404, "Tool not found.")
    upd = b.model_dump(exclude_none=True)
    if upd:
        await col("mcp_tools").update_one({"_id": tid}, {"$set": {**upd, "updated_at": now()}})
        t.update(upd)
    return {"id": tid, "enabled": t.get("enabled", False), "requires_approval": t.get("requires_approval", True)}


def _check_args(schema: dict, args: dict) -> None:
    """Minimal JSON-schema validation: required keys, unknown keys, primitive types."""
    props = schema.get("properties", {}) if isinstance(schema, dict) else {}
    for r in schema.get("required", []) if isinstance(schema, dict) else []:
        if r not in args:
            raise HTTPException(422, f"Missing required argument '{r}'.")
    types = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict}
    for k, v in args.items():
        if props and k not in props:
            raise HTTPException(422, f"Unknown argument '{k}'.")
        ty = props.get(k, {}).get("type")
        if isinstance(ty, str) and ty in types and not isinstance(v, types[ty]):
            raise HTTPException(422, f"Argument '{k}' must be {ty}.")


CALL_TIMEOUT = 900  # seconds allowed for one long-running tool call


async def run_tool(ws: str, tool, args: dict) -> dict:
    """Shared execution path (UI test button now; agent/chat later). Enforces enabled + schema + timeout + logging."""
    if not tool.enabled:
        raise HTTPException(403, "Tool is disabled. Enable it first.")
    s = _ns(await col("mcp_servers").find_one({"_id": tool.server_id, "workspace_id": ws}))
    if not s or not s.enabled:
        raise HTTPException(409, "Server is disabled or not found.")
    if not mgr.is_connected(s.id):
        await _connect_and_discover(s)
    _check_args(tool.input_schema, args)
    t0, status, text = time.perf_counter(), "success", ""
    try:
        # tool calls (e.g. design/code generation) are much slower than connecting, so they get their own, longer limit
        limit = max(s.timeout_s or 60, CALL_TIMEOUT)
        r = await asyncio.wait_for(mgr.session_for(s.id).call_tool(tool.name, args), limit)
        text = "\n".join(c.text if getattr(c, "type", "") == "text" else f"[{getattr(c, 'type', 'content')}]" for c in r.content)
        if r.isError:
            status = "error"
    except asyncio.TimeoutError:
        status, text = "error", f"Timed out after {int(limit)}s waiting for the tool to finish."
        await mgr.disconnect(s.id)  # a timed-out session can be stuck; the next call reconnects cleanly
    except Exception as e:  # noqa: BLE001
        status, text = "error", (f"{type(e).__name__}: {e}" if str(e) else type(e).__name__)[:500]
    text = mgr.sanitize(text)
    ms = (time.perf_counter() - t0) * 1000
    e = doc(workspace_id=ws, server_id=s.id, tool_name=tool.name, arguments=args, result=text,
            status=status, duration_ms=ms)
    await col("mcp_executions").insert_one(e)
    return {"status": status, "result": text, "duration_ms": round(ms)}


@router.post("/tools/{tid}/execute")
async def execute(tid: str, b: ExecIn, ws: str = Depends(current_workspace)):
    # Explicit user click in the hub = human approval for this call.
    t = await col("mcp_tools").find_one({"_id": tid, "workspace_id": ws})
    if not t:
        raise HTTPException(404, "Tool not found.")
    t = _ns(t)
    t.input_schema = t.input_schema or {}
    return await run_tool(ws, t, b.arguments)


@router.get("/executions")
async def executions(limit: int = 50, ws: str = Depends(current_workspace)):
    rows = await col("mcp_executions").find({"workspace_id": ws}).sort("created_at", -1).limit(min(limit, 200)).to_list(None)
    return [{"id": e["_id"], "server_id": e["server_id"], "tool": e["tool_name"], "arguments": e.get("arguments") or {},
             "result": (e.get("result") or "")[:2000], "status": e["status"], "duration_ms": round(e.get("duration_ms") or 0),
             "created_at": e["created_at"]} for e in rows]
