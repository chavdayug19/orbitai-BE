"""Orbit MCP server: exposes the RAG knowledge base as MCP tools.

Run (stdio, for Claude Desktop / Claude Code):   python -m app.mcp_server
Run (streamable HTTP on 127.0.0.1:8765):         python -m app.mcp_server --http

Scope: all tools act on ONE workspace, set by SYNTRA_MCP_WORKSPACE (required).
HTTP binds to localhost only; do not expose it publicly without an auth proxy.
"""
import json
import os
import sys
import time
from datetime import datetime, timezone

from mcp.server.fastmcp import FastMCP

from app.rag import store

mcp = FastMCP("orbit-rag", host="127.0.0.1", port=int(os.getenv("SYNTRA_MCP_PORT", "8765")))


def _ws() -> str:
    ws = os.getenv("SYNTRA_MCP_WORKSPACE", "")
    if not ws:
        raise RuntimeError("Set SYNTRA_MCP_WORKSPACE to the workspace id this server may access.")
    return ws


async def _log(tool: str, t0: float, ok: bool) -> None:
    try:
        await store._client()[store.get_settings().mongo_db]["mcp_calls"].insert_one(
            {"workspace_id": _ws(), "tool": tool, "ms": round((time.perf_counter() - t0) * 1000), "ok": ok,
             "at": datetime.now(timezone.utc)})
    except Exception:  # noqa: BLE001 - logging must never break a tool call
        pass


@mcp.tool()
async def rag_search(query: str, k: int = 5) -> str:
    """Hybrid (vector + keyword, RRF-fused) search over the knowledge base. Returns JSON list of chunks."""
    t0, ok = time.perf_counter(), True
    try:
        res = await store.hybrid_search(_ws(), query[:2000], max(1, min(k, 20)))
        return json.dumps(res, ensure_ascii=False)
    except Exception:
        ok = False
        raise
    finally:
        await _log("rag_search", t0, ok)


@mcp.tool()
async def rag_add_document(title: str, text: str) -> str:
    """Add a text document to the knowledge base (chunked + embedded)."""
    t0, ok = time.perf_counter(), True
    try:
        return json.dumps(await store.ingest(_ws(), title[:200], text[:2_000_000], source="mcp"))
    except Exception:
        ok = False
        raise
    finally:
        await _log("rag_add_document", t0, ok)


@mcp.tool()
async def rag_list_documents() -> str:
    """List documents in the knowledge base."""
    t0 = time.perf_counter()
    try:
        return json.dumps(await store.list_docs(_ws()), default=str)
    finally:
        await _log("rag_list_documents", t0, True)


if __name__ == "__main__":
    mcp.run(transport="streamable-http" if "--http" in sys.argv else "stdio")
