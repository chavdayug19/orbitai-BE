import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from app.ai import mcp_agent
from app.api import mcp


class FakeCollection:
    def __init__(self, row=None):
        self.row = row
        self.inserted = []

    async def find_one(self, query, projection=None):
        if self.row and self.row.get("_id") == query.get("_id"):
            return self.row
        return None

    async def insert_one(self, row):
        self.inserted.append(row)

    async def update_one(self, query, update):
        if not self.row or any(self.row.get(key) != value for key, value in query.items() if key != "expires_at"):
            return SimpleNamespace(modified_count=0)
        if "expires_at" in query and not self.row["expires_at"] > query["expires_at"]["$gt"]:
            return SimpleNamespace(modified_count=0)
        self.row.update(update["$set"])
        return SimpleNamespace(modified_count=1)

    async def delete_one(self, query):
        return None


@pytest.mark.asyncio
async def test_run_tool_reconnects_when_process_has_no_mcp_session(monkeypatch):
    collection = FakeCollection({
        "_id": "server-1",
        "workspace_id": "workspace-1",
        "enabled": True,
        "transport": "streamable_http",
        "url": "https://mcp.example/mcp",
        "command": None,
        "args": [],
        "headers_enc": None,
        "timeout_s": 10,
        "last_error": None,
    })
    monkeypatch.setattr(mcp, "col", lambda _: collection)
    connected = False
    reconnects = []
    session = SimpleNamespace(
        call_tool=lambda *_: _tool_result(),
    )

    async def reconnect(server):
        nonlocal connected
        reconnects.append(server.id)
        connected = True

    monkeypatch.setattr(mcp, "_connect_and_discover", reconnect)
    monkeypatch.setattr(mcp.mgr, "is_connected", lambda _: connected)
    monkeypatch.setattr(mcp.mgr, "session_for", lambda _: session if connected else None)

    result = await mcp.run_tool(
        "workspace-1",
        SimpleNamespace(enabled=True, server_id="server-1", name="lookup", input_schema={}, id="tool-1"),
        {},
    )

    assert reconnects == ["server-1"]
    assert result["status"] == "success"
    assert result["result"] == "remote result"
    assert len(collection.inserted) == 1


async def _tool_result():
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text="remote result")],
        isError=False,
    )


@pytest.mark.asyncio
async def test_approval_is_shared_through_database_between_processes(monkeypatch):
    collection = FakeCollection({
        "_id": "approval-1",
        "workspace_id": "workspace-1",
        "decision": None,
        "expires_at": datetime.now(timezone.utc) + timedelta(seconds=30),
    })
    monkeypatch.setattr(mcp_agent, "col", lambda _: collection)
    future = asyncio.get_running_loop().create_future()
    waiting = asyncio.create_task(mcp_agent._wait_for_approval("approval-1", "workspace-1", future))

    await mcp_agent.resolve("approval-1", "workspace-1", True)

    assert await waiting is True
    assert await mcp_agent.resolve("approval-1", "workspace-1", False) is False


@pytest.mark.asyncio
async def test_auto_transport_falls_back_to_sse_and_fails_fast_on_auth(monkeypatch):
    from app.mcp import manager as mgr

    calls = []

    async def fake_connect_once(sid, transport, url, command, args, headers, timeout):
        calls.append(transport)
        if transport == "streamable_http":
            raise mgr.McpError("HTTP 405. Method not allowed")
        return "sse-session"

    monkeypatch.setattr(mgr, "_connect_once", fake_connect_once)
    monkeypatch.setattr(mgr, "session_for", lambda _: None)

    session = await mgr.connect("srv-auto", "auto", "https://mcp.example/sse", None, [], {}, 10)
    assert session == "sse-session"
    assert calls == ["streamable_http", "sse"]

    calls.clear()

    async def fake_auth_fail(sid, transport, url, command, args, headers, timeout):
        calls.append(transport)
        raise mgr.McpError("HTTP 401. Unauthorized")

    monkeypatch.setattr(mgr, "_connect_once", fake_auth_fail)
    with pytest.raises(mgr.McpError, match="HTTP 401"):
        await mgr.connect("srv-auth", "auto", "https://mcp.example/mcp", None, [], {}, 10)
    assert calls == ["streamable_http"]


def test_enc_headers_and_out_hides_secret_values():
    enc = mcp._enc_headers("tok_secret", {"X-API-Key": "key_secret", " ": "ignored"})
    srv = SimpleNamespace(
        id="s1", name="Remote", description=None, transport="auto", url="https://mcp.example/mcp",
        command=None, args=[], enabled=True, timeout_s=60, last_error=None, last_connected_at=None,
        mode_only=False, headers_enc=enc,
    )
    res = mcp.out(srv, tools=3, enabled_tools=1)
    assert res["has_auth"] is True
    assert res["header_keys"] == ["Authorization", "X-API-Key"]
    assert "tok_secret" not in str(res)
    assert "key_secret" not in str(res)


@pytest.mark.asyncio
async def test_doc_tools_create_and_edit_all_formats(tmp_path, monkeypatch):
    import json
    from app.ai import doc_tools

    monkeypatch.setattr(doc_tools, "_ws_dir", lambda _: tmp_path)
    stored = {}

    class MemFiles:
        async def insert_one(self, row):
            stored[row["_id"]] = row

        async def find_one(self, query, projection=None):
            return stored.get(query.get("_id"))

        async def update_one(self, query, update):
            if query.get("_id") in stored:
                stored[query["_id"]].update(update["$set"])

    monkeypatch.setattr(doc_tools, "col", lambda _: MemFiles())

    for fname in ("report.docx", "budget.xlsx", "brief.pdf", "deck.pptx", "notes.md"):
        ok, out_str = await doc_tools.execute("ws-1", "builtin__create_document", {
            "filename": fname,
            "title": "Test Title",
            "sections": [{"heading": "Overview", "text": "Hello", "bullets": ["Item 1"], "table": [["Col1", "Col2"], ["A", "1"]]}],
            "sheets": [{"name": "Data", "rows": [["Item", "Cost"], ["Server", 10]]}],
            "style": {"accent_color": "#0E7490"},
        })
        assert ok is True
        payload = json.loads(out_str)
        assert payload["download_url"].startswith("/dl/files/")
        assert (tmp_path / f"{payload['file_id']}_{fname}").stat().st_size > 0

        if fname == "report.docx":
            ok2, _ = await doc_tools.execute("ws-1", "builtin__edit_document", {
                "file_id": payload["file_id"],
                "mode": "append",
                "sections": [{"heading": "Added Section", "text": "Appended text"}],
            })
            assert ok2 is True
