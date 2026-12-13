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
