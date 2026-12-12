"""Per-request usage tracker: AI calls, tokens, tool calls, MCP calls. Shown in the chat info popover."""
import time
from contextlib import contextmanager
from contextvars import ContextVar

_cur: ContextVar["Tracker | None"] = ContextVar("tracker", default=None)


class Tracker:
    def __init__(self) -> None:
        self.t0 = time.perf_counter()
        self.ai: list[dict] = []
        self.tools: list[dict] = []
        self.mcp: list[dict] = []
        self.embeds: list[dict] = []

    def ai_call(self, role: str, model: str, usage: dict | None, ms: float, ok: bool = True) -> None:
        u = usage or {}
        self.ai.append({"role": role, "model": model, "input_tokens": u.get("prompt_tokens") or 0,
                        "output_tokens": u.get("completion_tokens") or 0, "ms": round(ms), "ok": ok})

    def tool_call(self, name: str, ms: float, ok: bool = True, detail: str = "") -> None:
        self.tools.append({"name": name, "ms": round(ms), "ok": ok, "detail": detail[:120]})

    def mcp_call(self, server: str, tool: str, ms: float, ok: bool = True) -> None:
        self.mcp.append({"server": server, "tool": tool, "ms": round(ms), "ok": ok})

    def embed_call(self, model: str, texts: int, ms: float, ok: bool = True, task: str = "doc") -> None:
        self.embeds.append({"model": model, "texts": texts, "task": task, "ms": round(ms), "ok": ok})

    def summary(self) -> dict:
        i = sum(a["input_tokens"] for a in self.ai)
        o = sum(a["output_tokens"] for a in self.ai)
        return {"ai_calls": len(self.ai), "input_tokens": i, "output_tokens": o, "total_tokens": i + o,
                "tool_calls": len(self.tools), "mcp_calls": len(self.mcp),
                "embed_calls": len(self.embeds), "embed_texts": sum(e["texts"] for e in self.embeds),
                "models": sorted({a["model"] for a in self.ai}),
                "calls": self.ai, "tools": self.tools, "mcp": self.mcp, "embeds": self.embeds,
                "total_ms": round((time.perf_counter() - self.t0) * 1000)}


def current() -> "Tracker | None":
    return _cur.get()


@contextmanager
def track():
    t = Tracker()
    tok = _cur.set(t)
    try:
        yield t
    finally:
        _cur.reset(tok)
