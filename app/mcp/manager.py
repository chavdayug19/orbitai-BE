"""Persistent MCP client sessions. Each connection lives in its own task so anyio scopes enter/exit together."""
import asyncio
import logging
import os
import re
import shutil
from urllib.parse import urlparse
from dataclasses import dataclass, field

from mcp import ClientSession, StdioServerParameters
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client

from app.core.config import get_settings
from app.providers.openai_compat import ProviderError, validate_url

log = logging.getLogger("syntra.mcp")

# stdio runs a local process => strict allowlist (no arbitrary command execution).
STDIO_ALLOW = [("npx", re.compile(r"^@playwright/mcp(@[\w.\-]+)?$"))]
MAX_RESULT_CHARS = 20000


class McpError(Exception):
    pass


def _leaves(e: BaseException) -> list[BaseException]:
    subs = getattr(e, "exceptions", None)
    return [x for s in subs for x in _leaves(s)] if subs else [e]


def explain(e: BaseException) -> str:
    """Turn anyio ExceptionGroups / httpx errors into a short, actionable message."""
    import httpx
    msgs = []
    for x in _leaves(e):
        if isinstance(x, httpx.HTTPStatusError):
            c = x.response.status_code
            hint = {401: "Unauthorized - token/header missing or invalid (if this server only uses browser OAuth, supply an API key/PAT in Bearer token or Custom Headers).",
                    403: "Forbidden - the token has no access to this server.",
                    404: "Not found - check the URL path and the transport (Streamable HTTP vs SSE).",
                    405: "Method not allowed - try the other transport (SSE vs Streamable HTTP).",
                    406: "Server rejected the request headers - try the other transport."}.get(c, "")
            msgs.append(f"HTTP {c}. {hint}".strip())
        elif isinstance(x, (httpx.ConnectTimeout, httpx.ConnectError)):
            err = getattr(x, "__cause__", None)
            if getattr(err, "errno", None) in (65, 113):  # EHOSTUNREACH
                msgs.append("No route to host. On macOS this usually means Local Network access is blocked: System Settings > "
                            "Privacy & Security > Local Network > enable your terminal app (Terminal / iTerm / VS Code), then restart the backend. "
                            "Also check VPN/company network.")
            else:
                msgs.append("Cannot reach the server. For internal hosts check you are on the VPN/company network.")
        elif isinstance(x, (httpx.ReadTimeout, asyncio.TimeoutError, TimeoutError)):
            msgs.append("Timed out waiting for the server.")
        else:
            msgs.append(f"{type(x).__name__}: {x}"[:200])
    return " | ".join(dict.fromkeys(msgs))[:400] or "Connection failed."


def check_stdio(command: str | None, args: list) -> None:
    safe_flags = {"-y", "--yes", "--headless", "--isolated", "--no-sandbox"}
    for cmd, pat in STDIO_ALLOW:
        if command == cmd and any(pat.match(str(a)) for a in args):
            rest = [a for a in args if not pat.match(str(a))]
            if all(a in safe_flags or a in ("--browser=chromium", "--browser=chrome", "--browser=firefox") for a in rest):
                return
            raise McpError("Unsupported stdio arguments.")
    raise McpError("stdio command not allowlisted. Allowed: npx @playwright/mcp")


def check_http(url: str | None) -> None:
    url = (url or "").strip()
    if not url:
        raise McpError("Server URL required.")
    host = (urlparse(url).hostname or "").lower()
    # Private/internal hosts are blocked (SSRF) unless explicitly allow-listed, e.g. a company VPN MCP server.
    allow_local = os.environ.get("MCP_ALLOW_LOCAL", "").lower() == "true" or host in get_settings().mcp_hosts
    try:
        validate_url("custom" if allow_local else "mcp", url)
    except ProviderError as e:
        raise McpError(str(e))


@dataclass
class Conn:
    task: asyncio.Task
    stop: asyncio.Event
    session: ClientSession | None = None
    error: str | None = None
    ready: asyncio.Future = field(default_factory=lambda: asyncio.get_event_loop().create_future())


_conns: dict[str, Conn] = {}
_connect_locks: dict[str, asyncio.Lock] = {}


async def _run(conn: Conn, transport: str, url, command, args, headers, timeout):
    try:
        hdrs = headers or None
        if transport == "stdio":
            check_stdio(command, args)
            exe = shutil.which(command)
            if not exe:
                raise McpError(
                    f"'{command}' is not installed on this server. "
                    "Deploy with the Docker runtime (backend/Dockerfile includes Node.js + @playwright/mcp + Chromium), "
                    "or use Orbit's built-in Browse mode."
                )
            cm = stdio_client(StdioServerParameters(command=exe, args=args, env={**os.environ}))
        elif transport == "sse":
            check_http(url); cm = sse_client(url, headers=hdrs, timeout=timeout)
        else:
            check_http(url); cm = streamablehttp_client(url, headers=hdrs, timeout=timeout)
        async with cm as streams:
            async with ClientSession(streams[0], streams[1]) as session:
                await asyncio.wait_for(session.initialize(), timeout)
                conn.session = session
                if not conn.ready.done():
                    conn.ready.set_result(True)
                await conn.stop.wait()
    except BaseException as e:  # noqa: BLE001
        conn.error = explain(e)
        if not conn.ready.done():
            conn.ready.set_exception(McpError(conn.error))
    finally:
        conn.session = None


async def diagnose(url: str) -> str:
    """Raw DNS + TCP probe from the backend process, to tell DNS / refused / timeout / no-route apart."""
    import socket
    u = urlparse(url)
    port = u.port or (443 if u.scheme == "https" else 80)
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(u.hostname, port, type=socket.SOCK_STREAM)
    except OSError as e:
        return f"DNS lookup for {u.hostname} failed ({e.strerror or e}). Check the hostname / VPN DNS."
    out = []
    for fam, _, _, _, addr in infos[:3]:
        ip = addr[0]
        try:
            _, w = await asyncio.wait_for(asyncio.open_connection(ip, port), 5)
            w.close()
            out.append(f"TCP {ip}:{port} OK (server reachable; problem is TLS/HTTP/proxy)")
        except asyncio.TimeoutError:
            out.append(f"TCP {ip}:{port} timed out (firewall/VPN not routing)")
        except OSError as e:
            out.append(f"TCP {ip}:{port} {e.strerror or e} (errno {e.errno})")
    prox = [k for k in ("HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy", "HTTP_PROXY", "http_proxy") if os.environ.get(k)]
    if prox:
        out.append("proxy env set: " + ",".join(prox) + " (httpx uses it; internal hosts may need NO_PROXY)")
    return "; ".join(out)


async def _connect_once(sid: str, transport: str, url, command, args, headers, timeout: int) -> ClientSession:
    await disconnect(sid)
    conn = Conn(task=None, stop=asyncio.Event())  # type: ignore[arg-type]
    conn.task = asyncio.create_task(_run(conn, transport, url, command, args, headers, timeout))
    _conns[sid] = conn
    try:
        await asyncio.wait_for(asyncio.shield(conn.ready), timeout + 30 if transport == "stdio" else timeout)
    except Exception as e:  # noqa: BLE001
        await disconnect(sid)
        msg = str(e) or "Connection timed out."
        if url and transport != "stdio" and ("Cannot reach" in msg or "No route" in msg or "Timed out" in msg):
            diag = await diagnose(url)
            msg += " | Diagnosis: " + diag
            if "errno 65" in diag or "No route to host" in diag:
                msg += (" | FIX (macOS): System Settings > Privacy & Security > Local Network > turn ON the app that runs the backend "
                        "(Terminal / iTerm / VS Code), quit that app completely, reopen it and restart the backend.")
        log.warning("MCP connect failed (%s): %s", url, msg)
        raise McpError(msg[:700])
    return conn.session  # type: ignore[return-value]


async def connect(sid: str, transport: str, url, command, args, headers, timeout: int) -> ClientSession:
    lock = _connect_locks.setdefault(sid, asyncio.Lock())
    async with lock:
        existing = session_for(sid)
        if existing is not None:
            return existing
        if transport == "auto":
            try:
                return await _connect_once(sid, "streamable_http", url, command, args, headers, timeout)
            except McpError as first_err:
                # Auth errors (401/403) won't be fixed by switching transport; fail fast.
                if "HTTP 401" in str(first_err) or "HTTP 403" in str(first_err):
                    raise
                log.info("MCP auto-transport retrying %s with SSE after Streamable HTTP error: %s", url, first_err)
                try:
                    return await _connect_once(sid, "sse", url, command, args, headers, timeout)
                except McpError as second_err:
                    raise McpError(f"Streamable HTTP: {first_err} | SSE: {second_err}"[:700]) from second_err
        return await _connect_once(sid, transport, url, command, args, headers, timeout)


async def disconnect(sid: str) -> None:
    c = _conns.pop(sid, None)
    if c:
        c.stop.set()
        try:
            await asyncio.wait_for(c.task, 10)
        except Exception:  # noqa: BLE001
            c.task.cancel()


def session_for(sid: str) -> ClientSession | None:
    c = _conns.get(sid)
    return c.session if c else None


def is_connected(sid: str) -> bool:
    return session_for(sid) is not None


def sanitize(text: str) -> str:
    """Tool output is untrusted data: cap size, strip control chars."""
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
    return text[:MAX_RESULT_CHARS] + ("\n…[truncated]" if len(text) > MAX_RESULT_CHARS else "")
