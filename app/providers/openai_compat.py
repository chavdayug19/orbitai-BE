"""All supported providers speak the OpenAI-compatible HTTP API; one client serves them all."""
import ipaddress
import json
import socket
from typing import AsyncIterator
from urllib.parse import urlparse

import httpx

DEFAULTS = {
    "ollama": "http://localhost:11434/v1",
    "groq": "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "huggingface": "https://router.huggingface.co/v1",
    "custom": "",
}
LOCAL_OK = {"ollama", "custom"}  # user-configured local endpoints allowed


class ProviderError(Exception):
    pass


def validate_url(kind: str, url: str) -> None:
    p = urlparse(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        raise ProviderError("Base URL must be http(s).")
    try:
        ips = {ipaddress.ip_address(i[4][0]) for i in socket.getaddrinfo(p.hostname, p.port or 80)}
    except socket.gaierror:
        raise ProviderError(f"Cannot resolve host {p.hostname}.")
    for ip in ips:
        if ip.is_loopback or ip.is_private and not ip.is_link_local:
            if kind not in LOCAL_OK:
                raise ProviderError("Private addresses are only allowed for Ollama/custom providers.")
        elif ip.is_link_local or ip.is_multicast or ip.is_unspecified or ip.is_reserved:
            raise ProviderError("Blocked address (link-local/reserved).")


def _headers(key: str | None) -> dict:
    return {"Authorization": f"Bearer {key}"} if key else {}


def classify(kind: str, m: dict) -> str:
    """local | free | free-tier | paid | unknown. Never guess 'free' without evidence."""
    if kind == "ollama":
        return "local"
    if kind == "openrouter":
        pr = m.get("pricing") or {}
        try:
            if float(pr.get("prompt", "x")) == 0 and float(pr.get("completion", "x")) == 0:
                return "free"
            return "paid"
        except ValueError:
            return "unknown"
    if kind in ("groq", "gemini"):
        return "free-tier"  # provider offers a free tier; quotas may change
    return "unknown"


async def list_models(kind: str, base_url: str, key: str | None, timeout: int = 20) -> list[dict]:
    validate_url(kind, base_url)
    async with httpx.AsyncClient(timeout=timeout) as c:
        try:
            r = await c.get(f"{base_url.rstrip('/')}/models", headers=_headers(key))
        except httpx.HTTPError as e:
            raise ProviderError(f"Cannot reach provider: {type(e).__name__}. Check URL / that the server is running.")
    if r.status_code in (401, 403):
        raise ProviderError("API key rejected by provider.")
    if r.status_code >= 400:
        raise ProviderError(f"Provider returned HTTP {r.status_code}.")
    data = r.json()
    items = data.get("data") or data.get("models") or []
    out = []
    for m in items:
        mid = str(m.get("id") or m.get("name", "")).removeprefix("models/")
        if mid:
            out.append({"id": mid, "pricing": classify(kind, m)})
    return sorted(out, key=lambda x: x["id"])


async def stream_chat(kind: str, base_url: str, key: str | None, model: str, messages: list[dict],
                      temperature: float, max_tokens: int, timeout: int) -> AsyncIterator[dict]:
    """Yields {'delta': str} and finally {'usage': {...}}."""
    validate_url(kind, base_url)
    body = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens,
            "stream": True, "stream_options": {"include_usage": True}}
    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=15)) as c:
        try:
            async with c.stream("POST", f"{base_url.rstrip('/')}/chat/completions", json=body,
                                headers=_headers(key)) as r:
                if r.status_code >= 400:
                    txt = (await r.aread()).decode(errors="ignore")[:300]
                    hint = {401: "API key invalid.", 403: "API key invalid.", 404: "Model not found.",
                            429: "Rate limit exceeded. Try later or pick another model."}.get(r.status_code, "")
                    raise ProviderError(f"Provider HTTP {r.status_code}. {hint} {txt}".strip())
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        j = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    if j.get("usage"):
                        yield {"usage": j["usage"]}
                    for ch in j.get("choices") or []:
                        d = (ch.get("delta") or {}).get("content")
                        if d:
                            yield {"delta": d}
        except httpx.HTTPError as e:
            raise ProviderError(f"Provider unavailable: {type(e).__name__}.")


async def chat_once(kind, base_url, key, model, messages, tools=None, temperature=0.3, max_tokens=4096, timeout=180) -> tuple[dict, dict]:
    """Non-streaming call, optionally with OpenAI-style `tools`. Returns (assistant message, usage)."""
    validate_url(kind, base_url)
    body = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    if tools:
        body["tools"] = tools
    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=15)) as c:
        try:
            r = await c.post(f"{base_url.rstrip('/')}/chat/completions", json=body, headers=_headers(key))
        except httpx.HTTPError as e:
            raise ProviderError(f"Provider unavailable: {type(e).__name__}.")
    if r.status_code >= 400:
        raise ProviderError(f"Provider HTTP {r.status_code}. {r.text[:200]}")
    j = r.json()
    return (j["choices"][0]["message"] or {}), (j.get("usage") or {})


async def complete(kind, base_url, key, model, messages, temperature=0.3, max_tokens=2048, timeout=180,
                   usage_out: dict | None = None) -> str:
    out = []
    async for ev in stream_chat(kind, base_url, key, model, messages, temperature, max_tokens, timeout):
        if "delta" in ev:
            out.append(ev["delta"])
        elif usage_out is not None and "usage" in ev:
            usage_out.update(ev["usage"])
    return "".join(out)


async def ensure_allowed(kind, base_url, key, model, free_only: bool) -> None:
    """Policy gate: with free_only, refuse any model not known to be local/free/free-tier."""
    if not free_only:
        return
    ms = await list_models(kind, base_url, key, 10)
    pr = next((m["pricing"] for m in ms if m["id"] == model), "unknown")
    if pr not in ("local", "free", "free-tier"):
        raise ProviderError(f"Model pricing is '{pr}'; provider is restricted to free/local models.")
