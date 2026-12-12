"""DeepSeek = generation. JEV = small yes/no decisions (probability judge), DeepSeek fallback."""
import json
import logging
import time

import httpx

from app.ai import tracker
from app.core.config import get_settings

log = logging.getLogger("syntra.llm")
REASONING_HEADROOM = 1500
_jev_broken = False  # circuit breaker: JEV rejected our payload shape once -> stop wasting calls


class LLMError(Exception):
    pass


def configured() -> bool:
    return bool(get_settings().hms_api_key)


def _h() -> dict:
    return {"Authorization": f"Bearer {get_settings().hms_api_key}", "Content-Type": "application/json"}


async def generate(messages: list[dict], temperature: float = 0.3, max_tokens: int = 1024,
                   role: str = "generate", model: str | None = None) -> str:
    s = get_settings()
    if not s.hms_api_key:
        raise LLMError("HMS_API_KEY not set.")
    model = model or s.hms_chat_model
    max_tokens = min(max_tokens + REASONING_HEADROOM, 60000)  # reasoning tokens count against max_tokens
    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(180, connect=15)) as c:
            r = await c.post(f"{s.hms_base_url.rstrip('/')}/chat/completions", headers=_h(),
                             json={"model": model, "messages": messages, "temperature": temperature,
                                   "max_tokens": max_tokens})
        r.raise_for_status()
        j = r.json()
    except (httpx.HTTPError, ValueError) as e:
        if (t := tracker.current()):
            t.ai_call(role, model, None, (time.perf_counter() - t0) * 1000, ok=False)
        raise LLMError(f"Gateway error: {type(e).__name__}") from e
    if (t := tracker.current()):
        t.ai_call(role, model, j.get("usage"), (time.perf_counter() - t0) * 1000)
    return (j["choices"][0]["message"].get("content") or "").strip()


async def _jev(question: str, state: dict) -> float | None:
    """One JEV call. Payload: {model,state,questions:{id:{type,...}}}. Returns probability or None."""
    global _jev_broken
    s = get_settings()
    try:
        tpl = json.dumps(json.loads(s.jev_body))
        body = json.loads(tpl.replace("{question}", json.dumps(question)[1:-1]).replace("{context}", json.dumps(state.get("context", ""))[1:-1]))
        body.setdefault("model", s.hms_judge_model)
    except ValueError:
        log.warning("JEV_BODY is not valid JSON; using DeepSeek for decisions.")
        _jev_broken = True
        return None
    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=30) as c:
            r = await c.post(f"{s.hms_base_url.rstrip('/').removesuffix('/v1')}/v1/systemone", headers=_h(), json=body)
        ok = r.status_code == 200
        if (t := tracker.current()):
            t.ai_call("judge", s.hms_judge_model, None, (time.perf_counter() - t0) * 1000, ok=ok)
        if r.status_code == 400:
            _jev_broken = True
            log.warning("JEV rejected payload shape; falling back to DeepSeek judge. %s", r.text[:200])
            return None
        if not ok:
            return None
        j = r.json()
        # Accept {"q1": 0.8}, {"results":{"q1":0.8}} or {"probabilities":{...}}
        for src in (j, j.get("results"), j.get("probabilities"), j.get("answers")):
            if isinstance(src, dict) and "q1" in src:
                v = src["q1"]
                v = v.get("probability") if isinstance(v, dict) else v
                return float(v)
    except (httpx.HTTPError, ValueError, TypeError):
        return None
    return None


async def decide(question: str, context: str = "") -> bool:
    """Small yes/no decision. JEV first (1/5 price), DeepSeek fallback."""
    if not configured():
        return False
    if get_settings().jev_enabled and get_settings().jev_body and not _jev_broken:
        p = await _jev(question, {"context": context[:2000]})
        if p is not None:
            return p >= 0.5
    out = await generate(
        [{"role": "system", "content": "Answer with exactly one word: yes or no."},
         {"role": "user", "content": f"{question}\n\nContext: {context[:2000]}"}],
        temperature=0, max_tokens=20, role="judge-fallback")
    return out.lower().startswith("y")
