"""Automatic free/local model fallback for background features (Research). Never picks paid models."""
import asyncio
import re
import time
from types import SimpleNamespace

from app.api.providers import NON_CHAT
from app.core.config import get_settings
from app.core.security import decrypt_secret
from app.database.mongo import col
from app.providers import openai_compat as oc

FREE = ("local", "free", "free-tier")
# models that cannot do plain text chat (image/audio/video/embedding/etc.)
SKIP = NON_CHAT + ("image", "imagen", "veo", "lyria", "audio", "live", "vision-only", "robotics", "computer-use", "aqa", "learnlm", "gemma-3n")


async def build_candidates(ws: str, per_provider: int = 3) -> list[dict]:
    provs = [SimpleNamespace(**{"base_url": None, "api_key_enc": None, "default_model": None, "timeout_s": 120, **d})
             async for d in col("ai_providers").find({"workspace_id": ws, "enabled": True})]
    out = []
    gs = get_settings()
    if gs.hms_api_key:  # built-in gateway (DeepSeek) first: reliable, no per-minute free-tier caps
        out.append(dict(kind="custom", base=gs.hms_base_url, key=gs.hms_api_key, model=gs.hms_chat_model, tmo=180,
                        name="Orbit Gateway"))
    provs = sorted(provs, key=lambda p: (p.kind != "ollama", p.name))  # local first
    for p in provs:
        key = decrypt_secret(p.api_key_enc) if p.api_key_enc else None
        if p.kind != "ollama" and not key:
            continue
        try:
            ms = await oc.list_models(p.kind, p.base_url, key, 10)
        except Exception:  # noqa: BLE001
            continue
        ids = [m["id"] for m in ms if m["pricing"] in FREE and not any(x in m["id"].lower() for x in SKIP)]
        ids.sort(key=lambda i: (i != p.default_model, "preview" in i, i))
        for mid in ids[:per_provider]:
            out.append(dict(kind=p.kind, base=p.base_url, key=key, model=mid, tmo=p.timeout_s, name=p.name))
    return out


def _short(msg: str) -> str:
    """'Provider HTTP 404. Model not found. [{ "error": {...' -> 'HTTP 404: <provider message>'."""
    code = re.search(r"HTTP (\d{3})", msg)
    inner = re.search(r'"message"\s*:\s*"([^"]{3,160})', msg)
    hint = {"404": "model not available for this key", "429": "rate limited", "503": "service busy", "401": "key rejected"}.get(code.group(1) if code else "", "")
    bits = [f"HTTP {code.group(1)}" if code else "", hint, inner.group(1).strip() if inner else ""]
    return " - ".join(b for b in bits if b) or msg[:100]


class Fallback:
    def __init__(self, cands: list[dict], concurrency: int = 2):
        self.c, self.cool, self.sem, self.last = cands, {}, asyncio.Semaphore(concurrency), None

    async def complete(self, messages, temp, max_tokens) -> tuple[str, dict]:
        if not self.c:
            raise oc.ProviderError("No free/local model available. Add a provider (Ollama, Groq, Gemini…) in Settings.")
        errs = []
        for attempt in range(4):
            now = time.monotonic()
            order = sorted(range(len(self.c)), key=lambda i: (self.cool.get(i, 0) > now, i))
            wait = None
            for i in order:
                c = self.c[i]
                if self.cool.get(i, 0) > now:
                    wait = min(wait or 1e9, self.cool[i] - now); continue
                try:
                    mt = min(max_tokens + 2000, 60000) if c["name"] == "Orbit Gateway" else max_tokens  # reasoning model
                    for retry in range(3):  # an empty reply (reasoning ate the budget) gets one retry with more room
                        usage: dict = {}
                        async with self.sem:
                            txt = await oc.complete(c["kind"], c["base"], c["key"], c["model"], messages, temp, mt, c["tmo"], usage)
                        if txt.strip():
                            break
                        mt = min(int(mt * 1.5), 60000)
                        await asyncio.sleep(2 * (retry + 1))  # upstream is sometimes overloaded
                    if txt.strip():
                        self.last = c
                        return txt, {**c, "usage": usage}
                    errs.append(f"{c['name']}/{c['model']}: empty reply")
                except oc.ProviderError as e:
                    s = str(e); errs.append(f"{c['name']}/{c['model']}: {_short(s)}")
                    m = re.search(r"try again in ([\d.]+)s", s)
                    self.cool[i] = time.monotonic() + (float(m.group(1)) + 1 if m else 20 if re.search(r"HTTP (429|502|503|504)", s) else 3600 if "HTTP 404" in s else 60)
            if attempt < 3:
                wait = min([v - time.monotonic() for v in self.cool.values()] or [0])
                if wait > 0 and wait <= 45:
                    await asyncio.sleep(wait); continue
            break
        uniq = list(dict.fromkeys(errs))
        raise oc.ProviderError("All models failed. " + " | ".join(uniq[:4]) + (f" (+{len(uniq) - 4} more)" if len(uniq) > 4 else ""))
