from app.core.config import get_settings
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from types import SimpleNamespace

from app.api.deps import current_workspace
from app.core.security import decrypt_secret, encrypt_secret, mask_secret
from app.database.mongo import col, doc, now
from app.providers import openai_compat as oc

router = APIRouter(prefix="/api/models", tags=["models"])
NON_CHAT = ("whisper", "tts", "guard", "embed", "allam", "orpheus", "moderation", "image", "imagen", "veo", "lyria",
            "robotics", "aqa", "computer-use", "learnlm", "native-audio", "-live")
KINDS = "^(ollama|groq|openrouter|gemini|huggingface|custom)$"


class ProviderIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    kind: str = Field(pattern=KINDS)
    base_url: str | None = None
    api_key: str | None = None
    enabled: bool = True
    default_model: str | None = None
    free_only: bool = True
    temperature: float = Field(0.7, ge=0, le=2)
    max_tokens: int = Field(2048, ge=1, le=32768)
    timeout_s: int = Field(120, ge=5, le=600)
    system_prompt: str | None = None


class ProviderPatch(BaseModel):
    name: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    enabled: bool | None = None
    default_model: str | None = None
    free_only: bool | None = None
    temperature: float | None = Field(None, ge=0, le=2)
    max_tokens: int | None = Field(None, ge=1, le=32768)
    timeout_s: int | None = Field(None, ge=5, le=600)
    system_prompt: str | None = None


def out(p) -> dict:
    key = decrypt_secret(p.api_key_enc) if p.api_key_enc else None
    return {"id": p.id, "name": p.name, "kind": p.kind, "base_url": p.base_url, "api_key_masked": mask_secret(key),
            "has_key": bool(key), "enabled": p.enabled, "default_model": p.default_model, "free_only": p.free_only,
            "temperature": p.temperature, "max_tokens": p.max_tokens, "timeout_s": p.timeout_s,
            "system_prompt": p.system_prompt}


def _ns(d: dict) -> SimpleNamespace:
    d = dict(d)
    d["id"] = d.pop("_id")
    for k, v in (("base_url", None), ("api_key_enc", None), ("enabled", True), ("default_model", None), ("free_only", True),
                 ("temperature", 0.7), ("max_tokens", 2048), ("timeout_s", 120), ("system_prompt", None)):
        d.setdefault(k, v)
    return SimpleNamespace(**d)


async def get_provider(ws, pid) -> SimpleNamespace:
    d = await col("ai_providers").find_one({"_id": pid, "workspace_id": ws})
    if not d:
        raise HTTPException(404, "Provider not found.")
    return _ns(d)


@router.get("/providers")
async def list_providers(ws: str = Depends(current_workspace)):
    return [out(_ns(d)) async for d in col("ai_providers").find({"workspace_id": ws}).sort("created_at", 1)]


@router.post("/providers", status_code=201)
async def create_provider(body: ProviderIn, ws: str = Depends(current_workspace)):
    url = (body.base_url or oc.DEFAULTS[body.kind]).strip()
    if not url:
        raise HTTPException(422, "Base URL required for custom providers.")
    d = doc(workspace_id=ws, base_url=url, api_key_enc=encrypt_secret(body.api_key) if body.api_key else None,
            **body.model_dump(exclude={"base_url", "api_key"}))
    await col("ai_providers").insert_one(d)
    return out(_ns(d))


@router.patch("/providers/{pid}")
async def patch_provider(pid: str, body: ProviderPatch, ws: str = Depends(current_workspace)):
    await get_provider(ws, pid)
    d = body.model_dump(exclude_unset=True)
    if "api_key" in d:
        k = d.pop("api_key")
        if k:
            d["api_key_enc"] = encrypt_secret(k)
    d["updated_at"] = now()
    await col("ai_providers").update_one({"_id": pid, "workspace_id": ws}, {"$set": d})
    return out(await get_provider(ws, pid))


@router.delete("/providers/{pid}")
async def delete_provider(pid: str, ws: str = Depends(current_workspace)):
    await get_provider(ws, pid)
    await col("ai_providers").delete_one({"_id": pid, "workspace_id": ws})
    return {"ok": True}


@router.post("/providers/{pid}/test")
async def test_provider(pid: str, ws: str = Depends(current_workspace)):
    p = await get_provider(ws, pid)
    try:
        models = await oc.list_models(p.kind, p.base_url, decrypt_secret(p.api_key_enc) if p.api_key_enc else None, 15)
        return {"ok": True, "model_count": len(models)}
    except oc.ProviderError as e:
        return {"ok": False, "error": str(e)}


@router.get("/available")
async def available(ws: str = Depends(current_workspace)):
    """Models from all enabled providers. Honors per-provider free_only."""
    res = []
    gs = get_settings()
    if gs.hms_api_key:
        res.append({"provider_id": "builtin", "provider": "Orbit Gateway", "kind": "custom", "free_only": False, "error": None,
                    "models": [{"id": gs.hms_chat_model, "pricing": "free"}], "default_model": gs.hms_chat_model})
    for p in [_ns(d) async for d in col("ai_providers").find({"workspace_id": ws, "enabled": True})]:
        try:
            ms = await oc.list_models(p.kind, p.base_url, decrypt_secret(p.api_key_enc) if p.api_key_enc else None, 10)
            err = None
        except oc.ProviderError as e:
            ms, err = [], str(e)
        ms = [m for m in ms if not any(x in m["id"].lower() for x in NON_CHAT)]
        ms = [m for m in ms if m["pricing"] != "paid"]  # never offer paid models (unknown-price ones stay unless free_only)
        if p.free_only:
            ms = [m for m in ms if m["pricing"] in ("local", "free", "free-tier")]
        ms.sort(key=lambda m: (m["id"] != p.default_model, m["id"]))
        res.append({"provider_id": p.id, "provider": p.name, "kind": p.kind, "free_only": p.free_only,
                    "error": err, "models": ms, "default_model": p.default_model})
    return res
