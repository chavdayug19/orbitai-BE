"""Signed browser download endpoint for workspace-generated files."""
import hashlib
import hmac
import re
import time
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from app.core.config import get_settings
from app.database.mongo import col

router = APIRouter(prefix="/api/files", tags=["files"])


def sign_file(fid: str, exp: int) -> str:
    msg = f"{fid}|{exp}"
    return f"{exp}.{hmac.new(get_settings().secret_key.encode(), msg.encode(), hashlib.sha256).hexdigest()}"


def download_url(fid: str, ttl_s: int = 3600) -> str:
    return f"/dl/files/{fid}?sig={sign_file(fid, int(time.time()) + ttl_s)}"


@router.get("/{fid}")
async def download_file(fid: str, sig: str):
    try:
        exp = int(sig.split(".")[0])
    except ValueError:
        raise HTTPException(403, "Invalid download link.")
    if exp < time.time() or not hmac.compare_digest(sig, sign_file(fid, exp)):
        raise HTTPException(403, "Download link expired.")
    row = await col("generated_files").find_one({"_id": fid})
    if not row:
        raise HTTPException(404, "File not found.")
    path = Path(row["path"])
    if not path.is_file():
        raise HTTPException(404, "File no longer exists on disk.")
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", row["filename"]).strip("._") or "document"
    return FileResponse(
        path,
        filename=safe_name,
        media_type=row.get("mime") or "application/octet-stream",
        headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "no-store"},
    )
