"""Signed browser download and preview endpoints for workspace-generated files."""
import hashlib
import hmac
import re
import time
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from app.core.config import get_settings
from app.database.mongo import col

router = APIRouter(prefix="/api/files", tags=["files"])


def sign_file(fid: str, exp: int) -> str:
    msg = f"{fid}|{exp}"
    return f"{exp}.{hmac.new(get_settings().secret_key.encode(), msg.encode(), hashlib.sha256).hexdigest()}"


def download_url(fid: str, ttl_s: int = 86400) -> str:
    return f"/dl/files/{fid}?sig={sign_file(fid, int(time.time()) + ttl_s)}"


def preview_url(fid: str, ttl_s: int = 86400) -> str:
    return f"/dl/files/{fid}/preview?sig={sign_file(fid, int(time.time()) + ttl_s)}"


async def _load_verified(fid: str, sig: str) -> tuple[dict, Path, str]:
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
    return row, path, safe_name


@router.get("/{fid}")
async def download_file(fid: str, sig: str, inline: bool = Query(False)):
    row, path, safe_name = await _load_verified(fid, sig)
    disp = "inline" if inline else "attachment"
    return FileResponse(
        path,
        media_type=row.get("mime") or "application/octet-stream",
        headers={
            "Content-Disposition": f'{disp}; filename="{safe_name}"',
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "no-store",
        },
    )


@router.get("/{fid}/preview")
async def preview_file(fid: str, sig: str):
    row, path, safe_name = await _load_verified(fid, sig)
    ext = path.suffix.lower()
    if ext == ".pdf":
        return {"filename": safe_name, "ext": ext, "mode": "iframe", "inline_url": f"{download_url(fid)}&inline=1", "text": ""}
    text = ""
    if ext == ".docx":
        from docx import Document
        d = Document(str(path))
        parts = [p.text for p in d.paragraphs if p.text.strip()]
        for t in d.tables:
            parts.extend(" | ".join(c.text.strip() for c in r.cells) for r in t.rows)
        text = "\n".join(parts)
    elif ext == ".xlsx":
        from openpyxl import load_workbook
        wb = load_workbook(str(path), data_only=True)
        parts = []
        for s in wb.sheetnames:
            ws = wb[s]
            parts.append(f"=== {s} ===")
            for row_vals in ws.iter_rows(values_only=True):
                if any(v is not None for v in row_vals):
                    parts.append(" | ".join("" if v is None else str(v) for v in row_vals))
        text = "\n".join(parts)
    elif ext == ".pptx":
        from pptx import Presentation
        prs = Presentation(str(path))
        parts = []
        for i, sl in enumerate(prs.slides, 1):
            parts.append(f"--- Slide {i} ---")
            for sh in sl.shapes:
                if getattr(sh, "has_text_frame", False) and sh.text_frame.text.strip():
                    parts.append(sh.text_frame.text.strip())
        text = "\n".join(parts)
    else:
        text = path.read_text(encoding="utf-8", errors="replace")
    return {"filename": safe_name, "ext": ext, "mode": "text", "text": text[:30000]}
