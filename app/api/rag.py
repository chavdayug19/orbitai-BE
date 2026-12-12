from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.api.deps import current_workspace
from app.core.config import get_settings
from app.ai import embed as emb
from app.rag import parse, store
from app.rag.chunking import STRATEGIES

router = APIRouter(prefix="/api/rag", tags=["rag"])


class DocIn(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=2_000_000)
    strategy: str = "paragraph"
    chunk_size: int = Field(900, ge=200, le=4000)
    overlap: int = Field(120, ge=0, le=2000)
    embed_model: str | None = None


class SearchIn(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    k: int = Field(5, ge=1, le=20)


def _guard():
    if not get_settings().mongo_url:
        raise HTTPException(503, "RAG needs mongo_url in .env.")


@router.post("/documents", status_code=201)
async def add(body: DocIn, ws: str = Depends(current_workspace)):
    _guard()
    try:
        return await store.ingest(ws, body.title, body.text, strategy=body.strategy, size=body.chunk_size, overlap=body.overlap, embed_model=body.embed_model)
    except (store.RagError, emb.EmbedError) as e:
        raise HTTPException(400, str(e))
    except Exception as e:  # noqa: BLE001 - mongo/network
        raise HTTPException(503, f"Vector store unavailable: {type(e).__name__}")


@router.get("/options")
async def options(ws: str = Depends(current_workspace)):
    models = emb.local_models()
    google, note = [], None
    try:
        google = await emb.google_models(ws)
        if not google and not await emb.google_key(ws):
            note = "Add a Gemini provider (Settings) to unlock Google embedding models."
    except emb.EmbedError as e:
        note = str(e)
    models += [{**m, "dim": get_settings().embed_dim, "label": "Google · " + m["label"] + " · free tier"} for m in google]
    return {"strategies": STRATEGIES, "extensions": list(parse.SUPPORTED), "embed_models": models,
            "default_embed_model": (emb.GOOGLE_DEFAULT if emb.GOOGLE_DEFAULT in [m["id"] for m in models] else emb.local_id()), "embed_note": note}


@router.post("/upload", status_code=201)
async def upload(file: UploadFile = File(...), strategy: str = Form("paragraph"), chunk_size: int = Form(900),
                 overlap: int = Form(120), embed_model: str | None = Form(None), ws: str = Depends(current_workspace)):
    _guard()
    raw = await file.read()
    if len(raw) > get_settings().max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"File too large (max {get_settings().max_upload_mb} MB).")
    name = file.filename or "upload"
    try:
        text = parse.extract(name, raw)
    except ValueError as e:
        raise HTTPException(415 if "Unsupported" in str(e) else 422, str(e))
    try:
        return await store.ingest(ws, name, text, source="upload", strategy=strategy, size=chunk_size, overlap=overlap, embed_model=embed_model)
    except (store.RagError, emb.EmbedError) as e:
        raise HTTPException(400, str(e))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(503, f"Vector store unavailable: {type(e).__name__}")


@router.get("/documents")
async def listing(ws: str = Depends(current_workspace)):
    _guard()
    return await store.list_docs(ws)


@router.get("/documents/{doc_id}/chunks")
async def doc_chunks(doc_id: str, ws: str = Depends(current_workspace)):
    _guard()
    rows = await store.doc_chunks(ws, doc_id)
    if not rows:
        raise HTTPException(404, "Document not found.")
    return rows


@router.delete("/documents/{doc_id}", status_code=204)
async def remove(doc_id: str, ws: str = Depends(current_workspace)):
    _guard()
    if not await store.delete_doc(ws, doc_id):
        raise HTTPException(404, "Document not found.")


@router.post("/search")
async def search(body: SearchIn, ws: str = Depends(current_workspace)):
    _guard()
    return await store.hybrid_search(ws, body.query, body.k)


@router.post("/indexes")
async def indexes(ws: str = Depends(current_workspace)):
    _guard()
    return await store.ensure_indexes()
