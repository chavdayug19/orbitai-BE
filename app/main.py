import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api import auth, chat, conversations, dashboard, files, health, mcp, providers, rag, research, secrets
from app.core.config import get_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("syntra")

@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        from app.database.mongo import ensure_indexes
        await ensure_indexes()
    except Exception as e:  # noqa: BLE001 - keep API up so /api/health can report the DB problem
        log.error("MongoDB not ready (%s). Check mongo_url / Atlas IP allowlist.", type(e).__name__)
    yield


app = FastAPI(lifespan=lifespan, title="Orbit AI API", version="0.1.0", description="Intelligence. Connected. Evolving.")
app.add_middleware(CORSMiddleware, allow_origins=get_settings().cors_list,
                   allow_methods=["*"], allow_headers=["*"], allow_credentials=True,
                   expose_headers=["Content-Disposition"])


@app.middleware("http")
async def security_headers(request: Request, call_next):
    resp = await call_next(request)
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Referrer-Policy"] = "no-referrer"
    return resp


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    log.exception("Unhandled error on %s", request.url.path)
    return JSONResponse({"detail": "Internal error. Check server logs."}, status_code=500)


app.include_router(health.router)
app.include_router(auth.router)
app.include_router(conversations.router)
app.include_router(dashboard.router)
app.include_router(providers.router)
app.include_router(chat.router)
app.include_router(secrets.router)
app.include_router(research.router)
app.include_router(mcp.router)
app.include_router(rag.router)
app.include_router(files.router)
