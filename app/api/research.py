"""Research mode: Planner -> N parallel Researcher agents (Tavily) -> Writer -> Reviewer. Real sources only."""
import asyncio
import hashlib
import hmac
import json
import logging
import re
import time

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from app.api import citations
from app.api import research_export as ex
from app.api.chat import sse
from app.api.deps import current_workspace
from app.ai import tracker
from app.api.fallback import Fallback, build_candidates
from app.api.secrets import get_secret
from app.core.security import decrypt_secret
from app.core.config import get_settings
from types import SimpleNamespace

from app.database.mongo import col, doc, now, out as mout
from app.providers import openai_compat as oc
from app.providers import tavily

CITE_RE = re.compile(r"\s?\[\d+\]")
router = APIRouter(prefix="/api/research", tags=["research"])
log = logging.getLogger("syntra.research")


class ResearchIn(BaseModel):
    topic: str = Field(min_length=3, max_length=500)
    agents: int = Field(3, ge=1, le=6)
    style: str = Field("ieee", pattern="^(ieee|apa|mla|harvard|chicago|vancouver|acm|springer)$")


async def _report(rid: str, ws: str | None = None):
    q = {"_id": rid} if ws is None else {"_id": rid, "workspace_id": ws}
    d = await col("research_reports").find_one(q)
    if not d:
        return None
    d.setdefault("stats", None); d.setdefault("markdown", None); d.setdefault("sources", []); d.setdefault("model", None); d.setdefault("error", None)
    return SimpleNamespace(**mout(d))


@router.get("")
async def list_reports(ws: str = Depends(current_workspace)):
    rows = await col("research_reports").find({"workspace_id": ws}).sort("created_at", -1).limit(50).to_list(None)
    return [{"id": r["_id"], "topic": r["topic"], "status": r["status"], "created_at": r["created_at"]} for r in rows]


@router.get("/{rid}")
async def get_report(rid: str, ws: str = Depends(current_workspace)):
    r = await _report(rid, ws)
    if not r:
        raise HTTPException(404, "Report not found.")
    return {"id": r.id, "topic": r.topic, "status": r.status, "markdown": r.markdown, "sources": r.sources,
            "model": r.model, "error": r.error, "stats": r.stats, "created_at": r.created_at}


MIME = {"docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "pdf": "application/pdf", "md": "text/markdown; charset=utf-8"}


def _sign(rid: str, fmt: str, exp: int) -> str:
    msg = f"{rid}|{fmt}|{exp}"
    return f"{exp}.{hmac.new(get_settings().secret_key.encode(), msg.encode(), hashlib.sha256).hexdigest()}"


async def _render(r, fmt: str) -> Response:
    base = re.sub(r"[^A-Za-z0-9]+", "_", r.topic).strip("_")[:50] or "research_paper"
    data = {"docx": lambda: ex.to_docx(r.markdown, _style_of(r)), "pdf": lambda: ex.to_pdf(r.markdown, _style_of(r)),
            "md": lambda: r.markdown.encode()}[fmt]()
    return Response(data, media_type=MIME[fmt], headers={
        "Content-Disposition": f'attachment; filename="{base}.{fmt}"; filename*=UTF-8\'\'{base}.{fmt}',
        "X-Content-Type-Options": "nosniff", "Cache-Control": "no-store"})


@router.get("/{rid}/export-link")
async def export_link(rid: str, format: str = Query("docx", pattern="^(docx|pdf|md)$"), ws: str = Depends(current_workspace)):
    """Short-lived signed URL so the browser performs a native download (keeps filename + extension)."""
    r = await _report(rid, ws)
    if not r or not r.markdown:
        raise HTTPException(404, "Report not ready.")
    return {"url": f"/api/research/{rid}/file.{format}?sig={_sign(rid, format, int(time.time()) + 120)}"}


@router.get("/{rid}/file.{fmt}")
async def export_file(rid: str, fmt: str, sig: str):
    if fmt not in MIME:
        raise HTTPException(404, "Unknown format.")
    try:
        exp = int(sig.split(".")[0])
    except ValueError:
        raise HTTPException(403, "Bad link.")
    if exp < time.time() or not hmac.compare_digest(sig, _sign(rid, fmt, exp)):
        raise HTTPException(403, "Download link expired. Click download again.")
    r = await _report(rid)
    if not r or not r.markdown:
        raise HTTPException(404, "Report not ready.")
    return await _render(r, fmt)


@router.delete("/{rid}")
async def delete_report(rid: str, ws: str = Depends(current_workspace)):
    res = await col("research_reports").delete_one({"_id": rid, "workspace_id": ws})
    if not res.deleted_count:
        raise HTTPException(404, "Report not found.")
    return {"ok": True}


def _style_of(r): return getattr(r, "style", None) or "ieee"


def _json_list(text: str, n: int) -> list[str]:
    m = re.search(r"\[.*\]", text, re.S)
    if m:
        try:
            v = [str(x).strip() for x in json.loads(m.group(0)) if str(x).strip()]
            if v:
                return v[:n]
        except json.JSONDecodeError:
            pass
    lines = [re.sub(r"^[\s\-*\d.)]+", "", l).strip() for l in text.splitlines()]
    return [l for l in lines if len(l) > 5][:n]


@router.post("/stream")
async def research_stream(body: ResearchIn, ws: str = Depends(current_workspace)):
    tkey = await get_secret(ws, "tavily_api_key")
    if not tkey:
        raise HTTPException(400, "Research needs Tavily. Add the key in Settings → Web search.")
    cands = await build_candidates(ws)
    if not cands:
        raise HTTPException(400, "No free/local model available. Add a provider (Ollama, Groq, Gemini…) in Settings.")
    rep = doc(workspace_id=ws, topic=body.topic, status="running", markdown=None, sources=[], model="auto",
              style=body.style, error=None)
    await col("research_reports").insert_one(rep)
    rid = rep["_id"]
    fb = Fallback(cands)
    tr = tracker.Tracker()

    async def llm(system: str, user: str, max_tokens=2048, temp=0.3) -> str:
        t0 = time.perf_counter(); status = "success"; err = None; used = cands[0]
        try:
            txt, used = await fb.complete([{"role": "system", "content": system}, {"role": "user", "content": user}], temp, max_tokens)
            tr.ai_call("research", used["model"], used.get("usage"), (time.perf_counter() - t0) * 1000)
            return txt
        except Exception as e:  # noqa: BLE001
            status, err = "error", str(e)[:300]; raise
        finally:
            await col("ai_usage_logs").insert_one(doc(
                workspace_id=ws, conversation_id=None, provider=used["name"], model=used["model"], status=status,
                latency_ms=(time.perf_counter() - t0) * 1000, prompt_tokens=(used.get("usage") or {}).get("prompt_tokens"),
                completion_tokens=(used.get("usage") or {}).get("completion_tokens"), error=err))

    async def gen():
        try:
            yield sse("research.started", {"report_id": rid, "topic": body.topic})

            yield sse("research.agent", {"agent": "Planner", "state": "started"})
            plan = _json_list(await llm(
                "You are a research planner. Output ONLY a JSON array of distinct sub-questions.",
                f"Topic: {body.topic}\nBreak into {body.agents} focused sub-questions that together cover the topic.",
                400), body.agents) or [body.topic]
            yield sse("research.plan", {"subtopics": plan})
            yield sse("research.agent", {"agent": "Planner", "state": "completed"})

            sources: list[dict] = []  # global numbered list, only real Tavily URLs

            async def researcher(i: int, sub: str):
                ts = time.perf_counter()
                res = await tavily.search(tkey, sub, 7, "advanced")
                tr.tool_call("web_search", (time.perf_counter() - ts) * 1000, True, sub[:60])
                return i, sub, res

            tasks = [asyncio.create_task(researcher(i, s)) for i, s in enumerate(plan)]
            for i, s in enumerate(plan):
                yield sse("research.agent", {"agent": f"Researcher {i + 1}", "state": "started", "task": s})
            notes: dict[int, str] = {}
            for fut in asyncio.as_completed(tasks):
                i, sub, res = await fut
                idx = []
                for r in res:
                    if r["url"] and r["url"] not in [x["url"] for x in sources]:
                        sources.append(r)
                    if r["url"]:
                        idx.append(next(n for n, x in enumerate(sources, 1) if x["url"] == r["url"]))
                ctx = "\n\n".join(f"[{n}] {sources[n - 1]['title']}\n{sources[n - 1]['snippet'][:1200]}" for n in dict.fromkeys(idx))
                notes[i] = await llm(
                    "You are a research analyst. Using ONLY the numbered sources, write detailed findings (450-650 words): "
                    "specific facts, figures, names, dates, definitions, comparisons, competing views. Put an inline [n] citation "
                    "after every claim. If the sources are insufficient for a point, say so. Never cite a number not provided.",
                    f"Question: {sub}\n\nSources:\n{ctx or '(none found)'}", 1500)
                yield sse("research.agent", {"agent": f"Researcher {i + 1}", "state": "completed", "sources": len(idx)})

            yield sse("research.agent", {"agent": "Writer", "state": "started"})
            WSYS = ("You are an academic writer. Write formal, detailed prose in Markdown paragraphs (no headings, no bullet "
                    "lists unless essential). Use ONLY the provided material and keep its inline [n] citations. Never add "
                    "facts or citations that are not in the material.")
            overview = "\n".join(f"- {plan[i]}: {notes[i][:500]}" for i in sorted(notes))
            intro = await llm(WSYS, f"Write the INTRODUCTION (350-450 words) for a paper on: {body.topic}. Cover background, "
                              f"why it matters, and the research questions listed below.\n\nQuestions and key points:\n{overview}", 1100, 0.4)
            parts = []
            for i in sorted(notes):
                sec = await llm(WSYS, f"Write a findings subsection (450-650 words) answering: {plan[i]}\n\nMaterial:\n{notes[i]}", 1600, 0.4)
                parts.append(f"### {plan[i]}\n\n{sec.strip()}")
                yield sse("research.agent", {"agent": "Writer", "state": "started", "task": f"section {len(parts)}/{len(notes)}"})
            allnotes = "\n\n".join(notes[i] for i in sorted(notes))[:6000]
            disc = await llm(WSYS, f"Write the DISCUSSION (350-500 words): synthesize across the findings, compare views, note "
                             f"implications and open issues.\n\nMaterial:\n{allnotes}", 1200, 0.4)
            lim = await llm(WSYS, "Write the LIMITATIONS (150-220 words): this study relies on automated web search of publicly "
                            f"available pages (snippets, not full texts), limited source count ({len(sources)}), and model-written "
                            f"synthesis; mention gaps visible in the material.\n\nMaterial:\n{allnotes[:2500]}", 600, 0.4)
            concl = await llm(WSYS, f"Write the CONCLUSION (200-280 words) summarising main findings and future directions.\n\nMaterial:\n{allnotes[:3500]}", 800, 0.4)
            meth = (f"This study used automated multi-agent web research. A planning agent decomposed the topic into {len(plan)} "
                    f"research questions. {len(plan)} researcher agents queried the Tavily web-search API (advanced depth) and "
                    f"retrieved {len(sources)} unique web sources. A writing agent then drafted each section using only the "
                    "retrieved material, and a review step removed any citation that did not correspond to a retrieved source.")
            sections = (f"## 1. Introduction\n\n{intro.strip()}\n\n## 2. Methodology\n\n{meth}\n\n## 3. Findings\n\n"
                        + "\n\n".join(parts)
                        + f"\n\n## 4. Discussion\n\n{disc.strip()}\n\n## 5. Limitations\n\n{lim.strip()}\n\n## 6. Conclusion\n\n{concl.strip()}")
            head_txt = await llm("You are an academic editor. Output exactly two lines. Line 1: a precise paper title (no quotes, no markdown). "
                                 "Line 2: Index Terms: 4-6 comma-separated keywords drawn from the text.",
                                 f"Topic: {body.topic}\n\n{sections[:3500]}", 120, 0.2)
            hl = [l.strip() for l in head_txt.strip().splitlines() if l.strip()]
            title = re.sub(r"^[#*\s]+|[*\s]+$", "", hl[0]) if hl else body.topic.title()
            kw = next((re.sub(r"^\W*(index terms|keywords)\W*", "", l, flags=re.I) for l in hl[1:] if re.search(r"index terms|keywords", l, re.I)), "")
            abstract = await llm(WSYS, "Write the ABSTRACT (170-220 words, one paragraph): topic, method, main findings, "
                                 f"conclusion. Keep [n] citations out of the abstract.\n\nPaper:\n{sections[:6000]}", 600, 0.3)
            yield sse("research.agent", {"agent": "Writer", "state": "completed"})

            yield sse("research.agent", {"agent": "Reviewer", "state": "started"})
            abs_clean = CITE_RE.sub("", abstract).strip()
            body_md = f"# {title}\n\n## Abstract\n\n{abs_clean}\n\n"
            if kw:
                body_md += f"Index Terms: {kw.strip()}\n\n"
            body_md += sections
            bad = [n for n in re.findall(r"\[(\d+)\]", body_md) if not 1 <= int(n) <= len(sources)]
            body_md = re.sub(r"\[(\d+)\]", lambda m: m.group(0) if 1 <= int(m.group(1)) <= len(sources) else "", body_md)
            yield sse("research.agent", {"agent": "Reviewer", "state": "completed", "removed_citations": len(bad)})
            refs, note = citations.format_refs(body.style, sources)
            head = "References" if body.style in citations.NUMERIC or body.style in ("apa", "harvard") else (
                "Works Cited" if body.style == "mla" else "Bibliography")
            md = (f"{citations.intext(body.style, body_md.strip(), sources)}\n\n## {head}\n\n{refs}\n"
                  + (f"\n*{note}*\n" if note else ""))

            upd = {"markdown": md, "sources": sources, "status": "completed", "updated_at": now()}
            if fb.last: upd["model"] = f"{fb.last['name']} / {fb.last['model']}"
            upd["stats"] = tr.summary()
            await col("research_reports").update_one({"_id": rid}, {"$set": upd})
            yield sse("research.completed", {"report_id": rid, "sources": len(sources), "stats": upd["stats"]})
        except (oc.ProviderError, tavily.SearchError) as e:
            await _fail(rid, str(e)); yield sse("research.error", {"message": str(e)})
        except asyncio.CancelledError:
            await _fail(rid, "cancelled"); raise
        except Exception as e:  # noqa: BLE001
            log.exception("research failed")
            await _fail(rid, "internal error"); yield sse("research.error", {"message": "Research failed. See server logs."})

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


async def _fail(rid, msg):
    await col("research_reports").update_one({"_id": rid}, {"$set": {"status": "failed", "error": msg, "updated_at": now()}})
