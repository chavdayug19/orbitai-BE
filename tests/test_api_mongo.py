"""End-to-end API smoke test on in-memory Mongo (mongomock). Run: python tests/test_api_mongo.py"""
import json, sys, logging
import mongomock_motor
from fastapi.testclient import TestClient
from app.database import mongo
_mc = mongomock_motor.AsyncMongoMockClient(tz_aware=True)
mongo.client = lambda: _mc
from app.main import app  # noqa: E402

logging.disable(logging.CRITICAL)
fails = []
def check(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name, "" if cond else extra); 
    if not cond: fails.append(name)

with TestClient(app, raise_server_exceptions=False) as c:
    R = lambda m, p, h=None, **k: c.request(m, p, headers=h, **k)
    # --- auth
    r = R("POST", "/api/auth/register", json={"email": "t@x.com", "name": "T", "password": "password123"})
    check("register 201", r.status_code == 201, r.text); d = r.json()
    check("register dup 409", R("POST", "/api/auth/register", json={"email": "T@x.com", "name": "T", "password": "password123"}).status_code == 409)
    check("register short pw 422", R("POST", "/api/auth/register", json={"email": "u@x.com", "name": "U", "password": "short"}).status_code == 422)
    check("register bad email 422", R("POST", "/api/auth/register", json={"email": "nope", "name": "U", "password": "password123"}).status_code == 422)
    check("login ok", R("POST", "/api/auth/login", json={"email": "t@x.com", "password": "password123"}).status_code == 200)
    check("login bad 401", R("POST", "/api/auth/login", json={"email": "t@x.com", "password": "wrongpass1"}).status_code == 401)
    ws = d["workspaces"][0]["id"]; H = {"Authorization": "Bearer " + d["token"], "X-Workspace-Id": ws}
    check("me", R("GET", "/api/auth/me", H).json()["user"]["email"] == "t@x.com")
    check("me no token 401", R("GET", "/api/auth/me").status_code == 401)
    w2 = R("POST", "/api/auth/workspaces", H, json={"name": "W2"}); check("create workspace", w2.status_code == 201)
    # second user isolation
    d2 = R("POST", "/api/auth/register", json={"email": "o@x.com", "name": "O", "password": "password123"}).json()
    H2 = {"Authorization": "Bearer " + d2["token"], "X-Workspace-Id": d2["workspaces"][0]["id"]}
    check("cross-workspace 403", R("GET", "/api/conversations", {**H2, "X-Workspace-Id": ws}).status_code == 403)
    # --- conversations
    cv = R("POST", "/api/conversations", H, json={}).json(); cid = cv["id"]
    check("conv patch", R("PATCH", f"/api/conversations/{cid}", H, json={"title": "Hi", "pinned": True}).json()["title"] == "Hi")
    check("conv get", R("GET", f"/api/conversations/{cid}", H).status_code == 200)
    check("conv other user 404", R("GET", f"/api/conversations/{cid}", H2).status_code == 404)
    check("msg add", R("POST", f"/api/conversations/{cid}/messages", H, json={"content": "hello"}).status_code == 201)
    check("msg list", len(R("GET", f"/api/conversations/{cid}/messages", H).json()) == 1)
    # --- providers / secrets
    check("available has builtin", any(p["provider_id"] == "builtin" for p in R("GET", "/api/models/available", H).json()))
    p = R("POST", "/api/models/providers", H, json={"name": "Local", "kind": "ollama", "base_url": "http://localhost:11434"})
    check("provider create", p.status_code in (200, 201), p.text); pid = p.json().get("id")
    check("provider list", len(R("GET", "/api/models/providers", H).json()) >= 1)
    if pid:
        check("provider patch", R("PATCH", f"/api/models/providers/{pid}", H, json={"enabled": False}).status_code == 200)
        check("provider delete", R("DELETE", f"/api/models/providers/{pid}", H).status_code in (200, 204))
    check("secret put", R("PUT", "/api/settings/secrets/tavily_api_key", H, json={"value": "tvly-x"}).status_code in (200, 204))
    check("secret list", R("GET", "/api/settings/secrets", H).status_code == 200)
    check("secret delete", R("DELETE", "/api/settings/secrets/tavily_api_key", H).status_code in (200, 204))
    # --- chat (real DeepSeek call) + info stats
    r = R("POST", "/api/chat/stream", H, json={"conversation_id": cid, "provider_id": "builtin", "model": "deepseek-v4.1-flash-free", "content": "Say hi in 3 words"})
    ev = [l for l in r.text.splitlines() if l.startswith("event:")]
    check("chat stream ok", r.status_code == 200 and "event: chat.response.completed" in ev, r.text[:300])
    msgs = R("GET", f"/api/conversations/{cid}/messages", H).json()
    st = (msgs[-1].get("stats") or {}) if msgs else {}
    check("chat stats saved (ai_calls>=1, tokens)", st.get("ai_calls", 0) >= 1 and st.get("total_tokens", 0) > 0, str(st)[:200])
    check("chat other user 404", R("POST", "/api/chat/stream", H2, json={"conversation_id": cid, "provider_id": "builtin", "model": "x", "content": "y"}).status_code == 404)
    # --- rag
    r = R("POST", "/api/rag/documents", H, json={"title": "Policy", "text": "Refunds are processed within 14 days.\n\nOffice is in Berlin."})
    check("rag add", r.status_code == 201, r.text[:200]); did = r.json().get("id")
    check("rag list", len(R("GET", "/api/rag/documents", H).json()) == 1)
    s = R("POST", "/api/rag/search", H, json={"query": "how long do refunds take", "k": 3})
    check("rag search finds refund", s.status_code == 200 and "Refunds" in s.text, s.text[:200])
    check("rag isolation", R("POST", "/api/rag/search", H2, json={"query": "refunds"}).json() == [])
    if did: check("rag delete", R("DELETE", f"/api/rag/documents/{did}", H).status_code == 204)
    import io
    from reportlab.pdfgen import canvas
    buf = io.BytesIO(); cv_ = canvas.Canvas(buf); cv_.drawString(72, 750, "Warranty lasts two years for all devices."); cv_.save()
    for strat in ("paragraph", "fixed", "sentence", "markdown", "semantic"):
        r = R("POST", "/api/rag/upload", H, files={"file": ("w.pdf", buf.getvalue(), "application/pdf")}, data={"strategy": strat, "chunk_size": "300", "overlap": "30"})
        check(f"pdf upload strategy={strat}", r.status_code == 201 and r.json()["strategy"] == strat, r.text[:200])
    check("pdf searchable", "Warranty" in R("POST", "/api/rag/search", H, json={"query": "warranty period"}).text)
    check("bad strategy 400", R("POST", "/api/rag/upload", H, files={"file": ("a.txt", b"hello there", "text/plain")}, data={"strategy": "nope"}).status_code == 400)
    check("unsupported type 415", R("POST", "/api/rag/upload", H, files={"file": ("a.exe", b"x", "application/octet-stream")}).status_code == 415)
    check("corrupt pdf 422", R("POST", "/api/rag/upload", H, files={"file": ("bad.pdf", b"not a pdf", "application/pdf")}).status_code == 422)
    for fn in ("a.csv", "a.json", "a.md", "a.html"):
        check(f"upload {fn}", R("POST", "/api/rag/upload", H, files={"file": (fn, b"# T\n\nname,age\nbob,3" if fn != "a.json" else b'{"k":"v"}', "text/plain")}).status_code == 201)
    check("options", "semantic" in R("GET", "/api/rag/options", H).json()["strategies"])
    # --- multiple embedding models + chunk viewer
    from app.ai import embed as E_
    async def _fake_g(texts, model, ws, task): return E_._local_sync(texts, "BAAI/bge-small-en-v1.5")
    async def _fake_gm(ws): return [{"id": "google:gemini-embedding-001", "label": "Gemini Embedding 001"}]
    E_._google, E_.google_models = _fake_g, _fake_gm
    ids = [m["id"] for m in R("GET", "/api/rag/options", H).json()["embed_models"]]
    check("options list >=5 models incl google", len(ids) >= 5 and "google:gemini-embedding-001" in ids and "local:BAAI/bge-small-en-v1.5" in ids, str(ids))
    r1 = R("POST", "/api/rag/documents", H, json={"title": "G", "text": "The moon orbits the earth every 27 days.", "embed_model": "google:gemini-embedding-001"})
    check("ingest with google model", r1.status_code == 201 and r1.json()["embed_model"] == "google:gemini-embedding-001", r1.text[:200])
    r2 = R("POST", "/api/rag/documents", H, json={"title": "M", "text": "Photosynthesis converts light to energy.", "embed_model": "local:sentence-transformers/all-MiniLM-L6-v2"})
    check("ingest with MiniLM", r2.status_code == 201, r2.text[:200])
    check("bad embed model 400", R("POST", "/api/rag/documents", H, json={"title": "x", "text": "y z", "embed_model": "local:nope"}).status_code == 400)
    sr = R("POST", "/api/rag/search", H, json={"query": "how long is the lunar orbit"}).text
    check("search spans models (moon)", "moon" in sr, sr[:200])
    sr = R("POST", "/api/rag/search", H, json={"query": "how do plants make energy from light"}).text
    check("search spans models (photosynthesis)", "Photosynthesis" in sr, sr[:200])
    ch = R("GET", f"/api/rag/documents/{r1.json()['id']}/chunks", H)
    check("chunks endpoint", ch.status_code == 200 and ch.json()[0]["idx"] == 0 and "moon" in ch.json()[0]["text"])
    check("chunks other user 404", R("GET", f"/api/rag/documents/{r1.json()['id']}/chunks", H2).status_code == 404)
    # --- chat with RAG on
    R("POST", "/api/rag/documents", H, json={"title": "Policy", "text": "Refunds are processed within 14 days."})
    r = R("POST", "/api/chat/stream", H, json={"conversation_id": cid, "provider_id": "builtin", "model": "deepseek-v4.1-flash-free", "content": "How many days do refunds take according to my documents?", "rag": True})
    check("chat+rag ok", "event: chat.response.completed" in r.text, r.text[:300])
    last = [l for l in r.text.splitlines() if l.startswith("data:") and "stats" in l]
    cs = json.loads(last[-1][5:])["stats"] if last else {}
    check("chat stats include embedding + tool + judge calls", cs.get("embed_calls", 0) >= 1 and cs.get("tool_calls", 0) >= 1 and cs.get("ai_calls", 0) >= 2, str({k: v for k, v in cs.items() if k not in ("calls","tools","embeds","mcp")}))
    # --- mcp
    m = R("POST", "/api/mcp/servers", H, json={"name": "S", "transport": "streamable_http", "url": "https://example.com/mcp"})
    check("mcp create", m.status_code in (200, 201), m.text[:200]); sid = m.json().get("id")
    check("mcp list", R("GET", "/api/mcp/servers", H).status_code == 200)
    check("mcp executions", R("GET", "/api/mcp/executions", H).status_code == 200)
    if sid:
        check("mcp tools list", R("GET", f"/api/mcp/servers/{sid}/tools", H).status_code == 200)
        check("mcp patch", R("PATCH", f"/api/mcp/servers/{sid}", H, json={"description": "d"}).status_code == 200)
        check("mcp delete", R("DELETE", f"/api/mcp/servers/{sid}", H).status_code in (200, 204))
    # --- research (real DeepSeek via gateway fallback, Tavily stubbed)
    from app.providers import tavily as T_
    async def _fake_search(key, q, n=5, depth="basic"):
        return [{"title": "RAG overview", "url": "https://example.com/rag", "snippet": "Retrieval-augmented generation combines search with LLMs to ground answers.", "published": None}]
    T_.search = _fake_search
    R("PUT", "/api/settings/secrets/tavily_api_key", H, json={"value": "tvly-test"})
    rr = R("POST", "/api/research/stream", H, json={"topic": "retrieval augmented generation", "agents": 1, "style": "ieee"})
    check("research completes", "event: research.completed" in rr.text and "event: research.error" not in rr.text, rr.text[-400:])
    rid = [l for l in rr.text.splitlines() if "report_id" in l][0]; rid = json.loads(rid[5:])["report_id"]
    rep = R("GET", f"/api/research/{rid}", H).json()
    check("research report saved", rep["status"] == "completed" and len(rep["markdown"] or "") > 500, str(rep)[:200])
    st = rep.get("stats") or {}
    check("research stats (llm calls, tokens, tool calls)", st.get("ai_calls", 0) >= 5 and st.get("total_tokens", 0) > 0 and st.get("tool_calls", 0) >= 1, str(st)[:300])
    check("research used gateway model", "Orbit Gateway" in (rep.get("model") or ""), str(rep.get("model")))
    # --- research/dashboard/health/delete
    check("research list", R("GET", "/api/research", H).status_code == 200)
    ov = R("GET", "/api/dashboard/overview", H); check("dashboard", ov.status_code == 200, ov.text[:200])
    check("health", R("GET", "/api/health").json()["database"]["status"] == "operational")
    check("conv delete", R("DELETE", f"/api/conversations/{cid}", H).status_code == 200)
    check("conv gone 404", R("GET", f"/api/conversations/{cid}", H).status_code == 404)
print("\nFAILED:", fails if fails else "none"); sys.exit(1 if fails else 0)
