"""Test-only OpenAI-compatible server. Not part of product."""
import json, time
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
app = FastAPI()

@app.get("/v1/models")
def models(): return {"data": [{"id": "mock-1"}]}

@app.post("/v1/chat/completions")
def chat(body: dict):
    last = body["messages"][-1]["content"]
    def g():
        for w in f"Echo: {last}".split(" "):
            yield "data: " + json.dumps({"choices": [{"delta": {"content": w + " "}}]}) + "\n\n"; time.sleep(0.05)
        yield "data: " + json.dumps({"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 3}}) + "\n\n"
        yield "data: [DONE]\n\n"
    return StreamingResponse(g(), media_type="text/event-stream")
