from __future__ import annotations

from dataclasses import asdict
from html import escape
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from core.config import Settings
from core.orchestrator import AgentOrchestrator

settings = Settings()
agent = AgentOrchestrator(settings)

app = FastAPI(title=settings.app_name, version="2.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    session_id: str = Field(default="default", min_length=1)
    message: str = Field(min_length=1, max_length=20_000)


def _render_home() -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>{escape(settings.app_name)}</title>
  <style>
    :root {{
      color-scheme: dark;
      --bg: #0b1020;
      --card: #121a33;
      --muted: #8fa3c8;
      --text: #e8efff;
      --accent: #7ea6ff;
      --border: #233055;
    }}
    body {{
      margin: 0; font-family: Inter, system-ui, sans-serif; background: radial-gradient(circle at top, #172146, #0b1020 55%); color: var(--text);
    }}
    .wrap {{ max-width: 980px; margin: 0 auto; padding: 32px 20px 56px; }}
    .hero {{ padding: 28px; background: rgba(18,26,51,.88); border: 1px solid var(--border); border-radius: 24px; box-shadow: 0 16px 40px rgba(0,0,0,.25); }}
    h1 {{ margin: 0 0 8px; font-size: 34px; }}
    p {{ color: var(--muted); line-height: 1.6; }}
    .grid {{ display: grid; gap: 16px; grid-template-columns: 1.3fr .7fr; margin-top: 18px; }}
    .panel {{ background: rgba(18,26,51,.9); border: 1px solid var(--border); border-radius: 24px; padding: 18px; }}
    textarea, input {{
      width: 100%; box-sizing: border-box; border-radius: 16px; border: 1px solid var(--border); background: #0b1020; color: var(--text); padding: 12px 14px; font-size: 15px;
    }}
    textarea {{ min-height: 120px; resize: vertical; }}
    button {{
      margin-top: 12px; border: 0; background: var(--accent); color: #081021; font-weight: 700; padding: 12px 16px; border-radius: 14px; cursor: pointer;
    }}
    pre {{
      white-space: pre-wrap; background: #0b1020; border: 1px solid var(--border); padding: 14px; border-radius: 18px; min-height: 220px; overflow:auto;
    }}
    .meta {{ font-size: 13px; color: var(--muted); }}
    @media (max-width: 800px) {{ .grid {{ grid-template-columns: 1fr; }} }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="hero">
      <h1>{escape(settings.app_name)}</h1>
      <p>FastAPI + persistent memory + planning + safe tools + optional remote LLM. The system stays online even without API keys.</p>
      <p class="meta">UI: root path • API: /chat • Docs: /docs • Health: /health</p>
    </div>

    <div class="grid">
      <div class="panel">
        <label>Session ID</label>
        <input id="session_id" value="default" />
        <div style="height:10px"></div>
        <label>Message</label>
        <textarea id="message" placeholder="Ask anything..."></textarea>
        <button onclick="sendMsg()">Run agent</button>
      </div>

      <div class="panel">
        <div class="meta">Response</div>
        <pre id="out">Ready.</pre>
      </div>
    </div>
  </div>

<script>
async function sendMsg() {{
  const session_id = document.getElementById('session_id').value || 'default';
  const message = document.getElementById('message').value || '';
  const out = document.getElementById('out');
  out.textContent = 'Working...';
  try {{
    const res = await fetch('/chat', {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify({{ session_id, message }})
    }});
    const data = await res.json();
    out.textContent = JSON.stringify(data, null, 2);
  }} catch (err) {{
    out.textContent = 'Error: ' + err;
  }}
}}
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
def home() -> HTMLResponse:
    return HTMLResponse(_render_home())


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "app": settings.app_name,
        "mode": "remote-llm" if settings.llm_api_url and settings.llm_api_key else "local-fallback",
        "data_dir": str(settings.data_dir),
    }


@app.post("/chat")
def chat(req: ChatRequest) -> dict[str, Any]:
    result = agent.handle_turn(req.session_id, req.message)
    return {
        "session_id": result.session_id,
        "user_message": result.user_message,
        "response": result.response,
        "plan": {
            "goal": result.plan.goal,
            "intent": result.plan.intent,
            "steps": result.plan.steps,
            "tools": result.plan.tools,
            "confidence": result.plan.confidence,
        },
        "tools": [asdict(tool) for tool in result.tools],
        "reflection": result.reflection,
    }


@app.get("/sessions/{session_id}/memory")
def session_memory(session_id: str, limit: int = 20) -> dict[str, Any]:
    items = agent.memory.recent(session_id, limit=max(1, min(limit, 100)))
    return {"session_id": session_id, "items": items, "count": len(items)}
