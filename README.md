# CrewAI Project API

FastAPI service exposing ten CrewAI projects rebuilt from the original Colab
notebooks as JSON endpoints. Projects 1-4 are Crews (Agent/Task/Crew); projects
5-10 are Flows (Flow with @start/@listen/@router). The Gemini LLM key is loaded
from `.env` (never hardcoded).

## Local setup

Requires Python 3.11.

### Windows (PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
# edit .env and set GEMINI_API_KEY
python app.py
# or
uvicorn app:app --port 8000
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# edit .env and set GEMINI_API_KEY
python app.py
# or
uvicorn app:app --port 8000
```

Open `http://127.0.0.1:8000/docs` to inspect schemas and submit requests.

## Routes

| Route | Method | Input fields | Result |
|-------|--------|--------------|--------|
| `/agent1` | POST | `topic` | Edited Markdown blog post |
| `/agent2` | POST | `competitor_urls` (1-3 HTTPS URLs) | Hierarchical competitor + SWOT report |
| `/agent3` | POST | `transcript` | Meeting summary, actions, decisions |
| `/agent4` | POST | `csv_text` | Pandas statistics + reviewed findings report |
| `/agent5` | POST | `ticket` | Category, priority, support resolution |
| `/agent6` | POST | `resume_text`, `job_description` | Score, decision, summary or rejection email |
| `/agent7` | POST | `title`, `body`, optional `docs_url` | Issue label + triage response |
| `/agent8` | POST | `article_url` or `article_text` | LinkedIn post, six-tweet thread, newsletter |
| `/agent9` | POST | `name`, `website` | Lead score, action, profile, email draft |
| `/agent10` | POST | `topic`, `audience`, optional `draft`, `decision`, `feedback` | Draft / revision / final report |

`GET /` returns service info; `GET /health` returns `{status: "ok"}`.

Generated outputs are saved to the `artifacts/` folder and the artifact path is
included in each response.

## Sample JSON requests

### 1 - Blog Post Crew
```json
POST /agent1
{"topic": "The rise of remote work"}
```

### 2 - Competitor Analysis Crew
```json
POST /agent2
{"competitor_urls": ["https://example-competitor-a.com", "https://example-competitor-b.com"]}
```

### 3 - Meeting Notes Crew
```json
POST /agent3
{"transcript": "Thanks everyone for joining. Action: Sarah to draft the proposal by Friday. Decision: launch next month."}
```

### 4 - Data Report Crew
```json
POST /agent4
{"csv_text": "date,revenue,region\n2024-01-01,1000,US\n2024-01-02,1200,EU\n"}
```

### 5 - Customer Support Flow
```json
POST /agent5
{"ticket": "I cannot reset my password and I am locked out of my account."}
```

### 6 - Resume Screening Flow
```json
POST /agent6
{"resume_text": "...", "job_description": "..."}
```

### 7 - Bug Triage Flow
```json
POST /agent7
{"title": "Login fails on mobile", "body": "Tapping submit shows a 500 error on iOS Safari.", "docs_url": "https://docs.example.com/api/login"}
```

### 8 - Content Repurposing Flow
```json
POST /agent8
{"article_text": "Paste article text here..."}
```
or
```json
POST /agent8
{"article_url": "https://example.com/article"}
```

### 9 - Lead Qualification Flow
```json
POST /agent9
{"name": "Acme Corp", "website": "https://acme.example.com"}
```

### 10 - Approval Report Flow (two-call protocol)
Call 1 - create a draft:
```json
POST /agent10
{"topic": "Quarterly security review", "audience": "engineering"}
```
Returns `{"status": "awaiting_review", "draft": "..."}`.

Call 2 - approve:
```json
POST /agent10
{"topic": "Quarterly security review", "audience": "engineering", "draft": "<draft from call 1>", "decision": "approved"}
```
Returns `{"status": "published", "final_report": "..."}`.

Call 2 - revise:
```json
POST /agent10
{"topic": "Quarterly security review", "audience": "engineering", "draft": "<draft from call 1>", "decision": "revise", "feedback": "Add more detail on encryption."}
```
Returns `{"status": "awaiting_review", "draft": "<revised>"}`.

## Error handling

- `400` - invalid input (validation failure)
- `500` - unexpected error, including LLM failures after retries

LLM calls are retried up to 3 times on temporary errors (503 / rate limit /
quota / timeout).

## Test checklist

From `http://127.0.0.1:8000/docs`:

- [ ] `GET /` returns service info
- [ ] `GET /health` returns `{status: "ok"}`
- [ ] `/agent1` returns `{"project": 1, "result": {"blog_post": "...", "artifact": "..."}}`
- [ ] `/agent2` returns `{"project": 2, "result": {"report": "...", "artifact": "..."}}`
- [ ] `/agent3` returns `{"project": 3, "result": {"meeting_notes": "...", "artifact": "..."}}`
- [ ] `/agent4` returns `{"project": 4, "result": {"stats": {...}, "report": "...", "artifacts": {...}}}`
- [ ] `/agent5` returns `{"project": 5, "result": {"category": "...", "priority": "...", "resolution": "...", "artifact": "..."}}`
- [ ] `/agent6` returns `{"project": 6, "result": {"score": N, "decision": "...", "summary"|"rejection_email": "...", "artifact": "..."}}`
- [ ] `/agent7` returns `{"project": 7, "result": {"label": "...", "comment": "...", "artifact": "..."}}`
- [ ] `/agent8` returns `{"project": 8, "result": {"linkedin": "...", "twitter_thread": "...", "newsletter": "...", "artifact": "..."}}`
- [ ] `/agent9` returns `{"project": 9, "result": {"score": "...", "action": "...", "profile": "...", "email_draft": "...", "artifact": "..."}}`
- [ ] `/agent10` call 1 returns `awaiting_review` + draft; call 2 with `approved` returns `published` + final_report
- [ ] Invalid body (e.g. missing `topic`) returns `400`
- [ ] Missing `GEMINI_API_KEY` returns `503`
