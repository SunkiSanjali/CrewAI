# CREWAI Project API

FastAPI service exposing ten CrewAI projects as JSON endpoints: sequential and hierarchical Crews, parallel tasks, structured CSV analysis, and routed Flows. Generated artifacts are returned in API responses and are not written to application files.

## Local Setup

Requires Python 3.11.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:GEMINI_API_KEY = "your-gemini-api-key"
uvicorn app:app --reload
```

Open `http://127.0.0.1:8000/docs` to inspect schemas and submit requests. The API key must be set in the process environment; it is never stored in this project.

## Routes

| Route | Input fields | Result |
|---|---|---|
| `POST /agent/1` | `topic` | Edited Markdown blog post |
| `POST /agent/2` | `competitor_urls` (1-3 HTTP(S) URLs) | Hierarchical competitor and SWOT report |
| `POST /agent/3` | `transcript` | Meeting summary, actions, and decisions |
| `POST /agent/4` | `csv_text` | Pandas statistics and reviewed findings |
| `POST /agent/5` | `ticket` | Category, priority, and support resolution |
| `POST /agent/6` | `resume_text`, `job_description` | Score, decision, and summary or rejection email |
| `POST /agent/7` | `title`, `body`, optional `docs_url` | Issue label and triage response |
| `POST /agent/8` | `article_text` or `article_url` | LinkedIn post, six-tweet thread, and newsletter |
| `POST /agent/9` | `name`, `website` | Lead score, action, profile, and email draft |
| `POST /agent/10` | `topic`, `audience`, optional `draft`, `decision`, `feedback` | Draft/revision or final report |

`GET /` returns service information and `GET /health` returns the health status. For `/agent/10`, call once without `draft` to receive a draft with `awaiting_review`; call again with that draft and `decision` set to `revise` (also provide `feedback`) or `approved`.

## Render Deployment

- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `uvicorn app:app --host 0.0.0.0 --port $PORT`
- **Environment Variables:** `GEMINI_API_KEY` = your Gemini API key; `PYTHON_VERSION` = `3.11.9`

Live URL: `https://<your-render-service>.onrender.com`
