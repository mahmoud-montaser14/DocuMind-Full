# Deploying DocuMind

One FastAPI app serves all five problems plus the web UI (`web/`,
served at `GET /`). The language model is configured at runtime
through environment variables only — no key is ever baked into the
image or the UI.

## Run locally

```bash
uvicorn main:app --reload          # http://127.0.0.1:8000
```

Or the full stack (app + OmniRoute) with Docker Compose — see
`docker-compose.yml`. First create a `.env` next to it with:

```env
OMNIROUTE_INITIAL_PASSWORD=choose-a-strong-dashboard-password
OMNIROUTE_GATEWAY_KEY=<key created in the OmniRoute dashboard>
```

then `docker compose up --build`. The UI is at http://127.0.0.1:8000.

## Deploy on Railway

Railway is the recommended host: the app and the OmniRoute gateway
run as two services in one project.

### 1. The app service

1. In Railway, create a project from the repo (GitHub). Railway
   detects the `Dockerfile` and builds it (`railway.json` pins the
   Docker builder and the `/health` healthcheck).
2. Attach a volume to the service, mounted at `/app/data`, and set
   `HF_HOME=/app/data/hf-cache` — the speech model (~500 MB)
   downloads once on first transcription and then persists instead
   of re-downloading on every deploy.
3. Set the service variables (see below). Railway provides `$PORT`
   automatically; the container honours it.

### 2. The OmniRoute service

1. In the same Railway project, add a service from the
   [OmniRoute one-click template](https://railway.com/deploy/omniroute-openai-gateway)
   (official image `diegosouzapw/omniroute`, port 20128, persistent
   volume for `/app/data`).
2. Open its public domain, sign in with the generated
   `INITIAL_PASSWORD`, and change the password under
   Configuration → Security.
3. In the dashboard go to **Providers** and add a provider key
   (e.g. Gemini). Then open **API Keys** and create a gateway key.
4. Verify `https://<omniroute-domain>/v1/models` with that key.

### 3. Point the app at OmniRoute

In the **app** service variables, set:

| Variable | Value |
| --- | --- |
| `LLM_BASE_URL` | `https://<omniroute-domain>/v1` |
| `LLM_MODEL` | a model name, e.g. `gemini-3.5-flash-lite` |
| `LLM_API_KEY` | the gateway key created in the OmniRoute dashboard |

That is all three values the app needs — it already resolves them
this way (custom endpoint wins, then `OPENAI_API_KEY`, then
`LLM_API_KEY` → Gemini defaults).

**Fallback benefit (worth setting up in the OmniRoute dashboard):**
configure Gemini as the primary provider and OpenAI as a fallback
(if a key is added). When Gemini answers HTTP 429, OmniRoute routes
the request to the fallback instead of the app failing — the
quota exhaustion that blocked the live checks no longer kills the
app outright.

### Direct keys (no gateway)

If you would rather skip OmniRoute, set one of these on the app
service instead (never both `LLM_BASE_URL` and a direct key unless
you mean it — a custom endpoint wins):

| Variable | Value |
| --- | --- |
| `LLM_API_KEY` | a Gemini API key (default endpoint + `gemini-3.5-flash-lite`) |
| `OPENAI_API_KEY` | an OpenAI API key (default endpoint `https://api.openai.com/v1`, model `gpt-4o-mini` unless `LLM_MODEL` is set) |

With no key at all the app still runs: every problem has a
labelled no-key fallback (extractive answers, rule-based notes and
quizzes, rule-based simplification, rule-based extraction).

## What to expect on first deploy

- The build installs the full Python stack (FastAPI, faster-whisper,
  LangGraph, onnxruntime, scikit-learn) and ffmpeg — a few minutes.
- The first transcription downloads the faster-whisper `small`
  model (~500 MB) into `$HF_HOME`. Later transcriptions reuse it.
  Keep the volume attached or the download repeats after a redeploy.
- Uploads, voiceprints, audio jobs and tutor sessions live on disk
  (`uploads/`, `problem2_audio/job_store`,
  `problem2_audio/voiceprints`, `problem3_agent/sessions`). On
  Railway they persist only on an attached volume — without one
  they are lost on redeploy.
- `GET /health` reports `{"status": "ok", "llm_available": ...}` —
  use it to confirm the service and the LLM wiring after deploy.
