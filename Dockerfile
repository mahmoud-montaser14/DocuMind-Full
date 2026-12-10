# DocuMind — all five problems in one FastAPI app + web UI.
# python:3.12-slim. Model weights are NOT baked in: the speech model
# (~500 MB) downloads on first transcription into $HF_HOME, and the
# LLM is configured at runtime via environment variables (see DEPLOY.md).
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    PORT=8000

# ffmpeg: ffprobe reads mp3 durations, and audio decoding falls back
# to it. curl: container healthcheck.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Base deps + the two problems with extra packages (audio ASR,
# study-agent LangGraph). Duplicates across the three files are
# harmless — pip installs each once. SepFormer (torch +
# speechbrain) is deliberately NOT installed: it is optional, the
# app works without it, and the default PyPI torch wheel is a
# multi-GB CUDA build. See src/problem2_audio/requirements.txt.
COPY requirements.txt .
COPY src/problem2_audio/requirements.txt problem2_audio-requirements.txt
COPY src/problem3_agent/requirements.txt problem3_agent-requirements.txt
RUN pip install --upgrade pip \
    && pip install -r requirements.txt \
    && pip install -r problem2_audio-requirements.txt \
    && pip install -r problem3_agent-requirements.txt

COPY . .

EXPOSE 8000

# Generous start period: the first request may load the speech model.
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${PORT:-8000}/health" || exit 1

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]
