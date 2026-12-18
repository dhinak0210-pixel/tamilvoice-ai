# Docker Guide — TamilVoice AI

## Build & Run

```bash
# Build local image
docker build -t tamilvoice-ai .

# Run standalone container
docker run --rm -p 8000:8000 tamilvoice-ai

# Or run with Docker Compose (persists Hugging Face model cache)
docker compose up -d
```

## Image Design
- **Base:** `python:3.11-slim` with `ffmpeg` and `libsndfile1`.
- **Security:** Runs as non-root `appuser`; `.dockerignore` excludes `.git/`, `.venv/`, `data/`, `outputs/`, `tests/`, `.env*`, and audio files.
- **Port & Healthcheck:** Respects `${PORT:-8000}` and includes `HEALTHCHECK` on `http://127.0.0.1:8000/api/health`.
