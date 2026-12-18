# TamilVoice AI — Deployment Guide

## 1. Local Python Deployment (Zero-Budget CPU)

```bash
# 1. Create and activate virtual environment
python3 -m venv --system-site-packages .venv

# 2. Install dependencies & editable package
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install --no-deps -e .

# 3. Start local web server
.venv/bin/python -m uvicorn tamilvoice.api.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/` in your browser.

## 2. Local Docker Deployment

```bash
# Build image (includes ffmpeg, libsndfile1, non-root appuser)
docker build -t tamilvoice-ai:local .

# Run with Docker Compose (persists Hugging Face cache)
docker compose up -d

# Verify health endpoint
curl -sf http://127.0.0.1:8000/api/health
```

- **Verified:** `docker build -t tamilvoice-ai:local .` succeeded (`be0a29b9809a`); container `/api/health` returned `HTTP 200` as non-root `appuser`.

## 3. GitHub Actions CI

- Configured in [.github/workflows/ci.yml](.github/workflows/ci.yml) (runs `ruff check`, `pytest -m "not integration"`, and secret scan on `push`/`pull_request` to `main`/`master`).
- Note: Verified locally; remote GitHub Actions execution triggers upon pushing to GitHub.
