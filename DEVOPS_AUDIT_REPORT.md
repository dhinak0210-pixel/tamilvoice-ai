# DevOps Audit Report — TamilVoice AI

**Date:** 2026-12-18  
**Budget:** Strict Zero Cost

## 1. Inspected Stack
- **Frontend:** Vanilla HTML5 / CSS3 / ES6 JS (`frontend/index.html`, `styles.css`, `app.js`) served by FastAPI `StaticFiles` at `/`.
- **Backend:** Python `3.14.4`, `FastAPI 0.162.0`, `Uvicorn 0.54.0` (`src/tamilvoice/api/main.py`).
- **AI Models:** Faster-Whisper (`tamilvoice-finetuned`, `tamil-small`, `small`, `base`, `tiny` via CTranslate2 `int8`) + `facebook/nllb-200-distilled-600M` (~3.3 GB combined peak RSS).
- **Database:** None (stateless inference).
- **Containerization:** `Dockerfile` (`python:3.11-slim`, `ffmpeg`, `libsndfile1`, non-root `appuser`, `HEALTHCHECK`, `${PORT:-8000}`), `.dockerignore`, `docker-compose.yml`.
- **CI/CD:** `.github/workflows/ci.yml`, `deploy-frontend.yml`, `deploy-backend.yml`, `security.yml`.
