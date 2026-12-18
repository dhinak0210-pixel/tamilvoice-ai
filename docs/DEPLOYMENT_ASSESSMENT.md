# Deployment Assessment — TamilVoice AI

**Date:** 2026-12-18 | **Budget:** ₹0 / $0 (Strict Zero Cost)

## 1. Technology Stack & Entrypoint
- **Frontend:** Vanilla HTML5/CSS3/JS (`frontend/`) served at `/` by FastAPI `StaticFiles`.
- **Backend:** Python `3.14.4`, `FastAPI 0.162.0`, `Uvicorn 0.54.0` (`tamilvoice.api.main:app`).
- **AI Models:** Faster-Whisper (`tamilvoice-finetuned`, `tamil-small`, `small`, `base`, `tiny` via CTranslate2 `int8`) + `facebook/nllb-200-distilled-600M`.
- **Database:** None (stateless inference).

## 2. Resource Requirements & Blockers
- **Combined Peak RAM:** `~3.3 GB` RSS (`faster-whisper` + `nllb-200-distilled-600M` + PyTorch CPU).
- **Host / Free-Tier Blockers:**
  - Providers with `<= 512 MB` RAM (e.g., Render Free) cannot load both ML models without OOM.
  - Hugging Face Spaces requires `HF_TOKEN` auth (`LocalTokenNotFoundError` currently on host).
- **Recommended Zero-Cost Architecture:**
  - **GitHub + GitHub Actions + GitHub Pages** for source, CI/CD, and static frontend.
  - **Cloudflare Quick Tunnel** (`https://bathrooms-prison-overseas-rooms.trycloudflare.com`) for immediate live HTTPS full-stack inference, with **Hugging Face Spaces (Docker, 16 GB RAM Free)** as permanent cloud target once `HF_TOKEN` is set.
