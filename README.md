# TamilVoice AI

Zero-cost, privacy-preserving local Tamil speech recognition and Tamil-to-English translation platform powered by **FastAPI**, **Faster-Whisper (CTranslate2 `int8`)**, and **MarianMT (`Helsinki-NLP/opus-mt-dra-en`)**.

## Features

- **Tamil Audio → Tamil Text** (`POST /api/transcribe`): `tamil-small` (`vasista22/whisper-tamil-small`, `apache-2.0`, CTranslate2 `int8`), `small`, `base`, `tiny` with VAD filtering.
- **Tamil Audio → English Text** (`POST /api/translate/audio`): `cascade` (Tamil ASR → English MT), `whisper_direct`, or `both` with strictly separated outputs.
- **Tamil Text → English Text** (`POST /api/translate/text`): Commercial-ready `Helsinki-NLP/opus-mt-dra-en` (`apache-2.0`) with thread-safe tokenization and token-length chunking.
- **Responsive Web UI** (`frontend/`): Drag-and-drop/file upload, browser `MediaRecorder` capture, audio playback, copy, `.txt`/`.json` export, Clear/Reset, and Light/Dark mode.
- **Production Hardening**: `/api/health`, `/api/ready`, `/metrics` (Prometheus), `slowapi` per-IP rate limiting, bounded concurrency semaphore, optional `X-API-Key` auth, HTTP security headers, magic-byte audio validation, and early PyAV sample-count abort.

## Architecture

```text
User Browser (HTTPS / Local)
   │
   ▼
FastAPI + Uvicorn (0.0.0.0:${PORT:-8000})
   ├── GET  /                    → Responsive Frontend (frontend/)
   ├── GET  /api/health          → Health & model status
   ├── GET  /api/ready           → Readiness probe (200 / 503)
   ├── GET  /metrics             → Prometheus metrics
   ├── POST /api/transcribe      → Faster-Whisper (tamil-small, int8, LRU max=1)
   ├── POST /api/translate/audio → Cascade / Whisper Direct / Both
   └── POST /api/translate/text  → Helsinki-NLP/opus-mt-dra-en (Apache-2.0)
```

## Verified Benchmarks (CPU-Only, AMD Ryzen 5 5625U)

- **ASR (`google/fleurs` `ta_in`, `test`, `N = 20`, `tamil-small`)**: WER = **`28.57%`**, CER = **`11.56%`**, avg latency = `18.22s/clip`, peak RSS = `989.63 MB`.
- **Translation (`configs/bilingual_eval.json`, `N = 15`, `Helsinki-NLP/opus-mt-dra-en`)**: SacreBLEU = **`25.53`**, chrF = **`52.13`**, avg latency = `0.29s/example`, peak RSS = `760.35 MB`.
- **Automated Tests**: `76 passed, 3 deselected` (`pytest -m "not integration" -v`), `ruff check` clean, `pip-audit -r requirements-prod.txt` (`No known vulnerabilities found`).

## Local Setup & Run

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pip install --no-deps -e .

# Start local server
.venv/bin/python -m uvicorn tamilvoice.api.main:app --host 127.0.0.1 --port 8000
```

## Docker Deployment

```bash
docker build -t tamilvoice-ai:prod .
docker compose up -d
curl -sf http://127.0.0.1:8000/api/ready
```

## Documentation Index

- Architecture & Hosting: [ARCHITECTURE.md](ARCHITECTURE.md), [docs/DEPLOYMENT_ARCHITECTURE.md](docs/DEPLOYMENT_ARCHITECTURE.md), [docs/FREE_HOSTING_COMPARISON.md](docs/FREE_HOSTING_COMPARISON.md)
- Deployment & CI/CD: [docs/DEPLOYMENT_GUIDE.md](docs/DEPLOYMENT_GUIDE.md), [docs/CI_CD_GUIDE.md](docs/CI_CD_GUIDE.md), [REPRODUCE.md](REPRODUCE.md)
- Security & Audit: [SECURITY.md](SECURITY.md), [docs/SECURITY_AUDIT.md](docs/SECURITY_AUDIT.md), [reports/MODEL_EVALUATION_REPORT.md](reports/MODEL_EVALUATION_REPORT.md)
