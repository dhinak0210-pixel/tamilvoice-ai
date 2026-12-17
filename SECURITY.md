# Security & Privacy Policy — TamilVoice AI

TamilVoice AI processes Tamil voice recordings and transcripts locally with a strict zero-budget, privacy-first design.

## 1. Private Recording Protection

- **Git & Docker Exclusions:** Raw and private audio directories (`data/private/`, `data/raw/`, `outputs/`) and audio file extensions (`*.wav`, `*.mp3`, `*.flac`, `*.ogg`, `*.webm`, `*.m4a`) are excluded in both `.gitignore` and `.dockerignore` so private recordings are never committed to version control or copied into Docker build contexts.
- **No Unintended Remote Uploads:** All ASR and translation inference runs locally. No audio or transcript is sent to paid third-party APIs, and `push_to_hub` is not enabled for private datasets.
- **Privacy-Safe Logging:** Application logs and CI/evaluation artifacts must not dump raw private transcripts, speaker identifiers, or local user directory paths containing PII.

## 2. Audio Upload Limits & Input Validation

The FastAPI backend (`src/tamilvoice/api/main.py` and `src/tamilvoice/audio/audio_processor.py`) enforces:
- **Maximum Upload Size:** `25 MB` (`MAX_UPLOAD_MB=25` default), streamed in chunks with size enforcement before decoding.
- **Maximum Audio Duration:** `300` seconds (`MAX_DURATION_SEC=300` default).
- **Allowed Audio Extensions:** `.wav`, `.mp3`, `.ogg`, `.webm`, `.flac`, `.m4a`.
- **Safe Temporary File Handling:** Uploaded audio is written to isolated temporary files and cleaned up in `try ... finally` blocks after inference completes.
- **CORS Restriction:** Local origins (`http://127.0.0.1:8000`, `http://localhost:8000`) are configured by default.

## 3. Container Hardening

- **Non-Root Execution:** The `Dockerfile` creates and switches to a dedicated non-root user (`appuser`) before starting `uvicorn`.
- **Minimal Base Image:** Uses `python:3.11-slim` with only required system audio libraries (`ffmpeg`, `libsndfile1`) and `--no-install-recommends`.
- **No Baked Secrets or Weights:** `.env` files are excluded from `.dockerignore`, and Hugging Face model weights are mounted at runtime via a volume (`tamilvoice_hf_cache:/home/appuser/.cache/huggingface`).

## 4. Zero-Secret Policy

- Never hardcode `HF_TOKEN`, API keys, or credentials in `src/`, `frontend/`, `configs/`, `scripts/`, or workflows.
- Pass optional credentials exclusively via environment variables at runtime.
- GitHub Actions CI (`.github/workflows/ci.yml`) runs an automated secret-pattern scan on every push and pull request.
- If a token is ever accidentally committed, revoke/rotate it immediately on the issuing platform and remove it from git history.
