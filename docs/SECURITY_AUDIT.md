# Security Audit — TamilVoice AI

**Date:** 2026-12-18

- **Secret Scan:** `SECRET_SCAN_CLEAN` (0 hardcoded tokens/keys in `src/`, `frontend/`, `configs/`, `scripts/`, `.github/`, `Dockerfile`, `docker-compose.yml`).
- **Repository Hygiene:** `.gitignore` and `.dockerignore` exclude `.env*`, `.venv/`, `data/private/`, `data/raw/`, `outputs/`, and all audio extensions.
- **Upload & API Hardening:** Extension allowlist (`.wav`, `.mp3`, `.ogg`, `.webm`, `.flac`, `.m4a`), 25 MB chunked upload cap (`413`), 300s max duration (`400`), sanitized filenames (`Path(name).name`), `tempfile.TemporaryDirectory` cleanup in `finally`.
- **Container Security:** Non-root `appuser` in `Dockerfile`; no credentials baked into image layers.
- **Log Privacy:** Logs record `request_id`, `duration_sec`, `processing_time_sec`, and `strategy` without raw transcripts or filenames.
