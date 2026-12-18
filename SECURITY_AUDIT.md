# TamilVoice AI — Security Audit

**Audit Date:** 2026-12-18

## 1. Secret & Credential Scan
- **Command:** `grep -rnE "(hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,})" src/ frontend/ configs/ scripts/ .github/ Dockerfile docker-compose.yml`
- **Result:** **PASS (`SECRET_SCAN_CLEAN`)** — 0 matches.
- **Gitignore & Dockerignore:** `.env`, `.env.*`, `.venv/`, `data/private/`, `data/raw/`, `outputs/`, and all audio extensions (`*.wav`, `*.mp3`, `*.flac`, `*.ogg`, `*.webm`, `*.m4a`) are excluded.

## 2. Input & Upload Hardening
- **Extension Allowlist:** `.wav`, `.mp3`, `.ogg`, `.webm`, `.flac`, `.m4a` (`400 INVALID_AUDIO_FORMAT` otherwise).
- **Size & Duration Limits:** Chunked 64 KB streaming read capped at `25 MB` (`413 FILE_TOO_LARGE`); `0` bytes rejected (`400 EMPTY_FILE`); audio capped at `300s` (`400 AUDIO_TOO_LONG`).
- **Path Traversal & Temp Cleanup:** Filenames sanitized with `Path(file.filename or "").name`; uploads processed inside `tempfile.TemporaryDirectory(prefix="tamilvoice_")` with `try ... finally: tmp_dir.cleanup()`.

## 3. Container & Logging Privacy
- **Non-Root Container:** `Dockerfile` creates `appuser` and switches `USER appuser` before `EXPOSE 8000` and `CMD`.
- **Log Privacy:** API logs record `request_id`, `duration_sec`, `processing_time_sec`, and `strategy` only—never raw transcripts or user filenames.
- **Known Gap for Production:** No built-in rate limiting, authentication, or HTTPS termination (intended for local/trusted-network use behind a reverse proxy if exposed).
