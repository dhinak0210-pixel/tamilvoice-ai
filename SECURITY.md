# Security Policy — TamilVoice AI

## 1. Private Audio & Secret Protection
- `.gitignore` and `.dockerignore` exclude `.env*`, `.venv/`, `data/private/`, `data/raw/`, `outputs/`, and audio extensions (`*.wav`, `*.mp3`, `*.flac`, `*.ogg`, `*.webm`, `*.m4a`).
- API logs record `request_id`, `duration_sec`, `processing_time_sec`, and `strategy` without raw transcripts or filenames.
- Client `400`/`503`/`500` responses sanitize internal paths (`/tmp/`, `/home/`) so filesystem details are logged server-side only.

## 2. Upload & Runtime Hardening
- **Extension & Magic-Byte Validation**: Enforces `.wav`, `.mp3`, `.ogg`, `.webm`, `.flac`, `.m4a` plus container header inspection (`RIFF/WAVE`, `fLaC`, `OggS`, `ID3`/MPEG, WebM, `ftyp` M4A) before decoding.
- **Size & Duration Limits**: 25 MB chunked upload cap (`413 FILE_TOO_LARGE`) and 300s duration cap with early PyAV sample-count abort against compressed audio decompression bombs.
- **Rate Limiting & Concurrency**: Per-IP rate limiting via `slowapi` (`10/minute` audio, `30/minute` text → `429`) and bounded concurrency semaphore (`MAX_CONCURRENT_INFERENCES=2`).
- **Optional Auth & Security Headers**: `TAMILVOICE_API_KEY` (`X-API-Key` verified with `hmac.compare_digest`), plus `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`, and `Content-Security-Policy`.
- **Container**: Non-root `appuser` (`uid=1000`), `no-new-privileges:true`, `tmpfs: [/tmp]`, `pip-audit -r requirements-prod.txt` clean (`0` known CVEs).
