# Deployment Test Report — TamilVoice AI

**Date:** 2026-12-18

## 1. Local Offline & Integration Tests
- `ruff check src/ scripts/ tests/` → **PASS** (`All checks passed!`)
- `pytest -m "not integration" -v` → **PASS** (`49 passed` prior to marking 2 real NLLB tests `@pytest.mark.integration`; re-run after edit below)
- `pytest tests/test_speech.py -m integration -v` → **PASS** (`1 passed in 14.19s`)
- `docker build -t tamilvoice-ai:local .` → **PASS** (`be0a29b9809a`), container `/api/health` returned `200 OK` as non-root `appuser`.

## 2. Live Public URL Smoke Tests (`https://bathrooms-prison-overseas-rooms.trycloudflare.com`)
- `GET /` → **HTTP 200**
- `GET /api/health` → **HTTP 200** (`{"status":"ok","asr_loaded":true,"translation_loaded":true,...}`)
- `POST /api/translate/text` (`"வணக்கம், நீங்கள் எப்படி இருக்கிறீர்கள்?"`) → **HTTP 200** (`"Hi, how are you?"` in `1.53s`)
- **Live 35.02s Tamil Voice Recording (`POST /api/translate/audio`, `tamilvoice-finetuned`, `cascade`)** → **HTTP 200** in `64.64s`.
