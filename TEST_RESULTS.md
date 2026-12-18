# TamilVoice AI — Test Results

**Audit Date:** 2026-12-18  
**Python Environment:** `.venv/bin/python` (`Python 3.14.4`, `pytest 9.1.1`)

## 1. Automated Test Suites

### Non-Integration Suite (Unit + API + E2E)
- **Command:** `.venv/bin/python -m pytest -m "not integration" -v`
- **Result:** **PASS — `49 passed, 1 deselected in 23.46s`** (exit code `0`)
- **Coverage:**
  - `tests/test_api.py` (14 passed): `/api/health`, `/api/transcribe` (valid WAV, temp cleanup, `400` invalid ext, `400` empty, `413` >25 MB, `400` invalid model), `/api/translate/audio` (`cascade`, `whisper_direct`, `both`, `400` invalid strategy), `/api/translate/text` (valid, `422` blank, `503` unavailable), `/` static mount.
  - `tests/test_data.py` (10 passed): audio validation, 16 kHz mono resampling, Tamil NFC normalization, speaker-disjoint splitting, private recording upload guard, Common Voice TSV loader.
  - `tests/test_e2e.py` (7 passed): real audio decoding + FastAPI E2E across all 3 modes + live Uvicorn `curl -sf` smoke test.
  - `tests/test_finetune.py` (5 passed): `-100` label masking, Tamil NFC + `P*` normalization, WER/CER scoring, LoRA param count, config/`fp16` resolution.
  - `tests/test_speech.py` (8 passed): extension validation, stereo 44.1 kHz → 16 kHz mono resampling, empty/oversized/long rejection, `load_audio_bytes` + `save_wav`, chunking, YAML config, mocked `SpeechService`.
  - `tests/test_translation.py` (5 passed): YAML config, input validation, mocked strategy separation, real `facebook/nllb-200-distilled-600M` bilingual & audio→English integration.

### Speech Integration Test (Real Faster-Whisper CPU)
- **Command:** `.venv/bin/python -m pytest tests/test_speech.py -m integration -v`
- **Result:** **PASS — `1 passed, 8 deselected in 14.19s`** (`test_speech_service_real_faster_whisper_tiny_cpu`)

### Linter
- **Command:** `.venv/bin/python -m ruff check src/ scripts/ tests/`
- **Result:** **PASS — `All checks passed!`** (exit code `0`)

## 2. Live Browser & API Verification
- **Chrome UI (`http://127.0.0.1:8000/`)**: Verified `200 OK` on `/`, `/styles.css`, `/app.js`, `/api/health`; zero console errors; desktop (`1280x800`) and mobile (`375x812`) `hasHorizontalOverflow: false`; Dark/Light mode, Clear/Reset, Copy, and `.txt`/`.json` downloads verified.
- **Live 35.02s Tamil Voice Recording (`POST /api/translate/audio`, `model_size=tamilvoice-finetuned`, `strategy=cascade`)**: **PASS** in `64.64s` producing clean Tamil transcription and full English translation.
- **Microphone Recording**: **PARTIAL** (implemented via `MediaRecorder` in `frontend/app.js`; not tested with physical mic hardware in headless Linux).
