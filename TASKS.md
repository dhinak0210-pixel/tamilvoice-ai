# TamilVoice AI — Task Backlog

## Legend
- `[x]` Done | `[/]` In Progress | `[ ]` Pending

## Phase 1: Architecture & Planning (Agent 1 — Project Architect)
- [x] Inspect workspace, Python 3.14.4 environment, installed packages, CPU/RAM/GPU, Docker, ffmpeg
- [x] Define frozen API contracts (`/api/health`, `/api/transcribe`, `/api/translate/audio`, `/api/translate/text`)
- [x] Create `PROJECT_PLAN.md`, `ARCHITECTURE.md`, `TASKS.md`, `AGENT_ASSIGNMENTS.md`, `RISK_REGISTER.md`, `ENVIRONMENT_SETUP.md`
- [x] Review all agent deliverables and author `FINAL_AUDIT_REPORT.md` & `FINAL_PROJECT_REPORT.md`

## Phase 2: Backend Core & Config (Full-Stack Engineer)
- [x] Create `pyproject.toml`, `requirements.txt`, and `.env.example` (pinned zero-budget dependencies)
- [x] Create `src/tamilvoice/__init__.py` and `src/tamilvoice/config.py` (settings/env vars for limits, models, device, CORS)
- [x] Create `src/tamilvoice/api/schemas.py` matching frozen API contracts
- [x] Create `src/tamilvoice/api/main.py` (`/api/health`, `/api/transcribe`, `/api/translate/audio`, `/api/translate/text`, static mount for `frontend/`, error handlers, temp cleanup)

## Phase 3: Speech Recognition, Fine-Tuning & Dataset Pipeline (Speech AI & Data Engineers)
- [x] Create `configs/model_config.yaml` and `configs/finetune_config.yaml` (Faster-Whisper `tiny`/`base`/`small`, `int8`, `cpu_threads`, VAD, PEFT LoRA)
- [x] Create `src/tamilvoice/audio/audio_processor.py` (validate format/size/duration, convert to 16 kHz mono WAV, safe temp cleanup)
- [x] Create `src/tamilvoice/asr/speech_service.py` and `src/tamilvoice/asr/finetune.py` (`transcribe`, `translate`, PEFT LoRA `Seq2SeqTrainer`)
- [x] Create `src/tamilvoice/data/data_pipeline.py`, `src/tamilvoice/data/validate_audio.py`, `configs/dataset_config.yaml`, `DATASET_CARD.md`, `data/README.md`
- [x] Create `scripts/evaluate_asr.py`, `scripts/finetune_whisper.py`, `reports/ASR_REPORT.md`, and `reports/FINETUNE_REPORT.md`

## Phase 4: Translation Pipeline (Translation AI Engineer)
- [x] Create `configs/translation_config.yaml` and `configs/bilingual_eval.json`
- [x] Create `src/tamilvoice/translation/translation_service.py` (`cascade`, `whisper_direct`, `both`, lazy loading & thread safety)
- [x] Evaluate open-source Tamil→English models in `TRANSLATION_MODEL_REPORT.md` (`facebook/nllb-200-distilled-600M`, `Helsinki-NLP`, `IndicTrans2`)
- [x] Create `scripts/evaluate_translation.py` and `reports/TRANSLATION_REPORT.md` (SacreBLEU + chrF + human review checklist)

## Phase 5: Web Frontend (Full-Stack Engineer)
- [x] Create `frontend/index.html` (semantic layout, 3 modes, file upload, mic recorder, separate Tamil & English result panels, inline SVG favicon, theme toggle, Clear/Reset)
- [x] Create `frontend/styles.css` (responsive mobile/desktop, Tamil Unicode font stack, Light/Dark mode theme)
- [x] Create `frontend/app.js` (MediaRecorder mic capture, Fetch API calls, audio playback, copy, `.txt`/`.json` download, Clear/Reset, theme persistence, error states)

## Phase 6: Testing, Security, Docker, CI & Git (DevOps, Security & QA Engineer)
- [x] Create `.gitignore` (protect `data/private/`, `outputs/`, `*.wav`, `*.mp3`, `*.webm`, `.env`, `__pycache__/`)
- [x] Create `tests/` (`test_api.py`, `test_data.py`, `test_speech.py`, `test_translation.py`, `test_finetune.py`, `test_e2e.py`)
- [x] Create `Dockerfile`, `.dockerignore`, and `docker-compose.yml` (slim Python + `ffmpeg` + `libsndfile1`, non-root `appuser`, healthcheck)
- [x] Create `.github/workflows/ci.yml` (`ruff` + `pytest` + secret scan on push/PR)
- [x] Create `SECURITY.md`, `README.md`, `REPRODUCE.md`, and initialize GitHub-ready `main` branch
