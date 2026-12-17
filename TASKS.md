# TamilVoice AI — Task Backlog

## Legend
- `[x]` Done | `[/]` In Progress | `[ ]` Pending

## Phase 1: Architecture & Planning (Agent 1 — Project Architect)
- [x] Inspect workspace, Python 3.14.4 environment, installed packages, CPU/RAM/GPU, Docker, ffmpeg
- [x] Define frozen API contracts (`/api/health`, `/api/transcribe`, `/api/translate/audio`, `/api/translate/text`)
- [x] Create `PROJECT_PLAN.md`, `ARCHITECTURE.md`, `TASKS.md`, `AGENT_ASSIGNMENTS.md`, `RISK_REGISTER.md`
- [ ] Review all agent deliverables and author `FINAL_AUDIT_REPORT.md`

## Phase 2: Backend Core & Config (Agent 4 — Backend API Engineer)
- [ ] Create `pyproject.toml` and `requirements.txt` (pinned zero-budget dependencies)
- [ ] Create `src/tamilvoice/__init__.py` and `src/tamilvoice/config.py` (Pydantic Settings / env vars for limits, models, device, CORS)
- [ ] Create `src/tamilvoice/api/schemas.py` matching frozen API contracts
- [ ] Create `src/tamilvoice/api/routes.py` (`/api/health`, `/api/transcribe`, `/api/translate/audio`, `/api/translate/text`)
- [ ] Create `src/tamilvoice/api/app.py` (FastAPI lifespan, static mount for `frontend/`, error handlers, temp cleanup)

## Phase 3: Speech Recognition & Dataset Pipeline (Agent 2 — Speech AI & Dataset Engineer)
- [ ] Create `configs/asr_config.yaml` (Faster-Whisper `tiny`/`base`/`small`, `int8`, `cpu_threads`, VAD params)
- [ ] Create `src/tamilvoice/audio/preprocess.py` (validate format/size/duration, convert to 16 kHz mono WAV, safe temp cleanup)
- [ ] Create `src/tamilvoice/asr/whisper_service.py` (`transcribe_tamil` + `translate_speech_direct` with `faster-whisper`)
- [ ] Create `src/tamilvoice/data/dataset.py` (Common Voice / FLEURS Tamil loader + speaker-disjoint splits)
- [ ] Create `scripts/prepare_dataset.py` and `scripts/evaluate_asr.py` (JiWER WER/CER + Tamil text normalization)

## Phase 4: Translation Pipeline (Agent 3 — Translation AI Engineer)
- [ ] Create `configs/translation_config.yaml` (model IDs, max tokens, batching, CPU memory limits)
- [ ] Create `src/tamilvoice/translation/translator.py` (Tamil→English translator with lazy loading & thread safety)
- [ ] Evaluate open-source Tamil→English models (`facebook/nllb-200-distilled-600M`, `Helsinki-NLP/opus-mt-dra-en`, `IndicTrans2` compatibility check)
- [ ] Create `scripts/evaluate_translation.py` (SacreBLEU + chrF2 + qualitative sample output)

## Phase 5: Web Frontend (Agent 5 — Frontend UI/UX Engineer)
- [ ] Create `frontend/index.html` (semantic layout, 3 modes, file upload, mic recorder, separate Tamil & English result panels)
- [ ] Create `frontend/styles.css` (responsive mobile/desktop, Tamil Unicode font stack, high-contrast accessible theme)
- [ ] Create `frontend/app.js` (MediaRecorder mic capture, Fetch API calls, audio playback, copy, `.txt`/`.json` download, error states)

## Phase 6: Testing, Security, Docker & CI (Agent 6 — DevOps, Security & QA Engineer)
- [ ] Create `.gitignore` (protect `data/private/`, `models/`, `*.wav`, `*.mp3`, `*.webm`, `.env`, `__pycache__/`)
- [ ] Create `tests/` (`test_health.py`, `test_audio_preprocess.py`, `test_asr_mock.py`, `test_translation_mock.py`, `test_api_integration.py`)
- [ ] Create `Dockerfile`, `.dockerignore`, and `docker-compose.yml` (slim Python + `ffmpeg` + `libsndfile1`, non-root user, healthcheck)
- [ ] Create `.github/workflows/ci.yml` (`ruff` + `pytest` on push/PR)
- [ ] Create `SECURITY.md` and `README.md` (setup, local run, Docker run, privacy guarantees, factual limitations)
