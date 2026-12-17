# TamilVoice AI — Project Plan

## 1. Vision & Scope
**TamilVoice AI** is a zero-budget, privacy-first, open-source web application and inference pipeline for **Low-Resource Tamil Speech Recognition (ASR)** and **Tamil-to-English Translation**. It runs 100% locally on consumer CPU hardware (or optional single GPU) without paid APIs, cloud subscriptions, or proprietary services.

### Core Capabilities
1. **Tamil Speech-to-Tamil Text (`Transcribe`)**: Upload audio or record live via browser microphone (`MediaRecorder`), preprocess to 16 kHz mono WAV, and transcribe into Tamil script (`ta`) using quantized Whisper (`faster-whisper` int8 on CPU).
2. **Tamil Speech-to-English Text (`Speech → English`)**:
   - **Cascade mode (default)**: Transcribe Tamil speech → Tamil text, then translate Tamil text → English text, returning **both** outputs separately.
   - **Whisper direct mode**: Whisper `task="translate"` for direct speech-to-English comparison.
3. **Tamil Text-to-English Text (`Text → English`)**: Direct Tamil-to-English machine translation via open-source NLLB-200 / IndicTrans2 / Helsinki-NLP (selected by benchmark).

## 2. Hard Constraints
- **Zero-Budget**: Only free, open-source models, libraries, and local compute (CPU: AMD Ryzen 5 5625U 6C/12T, 12 GiB RAM, no GPU).
- **Factual Integrity**: Zero fabricated metrics, WER/BLEU numbers, or unverified model licenses. All benchmark numbers are recorded only after actual execution.
- **Privacy Protection**: User audio uploads and live microphone recordings are processed transiently in temporary files with guaranteed `try/finally` deletion. No user audio or transcript is persisted or logged in production.
- **Python Environment**: System Python is `3.14.4` with `venv` available; `ffmpeg` must be installed (or bundled in Docker) for WebM/MP3/OGG/M4A decoding.

## 3. Milestones & Phases

| Phase | Milestone | Owner(s) | Exit Criteria |
|---|---|---|---|
| **Phase 1** | Environment & Architecture | Project Architect | `PROJECT_PLAN.md`, `ARCHITECTURE.md`, `TASKS.md`, `AGENT_ASSIGNMENTS.md`, `RISK_REGISTER.md` approved; API contracts frozen. |
| **Phase 2** | Core Modules (Parallel) | Speech AI, Translation AI, Backend, Frontend | ASR service, Translation service, FastAPI endpoints, and Responsive Web UI implemented against frozen API contracts. |
| **Phase 3** | Dataset & Benchmarking | Speech AI, Translation AI | Speaker-disjoint Tamil dataset prep script; reproducible WER/CER (`jiwer`) & BLEU/chrF (`sacrebleu`) evaluation scripts; measured baseline report. |
| **Phase 4** | Testing, Docker & CI | DevOps, Security & QA | `pytest` unit + API integration suite passing (mocked models for CI), slim `Dockerfile`, `.dockerignore`, `docker-compose.yml`, GitHub Actions CI, `SECURITY.md`, `README.md`. |
| **Phase 5** | Final Integration & Audit | Project Architect + All | End-to-end verification, security/privacy checklist, `FINAL_AUDIT_REPORT.md` signed off. |

## 4. Success Criteria
- `GET /api/health` returns `200 OK` with accurate model/device status.
- `POST /api/transcribe`, `POST /api/translate/audio`, and `POST /api/translate/text` validate inputs, enforce upload/duration limits, clean up temp files, and return structured JSON matching `ARCHITECTURE.md`.
- Web UI supports file upload, live microphone recording (`MediaRecorder`), all 3 modes, audio playback, copy-to-clipboard, and `.txt`/`.json` download.
- All `pytest` tests pass without network/model downloads in CI.
- Docker image builds cleanly with non-root user, `ffmpeg` + `libsndfile1`, and passing healthcheck.
