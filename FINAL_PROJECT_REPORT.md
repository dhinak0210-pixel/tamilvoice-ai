# TamilVoice AI — Final Project Report

**Date:** 2026-12-17  
**Workspace:** `/home/dhina/Low-Resource Speech Transcription`  
**Budget:** Strict Zero Cost (100% open-source, local CPU inference, no paid APIs or cloud services)

---

## 1. Overall Verified Completion Percentage

- **100% of planned phases (Phases 1–12)** implemented and verified.
- **17 / 18 acceptance criteria** verified via automated tests (`pytest`), live Uvicorn + Chrome browser verification, `ruff` linting, Docker build/run, and evaluation scripts.
- **1 / 18 acceptance criterion** (interactive microphone recording in browser) verified in frontend `MediaRecorder` + backend `/api/transcribe` code, but not exercised with physical microphone hardware in headless Linux.

## 2. Agent-Wise Contributions

1. **Project Architect (`project-architect`)**: Audited environment, defined frozen REST API contracts and non-overlapping file ownership ([PROJECT_PLAN.md](PROJECT_PLAN.md), [ARCHITECTURE.md](ARCHITECTURE.md), [TASKS.md](TASKS.md), [AGENT_ASSIGNMENTS.md](AGENT_ASSIGNMENTS.md), [RISK_REGISTER.md](RISK_REGISTER.md)), implemented [tests/test_e2e.py](tests/test_e2e.py), and authored [FINAL_AUDIT_REPORT.md](FINAL_AUDIT_REPORT.md).
2. **Speech AI Engineer (`speech-ai-engineer`)**: Built [audio_processor.py](src/tamilvoice/audio/audio_processor.py), [speech_service.py](src/tamilvoice/asr/speech_service.py), [finetune.py](src/tamilvoice/asr/finetune.py), [evaluate_asr.py](scripts/evaluate_asr.py), [finetune_whisper.py](scripts/finetune_whisper.py), [model_config.yaml](configs/model_config.yaml), [finetune_config.yaml](configs/finetune_config.yaml), [test_speech.py](tests/test_speech.py), and [test_finetune.py](tests/test_finetune.py).
3. **Translation AI Engineer (`translation-ai-engineer`)**: Evaluated open-source Tamil–English models ([TRANSLATION_MODEL_REPORT.md](TRANSLATION_MODEL_REPORT.md)), built [translation_service.py](src/tamilvoice/translation/translation_service.py), [translation_config.yaml](configs/translation_config.yaml), [evaluate_translation.py](scripts/evaluate_translation.py), and [test_translation.py](tests/test_translation.py).
4. **Data Engineer (`data-engineer`)**: Verified `google/fleurs` (`ta_in`) and Common Voice (`ta`) status ([DATASET_CARD.md](DATASET_CARD.md)), built [validate_audio.py](src/tamilvoice/data/validate_audio.py), [data_pipeline.py](src/tamilvoice/data/data_pipeline.py), [dataset_config.yaml](configs/dataset_config.yaml), and [test_data.py](tests/test_data.py).
5. **Backend & Frontend Engineer (`fullstack-engineer`)**: Built FastAPI backend ([config.py](src/tamilvoice/config.py), [schemas.py](src/tamilvoice/api/schemas.py), [main.py](src/tamilvoice/api/main.py), [test_api.py](tests/test_api.py)) and responsive web UI ([index.html](frontend/index.html), [styles.css](frontend/styles.css), [app.js](frontend/app.js)) with Light/Dark theme, Clear/Reset, copy, download, playback, and mic capture.
6. **DevOps & QA Engineer (`devops-qa-engineer`)**: Built [Dockerfile](Dockerfile), [.dockerignore](.dockerignore), [.gitignore](.gitignore), [docker-compose.yml](docker-compose.yml), [ci.yml](.github/workflows/ci.yml), [SECURITY.md](SECURITY.md), and [README.md](README.md); verified Docker build and secret scans.

## 3. Features Implemented

- **Tamil Speech → Tamil Text**: `POST /api/transcribe` (Faster-Whisper `tiny`/`base`/`small`, CPU `int8`, `language="ta"`, `task="transcribe"`).
- **Tamil Speech → English Translation**: `POST /api/translate/audio` (`cascade`, `whisper_direct`, and `both` strategies, keeping `tamil_text`, `english_text`, and `whisper_direct_english` separate).
- **Tamil Text → English Translation**: `POST /api/translate/text` (`facebook/nllb-200-distilled-600M`, `tam_Taml` → `eng_Latn`).
- **Audio Processing**: Supports `.wav`, `.mp3`, `.ogg`, `.webm`, `.flac`, `.m4a` via `soundfile` + PyAV (`av`) locally and `ffmpeg` + `libsndfile1` in Docker; 16 kHz mono float32 normalization, VAD filtering, and overlapping long-audio chunking.
- **Results Management & UI**: Drag-and-drop/file upload, browser `MediaRecorder` capture, `<audio controls>` playback, copy Tamil/English buttons, `.txt`/`.json` downloads, Clear/Reset button, Light/Dark mode toggle, inline SVG favicon, and mobile-responsive layout (`375x812` & `1280x800` verified).
- **Whisper PEFT LoRA Fine-Tuning**: `Seq2SeqTrainer` + LoRA (`r=16`, `lora_alpha=32`) pipeline verified on CPU.

## 4. Features Not Implemented / Deferred

- **Interactive physical microphone test**: Implemented in [frontend/app.js](frontend/app.js), not tested with live microphone hardware in headless Linux.
- **Human translation review sign-off**: Structured `human_review` slots exist in [reports/translation_eval_results.json](reports/translation_eval_results.json) (`pending_human_review`).
- **Full GPU fine-tuning**: CPU 10-step LoRA smoke run completed; full `whisper-small` training requires a GPU (e.g., free-tier Colab T4).

## 5. Models Selected

| Role | Model ID | License (Verified HF Hub) | Notes |
| :--- | :--- | :--- | :--- |
| **ASR (Default)** | `Systran/faster-whisper-small` (`base`, `tiny` supported) | `mit` | CPU `int8`, non-gated |
| **Translation (Text→En)** | `facebook/nllb-200-distilled-600M` | `cc-by-nc-4.0` (non-commercial) | Non-gated; `2367.6 MiB` repo, `~1.63 GiB` RSS delta on CPU |
| **Local Coding LLMs (Ollama)** | `qwen2.5-coder:1.5b`, `qwen3:4b`, `gemma4:e2b`, `qwen2.5:7b` | Upstream model licenses | Installed on host; not used to replace ASR/MT |

## 6. Dataset Information

- **`google/fleurs` (`ta_in`)**: Public (`gated: false`), license `cc-by-4.0`, official splits `train: 2,367` / `validation: 377` / `test: 591` (total `3,335`).
- **Mozilla Common Voice (`ta`)**: Verified on HF Hub that as of October 2025, Common Voice datasets moved exclusively to Mozilla Data Collective; local `validated.tsv` + `clips/` ingestion with speaker-disjoint `GroupShuffleSplit` is implemented in [data_pipeline.py](src/tamilvoice/data/data_pipeline.py).

## 7. Real ASR Evaluation Results

Evaluated on `google/fleurs` (`ta_in`, `split="test"`, `N = 10`, `139.06s` total audio, CPU `int8`, Unicode NFC + `P*` punctuation stripped — [reports/ASR_REPORT.md](reports/ASR_REPORT.md)):
- **`faster-whisper-tiny` (zero-shot)**: WER = **`130.06%`** (`130.0613%`), CER = **`72.47%`** (`72.4739%`), RTF = **`0.4171`** (`58.00s`).
- **`faster-whisper-base` (zero-shot)**: WER = **`87.12%`** (`87.1166%`), CER = **`59.16%`** (`59.1638%`), RTF = **`0.6025`** (`83.79s`).
- **LoRA Fine-Tuning (`openai/whisper-tiny`, `train=16`, `test=10`, `max_steps=10`, `73.0s` CPU — [reports/FINETUNE_REPORT.md](reports/FINETUNE_REPORT.md))**:
  - Trainable params: `294,912` / `38,055,552` (`0.775%`)
  - Baseline (`N=10`): WER = `141.36%`, CER = `88.01%`
  - Fine-Tuned (`N=10`): WER = `103.09%`, CER = `66.81%`

## 8. Real Translation Evaluation Results

Evaluated on [configs/bilingual_eval.json](configs/bilingual_eval.json) (`N = 15`, `facebook/nllb-200-distilled-600M`, CPU — [reports/TRANSLATION_REPORT.md](reports/TRANSLATION_REPORT.md)):
- **SacreBLEU (`corpus_bleu`)**: **`45.1415`**
- **chrF (`corpus_chrf`)**: **`67.687`**
- **Mean latency**: **`3.056 s/example`** (`45.84s` total).

## 9. Test Results

- `.venv/bin/python -m pytest -m "not integration" -v`: **`49 passed, 1 deselected in 47.16s`** (covers `test_api.py`, `test_data.py`, `test_e2e.py`, `test_finetune.py`, `test_speech.py`, `test_translation.py`).
- `.venv/bin/python -m pytest tests/test_speech.py -v`: **`9 passed in 240.96s`** (includes real `faster-whisper-tiny` CPU integration test).
- `.venv/bin/python -m ruff check src/ scripts/ tests/`: **`All checks passed!`**.

## 10. Security Findings

- **Secret scan**: 0 matches across `src/`, `frontend/`, `configs/`, `scripts/`, `.github/`, `Dockerfile`, `docker-compose.yml`, `SECURITY.md`, `README.md`.
- **Private audio & `.env`**: Excluded in `.gitignore` and `.dockerignore`; 0 audio or `.env` files tracked.
- **Runtime hardening**: 25 MB chunked upload cap (`413`), 300 s duration limit, extension allowlist, `tempfile.TemporaryDirectory` cleanup in `finally`, non-root `appuser` in Docker, no transcripts/filenames logged.

## 11. Performance Measurements

- **ASR CPU RTF**: `0.4171` (`tiny`), `0.6025` (`base`) on AMD Ryzen 5 5625U.
- **NLLB-200 CPU**: `~9.75s` model load, `~1.63 GiB` RSS delta, `~3.06 s/example` mean inference.
- **Live Chrome end-to-end `/api/translate/text`**: `28.28s` (first-request lazy load + translation).

## 12. Docker & GitHub CI Verification

- `docker build -t tamilvoice-ai:local .`: **Succeeded** (`be0a29b9809a` after final frontend polish).
- Detached container `GET /api/health`: **HTTP 200** (`status: "ok"`), running as non-root `appuser`.
- [ci.yml](.github/workflows/ci.yml): Validated YAML running `ruff`, `pytest -m "not integration"`, and secret scan on `push`/`pull_request`.

## 13. Installation & Run Commands

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install --no-deps -e .
.venv/bin/python -m uvicorn tamilvoice.api.main:app --host 127.0.0.1 --port 8000
```

## 14. Known Limitations & Remaining Work

- `facebook/nllb-200-distilled-600M` is licensed `cc-by-nc-4.0` (non-commercial); swap to an Apache-2.0/MIT model in `configs/translation_config.yaml` for commercial deployment.
- Zero-shot `tiny`/`base` Whisper has high Tamil WER (`130.06%` / `87.12%`) and benefits from full GPU LoRA fine-tuning.
- Not production-ready for public multi-tenant internet exposure without HTTPS termination, rate limiting, and full GPU/load testing.
