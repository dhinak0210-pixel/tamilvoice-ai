# TamilVoice AI

Zero-budget, local-first **Tamil Speech-to-Text (ASR)** and **Tamil-to-English Translation** service built with `faster-whisper`, `facebook/nllb-200-distilled-600M`, FastAPI, and a vanilla HTML/CSS/JavaScript web interface.

## Features

- **Tamil Speech Recognition (`/api/transcribe`):** Local CPU `int8` inference using `faster-whisper` (`tiny`, `base`, `small`) with VAD filtering and 30 s chunking for long audio.
- **Tamil-to-English Audio Translation (`/api/translate-audio`):** Supports `cascade` (Tamil Whisper ASR -> NLLB-200), `whisper_direct` (Whisper translate task), and `both` strategies.
- **Tamil-to-English Text Translation (`/api/translate-text`):** Local CPU translation via `facebook/nllb-200-distilled-600M` (`tam_Taml` -> `eng_Latn`).
- **Audio Standardization:** Automatic decoding and resampling to `16 kHz` mono `16-bit PCM WAV` with upload size (`25 MB`) and duration (`300 s`) validation.
- **Web UI:** Lightweight static frontend served directly by FastAPI at `/` with microphone recording and file upload.
- **Health Endpoint (`/api/health`):** Reports service readiness, model configuration, and upload limits.

## Zero-Budget Constraints

- Runs completely offline on CPU (designed for consumer hardware such as AMD Ryzen 5 / 12 GiB RAM) with `int8` Whisper quantization and lazy model loading.
- Zero paid cloud APIs, zero paid GPU instances, and zero paid MLOps/registry services.
- Models are cached locally in `~/.cache/huggingface` (or mounted via Docker volume).

## Repository Structure

```text
├── configs/
│   ├── bilingual_eval.json        # 15-pair Tamil-English evaluation set
│   ├── dataset_config.yaml        # Dataset prep & split settings
│   ├── model_config.yaml          # ASR & audio processing defaults
│   └── translation_config.yaml    # NLLB-200 translation defaults
├── frontend/                      # Static web UI (HTML/CSS/JS)
├── reports/
│   ├── ASR_REPORT.md              # Held-out Tamil ASR benchmark report
│   └── TRANSLATION_REPORT.md      # Bilingual Tamil->English eval report
├── scripts/
│   ├── evaluate_asr.py            # WER/CER evaluation on google/fleurs ta_in
│   └── evaluate_translation.py    # SacreBLEU/chrF evaluation script
├── src/tamilvoice/
│   ├── api/                       # FastAPI app & Pydantic schemas
│   ├── asr/                       # faster-whisper SpeechService
│   ├── audio/                     # Audio validation, decoding & chunking
│   ├── data/                      # FLEURS & Common Voice dataset pipeline
│   ├── translation/               # NLLB-200 TamilTranslatorService
│   └── config.py                  # YAML + env configuration loader
├── tests/                         # Offline unit & e2e pytest suite
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
└── SECURITY.md
```

## Local Setup & Run

### Prerequisites

- Python `3.10+` (tested with `3.11`)
- System packages: `ffmpeg`, `libsndfile1`

### Installation

```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install --no-deps -e .
```

### Start the Server

```bash
.venv/bin/uvicorn tamilvoice.api.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser, or check `http://127.0.0.1:8000/api/health`.

## Testing, Linting & Evaluation

```bash
# Run offline unit & e2e tests (skips real ML model downloads)
.venv/bin/python -m pytest -m "not integration" -v

# Lint with Ruff
.venv/bin/ruff check src/ scripts/ tests/

# Run ASR evaluation (requires network on first run to stream google/fleurs & download weights)
.venv/bin/python scripts/evaluate_asr.py --models tiny base --limit 10

# Run translation evaluation (requires network on first run to download NLLB-200)
.venv/bin/python scripts/evaluate_translation.py
```

## Docker Deployment

### Build & Run Locally

```bash
# Build local image
docker build -t tamilvoice-ai:local .

# Run with persistent Hugging Face cache volume
docker run --rm -p 8000:8000 \
  -v tamilvoice_hf_cache:/home/appuser/.cache/huggingface \
  tamilvoice-ai:local
```

### Docker Compose

```bash
docker compose up --build
```

Verify health:

```bash
curl -sf http://127.0.0.1:8000/api/health
```

## Observed Evaluation Results

All metrics below are directly observed from the evaluation scripts and logged in [`reports/ASR_REPORT.md`](reports/ASR_REPORT.md) and [`reports/TRANSLATION_REPORT.md`](reports/TRANSLATION_REPORT.md).

### Tamil ASR (`google/fleurs`, `ta_in`, `test` split, `N = 10`, `139.06 s` audio, CPU `int8`)

| Model ID | N | WER (%) | CER (%) | Inference Time (s) | RTF |
| --- | ---: | ---: | ---: | ---: | ---: |
| `faster-whisper-tiny` | 10 | 130.06% | 72.47% | 57.9969 | 0.4171 |
| `faster-whisper-base` | 10 | 87.12% | 59.16% | 83.7900 | 0.6025 |

### Tamil-to-English Translation (`configs/bilingual_eval.json`, `N = 15`, CPU `float32`)

| Model | SacreBLEU | chrF | Mean Latency / Example |
| --- | ---: | ---: | ---: |
| `facebook/nllb-200-distilled-600M` | 45.1415 | 67.687 | 3.056 s |

## Models, Datasets & Licenses

- **Project Code (`tamilvoice`):** `MIT` (see `pyproject.toml`).
- **ASR Models (`Systran/faster-whisper-*` / OpenAI Whisper):** Verify upstream model card license on Hugging Face Hub before commercial redistribution.
- **Translation Model (`facebook/nllb-200-distilled-600M`):** `cc-by-nc-4.0` (non-commercial, verified on Hugging Face Hub).
- **Google FLEURS (`google/fleurs`, `ta_in`):** `cc-by-4.0` (Creative Commons Attribution 4.0 International, verified on Hugging Face Hub).
- **Mozilla Common Voice (`ta`):** Hosted via [Mozilla Data Collective](https://datacollective.mozillafoundation.org); verify active license and usage terms directly at download time.
