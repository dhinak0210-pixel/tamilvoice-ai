# TamilVoice AI — System Architecture

## 1. System Overview & End-to-End Flow

```mermaid
flowchart LR
    U["User (Browser / Mic / Audio File)"] --> FE["Web Frontend (HTML/CSS/JS + MediaRecorder)"]
    FE -->|"HTTP Multipart / JSON"| BE["FastAPI Backend (Uvicorn + Pydantic)"]
    BE -->|"Upload / Recording"| AP["Audio Processing (16 kHz Mono WAV + VAD + Limits)"]
    AP -->|"16 kHz PCM"| ASR["Speech Recognition (Faster-Whisper int8, ta)"]
    ASR -->|"Tamil Text"| OUT_TA["Tamil Text Output"]
    ASR -->|"Tamil Text (Cascade)"| MT["Translation Engine (NLLB-200 / MT)"]
    AP -->|"Optional Whisper Direct"| ASR_TR["Whisper task=translate"]
    BE -->|"Text Input"| MT
    MT -->|"English Text"| OUT_EN["English Text Output"]
    ASR_TR -->|"English Text"| OUT_EN
    OUT_TA --> RI["Results Interface (Display, Playback, Copy, Download)"]
    OUT_EN --> RI
    RI --> U
```

## 2. Component Architecture

```mermaid
flowchart TD
    subgraph Client["Browser Client (frontend/)"]
        UI["index.html + styles.css"]
        JS["app.js (MediaRecorder, Fetch API, Audio Player, Export)"]
    end

    subgraph API["FastAPI Service (src/tamilvoice/api/)"]
        APP["app.py (Lifespan, Static Mount, CORS, Error Handlers)"]
        ROUTES["routes.py (/health, /transcribe, /translate/audio, /translate/text)"]
        SCHEMAS["schemas.py (Pydantic v2 Request/Response Models)"]
        CFG["config.py (Env Settings: Limits, Model IDs, Device)"]
    end

    subgraph Core["Inference & Audio Pipeline (src/tamilvoice/)"]
        AUDIO["audio/preprocess.py (ffmpeg/soundfile -> 16kHz Mono WAV, Duration Check, Temp Cleanup)"]
        ASR_SVC["asr/whisper_service.py (Faster-Whisper tiny/base/small, int8 CPU)"]
        MT_SVC["translation/translator.py (NLLB-200 / Helsinki / IndicTrans2)"]
    end

    subgraph Offline["Offline Data & Evaluation (src/tamilvoice/data/ & scripts/)"]
        DATA["data/dataset.py (Common Voice / FLEURS Tamil, Speaker-Disjoint Splits)"]
        EVAL_ASR["scripts/evaluate_asr.py (JiWER WER/CER + Tamil Normalization)"]
        EVAL_MT["scripts/evaluate_translation.py (SacreBLEU + chrF)"]
    end

    JS -->|"REST / Multipart"| ROUTES
    ROUTES --> SCHEMAS
    ROUTES --> AUDIO
    AUDIO --> ASR_SVC
    ASR_SVC --> MT_SVC
    ROUTES --> MT_SVC
    APP --> CFG
```

## 3. Environment & Hardware Baseline (Observed)
- **OS**: Linux
- **CPU**: AMD Ryzen 5 5625U with Radeon Graphics (6 cores, 12 threads)
- **RAM**: 12 GiB total (~6.1 GiB available), 4.0 GiB swap
- **GPU**: None (CPU-only `torch 2.14.1+cpu`)
- **Python**: `Python 3.14.4` (`venv` available)
- **Docker**: `29.1.3`
- **Audio Tools**: `ffmpeg` not installed on host (must be installed locally or bundled in Docker image)

## 4. Frozen API Contracts

All endpoints are served under `/api`, while `/` serves the static frontend (`frontend/index.html`).

### 4.1 `GET /api/health`
Returns service readiness, loaded models, device configuration, and upload limits.
```json
{
  "status": "ok",
  "asr_model": "small",
  "asr_loaded": true,
  "translation_model": "facebook/nllb-200-distilled-600M",
  "translation_loaded": false,
  "device": "cpu",
  "compute_type": "int8",
  "max_upload_mb": 25,
  "max_duration_sec": 300
}
```

### 4.2 `POST /api/transcribe`
- **Content-Type**: `multipart/form-data`
- **Fields**:
  - `file` (`UploadFile`, required): `.wav`, `.mp3`, `.ogg`, `.webm`, `.flac`, `.m4a`
  - `model_size` (`str`, optional, default `"small"`, enum: `"tiny" | "base" | "small"`)
  - `beam_size` (`int`, optional, default `5`, range `1..10`)
  - `vad_filter` (`bool`, optional, default `true`)
- **Response `200 OK` (`TranscribeResponse`)**:
```json
{
  "request_id": "550e8400-e29b-41d4-a716-446655440000",
  "mode": "transcribe",
  "language": "ta",
  "tamil_text": "...",
  "english_text": null,
  "segments": [
    { "id": 0, "start": 0.0, "end": 2.45, "text": "..." }
  ],
  "duration_sec": 2.45,
  "processing_time_sec": 1.12,
  "model_used": "faster-whisper-small"
}
```

### 4.3 `POST /api/translate/audio`
- **Content-Type**: `multipart/form-data`
- **Fields**:
  - `file` (`UploadFile`, required)
  - `strategy` (`str`, optional, default `"cascade"`, enum: `"cascade" | "whisper_direct" | "both"`)
  - `model_size` (`str`, optional, default `"small"`, enum: `"tiny" | "base" | "small"`)
  - `vad_filter` (`bool`, optional, default `true`)
- **Behavior**:
  - `cascade`: Runs Faster-Whisper (`language="ta"`, `task="transcribe"`) → Tamil text → Tamil-to-English MT → English text. Returns **both** `tamil_text` and `english_text`.
  - `whisper_direct`: Runs Faster-Whisper (`language="ta"`, `task="translate"`) → `english_text` (`tamil_text` is `null`).
  - `both`: Runs `cascade` + `whisper_direct`, returning `tamil_text`, `english_text` (cascade), and `whisper_direct_english`.
- **Response `200 OK` (`AudioTranslateResponse`)**:
```json
{
  "request_id": "550e8400-e29b-41d4-a716-446655440000",
  "mode": "translate_audio",
  "strategy": "cascade",
  "language": "ta",
  "tamil_text": "...",
  "english_text": "...",
  "whisper_direct_english": null,
  "segments": [
    { "id": 0, "start": 0.0, "end": 2.45, "tamil_text": "...", "english_text": "..." }
  ],
  "duration_sec": 2.45,
  "processing_time_sec": 2.34,
  "asr_model_used": "faster-whisper-small",
  "translation_model_used": "facebook/nllb-200-distilled-600M"
}
```

### 4.4 `POST /api/translate/text`
- **Content-Type**: `application/json`
- **Request (`TextTranslateRequest`)**:
```json
{
  "text": "வணக்கம், நீங்கள் எப்படி இருக்கிறீர்கள்?",
  "source_lang": "ta",
  "target_lang": "en"
}
```
- **Response `200 OK` (`TextTranslateResponse`)**:
```json
{
  "request_id": "550e8400-e29b-41d4-a716-446655440000",
  "mode": "translate_text",
  "source_lang": "ta",
  "target_lang": "en",
  "tamil_text": "வணக்கம், நீங்கள் எப்படி இருக்கிறீர்கள்?",
  "english_text": "Hello, how are you?",
  "processing_time_sec": 0.45,
  "translation_model_used": "facebook/nllb-200-distilled-600M"
}
```

### 4.5 Error Contract (`ErrorResponse`)
- `400 Bad Request`: `INVALID_AUDIO_FORMAT`, `EMPTY_FILE`, `INVALID_INPUT`, `INVALID_STRATEGY`
- `413 Content Too Large`: `FILE_TOO_LARGE`, `AUDIO_TOO_LONG`
- `503 Service Unavailable`: `MODEL_UNAVAILABLE`
- Body: `{"detail": "...", "error_code": "..."}`

## 5. Subsystem Designs

### 5.1 Frontend (`frontend/`)
- Vanilla HTML5, CSS3, ES6+ JavaScript (zero build step, zero paid CDN/framework).
- **Audio Input**: Drag-and-drop / file picker + `navigator.mediaDevices.getUserMedia` + `MediaRecorder` (`audio/webm` or `audio/ogg` fallback).
- **Modes**: Segmented control for `Transcribe (Tamil)`, `Speech → English`, and `Text → English`.
- **Outputs**: Separate, clearly labeled cards for **Tamil Transcription** and **English Translation**, plus segment timestamps, audio playback (`<audio>`), Copy button, and Download (`.txt` / `.json`).
- **Accessibility**: Semantic landmarks, ARIA live regions for transcription status, keyboard-navigable controls, high-contrast typography supporting Tamil Unicode (`Noto Sans Tamil` / system Tamil fonts).

### 5.2 Audio Processing & Privacy (`src/tamilvoice/audio/`)
- Validate file extension and magic bytes/header before decoding.
- Enforce `MAX_UPLOAD_MB` (default `25` MB) during upload streaming and `MAX_DURATION_SEC` (default `300` s) after decoding.
- Convert any supported audio to **16 kHz, mono, 16-bit PCM WAV** using `ffmpeg` (via `subprocess` with safe argument list, no `shell=True`) or `soundfile` for native WAV/FLAC.
- All temporary files created in a dedicated per-request `tempfile.TemporaryDirectory()` and deleted in a `try/finally` block immediately after inference.

### 5.3 Speech Recognition (`src/tamilvoice/asr/`)
- Engine: `faster-whisper` (CTranslate2 backend) with `device="cpu"`, `compute_type="int8"`, `cpu_threads` configurable (default `4`–`6` to leave headroom on 6-core Ryzen 5).
- Supported models: `tiny` (~75 MB), `base` (~145 MB), `small` (~484 MB, default for Tamil accuracy/speed balance).
- Lazy-loaded or lifespan-loaded singleton with thread-safe lock; `vad_filter=True` by default to skip silence and reduce hallucinations.

### 5.4 Translation (`src/tamilvoice/translation/`)
- Primary candidate: `facebook/nllb-200-distilled-600M` (`tam_Taml` → `eng_Latn`) via Hugging Face `transformers` (or `ctranslate2` int8 conversion if needed for RAM/speed).
- Alternative candidates to benchmark (Agent 3): `ai4bharat/indictrans2-indic-en-dist-200M` (if license/deps permit on Python 3.14) and `Helsinki-NLP/opus-mt-dra-en`.
- Lazy-loaded on first translation request (or configurable preload) so ASR-only startup stays fast and within 6 GiB available RAM.

### 5.5 Dataset & Evaluation (`src/tamilvoice/data/`, `scripts/`)
- Public datasets: Google `FLEURS` (`ta_in`) and Mozilla `Common Voice` Tamil (subject to verified dataset terms).
- Speaker-disjoint train/validation/test splitting (`GroupShuffleSplit` by `speaker_id` / `client_id`) to prevent speaker leakage.
- Metrics:
  - ASR: `jiwer` WER and CER with Unicode NFC normalization and Tamil punctuation stripping.
  - Translation: `sacrebleu` BLEU and chrF2, plus qualitative human review template.

### 5.6 Deployment & CI (`Dockerfile`, `.github/workflows/`)
- Multi-stage slim `python:3.12-slim` or `python:3.11-slim` Docker image (selected for broadest `ctranslate2`/`faster-whisper`/`torch` wheel compatibility) with `ffmpeg` and `libsndfile1`, non-root `appuser`, `HEALTHCHECK` calling `/api/health`.
- GitHub Actions CI: `ruff` lint/format check + `pytest` unit/integration tests with mocked ASR/MT models (no model downloads in CI).
