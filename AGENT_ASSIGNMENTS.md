# TamilVoice AI — Agent Assignments & File Ownership

To enable parallel development with **zero merge or edit conflicts**, every file and directory is assigned to a single owner agent. Agents MUST NOT edit files owned by another agent without coordinating through the Project Architect.

## Ownership Matrix

| Agent | Role | Owned Files & Directories | Interface / Dependencies |
|---|---|---|---|
| **Agent 1** | **Project Architect (Team Leader)** | `PROJECT_PLAN.md`, `ARCHITECTURE.md`, `TASKS.md`, `AGENT_ASSIGNMENTS.md`, `RISK_REGISTER.md`, `FINAL_AUDIT_REPORT.md` | Governs API contracts and cross-agent integration |
| **Agent 2** | **Speech AI & Dataset Engineer** | `src/tamilvoice/asr/__init__.py`, `src/tamilvoice/asr/whisper_service.py`, `src/tamilvoice/audio/__init__.py`, `src/tamilvoice/audio/preprocess.py`, `src/tamilvoice/data/__init__.py`, `src/tamilvoice/data/dataset.py`, `scripts/prepare_dataset.py`, `scripts/evaluate_asr.py`, `configs/asr_config.yaml` | Exposes `AudioPreprocessor` & `WhisperASRService` to Backend |
| **Agent 3** | **Translation AI Engineer** | `src/tamilvoice/translation/__init__.py`, `src/tamilvoice/translation/translator.py`, `scripts/evaluate_translation.py`, `configs/translation_config.yaml` | Exposes `TamilTranslatorService` to Backend |
| **Agent 4** | **Backend API Engineer** | `pyproject.toml`, `requirements.txt`, `src/tamilvoice/__init__.py`, `src/tamilvoice/config.py`, `src/tamilvoice/api/__init__.py`, `src/tamilvoice/api/schemas.py`, `src/tamilvoice/api/routes.py`, `src/tamilvoice/api/app.py` | Consumes Agent 2 & Agent 3 services; serves Agent 5 `frontend/` |
| **Agent 5** | **Frontend UI/UX Engineer** | `frontend/index.html`, `frontend/styles.css`, `frontend/app.js`, `frontend/assets/*` | Calls `/api/health`, `/api/transcribe`, `/api/translate/audio`, `/api/translate/text` |
| **Agent 6** | **DevOps, Security & QA Engineer** | `tests/*`, `Dockerfile`, `docker-compose.yml`, `.dockerignore`, `.gitignore`, `.github/workflows/*`, `README.md`, `SECURITY.md` | Tests all modules (with mocks in CI); packages & hardens deployment |

## Python Module Interface Contracts

### Agent 2 → Agent 4 (`src/tamilvoice/audio/preprocess.py` & `src/tamilvoice/asr/whisper_service.py`)
- `preprocess_audio(input_path: Path, output_dir: Path, max_duration_sec: int = 300) -> PreprocessedAudio`:
  - Returns dataclass/NamedTuple with `wav_path: Path`, `duration_sec: float`, `sample_rate: int = 16000`, `channels: int = 1`.
  - Raises `AudioValidationError(message, error_code, status_code)` on invalid format, empty audio, or duration > `max_duration_sec`.
- `WhisperASRService`:
  - `is_loaded(model_size: str | None = None) -> bool`
  - `transcribe(wav_path: Path, model_size: str = "small", beam_size: int = 5, vad_filter: bool = True) -> ASRResult`
  - `translate_direct(wav_path: Path, model_size: str = "small", beam_size: int = 5, vad_filter: bool = True) -> ASRResult`
  - `ASRResult` fields: `text: str`, `segments: list[ASRSegment]` (`id`, `start`, `end`, `text`), `language: str`, `duration_sec: float`, `model_used: str`.

### Agent 3 → Agent 4 (`src/tamilvoice/translation/translator.py`)
- `TamilTranslatorService`:
  - `is_loaded: bool` (property)
  - `model_name: str` (property)
  - `translate(text: str, source_lang: str = "ta", target_lang: str = "en") -> str`
  - `translate_batch(texts: list[str], source_lang: str = "ta", target_lang: str = "en") -> list[str]`
  - Raises `TranslationError(message, error_code, status_code)` on empty/oversized input or model failure.
