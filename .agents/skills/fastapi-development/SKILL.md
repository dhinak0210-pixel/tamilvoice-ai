---
name: fastapi-development
description: >-
  Guides building FastAPI inference services for TamilVoice AI with Pydantic schemas, lifespan
  model loading, audio upload validation, and uvicorn. Use when creating or updating REST API
  endpoints for Tamil speech transcription and health checks.
---

# FastAPI Development (TamilVoice AI)

Build fast, type-safe, zero-budget local REST APIs for Tamil speech transcription using official FastAPI (`fastapi.tiangolo.com`) and `uvicorn`.

## Activation Conditions

Activate this skill when:
- Creating or modifying FastAPI routes (`/health`, `/transcribe`), Pydantic response models, or `lifespan` model loaders.
- Handling `UploadFile` audio uploads, temporary file cleanup, or CORS/size-limit middleware.

## Workflow

1. **Model Loading via `lifespan`**:
   - Load the Whisper processor and model once in FastAPI's `@asynccontextmanager async def lifespan(app: FastAPI)` and store on `app.state`, never per-request.
2. **Input Validation & Privacy**:
   - Validate `UploadFile.filename` extension (`.wav`, `.flac`, `.mp3`, `.ogg`) and enforce a byte size limit (e.g., 25 MB) before running inference.
   - Write uploaded bytes to a `tempfile.NamedTemporaryFile(delete=False)` and delete it in a `finally:` block so private voice recordings are never persisted on disk.
   - Never log the transcribed Tamil text or filename PII at `INFO` level in production.
3. **Sync vs Async**:
   - Define CPU/GPU-bound transcription endpoints as `def` (not `async def`) or offload to `run_in_threadpool` so FastAPI's event loop is not blocked.
4. **Structured Responses**:
   - Return typed Pydantic `BaseModel` schemas (`text`, `language`, `model_id`, `duration_s`).

## Commands

```bash
# Run local FastAPI dev server
uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload

# Test health endpoint
curl -s http://127.0.0.1:8000/health

# Test transcription endpoint with a local WAV file
curl -s -X POST http://127.0.0.1:8000/transcribe \
  -F "file=@sample_ta.wav"
```

## Examples

### Lifespan & Safe Audio Upload Endpoint

```python
from contextlib import asynccontextmanager
from pathlib import Path
import tempfile
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

MAX_BYTES = 25 * 1024 * 1024
ALLOWED_EXTS = {".wav", ".flac", ".mp3", ".ogg"}


class TranscriptionResponse(BaseModel):
    text: str
    language: str
    model_id: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model_id = "openai/whisper-small"
    # Load model/pipeline here
    yield


app = FastAPI(title="TamilVoice AI", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/transcribe", response_model=TranscriptionResponse)
def transcribe(file: UploadFile = File(...)) -> TranscriptionResponse:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTS:
        raise HTTPException(status_code=400, detail="Unsupported audio format")

    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="Audio file too large")

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(data)
            tmp_path = Path(tmp.name)
        # Run ASR on tmp_path
        text = ""
        return TranscriptionResponse(text=text, language="ta", model_id=app.state.model_id)
    finally:
        if tmp_path and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
```

## Error Handling

- **Event loop freezes during transcription**: Change `async def transcribe` to `def transcribe` (FastAPI runs sync routes in a threadpool) or use `starlette.concurrency.run_in_threadpool`.
- **422 Unprocessable Entity on `/transcribe`**: Ensure the form field name in `curl -F "file=@..."` matches the parameter name `file: UploadFile = File(...)`.

## Verification

- `TestClient(app)` tests pass for `/health` (`200`), invalid extension (`400`), oversized file (`413`), and valid synthetic audio (`200`).
- Temporary audio files are removed after request completion.
