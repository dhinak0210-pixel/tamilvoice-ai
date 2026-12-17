---
name: docker-deployment
description: >-
  Guides containerizing TamilVoice AI with slim multi-stage Dockerfiles, .dockerignore, non-root
  users, ffmpeg/libsndfile audio dependencies, and healthchecks. Use when building, optimizing, or
  debugging local Docker or Docker Compose deployments for the ASR service.
---

# Docker Deployment (TamilVoice AI)

Package TamilVoice AI into small, secure, reproducible containers using official Docker best practices without paid cloud registries.

## Activation Conditions

Activate this skill when:
- Writing or updating `Dockerfile`, `.dockerignore`, or `docker-compose.yml`.
- Installing system audio libraries (`ffmpeg`, `libsndfile1`) inside containers.
- Debugging container build size, Hugging Face cache mounts, or container healthchecks.

## Workflow

1. **`.dockerignore` First**:
   - Exclude `.git`, `.venv`, `__pycache__`, `.env`, `data/private/`, `outputs/`, and `*.wav`/`*.mp3`/`*.flac` so private recordings and secrets never enter the Docker build context.
2. **Slim Base Image & System Audio Deps**:
   - Use `python:3.11-slim` (or official PyTorch CUDA runtime image only when GPU is required).
   - Install `ffmpeg` and `libsndfile1` with `--no-install-recommends` and clean `/var/lib/apt/lists/*`.
3. **Security & Cache Efficiency**:
   - Copy `pyproject.toml` / `requirements.txt` and install Python packages before copying `src/` for layer caching.
   - Create and switch to a non-root user (`appuser`) before `CMD`.
   - Mount Hugging Face cache (`-v hf_cache:/home/appuser/.cache/huggingface`) at runtime instead of baking multi-GB weights into the image.
4. **Healthcheck**:
   - Add a `HEALTHCHECK` hitting `/health` (using Python `urllib.request` so `curl` is not required in slim images).

## Commands

```bash
# Build local image
docker build -t tamilvoice-ai:local .

# Run container locally with persistent Hugging Face model cache
docker run --rm -p 8000:8000 \
  -v tamilvoice_hf_cache:/home/appuser/.cache/huggingface \
  tamilvoice-ai:local

# Verify container health
docker ps --format "table {{.Names}}\t{{.Status}}"
```

## Examples

### Zero-Budget `Dockerfile` Pattern

```dockerfile
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --shell /bin/bash appuser
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=appuser:appuser src/ ./src/
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

## Error Handling

- **`PermissionError` writing to `~/.cache/huggingface`**: Ensure `/home/appuser/.cache/huggingface` is owned by `appuser` or set `HF_HOME=/tmp/hf_cache`.
- **`LibsndfileError` / `ffmpeg` not found at runtime**: Verify `ffmpeg` and `libsndfile1` are installed in the final runtime stage, not only in a builder stage.

## Verification

- `docker build -t tamilvoice-ai:local .` succeeds without errors.
- Container starts, `GET http://127.0.0.1:8000/health` returns `200 OK`, and `docker exec ... whoami` outputs `appuser`.
