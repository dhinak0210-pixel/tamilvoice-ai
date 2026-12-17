# Environment Setup & Hardware Audit

This document records the verified local development environment used to build and test **TamilVoice AI** under strict zero-budget constraints.

## 1. Verified Hardware & OS

| Component | Observed Specification |
| :--- | :--- |
| **OS** | Ubuntu Linux |
| **CPU** | AMD Ryzen 5 5625U (6 cores, 12 threads) |
| **RAM** | 12 GiB total (~6.1 GiB available at audit), 4.0 GiB swap |
| **GPU / CUDA** | None (CPU-only `torch 2.14.1+cpu`) |
| **Disk Space** | 468 GB NVMe (`~328 GB` free) |

## 2. Verified Software & Tooling

| Tool / Runtime | Version / Status |
| :--- | :--- |
| **Python** | `3.14.4` (`/usr/bin/python3` + `.venv`) |
| **PyTorch** | `2.14.1+cpu` |
| **FastAPI / Uvicorn** | `fastapi 0.162.0`, `uvicorn 0.54.0` |
| **Faster-Whisper** | `1.2.1` (`compute_type="int8"`, PyAV audio decoding) |
| **Transformers / PEFT** | `transformers`, `peft 0.22.0`, `accelerate 1.16.0`, `sentencepiece` |
| **Evaluation / QA** | `jiwer`, `sacrebleu`, `pytest 9.1.1`, `httpx 0.28.1`, `ruff` |
| **Docker** | `29.1.3` |
| **FFmpeg CLI** | Not installed on host OS (handled via PyAV locally; `ffmpeg` + `libsndfile1` installed inside `Dockerfile`) |
| **Ollama (Local LLMs)** | `/usr/local/bin/ollama` installed (`qwen2.5-coder:1.5b`, `qwen3:4b`, `gemma4:e2b`, `qwen2.5:7b` available for coding/helper tasks; specialized Whisper & NLLB-200 models are used for ASR/translation) |

## 3. Local Setup Steps

```bash
# 1. Create virtual environment inheriting system PyTorch/FastAPI or install fresh
python3 -m venv --system-site-packages .venv

# 2. Install Python dependencies and editable package
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install --no-deps -e .

# 3. Copy example environment variables (optional)
cp .env.example .env

# 4. Run non-integration test suite & linter
.venv/bin/python -m pytest -m "not integration" -v
.venv/bin/python -m ruff check src/ scripts/ tests/

# 5. Start local web application
.venv/bin/python -m uvicorn tamilvoice.api.main:app --host 127.0.0.1 --port 8000
```
