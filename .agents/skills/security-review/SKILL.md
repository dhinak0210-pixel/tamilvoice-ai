---
name: security-review
description: >-
  Guides security and privacy reviews for TamilVoice AI, focusing on protecting private Tamil voice
  recordings, preventing secret leaks, validating audio uploads, and hardening FastAPI and Docker
  configs. Use when reviewing code, PRs, configs, or data pipelines for security and privacy risks.
---

# Security Review (TamilVoice AI)

Protect private voice recordings, credentials, and inference endpoints across the TamilVoice AI lifecycle.

## Activation Conditions

Activate this skill when:
- Reviewing new endpoints, file upload handlers, dataset scripts, or Dockerfiles.
- Auditing `.gitignore`, `.env` handling, logging statements, or Hugging Face Hub upload scripts.
- Preparing the repository for sharing or deployment.

## Workflow

1. **Private Recording Protection**:
   - Verify raw/private audio directories (e.g., `data/raw/`, `data/private/`, `*.wav`, `*.mp3`, `*.flac`) are listed in `.gitignore` and `.dockerignore`.
   - Confirm Hugging Face `push_to_hub` calls default to `private=True` or are disabled for private datasets.
   - Ensure logs never dump raw transcripts, speaker identifiers, or full audio file paths containing usernames/PII.
2. **Secrets & Credentials**:
   - Scan for hardcoded `HF_TOKEN`, API keys, or passwords. Require environment variables (`os.environ["HF_TOKEN"]`).
3. **Upload & Input Validation (FastAPI / CLI)**:
   - Enforce maximum upload size (e.g., 25 MB), allowed MIME types/extensions (`.wav`, `.flac`, `.mp3`, `.ogg`), and safe filename handling (`Path(filename).name`, never unsanitized path joins).
   - Clean up temporary uploaded audio files in `try ... finally` blocks.
4. **Dependency & Container Hardening**:
   - Ensure Docker containers run as a non-root user and do not bake `.env` or private data into image layers.

## Commands

```bash
# Quick secret & private-data pattern check
grep -rnE "(hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|SECRET_KEY|PASSWORD)" src/ configs/ || true

# Check git status for accidental audio or .env tracking
git status --short
```

## Examples

### Safe Temporary Upload Handling

```python
import tempfile
from pathlib import Path

ALLOWED_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg"}


def validate_audio_filename(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported audio format: {suffix}")
    return suffix
```

## Error Handling

- **Private audio tracked by git**: Remove from index immediately with `git rm --cached <file>` and add pattern to `.gitignore`.
- **Token accidentally committed**: Rotate/revoke the token on Hugging Face / GitHub immediately; do not rely solely on a follow-up commit.

## Verification

- No secrets, tokens, or private audio files are present in tracked files or container build contexts.
- Upload handlers enforce size/type limits and clean up temporary files.
- `push_to_hub` / external network calls are absent or explicitly gated for private data.
