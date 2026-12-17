---
name: python-engineering
description: >-
  Guides Python 3.10+ engineering for TamilVoice AI using type hints, dataclasses or Pydantic,
  virtual environments, ruff linting/formatting, and clean modular structure. Use when creating,
  refactoring, or reviewing Python modules, CLI scripts, or package configurations in the project.
---

# Python Engineering (TamilVoice AI)

Follow official Python (`docs.python.org/3/`) standards for clean, maintainable, zero-budget local Python development.

## Activation Conditions

Activate this skill when:
- Creating new Python packages, modules, or CLI entrypoints.
- Refactoring existing `.py` files, adding type annotations, or configuring `pyproject.toml`.
- Resolving dependency, virtual environment, or linting/formatting issues.

## Workflow

1. **Environment Setup**:
   - Use Python 3.10+ with an isolated virtual environment (`.venv`).
   - Pin dependencies in `pyproject.toml` or `requirements.txt` using open-source packages only.
2. **Code Structure & Typing**:
   - Use `from __future__ import annotations` where helpful and full PEP 484/585/604 type hints (`list[str]`, `Path | None`).
   - Prefer `pathlib.Path` over `os.path` for cross-platform file handling.
   - Use `dataclasses` or `pydantic` for configuration and structured payloads; avoid raw nested dicts for domain objects.
   - Use `logging` (module-level `logger = logging.getLogger(__name__)`) instead of `print()` in library code.
3. **Zero-Budget & Privacy Guardrails**:
   - Never hardcode API keys, Hugging Face tokens (`HF_TOKEN`), or private audio paths. Load secrets via `os.environ` or `.env` (excluded in `.gitignore`).
   - Avoid paid third-party SDKs or telemetry wrappers.
4. **Lint & Format**:
   - Run `ruff check` and `ruff format` before considering any Python change complete.

## Commands

```bash
# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install project in editable mode with dev tools
pip install -e ".[dev]"

# Lint and format with ruff
ruff check src/ tests/
ruff format --check src/ tests/
```

## Examples

### Typed Configuration Dataclass with `pathlib`

```python
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TranscriptionConfig:
    model_id: str = "openai/whisper-small"
    language: str = "ta"
    task: str = "transcribe"
    device: str = "cpu"
    output_dir: Path = Path("outputs")
```

## Error Handling

- **`ModuleNotFoundError` / wrong interpreter**: Verify `which python3` points to `.venv/bin/python3` and reinstall with `pip install -e .`.
- **`ruff` lint/format failures**: Run `ruff check --fix src/ tests/` and `ruff format src/ tests/`, then re-run checks without `--fix` to confirm clean output.
- **Unicode / Tamil UTF-8 issues**: Always open text files with `encoding="utf-8"` (`Path.read_text(encoding="utf-8")`) to preserve Tamil script (`தமிழ்`).

## Verification

- `python3 -m py_compile` succeeds on all modified `.py` files.
- `ruff check src/ tests/` and `ruff format --check src/ tests/` exit with code `0`.
- `pytest` passes with no regressions.
