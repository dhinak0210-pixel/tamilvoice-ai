---
name: pytest-testing
description: >-
  Guides unit, integration, and regression testing for TamilVoice AI using pytest with fixtures,
  monkeypatch, temporary paths, and synthetic audio tensors. Use when writing tests, fixing failing
  test suites, or verifying ASR, API, and dataset pipelines without downloading large models.
---

# Pytest Testing (TamilVoice AI)

Ensure fast, deterministic, offline-capable test suites using official `pytest` patterns (`docs.pytest.org`).

## Activation Conditions

Activate this skill when:
- Adding unit or integration tests under `tests/`.
- Testing audio preprocessing, Whisper inference wrappers, WER calculation, or FastAPI endpoints.
- Debugging failing tests or setting up CI test commands.

## Workflow

1. **Test Isolation & Zero-Budget Speed**:
   - Never download multi-gigabyte Hugging Face models or hit paid external APIs in unit tests.
   - Use `tmp_path` for temporary files/audio artifacts and `monkeypatch` / `unittest.mock` for model pipelines.
   - Generate tiny synthetic waveforms with `torch.zeros((1, 16000))` or `numpy` for 1-second 16 kHz audio fixtures.
2. **Privacy Protection**:
   - Never commit or reference real private Tamil voice recordings in `tests/fixtures/`. Use synthetic sine waves or silence tensors.
3. **API & Metrics Testing**:
   - Use `fastapi.testclient.TestClient` to test FastAPI routes without starting a live server.
   - Test Tamil UTF-8 normalization and WER edge cases (empty reference/hypothesis, punctuation, mixed Tamil-English).
4. **Run & Inspect**:
   - Execute `pytest` with verbose output and fail-fast during debugging.

## Commands

```bash
# Run full test suite
pytest -v

# Run a single test file or keyword filter
pytest tests/test_wer.py -v
pytest -k "tamil" -v

# Run with coverage (if pytest-cov is installed)
pytest --cov=src --cov-report=term-missing
```

## Examples

### Synthetic 16 kHz Audio Fixture

```python
import numpy as np
import pytest


@pytest.fixture
def sample_audio_16k() -> tuple[np.ndarray, int]:
    """Return 1 second of synthetic mono audio at 16 kHz."""
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    waveform = 0.01 * np.sin(2 * np.pi * 440.0 * t)
    return waveform, sr
```

## Error Handling

- **Tests hang downloading Hugging Face weights**: Mock `AutoProcessor.from_pretrained` and `AutoModelForSpeechSeq2Seq.from_pretrained`, or mark integration tests with `@pytest.mark.slow` and skip by default (`pytest -m "not slow"`).
- **Async endpoint test failures**: Install `httpx` (required by `TestClient`) and use `pytest-asyncio` only if testing async functions directly.
- **Floating-point assertion flakiness**: Use `pytest.approx(expected, rel=1e-4)` for WER/loss comparisons.

## Verification

- `pytest -v` exits with code `0` and all expected tests pass (no silent skips unless explicitly marked).
- No network calls or private audio files are required to run the default unit test suite.
