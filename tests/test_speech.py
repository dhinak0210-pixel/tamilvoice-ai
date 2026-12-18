"""Unit and integration tests for TamilVoice AI audio preprocessing and ASR."""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from tamilvoice.asr.speech_service import (
    SpeechService,
    SpeechServiceConfig,
    TranscriptionResult,
    load_speech_config,
)
from tamilvoice.audio.audio_processor import (
    TARGET_SAMPLE_RATE,
    AudioProcessingError,
    chunk_audio,
    load_audio,
    load_audio_bytes,
    save_wav,
    validate_extension,
)


def _make_sine_wav(
    path: Path,
    *,
    sample_rate: int = 16000,
    duration_sec: float = 1.0,
    channels: int = 1,
) -> Path:
    t = np.linspace(0.0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    mono = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    data = np.stack([mono] * channels, axis=1) if channels > 1 else mono
    sf.write(path, data, sample_rate, subtype="PCM_16")
    return path


def test_validate_extension_accepts_supported_and_rejects_unknown() -> None:
    assert validate_extension("sample.WAV") == ".wav"
    assert validate_extension("clip.webm") == ".webm"
    with pytest.raises(AudioProcessingError) as exc_info:
        validate_extension("notes.txt")
    assert exc_info.value.error_code == "INVALID_AUDIO_FORMAT"


def test_load_audio_resamples_stereo_44100_to_16k_mono(tmp_path: Path) -> None:
    wav_path = _make_sine_wav(
        tmp_path / "stereo_44k.wav", sample_rate=44100, duration_sec=1.5, channels=2
    )
    processed = load_audio(wav_path)
    assert processed.sample_rate == TARGET_SAMPLE_RATE
    assert processed.samples.ndim == 1
    assert processed.samples.dtype == np.float32
    assert processed.original_sample_rate == 44100
    assert processed.original_channels == 2
    assert processed.duration_sec == pytest.approx(1.5, abs=0.02)
    assert processed.samples.shape[0] == pytest.approx(24000, abs=32)


def test_load_audio_rejects_empty_and_oversized_and_too_long(tmp_path: Path) -> None:
    empty_wav = tmp_path / "empty.wav"
    empty_wav.write_bytes(b"")
    with pytest.raises(AudioProcessingError) as empty_exc:
        load_audio(empty_wav)
    assert empty_exc.value.error_code == "EMPTY_FILE"

    small_wav = _make_sine_wav(
        tmp_path / "short.wav", sample_rate=16000, duration_sec=0.5
    )
    with pytest.raises(AudioProcessingError) as size_exc:
        load_audio(small_wav, max_upload_mb=0.001)
    assert size_exc.value.error_code == "FILE_TOO_LARGE"

    long_wav = _make_sine_wav(
        tmp_path / "long.wav", sample_rate=16000, duration_sec=3.0
    )
    with pytest.raises(AudioProcessingError) as dur_exc:
        load_audio(long_wav, max_duration_sec=2.0)
    assert dur_exc.value.error_code == "AUDIO_TOO_LONG"


def test_load_audio_bytes_and_save_wav_roundtrip(tmp_path: Path) -> None:
    wav_path = _make_sine_wav(
        tmp_path / "orig.wav", sample_rate=22050, duration_sec=1.0
    )
    raw_bytes = wav_path.read_bytes()

    processed = load_audio_bytes(raw_bytes, "recording.wav")
    assert processed.sample_rate == TARGET_SAMPLE_RATE
    assert processed.duration_sec == pytest.approx(1.0, abs=0.02)

    out_path = save_wav(processed.samples, tmp_path / "out.wav")
    assert out_path.is_file()
    reloaded, sr = sf.read(out_path, dtype="float32")
    assert sr == TARGET_SAMPLE_RATE
    assert reloaded.shape == processed.samples.shape


def test_chunk_audio_short_and_long() -> None:
    short = np.zeros(16000 * 10, dtype=np.float32)
    short_chunks = chunk_audio(
        short, sample_rate=16000, chunk_duration_sec=30.0, overlap_sec=2.0
    )
    assert len(short_chunks) == 1
    assert short_chunks[0][0] == 0.0

    long_audio = np.zeros(16000 * 65, dtype=np.float32)
    chunks = chunk_audio(
        long_audio, sample_rate=16000, chunk_duration_sec=30.0, overlap_sec=2.0
    )
    # Step is 28s: starts at 0s, 28s, 56s -> 3 chunks
    assert len(chunks) == 3
    assert [start for start, _ in chunks] == pytest.approx([0.0, 28.0, 56.0])
    assert chunks[0][1].shape[0] == 16000 * 30
    assert chunks[-1][1].shape[0] == 16000 * 9


def test_load_speech_config_from_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MAX_LOADED_ASR_MODELS", raising=False)
    cfg = load_speech_config()
    assert cfg.default_model_size == "tamil-small"
    assert cfg.language == "ta"
    assert cfg.default_task == "transcribe"
    assert cfg.device == "cpu"
    assert cfg.compute_type == "int8"
    assert cfg.max_loaded_models == 1

    monkeypatch.setenv("MAX_LOADED_ASR_MODELS", "2")
    cfg_env = load_speech_config()
    assert cfg_env.max_loaded_models == 2


def test_speech_service_transcribe_and_translate_mocked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    init_calls: list[dict[str, object]] = []
    transcribe_calls: list[dict[str, object]] = []

    class FakeWhisperModel:
        def __init__(self, model_size: str, **kwargs: object) -> None:
            init_calls.append({"model_size": model_size, **kwargs})

        def transcribe(self, audio: np.ndarray, **kwargs: object):
            transcribe_calls.append({"shape": audio.shape, **kwargs})
            task = kwargs.get("task", "transcribe")
            text = "வணக்கம் தமிழ்" if task == "transcribe" else "Hello Tamil"
            seg = SimpleNamespace(start=0.0, end=1.25, text=f" {text} ")
            info = SimpleNamespace(language="ta", duration=1.25)
            return iter([seg]), info

    monkeypatch.setattr("tamilvoice.asr.speech_service.WhisperModel", FakeWhisperModel)

    service = SpeechService(SpeechServiceConfig(default_model_size="small"))
    assert not service.is_loaded("small")

    wav_path = _make_sine_wav(
        tmp_path / "tamil_mock.wav", sample_rate=16000, duration_sec=1.25
    )
    result = service.transcribe(wav_path)

    assert isinstance(result, TranscriptionResult)
    assert service.is_loaded("small")
    assert result.tamil_text == "வணக்கம் தமிழ்"
    assert result.english_text is None
    assert result.model_used == "faster-whisper-small"
    assert result.language == "ta"
    assert result.task == "transcribe"
    assert result.duration_sec == pytest.approx(1.25, abs=0.01)
    assert result.processing_time_sec >= 0.0
    assert len(result.segments) == 1
    assert result.segments[0].text == "வணக்கம் தமிழ்"

    assert init_calls[0]["compute_type"] == "int8"
    assert init_calls[0]["device"] == "cpu"
    assert transcribe_calls[0]["language"] == "ta"
    assert transcribe_calls[0]["task"] == "transcribe"

    # Second call reuses cached model and supports task="translate" via translate_direct
    tr_result = service.translate_direct(wav_path)
    assert len(init_calls) == 1
    assert tr_result.tamil_text is None
    assert tr_result.english_text == "Hello Tamil"
    assert tr_result.text == "Hello Tamil"
    assert tr_result.task == "translate"
    assert tr_result.to_dict()["english_text"] == "Hello Tamil"


def test_speech_service_lru_eviction(monkeypatch: pytest.MonkeyPatch) -> None:
    loaded_sources: list[str] = []

    class FakeWhisperModel:
        def __init__(self, model_source: str, **kwargs: object) -> None:
            loaded_sources.append(model_source)

    monkeypatch.setattr("tamilvoice.asr.speech_service.WhisperModel", FakeWhisperModel)

    # max_loaded_models=1 evicts the previous model on loading a new one
    service = SpeechService(
        SpeechServiceConfig(default_model_size="tiny", max_loaded_models=1)
    )
    service.load_model("tiny")
    assert service.is_loaded("tiny")
    assert not service.is_loaded("base")

    service.load_model("base")
    assert not service.is_loaded("tiny")
    assert service.is_loaded("base")

    # max_loaded_models=2 evicts the least-recently-used model
    service_two = SpeechService(
        SpeechServiceConfig(default_model_size="tiny", max_loaded_models=2)
    )
    service_two.load_model("tiny")
    service_two.load_model("base")
    # Access "tiny" again to mark it as most-recently-used
    service_two.load_model("tiny")
    # Loading "small" should evict "base" (LRU), keeping "tiny" and "small"
    service_two.load_model("small")
    assert service_two.is_loaded("tiny")
    assert not service_two.is_loaded("base")
    assert service_two.is_loaded("small")
    assert loaded_sources == ["tiny", "base", "tiny", "base", "small"]


def test_speech_service_is_loaded_thread_safe_and_non_blocking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started_tiny = threading.Event()
    release_tiny = threading.Event()

    class SlowFakeWhisperModel:
        def __init__(self, model_source: str, **kwargs: object) -> None:
            if model_source == "tiny":
                started_tiny.set()
                assert release_tiny.wait(timeout=5.0)

    monkeypatch.setattr(
        "tamilvoice.asr.speech_service.WhisperModel", SlowFakeWhisperModel
    )

    service = SpeechService(
        SpeechServiceConfig(default_model_size="tiny", max_loaded_models=2)
    )
    errors: list[BaseException] = []

    def load_tiny() -> None:
        try:
            service.load_model("tiny")
        except BaseException as exc:  # pragma: no cover - defensive
            errors.append(exc)

    loader = threading.Thread(target=load_tiny)
    loader.start()
    assert started_tiny.wait(timeout=2.0)

    # While "tiny" is still loading, is_loaded() and loading "base" must not block
    assert not service.is_loaded("tiny")
    service.load_model("base")
    assert service.is_loaded("base")

    # Hammer is_loaded() from multiple threads concurrently before releasing "tiny"
    def check_loaded() -> None:
        try:
            for _ in range(50):
                service.is_loaded("tiny")
                service.is_loaded("base")
        except BaseException as exc:  # pragma: no cover - defensive
            errors.append(exc)

    checkers = [threading.Thread(target=check_loaded) for _ in range(4)]
    for t in checkers:
        t.start()

    release_tiny.set()
    loader.join(timeout=2.0)
    for t in checkers:
        t.join(timeout=2.0)

    assert not errors
    assert service.is_loaded("tiny")
    assert service.is_loaded("base")


def test_speech_service_rejects_invalid_model_or_task() -> None:
    service = SpeechService()
    with pytest.raises(ValueError, match="Unsupported Whisper model_size"):
        service.load_model("large-v3")
    with pytest.raises(ValueError, match="Unsupported Whisper task"):
        service.transcribe(np.zeros(16000, dtype=np.float32), task="invalid")


@pytest.mark.integration
def test_speech_service_real_faster_whisper_tiny_cpu(tmp_path: Path) -> None:
    """Smoke test real Faster-Whisper tiny int8 CPU inference on synthetic 16 kHz audio."""
    wav_path = _make_sine_wav(
        tmp_path / "silence.wav", sample_rate=16000, duration_sec=1.0
    )
    service = SpeechService(
        SpeechServiceConfig(default_model_size="tiny", vad_filter=False)
    )
    result = service.transcribe(wav_path, model_size="tiny", vad_filter=False)
    assert result.model_used == "faster-whisper-tiny"
    assert result.language == "ta"
    assert result.duration_sec == pytest.approx(1.0, abs=0.05)
    assert result.tamil_text is not None
