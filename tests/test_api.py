"""FastAPI TestClient tests for TamilVoice AI endpoints (offline, mocked ML services)."""

from __future__ import annotations

import io
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from tamilvoice.api.main import create_app
from tamilvoice.asr.speech_service import TranscriptionResult, TranscriptionSegment
from tamilvoice.config import Settings
from tamilvoice.translation.translation_service import (
    AudioTranslationResult,
    TextTranslationResult,
    TranslatedSegment,
    TranslationError,
)


def _make_wav_bytes(duration_sec: float = 0.5, sample_rate: int = 16000) -> bytes:
    """Create valid synthetic 16-bit PCM WAV bytes in memory."""
    num_samples = int(duration_sec * sample_rate)
    t = np.linspace(0, duration_sec, num_samples, endpoint=False, dtype=np.float32)
    samples = 0.1 * np.sin(2 * np.pi * 440.0 * t)
    buf = io.BytesIO()
    sf.write(buf, samples, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class MockSpeechService:
    """Fast in-memory mock matching SpeechService interface."""

    def __init__(self, loaded: bool = True) -> None:
        self._loaded = loaded

    def is_loaded(self, _model_size: str | None = None) -> bool:
        return self._loaded

    def load_model(self, _model_size: str | None = None) -> None:
        self._loaded = True

    def transcribe(
        self,
        _audio: str | Path | np.ndarray,
        *,
        model_size: str | None = None,
        beam_size: int | None = None,
        vad_filter: bool | None = None,
        language: str | None = None,
        task: str | None = None,
    ) -> TranscriptionResult:
        resolved_size = model_size or "small"
        resolved_task = task or "transcribe"
        if resolved_task == "translate":
            return TranscriptionResult(
                tamil_text=None,
                english_text="Hello, how are you?",
                segments=[
                    TranscriptionSegment(
                        id=0, start=0.0, end=0.5, text="Hello, how are you?"
                    )
                ],
                duration_sec=0.5,
                processing_time_sec=0.02,
                model_used=f"faster-whisper-{resolved_size}",
                language=language or "ta",
                task="translate",
            )
        return TranscriptionResult(
            tamil_text="வணக்கம், நீங்கள் எப்படி இருக்கிறீர்கள்?",
            english_text=None,
            segments=[
                TranscriptionSegment(
                    id=0,
                    start=0.0,
                    end=0.5,
                    text="வணக்கம், நீங்கள் எப்படி இருக்கிறீர்கள்?",
                )
            ],
            duration_sec=0.5,
            processing_time_sec=0.02,
            model_used=f"faster-whisper-{resolved_size}",
            language=language or "ta",
            task="transcribe",
        )

    def translate_audio_to_english(
        self,
        audio: str | Path | np.ndarray,
        *,
        model_size: str | None = None,
        beam_size: int | None = None,
        vad_filter: bool | None = None,
    ) -> TranscriptionResult:
        return self.transcribe(
            audio,
            model_size=model_size,
            beam_size=beam_size,
            vad_filter=vad_filter,
            task="translate",
        )


class MockTranslatorService:
    """Fast in-memory mock matching TamilTranslatorService interface."""

    def __init__(self, loaded: bool = False, fail_unavailable: bool = False) -> None:
        self._loaded = loaded
        self._fail_unavailable = fail_unavailable
        self.model_name = "facebook/nllb-200-distilled-600M"

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        if self._fail_unavailable:
            raise TranslationError(
                "Translation model unavailable",
                error_code="MODEL_UNAVAILABLE",
                status_code=503,
            )
        self._loaded = True

    def translate_text(
        self,
        text: str,
        source_lang: str = "ta",
        target_lang: str = "en",
    ) -> TextTranslationResult:
        if self._fail_unavailable:
            raise TranslationError(
                "Translation model unavailable",
                error_code="MODEL_UNAVAILABLE",
                status_code=503,
            )
        return TextTranslationResult(
            tamil_text=text.strip(),
            english_text="Hello, how are you?",
            source_lang=source_lang,
            target_lang=target_lang,
            processing_time_sec=0.01,
            translation_model_used=self.model_name,
        )

    def translate_audio(
        self,
        audio_path: Path | str,
        asr_service: Any,
        strategy: str = "cascade",
        model_size: str = "small",
        beam_size: int = 5,
        vad_filter: bool = True,
    ) -> AudioTranslationResult:
        wav_path = Path(audio_path)
        if strategy == "whisper_direct":
            direct = asr_service.translate_direct(
                wav_path, model_size=model_size, beam_size=beam_size, vad_filter=vad_filter
            )
            return AudioTranslationResult(
                strategy="whisper_direct",
                language="ta",
                tamil_text=None,
                english_text=direct.text,
                whisper_direct_english=None,
                segments=[
                    TranslatedSegment(
                        id=0, start=0.0, end=0.5, tamil_text=None, english_text=direct.text
                    )
                ],
                duration_sec=direct.duration_sec,
                processing_time_sec=0.03,
                asr_model_used=direct.model_used,
                translation_model_used=direct.model_used,
            )

        asr_res = asr_service.transcribe(
            wav_path, model_size=model_size, beam_size=beam_size, vad_filter=vad_filter
        )
        direct_en: str | None = None
        if strategy == "both":
            direct_res = asr_service.translate_direct(
                wav_path, model_size=model_size, beam_size=beam_size, vad_filter=vad_filter
            )
            direct_en = direct_res.text

        return AudioTranslationResult(
            strategy=strategy,
            language="ta",
            tamil_text=asr_res.text,
            english_text="Hello, how are you? (NLLB)",
            whisper_direct_english=direct_en,
            segments=[
                TranslatedSegment(
                    id=0,
                    start=0.0,
                    end=0.5,
                    tamil_text=asr_res.text,
                    english_text="Hello, how are you? (NLLB)",
                )
            ],
            duration_sec=asr_res.duration_sec,
            processing_time_sec=0.05,
            asr_model_used=asr_res.model_used,
            translation_model_used=self.model_name,
        )


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    settings = Settings(
        max_upload_mb=1,
        max_duration_sec=300,
        default_asr_model="small",
        frontend_dir=tmp_path / "missing_frontend",
    )
    app = create_app(
        settings=settings,
        speech_service=MockSpeechService(loaded=True),
        translator_service=MockTranslatorService(loaded=False),
    )
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client: TestClient) -> None:
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["asr_model"] == "small"
    assert data["asr_loaded"] is True
    assert data["translation_model"] == "facebook/nllb-200-distilled-600M"
    assert data["translation_loaded"] is False
    assert data["device"] == "cpu"
    assert data["compute_type"] == "int8"
    assert data["max_upload_mb"] == 1
    assert data["max_duration_sec"] == 300


def test_transcribe_valid_wav_and_temp_cleanup(client: TestClient) -> None:
    wav_bytes = _make_wav_bytes(0.5)
    before = set(Path(tempfile.gettempdir()).glob("tamilvoice_*"))
    res = client.post(
        "/api/transcribe",
        files={"file": ("sample.wav", wav_bytes, "audio/wav")},
        data={"model_size": "tiny", "beam_size": "3", "vad_filter": "true"},
    )
    after = set(Path(tempfile.gettempdir()).glob("tamilvoice_*"))
    assert after == before

    assert res.status_code == 200
    body = res.json()
    assert body["mode"] == "transcribe"
    assert body["language"] == "ta"
    assert body["tamil_text"] == "வணக்கம், நீங்கள் எப்படி இருக்கிறீர்கள்?"
    assert body["english_text"] is None
    assert body["model_used"] == "faster-whisper-tiny"
    assert len(body["segments"]) == 1
    assert body["duration_sec"] == pytest.approx(0.5, abs=0.05)


def test_transcribe_invalid_extension_returns_400(client: TestClient) -> None:
    res = client.post(
        "/api/transcribe",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert res.status_code == 400
    body = res.json()
    assert body["error_code"] == "INVALID_AUDIO_FORMAT"


def test_transcribe_empty_file_returns_400(client: TestClient) -> None:
    res = client.post(
        "/api/transcribe",
        files={"file": ("empty.wav", b"", "audio/wav")},
    )
    assert res.status_code == 400
    body = res.json()
    assert body["error_code"] == "EMPTY_FILE"


def test_transcribe_oversized_file_returns_413(client: TestClient) -> None:
    oversized = b"0" * (1024 * 1024 + 10)
    res = client.post(
        "/api/transcribe",
        files={"file": ("big.wav", oversized, "audio/wav")},
    )
    assert res.status_code == 413
    body = res.json()
    assert body["error_code"] == "FILE_TOO_LARGE"


def test_transcribe_invalid_model_size_returns_400(client: TestClient) -> None:
    wav_bytes = _make_wav_bytes(0.3)
    res = client.post(
        "/api/transcribe",
        files={"file": ("sample.wav", wav_bytes, "audio/wav")},
        data={"model_size": "large-v3"},
    )
    assert res.status_code == 400
    assert res.json()["error_code"] == "INVALID_INPUT"


@pytest.mark.parametrize("strategy", ["cascade", "whisper_direct", "both"])
def test_translate_audio_strategies(client: TestClient, strategy: str) -> None:
    wav_bytes = _make_wav_bytes(0.5)
    res = client.post(
        "/api/translate/audio",
        files={"file": ("speech.wav", wav_bytes, "audio/wav")},
        data={"strategy": strategy, "model_size": "small"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["mode"] == "translate_audio"
    assert body["strategy"] == strategy
    assert body["english_text"]
    if strategy == "whisper_direct":
        assert body["tamil_text"] is None
        assert body["whisper_direct_english"] is None
    elif strategy == "cascade":
        assert body["tamil_text"] == "வணக்கம், நீங்கள் எப்படி இருக்கிறீர்கள்?"
        assert body["whisper_direct_english"] is None
    elif strategy == "both":
        assert body["tamil_text"] == "வணக்கம், நீங்கள் எப்படி இருக்கிறீர்கள்?"
        assert body["whisper_direct_english"] == "Hello, how are you?"


def test_translate_audio_invalid_strategy_returns_400(client: TestClient) -> None:
    wav_bytes = _make_wav_bytes(0.3)
    res = client.post(
        "/api/translate/audio",
        files={"file": ("speech.wav", wav_bytes, "audio/wav")},
        data={"strategy": "unsupported"},
    )
    assert res.status_code == 400
    assert res.json()["error_code"] == "INVALID_STRATEGY"


def test_translate_text_valid(client: TestClient) -> None:
    res = client.post(
        "/api/translate/text",
        json={"text": "  வணக்கம்  ", "source_lang": "ta", "target_lang": "en"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["mode"] == "translate_text"
    assert body["tamil_text"] == "வணக்கம்"
    assert body["english_text"] == "Hello, how are you?"
    assert body["source_lang"] == "ta"
    assert body["target_lang"] == "en"


def test_translate_text_empty_rejected(client: TestClient) -> None:
    res = client.post(
        "/api/translate/text",
        json={"text": "   ", "source_lang": "ta", "target_lang": "en"},
    )
    assert res.status_code == 422


def test_translate_text_model_unavailable_returns_503(tmp_path: Path) -> None:
    settings = Settings(frontend_dir=tmp_path / "missing_frontend")
    app = create_app(
        settings=settings,
        speech_service=MockSpeechService(),
        translator_service=MockTranslatorService(fail_unavailable=True),
    )
    with TestClient(app) as test_client:
        res = test_client.post(
            "/api/translate/text",
            json={"text": "வணக்கம்", "source_lang": "ta", "target_lang": "en"},
        )
        assert res.status_code == 503
        assert res.json()["error_code"] == "MODEL_UNAVAILABLE"


def test_frontend_static_mount() -> None:
    frontend_dir = Path(__file__).resolve().parents[1] / "frontend"
    settings = Settings(frontend_dir=frontend_dir)
    app = create_app(
        settings=settings,
        speech_service=MockSpeechService(),
        translator_service=MockTranslatorService(),
    )
    with TestClient(app) as test_client:
        res_html = test_client.get("/")
        assert res_html.status_code == 200
        assert "TamilVoice AI" in res_html.text

        res_css = test_client.get("/styles.css")
        assert res_css.status_code == 200

        res_js = test_client.get("/app.js")
        assert res_js.status_code == 200
        assert "/api/transcribe" in res_js.text

