"""End-to-end integration tests for TamilVoice AI (FastAPI + audio_processor + frontend + live Uvicorn)."""

from __future__ import annotations

import io
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from tamilvoice.api.main import create_app
from tamilvoice.asr.speech_service import TranscriptionResult, TranscriptionSegment
from tamilvoice.audio.audio_processor import TARGET_SAMPLE_RATE
from tamilvoice.config import PROJECT_ROOT, load_settings
from tamilvoice.translation.translation_service import (
    TamilTranslatorService,
    TranslationConfig,
)


def _make_stereo_44100_wav_bytes(duration_sec: float = 0.6) -> bytes:
    """Create synthetic 44.1 kHz stereo 16-bit PCM WAV bytes for real audio_processor decoding."""
    sample_rate = 44100
    num_samples = int(duration_sec * sample_rate)
    t = np.linspace(0.0, duration_sec, num_samples, endpoint=False, dtype=np.float32)
    left = 0.2 * np.sin(2.0 * np.pi * 440.0 * t)
    right = 0.15 * np.sin(2.0 * np.pi * 880.0 * t)
    stereo = np.stack([left, right], axis=1)
    buf = io.BytesIO()
    sf.write(buf, stereo, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class _VerifyingStubSpeechService:
    """Stub SpeechService that verifies real 16 kHz mono WAV normalization on disk."""

    def __init__(self) -> None:
        self._loaded = True
        self.observed_wav_specs: list[tuple[int, int]] = []

    def is_loaded(self, _model_size: str | None = None) -> bool:
        return self._loaded

    def load_model(self, _model_size: str | None = None) -> None:
        self._loaded = True

    def _inspect_normalized_wav(self, audio: str | Path | np.ndarray) -> None:
        if isinstance(audio, np.ndarray):
            assert audio.ndim == 1
            assert audio.dtype == np.float32
            assert audio.size > 0
            self.observed_wav_specs.append((TARGET_SAMPLE_RATE, 1))
            return
        if isinstance(audio, (str, Path)):
            info = sf.info(str(audio))
            self.observed_wav_specs.append((info.samplerate, info.channels))
            assert info.samplerate == TARGET_SAMPLE_RATE
            assert info.channels == 1

    def transcribe(
        self,
        audio: str | Path | np.ndarray,
        *,
        model_size: str | None = None,
        beam_size: int | None = None,
        vad_filter: bool | None = None,
        language: str | None = None,
        task: str | None = None,
    ) -> TranscriptionResult:
        self._inspect_normalized_wav(audio)
        resolved_size = model_size or "small"
        resolved_task = task or "transcribe"
        if resolved_task == "translate":
            return TranscriptionResult(
                tamil_text=None,
                english_text="Hello, how are you?",
                segments=[
                    TranscriptionSegment(
                        id=0, start=0.0, end=0.6, text="Hello, how are you?"
                    )
                ],
                duration_sec=0.6,
                processing_time_sec=0.01,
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
                    end=0.6,
                    text="வணக்கம், நீங்கள் எப்படி இருக்கிறீர்கள்?",
                )
            ],
            duration_sec=0.6,
            processing_time_sec=0.01,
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


class _DeterministicTranslatorService(TamilTranslatorService):
    """Real TamilTranslatorService exercising cascade/whisper_direct/both without HF downloads."""

    def __init__(self) -> None:
        super().__init__(
            TranslationConfig(
                model_id="facebook/nllb-200-distilled-600M",
                device="cpu",
                lazy_load=True,
            )
        )
        self._fake_loaded = True

    @property
    def is_loaded(self) -> bool:
        return self._fake_loaded

    def load(self) -> None:
        self._fake_loaded = True

    def translate_batch(
        self,
        texts: list[str],
        source_lang: str | None = None,
        target_lang: str | None = None,
    ) -> list[str]:
        _ = (source_lang, target_lang)
        mapping = {
            "வணக்கம், நீங்கள் எப்படி இருக்கிறீர்கள்?": "Hello, how are you?",
            "இன்று வானிலை மிகவும் நன்றாக உள்ளது.": "The weather is very good today.",
        }
        return [mapping.get(t.strip(), f"Translated: {t.strip()}") for t in texts]


@pytest.fixture()
def e2e_client() -> tuple[TestClient, _VerifyingStubSpeechService]:
    """Create FastAPI TestClient with real audio_processor and deterministic ML backends."""
    settings = load_settings()
    speech = _VerifyingStubSpeechService()
    translator = _DeterministicTranslatorService()
    app = create_app(
        settings=settings,
        speech_service=speech,
        translator_service=translator,
    )
    with TestClient(app) as client:
        yield client, speech


def test_e2e_health_and_frontend_assets(
    e2e_client: tuple[TestClient, _VerifyingStubSpeechService],
) -> None:
    client, _ = e2e_client

    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200
    health = health_resp.json()
    assert health["status"] == "ok"
    assert health["asr_loaded"] is True
    assert health["translation_loaded"] is True
    assert health["max_upload_mb"] == 25
    assert health["max_duration_sec"] == 300

    index_resp = client.get("/")
    assert index_resp.status_code == 200
    assert "text/html" in index_resp.headers["content-type"]
    assert "TamilVoice AI" in index_resp.text

    css_resp = client.get("/styles.css")
    assert css_resp.status_code == 200
    assert "text/css" in css_resp.headers["content-type"]

    js_resp = client.get("/app.js")
    assert js_resp.status_code == 200
    assert "javascript" in js_resp.headers["content-type"]
    assert "/api/transcribe" in js_resp.text
    assert "/api/translate/audio" in js_resp.text
    assert "/api/translate/text" in js_resp.text


def test_e2e_mode1_transcribe_real_audio_decoding(
    e2e_client: tuple[TestClient, _VerifyingStubSpeechService],
) -> None:
    client, speech = e2e_client
    wav_bytes = _make_stereo_44100_wav_bytes(duration_sec=0.6)

    resp = client.post(
        "/api/transcribe",
        files={"file": ("stereo_44100.wav", wav_bytes, "audio/wav")},
        data={"model_size": "tiny", "beam_size": "3", "vad_filter": "true"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["mode"] == "transcribe"
    assert body["language"] == "ta"
    assert body["tamil_text"] == "வணக்கம், நீங்கள் எப்படி இருக்கிறீர்கள்?"
    assert body["english_text"] is None
    assert body["model_used"] == "faster-whisper-tiny"
    assert body["duration_sec"] == pytest.approx(0.6, abs=0.05)
    assert len(body["segments"]) == 1
    assert speech.observed_wav_specs == [(16000, 1)]


@pytest.mark.parametrize("strategy", ["cascade", "whisper_direct", "both"])
def test_e2e_mode2_translate_audio_all_strategies(
    e2e_client: tuple[TestClient, _VerifyingStubSpeechService],
    strategy: str,
) -> None:
    client, speech = e2e_client
    wav_bytes = _make_stereo_44100_wav_bytes(duration_sec=0.6)

    resp = client.post(
        "/api/translate/audio",
        files={"file": ("stereo_44100.wav", wav_bytes, "audio/wav")},
        data={"strategy": strategy, "model_size": "base"},
    )
    assert resp.status_code == 200
    body: dict[str, Any] = resp.json()
    assert body["mode"] == "translate_audio"
    assert body["strategy"] == strategy
    assert body["english_text"] == "Hello, how are you?"
    assert body["duration_sec"] == pytest.approx(0.6, abs=0.05)

    if strategy == "cascade":
        assert body["tamil_text"] == "வணக்கம், நீங்கள் எப்படி இருக்கிறீர்கள்?"
        assert body["whisper_direct_english"] is None
        assert len(body["segments"]) == 1
        assert body["segments"][0]["english_text"] == "Hello, how are you?"
    elif strategy == "whisper_direct":
        assert body["tamil_text"] is None
        assert body["whisper_direct_english"] is None
    else:
        assert body["tamil_text"] == "வணக்கம், நீங்கள் எப்படி இருக்கிறீர்கள்?"
        assert body["whisper_direct_english"] == "Hello, how are you?"

    assert all(spec == (16000, 1) for spec in speech.observed_wav_specs)


def test_e2e_mode3_translate_text(
    e2e_client: tuple[TestClient, _VerifyingStubSpeechService],
) -> None:
    client, _ = e2e_client
    resp = client.post(
        "/api/translate/text",
        json={
            "text": "இன்று வானிலை மிகவும் நன்றாக உள்ளது.",
            "source_lang": "ta",
            "target_lang": "en",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["mode"] == "translate_text"
    assert body["source_lang"] == "ta"
    assert body["target_lang"] == "en"
    assert body["tamil_text"] == "இன்று வானிலை மிகவும் நன்றாக உள்ளது."
    assert body["english_text"] == "The weather is very good today."


def _get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_live_uvicorn_curl_smoke() -> None:
    """Start real Uvicorn on an ephemeral port, probe /api/health and / with curl, then stop."""
    port = _get_free_port()
    base_url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    src_path = str(PROJECT_ROOT / "src")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_path
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "tamilvoice.api.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        health_json: dict[str, Any] | None = None
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                stderr = proc.stderr.read() if proc.stderr else ""
                pytest.fail(f"Uvicorn exited early with code {proc.returncode}: {stderr}")
            probe = subprocess.run(
                ["curl", "-sf", f"{base_url}/api/health"],
                capture_output=True,
                text=True,
                timeout=2,
            )
            if probe.returncode == 0:
                health_json = json.loads(probe.stdout)
                break
            time.sleep(0.2)

        assert health_json is not None, "Timed out waiting for Uvicorn /api/health"
        assert health_json["status"] == "ok"
        assert health_json["max_upload_mb"] == 25
        assert health_json["max_duration_sec"] == 300

        root_probe = subprocess.run(
            ["curl", "-sf", f"{base_url}/"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        assert "TamilVoice AI" in root_probe.stdout
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
