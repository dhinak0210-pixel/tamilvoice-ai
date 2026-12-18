"""Security and resource-limit unit tests for TamilVoice AI audio preprocessing."""

from __future__ import annotations

import io
from pathlib import Path

import av
import numpy as np
import pytest

from tamilvoice.audio.audio_processor import (
    AudioProcessingError,
    AudioValidationError,
    _decode_with_pyav,
    load_audio,
    load_audio_bytes,
    validate_audio_magic_bytes,
)


@pytest.mark.parametrize(
    ("header", "ext"),
    [
        (b"RIFF\x24\x00\x00\x00WAVEfmt ", ".wav"),
        (b"fLaC\x00\x00\x00\x22", ".flac"),
        (b"OggS\x00\x02\x00\x00", ".ogg"),
        (b"ID3\x04\x00\x00\x00\x00", ".mp3"),
        (b"\xff\xfb\x90\x00\x00\x00", ".mp3"),
        (b"\x1a\x45\xdf\xa3\x9f\x42\x86\x81", ".webm"),
        (b"\x00\x00\x00\x20ftypM4A ", ".m4a"),
    ],
)
def test_validate_audio_magic_bytes_accepts_valid_headers(
    header: bytes, ext: str
) -> None:
    validate_audio_magic_bytes(header, ext)


@pytest.mark.parametrize(
    ("header", "ext"),
    [
        (b"NOTAWAV\x00\x00\x00\x00\x00", ".wav"),
        (b"MZ\x90\x00\x03\x00\x00\x00\x04\x00\x00\x00", ".wav"),
        (b"RIFF\x00\x00\x00\x00AVI ", ".wav"),
        (b"RIFF\x00\x00\x00\x00WAVE", ".mp3"),
        (b"OggS\x00\x02", ".flac"),
        (b"\x00\x00\x00\x20NOTFTYP", ".m4a"),
        (b"\x1a\x45", ".webm"),
    ],
)
def test_validate_audio_magic_bytes_rejects_mismatched_headers(
    header: bytes, ext: str
) -> None:
    with pytest.raises(AudioValidationError) as exc_info:
        validate_audio_magic_bytes(header, ext)
    assert exc_info.value.error_code == "INVALID_AUDIO_FORMAT"
    assert exc_info.value.status_code == 400


def test_load_audio_bytes_rejects_fake_wav_before_decoding() -> None:
    for payload in (b"NOTAWAV_CONTENT_1234", b"MZ\x90\x00\x03\x00\x00\x00PE\x00\x00"):
        with pytest.raises(AudioValidationError) as exc_info:
            load_audio_bytes(payload, "spoofed.wav")
        assert exc_info.value.error_code == "INVALID_AUDIO_FORMAT"
        assert exc_info.value.status_code == 400


def test_decode_with_pyav_early_sample_count_abort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    decoded_frames = 0
    total_fake_frames = 20

    class FakeResampledFrame:
        def __init__(self, n_samples: int) -> None:
            self._arr = np.zeros((1, n_samples), dtype=np.float32)

        def to_ndarray(self) -> np.ndarray:
            return self._arr

    class FakeResampler:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

        def resample(self, frame: object | None) -> list[FakeResampledFrame]:
            if frame is None:
                return []
            # Each frame yields 16000 samples (1.0s at 16 kHz)
            return [FakeResampledFrame(16000)]

    class FakeStream:
        type = "audio"
        sample_rate = 16000
        channels = 1

    class FakeContainer:
        streams = [FakeStream()]

        def __enter__(self) -> FakeContainer:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def decode(self, _stream: object):
            nonlocal decoded_frames
            for i in range(total_fake_frames):
                decoded_frames += 1
                yield i

    monkeypatch.setattr(av, "open", lambda _arg: FakeContainer())
    monkeypatch.setattr(av, "AudioResampler", FakeResampler)

    # max_duration_sec=2.0 -> max_samples = int((2.0 + 1.0) * 16000) = 48000
    # Frame 4 brings total_samples to 64000 > 48000, aborting well before frame 20.
    with pytest.raises(AudioValidationError) as exc_info:
        _decode_with_pyav(io.BytesIO(b"dummy"), target_sr=16000, max_duration_sec=2.0)

    assert exc_info.value.error_code == "AUDIO_TOO_LONG"
    assert isinstance(exc_info.value, AudioProcessingError)
    assert decoded_frames == 4
    assert decoded_frames < total_fake_frames


def test_error_messages_sanitize_internal_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    missing_path = tmp_path / "nonexistent_private.wav"
    with pytest.raises(AudioProcessingError) as missing_exc:
        load_audio(missing_path)
    assert "/tmp/" not in str(missing_exc.value)
    assert "/home/" not in str(missing_exc.value)

    def _raise_path_error(_arg: object) -> object:
        raise RuntimeError(
            "Invalid data in /tmp/tamilvoice_secret/upload.mp3 and /home/dhina/raw.mp3"
        )

    monkeypatch.setattr(av, "open", _raise_path_error)
    with pytest.raises(AudioProcessingError) as decode_exc:
        _decode_with_pyav(io.BytesIO(b"ID3\x04\x00"), target_sr=16000)
    msg = str(decode_exc.value)
    assert "/tmp/" not in msg
    assert "/home/" not in msg
