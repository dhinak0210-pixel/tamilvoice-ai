"""Audio preprocessing, validation, resampling, and chunking for TamilVoice AI."""

from __future__ import annotations

import io
import logging
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

logger = logging.getLogger(__name__)

TARGET_SAMPLE_RATE = 16000
TARGET_CHANNELS = 1
DEFAULT_MAX_UPLOAD_MB = 25.0
DEFAULT_MAX_DURATION_SEC = 300.0
DEFAULT_MIN_DURATION_SEC = 0.1
SUPPORTED_AUDIO_EXTENSIONS: frozenset[str] = frozenset(
    {".wav", ".mp3", ".ogg", ".webm", ".flac", ".m4a"}
)
_SOUNDFILE_EXTENSIONS: frozenset[str] = frozenset({".wav", ".flac", ".ogg"})


class AudioProcessingError(ValueError):
    """Raised when audio validation, decoding, or preprocessing fails."""

    def __init__(self, message: str, error_code: str = "INVALID_AUDIO_FORMAT") -> None:
        super().__init__(message)
        self.error_code = error_code


@dataclass(frozen=True)
class ProcessedAudio:
    """Normalized 16 kHz mono float32 audio container."""

    samples: np.ndarray
    sample_rate: int
    duration_sec: float
    original_sample_rate: int
    original_channels: int


def validate_extension(filename_or_path: str | Path) -> str:
    """Validate that the audio filename has a supported extension."""
    ext = Path(filename_or_path).suffix.lower()
    if ext not in SUPPORTED_AUDIO_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_AUDIO_EXTENSIONS))
        raise AudioProcessingError(
            f"Unsupported audio format '{ext or '<none>'}'. Supported: {supported}.",
            error_code="INVALID_AUDIO_FORMAT",
        )
    return ext


def _to_mono_float32(samples: np.ndarray) -> tuple[np.ndarray, int]:
    """Convert audio array of shape (N,) or (N, C) to mono float32."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 1:
        return arr, 1
    if arr.ndim == 2:
        channels = arr.shape[1]
        if channels == 1:
            return arr[:, 0], 1
        return arr.mean(axis=1, dtype=np.float32), channels
    raise AudioProcessingError(
        f"Unexpected audio array dimensions: {arr.ndim}",
        error_code="INVALID_AUDIO_FORMAT",
    )


def _resample_audio(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample 1D float32 audio from orig_sr to target_sr."""
    if orig_sr == target_sr:
        return samples
    if orig_sr <= 0 or target_sr <= 0:
        raise AudioProcessingError(
            f"Invalid sample rate: orig={orig_sr}, target={target_sr}",
            error_code="INVALID_AUDIO_FORMAT",
        )
    gcd = math.gcd(orig_sr, target_sr)
    up = target_sr // gcd
    down = orig_sr // gcd
    resampled = resample_poly(samples, up, down)
    return np.asarray(resampled, dtype=np.float32)


def _decode_with_soundfile(
    source: Path | io.BytesIO, target_sr: int
) -> tuple[np.ndarray, int, int]:
    """Decode audio with soundfile and resample to target_sr mono float32."""
    if isinstance(source, io.BytesIO):
        source.seek(0)
    data, orig_sr = sf.read(source, dtype="float32", always_2d=False)
    mono, orig_channels = _to_mono_float32(data)
    resampled = _resample_audio(mono, orig_sr, target_sr)
    return resampled, orig_sr, orig_channels


def _decode_with_pyav(
    source: Path | io.BytesIO, target_sr: int
) -> tuple[np.ndarray, int, int]:
    """Decode and resample any container/codec supported by PyAV (no ffmpeg CLI needed)."""
    if isinstance(source, io.BytesIO):
        source.seek(0)
    open_arg: str | io.BytesIO = str(source) if isinstance(source, Path) else source
    chunks: list[np.ndarray] = []
    orig_sr = target_sr
    orig_channels = 1

    try:
        with av.open(open_arg) as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                raise AudioProcessingError(
                    "No audio stream found in file.",
                    error_code="INVALID_AUDIO_FORMAT",
                )
            stream = audio_streams[0]
            orig_sr = int(stream.sample_rate or target_sr)
            orig_channels = int(stream.channels or 1)
            resampler = av.AudioResampler(
                format="flt",
                layout="mono",
                rate=target_sr,
            )
            for frame in container.decode(stream):
                for resampled_frame in resampler.resample(frame):
                    chunks.append(resampled_frame.to_ndarray().reshape(-1))
            for resampled_frame in resampler.resample(None):
                chunks.append(resampled_frame.to_ndarray().reshape(-1))
    except AudioProcessingError:
        raise
    except Exception as exc:
        raise AudioProcessingError(
            f"Failed to decode audio stream: {exc}",
            error_code="INVALID_AUDIO_FORMAT",
        ) from exc

    if not chunks:
        raise AudioProcessingError(
            "Decoded audio contains no samples.",
            error_code="EMPTY_FILE",
        )
    audio = np.concatenate(chunks).astype(np.float32, copy=False)
    return audio, orig_sr, orig_channels


def _finalize_audio(
    samples: np.ndarray,
    orig_sr: int,
    orig_channels: int,
    target_sr: int,
    min_duration_sec: float,
    max_duration_sec: float,
) -> ProcessedAudio:
    """Validate duration, normalize range, and wrap in ProcessedAudio."""
    if samples.size == 0:
        raise AudioProcessingError(
            "Audio file contains zero samples.",
            error_code="EMPTY_FILE",
        )

    duration_sec = float(samples.shape[0]) / float(target_sr)
    if duration_sec < min_duration_sec:
        raise AudioProcessingError(
            f"Audio duration {duration_sec:.3f}s is shorter than minimum {min_duration_sec:.2f}s.",
            error_code="EMPTY_FILE",
        )
    if duration_sec > max_duration_sec:
        raise AudioProcessingError(
            f"Audio duration {duration_sec:.2f}s exceeds maximum {max_duration_sec:.0f}s.",
            error_code="AUDIO_TOO_LONG",
        )

    # Guard against NaN/Inf and clip to [-1.0, 1.0]
    clean = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
    clean = np.clip(clean, -1.0, 1.0).astype(np.float32, copy=False)

    return ProcessedAudio(
        samples=clean,
        sample_rate=target_sr,
        duration_sec=duration_sec,
        original_sample_rate=orig_sr,
        original_channels=orig_channels,
    )


def load_audio(
    file_path: str | Path,
    *,
    target_sr: int = TARGET_SAMPLE_RATE,
    max_upload_mb: float = DEFAULT_MAX_UPLOAD_MB,
    max_duration_sec: float = DEFAULT_MAX_DURATION_SEC,
    min_duration_sec: float = DEFAULT_MIN_DURATION_SEC,
) -> ProcessedAudio:
    """Load, validate, and normalize an audio file to 16 kHz mono float32."""
    path = Path(file_path)
    if not path.is_file():
        raise AudioProcessingError(
            f"Audio file not found: {path}",
            error_code="INVALID_AUDIO_FORMAT",
        )

    ext = validate_extension(path)
    file_size = path.stat().st_size
    if file_size == 0:
        raise AudioProcessingError(
            "Uploaded audio file is empty.", error_code="EMPTY_FILE"
        )

    max_bytes = int(max_upload_mb * 1024 * 1024)
    if file_size > max_bytes:
        raise AudioProcessingError(
            f"Audio file size ({file_size / (1024 * 1024):.2f} MB) exceeds "
            f"limit of {max_upload_mb:.0f} MB.",
            error_code="FILE_TOO_LARGE",
        )

    samples: np.ndarray
    orig_sr: int
    orig_channels: int
    if ext in _SOUNDFILE_EXTENSIONS:
        try:
            samples, orig_sr, orig_channels = _decode_with_soundfile(path, target_sr)
        except sf.LibsndfileError as exc:
            logger.debug(
                "soundfile decode failed for %s (%s); falling back to PyAV", path, exc
            )
            samples, orig_sr, orig_channels = _decode_with_pyav(path, target_sr)
    else:
        samples, orig_sr, orig_channels = _decode_with_pyav(path, target_sr)

    return _finalize_audio(
        samples=samples,
        orig_sr=orig_sr,
        orig_channels=orig_channels,
        target_sr=target_sr,
        min_duration_sec=min_duration_sec,
        max_duration_sec=max_duration_sec,
    )


def load_audio_bytes(
    data: bytes,
    filename: str,
    *,
    target_sr: int = TARGET_SAMPLE_RATE,
    max_upload_mb: float = DEFAULT_MAX_UPLOAD_MB,
    max_duration_sec: float = DEFAULT_MAX_DURATION_SEC,
    min_duration_sec: float = DEFAULT_MIN_DURATION_SEC,
) -> ProcessedAudio:
    """Load, validate, and normalize raw audio bytes using a scoped temp dir if needed."""
    ext = validate_extension(filename)
    if not data:
        raise AudioProcessingError(
            "Uploaded audio payload is empty.", error_code="EMPTY_FILE"
        )

    max_bytes = int(max_upload_mb * 1024 * 1024)
    if len(data) > max_bytes:
        raise AudioProcessingError(
            f"Audio payload ({len(data) / (1024 * 1024):.2f} MB) exceeds "
            f"limit of {max_upload_mb:.0f} MB.",
            error_code="FILE_TOO_LARGE",
        )

    # Write to a dedicated per-request temporary directory and clean up immediately.
    with tempfile.TemporaryDirectory(prefix="tamilvoice_") as tmp_dir:
        tmp_path = Path(tmp_dir) / f"upload{ext}"
        tmp_path.write_bytes(data)
        return load_audio(
            tmp_path,
            target_sr=target_sr,
            max_upload_mb=max_upload_mb,
            max_duration_sec=max_duration_sec,
            min_duration_sec=min_duration_sec,
        )


def save_wav(
    samples: np.ndarray,
    output_path: str | Path,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> Path:
    """Save 1D float32 samples as a 16-bit PCM WAV file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mono, _ = _to_mono_float32(samples)
    sf.write(out, mono, sample_rate, subtype="PCM_16")
    return out


def chunk_audio(
    samples: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
    chunk_duration_sec: float = 30.0,
    overlap_sec: float = 2.0,
) -> list[tuple[float, np.ndarray]]:
    """Split long audio into overlapping chunks for bounded-memory processing.

    Returns a list of ``(start_time_sec, chunk_samples)`` tuples.
    """
    if chunk_duration_sec <= 0:
        raise ValueError("chunk_duration_sec must be positive.")
    if overlap_sec < 0 or overlap_sec >= chunk_duration_sec:
        raise ValueError("overlap_sec must be >= 0 and < chunk_duration_sec.")

    mono, _ = _to_mono_float32(samples)
    chunk_samples = round(chunk_duration_sec * sample_rate)
    overlap_samples = round(overlap_sec * sample_rate)
    step_samples = chunk_samples - overlap_samples

    if mono.shape[0] <= chunk_samples:
        return [(0.0, mono)]

    chunks: list[tuple[float, np.ndarray]] = []
    start = 0
    total = mono.shape[0]
    while start < total:
        end = min(start + chunk_samples, total)
        chunks.append((start / float(sample_rate), mono[start:end]))
        if end == total:
            break
        start += step_samples
    return chunks
