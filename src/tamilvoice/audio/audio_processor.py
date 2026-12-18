"""Audio preprocessing, validation, resampling, and chunking for TamilVoice AI."""

from __future__ import annotations

import io
import logging
import math
import re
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
_MAGIC_HEADER_READ_BYTES = 32
_PATH_SANITIZE_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])/(?:tmp|home|var|etc|usr|opt|root|app|mnt|srv|proc|sys|dev|run)(?:/[^\s'\";:,\])}]*)+"
    r"|(?:/[A-Za-z0-9_.\-]+){2,}"
)


def _sanitize_error_message(message: str) -> str:
    """Redact filesystem paths from error messages to prevent internal path disclosure."""
    return _PATH_SANITIZE_PATTERN.sub("<redacted-path>", message)


class AudioProcessingError(ValueError):
    """Raised when audio validation, decoding, or preprocessing fails."""

    def __init__(
        self,
        message: str,
        error_code: str = "INVALID_AUDIO_FORMAT",
        status_code: int | None = None,
    ) -> None:
        super().__init__(_sanitize_error_message(message))
        self.error_code = error_code
        if status_code is None:
            status_code = (
                413 if error_code in {"FILE_TOO_LARGE", "AUDIO_TOO_LONG"} else 400
            )
        self.status_code = status_code


class AudioValidationError(AudioProcessingError):
    """Raised when audio security, header, or duration validation fails."""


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


def validate_audio_magic_bytes(header: bytes, ext: str) -> None:
    """Validate container magic bytes against the declared audio extension."""
    normalized_ext = ext.lower() if ext.startswith(".") else f".{ext.lower()}"
    if normalized_ext not in SUPPORTED_AUDIO_EXTENSIONS:
        raise AudioValidationError(
            f"Unsupported audio format '{normalized_ext}'.",
            error_code="INVALID_AUDIO_FORMAT",
            status_code=400,
        )

    is_valid = False
    if normalized_ext == ".wav":
        is_valid = (
            len(header) >= 12
            and header.startswith(b"RIFF")
            and header[8:12] == b"WAVE"
        )
    elif normalized_ext == ".flac":
        is_valid = header.startswith(b"fLaC")
    elif normalized_ext == ".ogg":
        is_valid = header.startswith(b"OggS")
    elif normalized_ext == ".mp3":
        is_valid = header.startswith(b"ID3") or (
            len(header) >= 2 and header[0] == 0xFF and (header[1] & 0xE0) == 0xE0
        )
    elif normalized_ext == ".webm":
        is_valid = header.startswith(b"\x1a\x45\xdf\xa3")
    elif normalized_ext == ".m4a":
        is_valid = len(header) >= 8 and b"ftyp" in header[4:12]

    if not is_valid:
        raise AudioValidationError(
            f"Audio file header does not match declared '{normalized_ext}' format.",
            error_code="INVALID_AUDIO_FORMAT",
            status_code=400,
        )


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
    source: Path | io.BytesIO,
    target_sr: int,
    max_duration_sec: float = DEFAULT_MAX_DURATION_SEC,
) -> tuple[np.ndarray, int, int]:
    """Decode and resample any container/codec supported by PyAV (no ffmpeg CLI needed)."""
    if isinstance(source, io.BytesIO):
        source.seek(0)
    open_arg: str | io.BytesIO = str(source) if isinstance(source, Path) else source
    chunks: list[np.ndarray] = []
    orig_sr = target_sr
    orig_channels = 1
    max_samples = int((max_duration_sec + 1.0) * target_sr)
    total_samples = 0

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
                    arr = resampled_frame.to_ndarray().reshape(-1)
                    total_samples += arr.shape[0]
                    if total_samples > max_samples:
                        raise AudioValidationError(
                            f"Audio duration exceeds maximum {max_duration_sec:.0f}s.",
                            error_code="AUDIO_TOO_LONG",
                            status_code=413,
                        )
                    chunks.append(arr)
            for resampled_frame in resampler.resample(None):
                arr = resampled_frame.to_ndarray().reshape(-1)
                total_samples += arr.shape[0]
                if total_samples > max_samples:
                    raise AudioValidationError(
                        f"Audio duration exceeds maximum {max_duration_sec:.0f}s.",
                        error_code="AUDIO_TOO_LONG",
                        status_code=413,
                    )
                chunks.append(arr)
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
            f"Audio file not found: {path.name}",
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

    with path.open("rb") as fh:
        header = fh.read(_MAGIC_HEADER_READ_BYTES)
    validate_audio_magic_bytes(header, ext)

    samples: np.ndarray
    orig_sr: int
    orig_channels: int
    if ext in _SOUNDFILE_EXTENSIONS:
        try:
            samples, orig_sr, orig_channels = _decode_with_soundfile(path, target_sr)
        except sf.LibsndfileError as exc:
            logger.debug(
                "soundfile decode failed for %s (%s); falling back to PyAV",
                path.name,
                exc,
            )
            samples, orig_sr, orig_channels = _decode_with_pyav(
                path, target_sr, max_duration_sec=max_duration_sec
            )
    else:
        samples, orig_sr, orig_channels = _decode_with_pyav(
            path, target_sr, max_duration_sec=max_duration_sec
        )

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

    validate_audio_magic_bytes(data[:_MAGIC_HEADER_READ_BYTES], ext)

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
