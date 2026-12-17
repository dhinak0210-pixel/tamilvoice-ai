"""Audio validation utilities for TamilVoice AI datasets."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

ALLOWED_EXTENSIONS: frozenset[str] = frozenset(
    {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".webm"}
)
DEFAULT_MIN_DURATION_SEC = 0.5
DEFAULT_MAX_DURATION_SEC = 30.0
DEFAULT_SILENCE_RMS_THRESHOLD = 1e-4
DEFAULT_CLIPPING_PEAK_THRESHOLD = 0.999
DEFAULT_MAX_CLIPPING_RATIO = 0.01
DEFAULT_MAX_FILE_SIZE_MB = 25.0


@dataclass(frozen=True)
class AudioValidationConfig:
    """Configuration thresholds for validating speech audio clips."""

    allowed_extensions: frozenset[str] = ALLOWED_EXTENSIONS
    min_duration_sec: float = DEFAULT_MIN_DURATION_SEC
    max_duration_sec: float = DEFAULT_MAX_DURATION_SEC
    silence_rms_threshold: float = DEFAULT_SILENCE_RMS_THRESHOLD
    clipping_peak_threshold: float = DEFAULT_CLIPPING_PEAK_THRESHOLD
    max_clipping_ratio: float = DEFAULT_MAX_CLIPPING_RATIO
    max_file_size_mb: float = DEFAULT_MAX_FILE_SIZE_MB


@dataclass
class AudioValidationResult:
    """Structured result of audio file or array validation."""

    is_valid: bool
    sample_rate: int | None = None
    channels: int | None = None
    duration_sec: float | None = None
    rms_energy: float | None = None
    peak_amplitude: float | None = None
    clipping_ratio: float | None = None
    issues: list[str] = field(default_factory=list)


def validate_audio_extension(
    path: str | Path,
    allowed_extensions: frozenset[str] | set[str] | None = None,
) -> str:
    """Return the lowercased file extension if supported, else raise ValueError."""
    allowed = (
        allowed_extensions if allowed_extensions is not None else ALLOWED_EXTENSIONS
    )
    suffix = Path(path).suffix.lower()
    if suffix not in allowed:
        raise ValueError(f"Unsupported audio format: {suffix or '<none>'}")
    return suffix


def compute_rms(samples: np.ndarray) -> float:
    """Compute root-mean-square energy of an audio signal."""
    if samples.size == 0:
        return 0.0
    arr = np.asarray(samples, dtype=np.float64)
    return float(np.sqrt(np.mean(np.square(arr))))


def compute_clipping_ratio(
    samples: np.ndarray,
    peak_threshold: float = DEFAULT_CLIPPING_PEAK_THRESHOLD,
) -> float:
    """Compute fraction of samples at or above the clipping threshold."""
    if samples.size == 0:
        return 0.0
    arr = np.abs(np.asarray(samples, dtype=np.float64))
    clipped = np.count_nonzero(arr >= peak_threshold)
    return float(clipped / arr.size)


def validate_audio_array(
    samples: np.ndarray,
    sample_rate: int,
    config: AudioValidationConfig | None = None,
) -> AudioValidationResult:
    """Validate an in-memory audio array for duration, finiteness, silence, and clipping."""
    cfg = config or AudioValidationConfig()
    issues: list[str] = []

    if sample_rate <= 0:
        return AudioValidationResult(
            is_valid=False,
            sample_rate=sample_rate,
            issues=["invalid_sample_rate"],
        )

    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return AudioValidationResult(
            is_valid=False,
            sample_rate=sample_rate,
            issues=["empty_audio"],
        )

    if arr.ndim == 1:
        channels = 1
        num_frames = arr.shape[0]
        mono_view = arr
    elif arr.ndim == 2:
        channels = arr.shape[1]
        num_frames = arr.shape[0]
        mono_view = arr.mean(axis=1, dtype=np.float32)
    else:
        return AudioValidationResult(
            is_valid=False,
            sample_rate=sample_rate,
            issues=["invalid_channel_dimensions"],
        )

    if not np.all(np.isfinite(arr)):
        issues.append("non_finite_samples")

    duration_sec = float(num_frames / sample_rate)
    if duration_sec < cfg.min_duration_sec:
        issues.append("duration_too_short")
    if duration_sec > cfg.max_duration_sec:
        issues.append("duration_too_long")

    rms = compute_rms(mono_view)
    if rms < cfg.silence_rms_threshold:
        issues.append("silence_detected")

    peak = float(np.max(np.abs(arr)))
    clip_ratio = compute_clipping_ratio(arr, cfg.clipping_peak_threshold)
    if clip_ratio > cfg.max_clipping_ratio:
        issues.append("clipping_detected")

    return AudioValidationResult(
        is_valid=len(issues) == 0,
        sample_rate=sample_rate,
        channels=channels,
        duration_sec=duration_sec,
        rms_energy=rms,
        peak_amplitude=peak,
        clipping_ratio=clip_ratio,
        issues=issues,
    )


def validate_audio_file(
    path: str | Path,
    config: AudioValidationConfig | None = None,
) -> AudioValidationResult:
    """Validate an audio file on disk without exposing raw paths in issues."""
    cfg = config or AudioValidationConfig()
    file_path = Path(path)

    if not file_path.is_file():
        return AudioValidationResult(is_valid=False, issues=["file_not_found"])

    try:
        validate_audio_extension(file_path, cfg.allowed_extensions)
    except ValueError:
        return AudioValidationResult(is_valid=False, issues=["unsupported_extension"])

    size_bytes = file_path.stat().st_size
    if size_bytes == 0:
        return AudioValidationResult(is_valid=False, issues=["empty_file"])

    max_bytes = int(cfg.max_file_size_mb * 1024 * 1024)
    if size_bytes > max_bytes:
        return AudioValidationResult(is_valid=False, issues=["file_too_large"])

    try:
        samples, sample_rate = sf.read(str(file_path), dtype="float32", always_2d=False)
    except (sf.LibsndfileError, RuntimeError, OSError):
        return AudioValidationResult(is_valid=False, issues=["decode_error"])

    return validate_audio_array(samples, sample_rate, config=cfg)
