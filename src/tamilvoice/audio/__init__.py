"""Audio processing utilities for TamilVoice AI."""

from __future__ import annotations

from tamilvoice.audio.audio_processor import (
    DEFAULT_MAX_DURATION_SEC,
    DEFAULT_MAX_UPLOAD_MB,
    SUPPORTED_AUDIO_EXTENSIONS,
    TARGET_SAMPLE_RATE,
    AudioProcessingError,
    ProcessedAudio,
    chunk_audio,
    load_audio,
    load_audio_bytes,
    save_wav,
    validate_extension,
)

__all__ = [
    "DEFAULT_MAX_DURATION_SEC",
    "DEFAULT_MAX_UPLOAD_MB",
    "SUPPORTED_AUDIO_EXTENSIONS",
    "TARGET_SAMPLE_RATE",
    "AudioProcessingError",
    "ProcessedAudio",
    "chunk_audio",
    "load_audio",
    "load_audio_bytes",
    "save_wav",
    "validate_extension",
]
