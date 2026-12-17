"""Speech recognition services for TamilVoice AI."""

from __future__ import annotations

from tamilvoice.asr.speech_service import (
    SUPPORTED_MODEL_SIZES,
    SUPPORTED_TASKS,
    SpeechService,
    SpeechServiceConfig,
    TranscriptionResult,
    TranscriptionSegment,
    load_speech_config,
)

__all__ = [
    "SUPPORTED_MODEL_SIZES",
    "SUPPORTED_TASKS",
    "SpeechService",
    "SpeechServiceConfig",
    "TranscriptionResult",
    "TranscriptionSegment",
    "load_speech_config",
]
