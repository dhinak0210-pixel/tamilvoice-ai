"""Translation package for TamilVoice AI."""

from __future__ import annotations

from tamilvoice.translation.translation_service import (
    SUPPORTED_STRATEGIES,
    AudioTranslationResult,
    TamilTranslatorService,
    TextTranslationResult,
    TranslatedSegment,
    TranslationConfig,
    TranslationError,
    TranslationService,
)

__all__ = [
    "SUPPORTED_STRATEGIES",
    "AudioTranslationResult",
    "TamilTranslatorService",
    "TextTranslationResult",
    "TranslatedSegment",
    "TranslationConfig",
    "TranslationError",
    "TranslationService",
]
