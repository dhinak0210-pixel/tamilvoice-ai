"""Pydantic v2 request and response schemas for TamilVoice AI REST API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class HealthResponse(BaseModel):
    """Response payload for GET /api/health."""

    status: Literal["ok", "degraded"] = "ok"
    asr_model: str
    asr_loaded: bool
    translation_model: str
    translation_loaded: bool
    device: str
    compute_type: str
    max_upload_mb: int
    max_duration_sec: int


class SegmentItem(BaseModel):
    """Timestamped transcript or translation segment."""

    id: int
    start: float
    end: float
    text: str | None = None
    tamil_text: str | None = None
    english_text: str | None = None


class TranscribeResponse(BaseModel):
    """Response payload for POST /api/transcribe."""

    request_id: str
    mode: Literal["transcribe"] = "transcribe"
    language: str = "ta"
    tamil_text: str
    english_text: str | None = None
    segments: list[SegmentItem] = Field(default_factory=list)
    duration_sec: float
    processing_time_sec: float
    model_used: str


class AudioTranslateResponse(BaseModel):
    """Response payload for POST /api/translate/audio."""

    request_id: str
    mode: Literal["translate_audio"] = "translate_audio"
    strategy: Literal["cascade", "whisper_direct", "both"]
    language: str = "ta"
    tamil_text: str | None = None
    english_text: str
    whisper_direct_english: str | None = None
    segments: list[SegmentItem] = Field(default_factory=list)
    duration_sec: float
    processing_time_sec: float
    asr_model_used: str
    translation_model_used: str


class TextTranslateRequest(BaseModel):
    """Request payload for POST /api/translate/text."""

    text: str = Field(..., min_length=1, max_length=5000)
    source_lang: Literal["ta"] = Field(default="ta")
    target_lang: Literal["en"] = Field(default="en")

    @field_validator("text")
    @classmethod
    def validate_non_empty_text(cls, value: str) -> str:
        """Strip whitespace and reject blank text inputs."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Input text must not be empty or whitespace.")
        return cleaned


class TextTranslateResponse(BaseModel):
    """Response payload for POST /api/translate/text."""

    request_id: str
    mode: Literal["translate_text"] = "translate_text"
    source_lang: str
    target_lang: str
    tamil_text: str
    english_text: str
    processing_time_sec: float
    translation_model_used: str


class ErrorResponse(BaseModel):
    """Structured error response body."""

    detail: str
    error_code: str
