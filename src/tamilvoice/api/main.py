"""FastAPI REST API for TamilVoice AI speech transcription and translation."""

from __future__ import annotations

import logging
import tempfile
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Annotated, Any

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from tamilvoice.api.schemas import (
    AudioTranslateResponse,
    ErrorResponse,
    HealthResponse,
    SegmentItem,
    TextTranslateRequest,
    TextTranslateResponse,
    TranscribeResponse,
)
from tamilvoice.asr.speech_service import (
    SUPPORTED_MODEL_SIZES,
    SpeechService,
    load_speech_config,
)
from tamilvoice.audio.audio_processor import (
    AudioProcessingError,
    load_audio,
    save_wav,
    validate_extension,
)
from tamilvoice.config import Settings, load_settings
from tamilvoice.translation.translation_service import (
    SUPPORTED_STRATEGIES,
    TamilTranslatorService,
    TranslationConfig,
    TranslationError,
)

logger = logging.getLogger(__name__)

_READ_CHUNK_BYTES = 64 * 1024


class APIError(Exception):
    """Structured API error mapped to ErrorResponse JSON."""

    def __init__(self, status_code: int, detail: str, error_code: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
        self.error_code = error_code


@dataclass(frozen=True)
class _AdaptedASRResult:
    """Adapter result exposing `.text` for TamilTranslatorService."""

    text: str
    segments: list[Any]
    language: str
    duration_sec: float
    model_used: str


class _SpeechServiceASRAdapter:
    """Adapts SpeechService to ASRServiceProtocol expected by TamilTranslatorService."""

    def __init__(self, speech_service: Any) -> None:
        self._speech = speech_service

    def transcribe(
        self,
        wav_path: Path,
        model_size: str = "small",
        beam_size: int = 5,
        vad_filter: bool = True,
    ) -> _AdaptedASRResult:
        res = self._speech.transcribe(
            wav_path,
            model_size=model_size,
            beam_size=beam_size,
            vad_filter=vad_filter,
            task="transcribe",
        )
        text = getattr(res, "tamil_text", None)
        if text is None:
            text = getattr(res, "text", "") or ""
        return _AdaptedASRResult(
            text=text,
            segments=list(res.segments),
            language=res.language,
            duration_sec=float(res.duration_sec),
            model_used=res.model_used,
        )

    def translate_direct(
        self,
        wav_path: Path,
        model_size: str = "small",
        beam_size: int = 5,
        vad_filter: bool = True,
    ) -> _AdaptedASRResult:
        if hasattr(self._speech, "translate_direct"):
            res = self._speech.translate_direct(
                wav_path,
                model_size=model_size,
                beam_size=beam_size,
                vad_filter=vad_filter,
            )
            text = getattr(res, "text", None) or getattr(res, "english_text", "") or ""
        else:
            res = self._speech.translate_audio_to_english(
                wav_path,
                model_size=model_size,
                beam_size=beam_size,
                vad_filter=vad_filter,
            )
            text = getattr(res, "english_text", None) or getattr(res, "text", "") or ""
        return _AdaptedASRResult(
            text=text,
            segments=list(res.segments),
            language=res.language,
            duration_sec=float(res.duration_sec),
            model_used=res.model_used,
        )


def _read_upload_bytes(upload: UploadFile, max_bytes: int, max_mb: int) -> bytes:
    """Read uploaded stream in chunks while enforcing maximum byte limit."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = upload.file.read(_READ_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise APIError(
                status_code=413,
                detail=f"Audio file exceeds maximum upload limit of {max_mb} MB.",
                error_code="FILE_TOO_LARGE",
            )
        chunks.append(chunk)
    if total == 0:
        raise APIError(
            status_code=400,
            detail="Uploaded audio file is empty.",
            error_code="EMPTY_FILE",
        )
    return b"".join(chunks)


def _validate_asr_params(model_size: str, beam_size: int) -> None:
    if model_size not in SUPPORTED_MODEL_SIZES:
        raise APIError(
            status_code=400,
            detail=f"Unsupported model_size '{model_size}'. Choose from: {', '.join(SUPPORTED_MODEL_SIZES)}.",
            error_code="INVALID_INPUT",
        )
    if not 1 <= beam_size <= 10:
        raise APIError(
            status_code=400,
            detail="beam_size must be between 1 and 10.",
            error_code="INVALID_INPUT",
        )


def _build_speech_service(settings: Settings) -> SpeechService:
    base_cfg = load_speech_config(settings.model_config_path)
    cfg = replace(
        base_cfg,
        default_model_size=settings.default_asr_model,
        device=settings.device,
        compute_type=settings.compute_type,
        cpu_threads=settings.cpu_threads,
        max_upload_mb=float(settings.max_upload_mb),
        max_duration_sec=float(settings.max_duration_sec),
    )
    return SpeechService(config=cfg)


def _build_translator_service(settings: Settings) -> TamilTranslatorService:
    if settings.translation_config_path.is_file():
        base_cfg = TranslationConfig.from_yaml(settings.translation_config_path)
        cfg = replace(
            base_cfg,
            model_id=settings.translation_model_id,
            device=settings.device,
        )
    else:
        cfg = TranslationConfig(
            model_id=settings.translation_model_id,
            device=settings.device,
        )
    return TamilTranslatorService(config=cfg)


def create_app(
    settings: Settings | None = None,
    speech_service: Any | None = None,
    translator_service: Any | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    resolved_settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        cfg: Settings = application.state.settings
        if application.state.speech_service is None:
            application.state.speech_service = _build_speech_service(cfg)
        if application.state.translator_service is None:
            application.state.translator_service = _build_translator_service(cfg)

        if cfg.preload_asr:
            application.state.speech_service.load_model()
        if cfg.preload_translation:
            application.state.translator_service.load()

        logger.info(
            "TamilVoice AI ready (asr_model=%s, translation_model=%s, device=%s)",
            cfg.default_asr_model,
            cfg.translation_model_id,
            cfg.device,
        )
        yield

    application = FastAPI(
        title="TamilVoice AI",
        version="0.1.0",
        description="Zero-budget local Tamil Speech-to-Text and Tamil-to-English Translation API",
        lifespan=lifespan,
    )

    application.state.settings = resolved_settings
    application.state.speech_service = speech_service
    application.state.translator_service = translator_service

    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(resolved_settings.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @application.exception_handler(APIError)
    async def handle_api_error(_request: Request, exc: APIError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(detail=exc.detail, error_code=exc.error_code).model_dump(),
        )

    @application.exception_handler(AudioProcessingError)
    async def handle_audio_error(
        _request: Request, exc: AudioProcessingError
    ) -> JSONResponse:
        status_code = 413 if exc.error_code in {"FILE_TOO_LARGE", "AUDIO_TOO_LONG"} else 400
        return JSONResponse(
            status_code=status_code,
            content=ErrorResponse(detail=str(exc), error_code=exc.error_code).model_dump(),
        )

    @application.exception_handler(TranslationError)
    async def handle_translation_error(
        _request: Request, exc: TranslationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(detail=exc.message, error_code=exc.error_code).model_dump(),
        )

    @application.exception_handler(HTTPException)
    async def handle_http_error(_request: Request, exc: HTTPException) -> JSONResponse:
        code_map = {
            400: "INVALID_INPUT",
            413: "FILE_TOO_LARGE",
            503: "MODEL_UNAVAILABLE",
        }
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(
                detail=str(exc.detail),
                error_code=code_map.get(exc.status_code, "HTTP_ERROR"),
            ).model_dump(),
        )

    @application.get("/api/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        """Return service readiness, loaded models, and upload limits."""
        cfg: Settings = request.app.state.settings
        asr = request.app.state.speech_service
        translator = request.app.state.translator_service

        asr_loaded = bool(asr.is_loaded(cfg.default_asr_model)) if asr is not None else False
        trans_loaded = bool(translator.is_loaded) if translator is not None else False

        return HealthResponse(
            status="ok",
            asr_model=cfg.default_asr_model,
            asr_loaded=asr_loaded,
            translation_model=cfg.translation_model_id,
            translation_loaded=trans_loaded,
            device=cfg.device,
            compute_type=cfg.compute_type,
            max_upload_mb=cfg.max_upload_mb,
            max_duration_sec=cfg.max_duration_sec,
        )

    @application.post("/api/transcribe", response_model=TranscribeResponse)
    def transcribe_audio(
        request: Request,
        file: Annotated[UploadFile, File(...)],
        model_size: Annotated[str | None, Form()] = None,
        beam_size: Annotated[int, Form()] = 1,
        vad_filter: Annotated[bool, Form()] = True,
    ) -> TranscribeResponse:
        """Transcribe uploaded Tamil audio into Tamil script."""
        cfg: Settings = request.app.state.settings
        resolved_model = model_size or cfg.default_asr_model
        _validate_asr_params(resolved_model, beam_size)

        safe_name = Path(file.filename or "").name
        ext = validate_extension(safe_name)
        payload = _read_upload_bytes(file, cfg.max_upload_bytes, cfg.max_upload_mb)

        asr = request.app.state.speech_service
        if asr is None:
            raise APIError(503, "ASR service is unavailable.", "MODEL_UNAVAILABLE")

        request_id = str(uuid.uuid4())
        tmp_dir = tempfile.TemporaryDirectory(prefix="tamilvoice_")
        try:
            raw_path = Path(tmp_dir.name) / f"upload{ext}"
            raw_path.write_bytes(payload)

            processed = load_audio(
                raw_path,
                max_upload_mb=float(cfg.max_upload_mb),
                max_duration_sec=float(cfg.max_duration_sec),
            )
            wav_path = Path(tmp_dir.name) / "normalized.wav"
            save_wav(processed.samples, wav_path)

            try:
                result = asr.transcribe(
                    wav_path,
                    model_size=resolved_model,
                    beam_size=beam_size,
                    vad_filter=vad_filter,
                    task="transcribe",
                )
            except (RuntimeError, OSError) as exc:
                logger.exception("ASR inference failed for request_id=%s", request_id)
                raise APIError(
                    503, f"ASR model unavailable: {exc}", "MODEL_UNAVAILABLE"
                ) from exc

            segments = [
                SegmentItem(
                    id=int(seg.id),
                    start=float(seg.start),
                    end=float(seg.end),
                    text=str(seg.text),
                )
                for seg in result.segments
            ]

            logger.info(
                "transcribe completed request_id=%s duration_sec=%.2f processing_time_sec=%.2f",
                request_id,
                processed.duration_sec,
                result.processing_time_sec,
            )

            return TranscribeResponse(
                request_id=request_id,
                language=result.language or "ta",
                tamil_text=result.tamil_text or "",
                english_text=None,
                segments=segments,
                duration_sec=round(processed.duration_sec, 4),
                processing_time_sec=float(result.processing_time_sec),
                model_used=result.model_used,
            )
        finally:
            tmp_dir.cleanup()

    @application.post("/api/translate/audio", response_model=AudioTranslateResponse)
    def translate_audio(
        request: Request,
        file: Annotated[UploadFile, File(...)],
        strategy: Annotated[str, Form()] = "cascade",
        model_size: Annotated[str | None, Form()] = None,
        beam_size: Annotated[int, Form()] = 1,
        vad_filter: Annotated[bool, Form()] = True,
    ) -> AudioTranslateResponse:
        """Translate Tamil speech to English using cascade, whisper_direct, or both."""
        cfg: Settings = request.app.state.settings
        resolved_model = model_size or cfg.default_asr_model
        _validate_asr_params(resolved_model, beam_size)

        if strategy not in SUPPORTED_STRATEGIES:
            raise APIError(
                status_code=400,
                detail=f"Invalid translation strategy '{strategy}'. Must be one of {SUPPORTED_STRATEGIES}.",
                error_code="INVALID_STRATEGY",
            )

        safe_name = Path(file.filename or "").name
        ext = validate_extension(safe_name)
        payload = _read_upload_bytes(file, cfg.max_upload_bytes, cfg.max_upload_mb)

        asr = request.app.state.speech_service
        translator = request.app.state.translator_service
        if asr is None or translator is None:
            raise APIError(503, "Speech or translation service is unavailable.", "MODEL_UNAVAILABLE")

        request_id = str(uuid.uuid4())
        tmp_dir = tempfile.TemporaryDirectory(prefix="tamilvoice_")
        try:
            raw_path = Path(tmp_dir.name) / f"upload{ext}"
            raw_path.write_bytes(payload)

            processed = load_audio(
                raw_path,
                max_upload_mb=float(cfg.max_upload_mb),
                max_duration_sec=float(cfg.max_duration_sec),
            )
            wav_path = Path(tmp_dir.name) / "normalized.wav"
            save_wav(processed.samples, wav_path)

            adapter = _SpeechServiceASRAdapter(asr)
            try:
                result = translator.translate_audio(
                    wav_path,
                    asr_service=adapter,
                    strategy=strategy,
                    model_size=resolved_model,
                    beam_size=beam_size,
                    vad_filter=vad_filter,
                )
            except (TranslationError, APIError):
                raise
            except (RuntimeError, OSError) as exc:
                logger.exception("Audio translation failed for request_id=%s", request_id)
                raise APIError(
                    503, f"Translation or ASR model unavailable: {exc}", "MODEL_UNAVAILABLE"
                ) from exc

            segments = [
                SegmentItem(
                    id=int(seg.id),
                    start=float(seg.start),
                    end=float(seg.end),
                    tamil_text=seg.tamil_text,
                    english_text=seg.english_text,
                )
                for seg in result.segments
            ]

            logger.info(
                "translate_audio completed request_id=%s strategy=%s duration_sec=%.2f processing_time_sec=%.2f",
                request_id,
                strategy,
                processed.duration_sec,
                result.processing_time_sec,
            )

            return AudioTranslateResponse(
                request_id=request_id,
                strategy=strategy,  # type: ignore[arg-type]
                language=result.language or "ta",
                tamil_text=result.tamil_text,
                english_text=result.english_text,
                whisper_direct_english=result.whisper_direct_english,
                segments=segments,
                duration_sec=round(processed.duration_sec, 4),
                processing_time_sec=float(result.processing_time_sec),
                asr_model_used=result.asr_model_used,
                translation_model_used=result.translation_model_used,
            )
        finally:
            tmp_dir.cleanup()

    @application.post("/api/translate/text", response_model=TextTranslateResponse)
    def translate_text(
        request: Request,
        body: TextTranslateRequest,
    ) -> TextTranslateResponse:
        """Translate Tamil text to English."""
        translator = request.app.state.translator_service
        if translator is None:
            raise APIError(503, "Translation service is unavailable.", "MODEL_UNAVAILABLE")

        request_id = str(uuid.uuid4())
        result = translator.translate_text(
            body.text,
            source_lang=body.source_lang,
            target_lang=body.target_lang,
        )

        logger.info(
            "translate_text completed request_id=%s processing_time_sec=%.2f",
            request_id,
            result.processing_time_sec,
        )

        return TextTranslateResponse(
            request_id=request_id,
            source_lang=result.source_lang,
            target_lang=result.target_lang,
            tamil_text=result.tamil_text,
            english_text=result.english_text,
            processing_time_sec=float(result.processing_time_sec),
            translation_model_used=result.translation_model_used,
        )

    if resolved_settings.frontend_dir.is_dir():
        application.mount(
            "/",
            StaticFiles(directory=str(resolved_settings.frontend_dir), html=True),
            name="frontend",
        )

    return application


app = create_app()


if __name__ == "__main__":
    runtime_settings = load_settings()
    uvicorn.run(
        "tamilvoice.api.main:app",
        host=runtime_settings.host,
        port=runtime_settings.port,
        reload=False,
    )
