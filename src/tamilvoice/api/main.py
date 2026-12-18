"""FastAPI REST API for TamilVoice AI speech transcription and translation."""

from __future__ import annotations

import hmac
import logging
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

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
    load_audio_bytes,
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
_INTERNAL_PATH_RE = re.compile(r"(?:^|\s)(?:/tmp/|/home/|/var/|/usr/|/etc/|[A-Za-z]:\\)")

_SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "microphone=(self)",
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self'; "
        "img-src 'self' data:; media-src 'self' blob:; connect-src 'self'"
    ),
}

REQUEST_COUNT = Counter(
    "tamilvoice_requests_total",
    "Total inference HTTP requests",
    ["endpoint", "status"],
)
ERROR_COUNT = Counter(
    "tamilvoice_errors_total",
    "Total API errors",
    ["endpoint", "error_code"],
)
INFERENCE_DURATION = Histogram(
    "tamilvoice_inference_duration_seconds",
    "Inference request duration in seconds",
    ["endpoint"],
)
ACTIVE_REQUESTS = Gauge(
    "tamilvoice_active_requests",
    "Number of currently active inference requests",
)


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

    def __init__(
        self, speech_service: Any, audio_samples: np.ndarray | None = None
    ) -> None:
        self._speech = speech_service
        self._audio_samples = audio_samples

    def _resolve_audio(self, wav_path: Path) -> Path | np.ndarray:
        return self._audio_samples if self._audio_samples is not None else wav_path

    def transcribe(
        self,
        wav_path: Path,
        model_size: str = "small",
        beam_size: int = 5,
        vad_filter: bool = True,
    ) -> _AdaptedASRResult:
        res = self._speech.transcribe(
            self._resolve_audio(wav_path),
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
        audio_input = self._resolve_audio(wav_path)
        if hasattr(self._speech, "translate_direct"):
            res = self._speech.translate_direct(
                audio_input,
                model_size=model_size,
                beam_size=beam_size,
                vad_filter=vad_filter,
            )
            text = getattr(res, "text", None) or getattr(res, "english_text", "") or ""
        else:
            res = self._speech.translate_audio_to_english(
                audio_input,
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


def _sanitize_error_detail(message: str, fallback: str) -> str:
    """Strip internal filesystem paths or raw exception leakage from client error details."""
    if not message or _INTERNAL_PATH_RE.search(message):
        return fallback
    return message


def _verify_api_key(request: Request, cfg: Settings) -> None:
    """Enforce optional X-API-Key header using constant-time comparison."""
    if not cfg.api_key:
        return
    provided = request.headers.get("X-API-Key", "")
    if not provided or not hmac.compare_digest(provided, cfg.api_key):
        raise APIError(401, "Invalid or missing API key.", "UNAUTHORIZED")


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
    limiter = Limiter(key_func=get_remote_address)
    inference_semaphore = threading.Semaphore(resolved_settings.max_concurrent_inferences)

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
    application.state.limiter = limiter
    application.state.inference_semaphore = inference_semaphore

    @application.middleware("http")
    async def add_security_headers(request: Request, call_next: Any) -> Response:
        response: Response = await call_next(request)
        for header, value in _SECURITY_HEADERS.items():
            response.headers.setdefault(header, value)
        return response

    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(resolved_settings.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-API-Key"],
    )

    @application.exception_handler(RateLimitExceeded)
    async def handle_rate_limit(request: Request, _exc: RateLimitExceeded) -> JSONResponse:
        ERROR_COUNT.labels(endpoint=request.url.path, error_code="RATE_LIMITED").inc()
        return JSONResponse(
            status_code=429,
            content=ErrorResponse(
                detail="Rate limit exceeded. Please try again later.",
                error_code="RATE_LIMITED",
            ).model_dump(),
        )

    @application.exception_handler(APIError)
    async def handle_api_error(request: Request, exc: APIError) -> JSONResponse:
        ERROR_COUNT.labels(endpoint=request.url.path, error_code=exc.error_code).inc()
        detail = _sanitize_error_detail(exc.detail, "Request could not be processed.")
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(detail=detail, error_code=exc.error_code).model_dump(),
        )

    @application.exception_handler(AudioProcessingError)
    async def handle_audio_error(
        request: Request, exc: AudioProcessingError
    ) -> JSONResponse:
        logger.warning("Audio processing error (%s): %s", exc.error_code, exc)
        ERROR_COUNT.labels(endpoint=request.url.path, error_code=exc.error_code).inc()
        status_code = 413 if exc.error_code in {"FILE_TOO_LARGE", "AUDIO_TOO_LONG"} else 400
        detail = _sanitize_error_detail(str(exc), "Invalid or unreadable audio file.")
        return JSONResponse(
            status_code=status_code,
            content=ErrorResponse(detail=detail, error_code=exc.error_code).model_dump(),
        )

    @application.exception_handler(TranslationError)
    async def handle_translation_error(
        request: Request, exc: TranslationError
    ) -> JSONResponse:
        logger.warning("Translation error (%s): %s", exc.error_code, exc.message)
        ERROR_COUNT.labels(endpoint=request.url.path, error_code=exc.error_code).inc()
        fallback = (
            "Translation model is currently unavailable."
            if exc.status_code >= 500
            else "Invalid translation request."
        )
        detail = _sanitize_error_detail(exc.message, fallback)
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(detail=detail, error_code=exc.error_code).model_dump(),
        )

    @application.exception_handler(HTTPException)
    async def handle_http_error(request: Request, exc: HTTPException) -> JSONResponse:
        code_map = {
            400: "INVALID_INPUT",
            401: "UNAUTHORIZED",
            413: "FILE_TOO_LARGE",
            429: "RATE_LIMITED",
            503: "MODEL_UNAVAILABLE",
        }
        error_code = code_map.get(exc.status_code, "HTTP_ERROR")
        ERROR_COUNT.labels(endpoint=request.url.path, error_code=error_code).inc()
        detail = _sanitize_error_detail(str(exc.detail), "Request failed.")
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(detail=detail, error_code=error_code).model_dump(),
        )

    @application.exception_handler(Exception)
    async def handle_unhandled_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s: %s", request.url.path, exc)
        ERROR_COUNT.labels(endpoint=request.url.path, error_code="INTERNAL_ERROR").inc()
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                detail="An internal server error occurred.",
                error_code="INTERNAL_ERROR",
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
        status = "degraded" if (asr is None or translator is None) else "ok"

        return HealthResponse(
            status=status,
            asr_model=cfg.default_asr_model,
            asr_loaded=asr_loaded,
            translation_model=cfg.translation_model_id,
            translation_loaded=trans_loaded,
            device=cfg.device,
            compute_type=cfg.compute_type,
            max_upload_mb=cfg.max_upload_mb,
            max_duration_sec=cfg.max_duration_sec,
        )

    @application.get("/api/ready")
    def ready(request: Request) -> JSONResponse:
        """Return 200 when both ASR and translation services are initialized, else 503."""
        asr = request.app.state.speech_service
        translator = request.app.state.translator_service
        is_ready = asr is not None and translator is not None
        return JSONResponse(
            status_code=200 if is_ready else 503,
            content={"ready": is_ready},
        )

    @application.get("/metrics")
    def metrics(request: Request) -> Response:
        """Expose Prometheus metrics (protected by X-API-Key when configured)."""
        _verify_api_key(request, request.app.state.settings)
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @application.post("/api/transcribe", response_model=TranscribeResponse)
    @limiter.limit(lambda: resolved_settings.rate_limit_audio)
    def transcribe_audio(
        request: Request,
        file: Annotated[UploadFile, File(...)],
        model_size: Annotated[str | None, Form()] = None,
        beam_size: Annotated[int, Form()] = 1,
        vad_filter: Annotated[bool, Form()] = True,
    ) -> TranscribeResponse:
        """Transcribe uploaded Tamil audio into Tamil script."""
        cfg: Settings = request.app.state.settings
        _verify_api_key(request, cfg)

        resolved_model = model_size or cfg.default_asr_model
        _validate_asr_params(resolved_model, beam_size)

        safe_name = Path(file.filename or "").name
        validate_extension(safe_name)
        payload = _read_upload_bytes(file, cfg.max_upload_bytes, cfg.max_upload_mb)

        asr = request.app.state.speech_service
        if asr is None:
            raise APIError(503, "ASR service is unavailable.", "MODEL_UNAVAILABLE")

        request_id = str(uuid.uuid4())
        t0 = time.perf_counter()
        ACTIVE_REQUESTS.inc()
        try:
            with inference_semaphore:
                processed = load_audio_bytes(
                    payload,
                    filename=safe_name,
                    max_upload_mb=float(cfg.max_upload_mb),
                    max_duration_sec=float(cfg.max_duration_sec),
                )
                try:
                    result = asr.transcribe(
                        processed.samples,
                        model_size=resolved_model,
                        beam_size=beam_size,
                        vad_filter=vad_filter,
                        task="transcribe",
                    )
                except (RuntimeError, OSError) as exc:
                    logger.exception("ASR inference failed for request_id=%s", request_id)
                    raise APIError(
                        503, "ASR model is currently unavailable.", "MODEL_UNAVAILABLE"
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
            REQUEST_COUNT.labels(endpoint="/api/transcribe", status="200").inc()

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
            INFERENCE_DURATION.labels(endpoint="/api/transcribe").observe(
                time.perf_counter() - t0
            )
            ACTIVE_REQUESTS.dec()

    @application.post("/api/translate/audio", response_model=AudioTranslateResponse)
    @limiter.limit(lambda: resolved_settings.rate_limit_audio)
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
        _verify_api_key(request, cfg)

        resolved_model = model_size or cfg.default_asr_model
        _validate_asr_params(resolved_model, beam_size)

        if strategy not in SUPPORTED_STRATEGIES:
            raise APIError(
                status_code=400,
                detail=f"Invalid translation strategy '{strategy}'. Must be one of {SUPPORTED_STRATEGIES}.",
                error_code="INVALID_STRATEGY",
            )

        safe_name = Path(file.filename or "").name
        validate_extension(safe_name)
        payload = _read_upload_bytes(file, cfg.max_upload_bytes, cfg.max_upload_mb)

        asr = request.app.state.speech_service
        translator = request.app.state.translator_service
        if asr is None or translator is None:
            raise APIError(503, "Speech or translation service is unavailable.", "MODEL_UNAVAILABLE")

        request_id = str(uuid.uuid4())
        t0 = time.perf_counter()
        ACTIVE_REQUESTS.inc()
        try:
            with inference_semaphore:
                processed = load_audio_bytes(
                    payload,
                    filename=safe_name,
                    max_upload_mb=float(cfg.max_upload_mb),
                    max_duration_sec=float(cfg.max_duration_sec),
                )
                adapter = _SpeechServiceASRAdapter(asr, audio_samples=processed.samples)
                try:
                    result = translator.translate_audio(
                        "in_memory.wav",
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
                        503,
                        "Translation or ASR model is currently unavailable.",
                        "MODEL_UNAVAILABLE",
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
            REQUEST_COUNT.labels(endpoint="/api/translate/audio", status="200").inc()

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
            INFERENCE_DURATION.labels(endpoint="/api/translate/audio").observe(
                time.perf_counter() - t0
            )
            ACTIVE_REQUESTS.dec()

    @application.post("/api/translate/text", response_model=TextTranslateResponse)
    @limiter.limit(lambda: resolved_settings.rate_limit_text)
    def translate_text(
        request: Request,
        body: TextTranslateRequest,
    ) -> TextTranslateResponse:
        """Translate Tamil text to English."""
        cfg: Settings = request.app.state.settings
        _verify_api_key(request, cfg)

        translator = request.app.state.translator_service
        if translator is None:
            raise APIError(503, "Translation service is unavailable.", "MODEL_UNAVAILABLE")

        request_id = str(uuid.uuid4())
        t0 = time.perf_counter()
        ACTIVE_REQUESTS.inc()
        try:
            with inference_semaphore:
                try:
                    result = translator.translate_text(
                        body.text,
                        source_lang=body.source_lang,
                        target_lang=body.target_lang,
                    )
                except (TranslationError, APIError):
                    raise
                except (RuntimeError, OSError) as exc:
                    logger.exception("Text translation failed for request_id=%s", request_id)
                    raise APIError(
                        503,
                        "Translation model is currently unavailable.",
                        "MODEL_UNAVAILABLE",
                    ) from exc

            logger.info(
                "translate_text completed request_id=%s processing_time_sec=%.2f",
                request_id,
                result.processing_time_sec,
            )
            REQUEST_COUNT.labels(endpoint="/api/translate/text", status="200").inc()

            return TextTranslateResponse(
                request_id=request_id,
                source_lang=result.source_lang,
                target_lang=result.target_lang,
                tamil_text=result.tamil_text,
                english_text=result.english_text,
                processing_time_sec=float(result.processing_time_sec),
                translation_model_used=result.translation_model_used,
            )
        finally:
            INFERENCE_DURATION.labels(endpoint="/api/translate/text").observe(
                time.perf_counter() - t0
            )
            ACTIVE_REQUESTS.dec()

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
