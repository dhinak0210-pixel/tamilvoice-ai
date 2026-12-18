"""CPU-optimized Tamil ASR inference service powered by Faster-Whisper."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from faster_whisper import WhisperModel

from tamilvoice.audio.audio_processor import TARGET_SAMPLE_RATE, load_audio

logger = logging.getLogger(__name__)

SUPPORTED_MODEL_SIZES: tuple[str, ...] = (
    "tiny",
    "base",
    "small",
    "tamil-small",
    "tamilvoice-finetuned",
)
TAMIL_SMALL_HF_ID = "vasista22/whisper-tamil-small"
DEFAULT_TAMIL_SMALL_DIR = (
    Path.home() / ".cache" / "tamilvoice" / "whisper-tamil-small-ct2"
)
DEFAULT_FINETUNED_DIR = (
    Path.home() / ".cache" / "tamilvoice" / "tamilvoice-finetuned-ct2"
)
SUPPORTED_TASKS: tuple[str, ...] = ("transcribe", "translate")
DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "model_config.yaml"
)


@dataclass(frozen=True)
class TranscriptionSegment:
    """Single timestamped speech recognition segment."""

    id: int
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class TranscriptionResult:
    """Structured output returned by SpeechService."""

    tamil_text: str | None
    english_text: str | None
    segments: list[TranscriptionSegment]
    duration_sec: float
    processing_time_sec: float
    model_used: str
    language: str = "ta"
    task: str = "transcribe"

    @property
    def text(self) -> str:
        """Primary text output for protocol compatibility."""
        if self.tamil_text is not None:
            return self.tamil_text
        return self.english_text or ""

    def to_dict(self) -> dict[str, Any]:
        """Convert result to a JSON-serializable dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class SpeechServiceConfig:
    """Configuration for Faster-Whisper Tamil ASR."""

    default_model_size: str = "tamil-small"
    language: str = "ta"
    default_task: str = "transcribe"
    device: str = "cpu"
    compute_type: str = "int8"
    cpu_threads: int = 4
    num_workers: int = 1
    beam_size: int = 5
    vad_filter: bool = True
    vad_parameters: dict[str, Any] = field(
        default_factory=lambda: {"min_silence_duration_ms": 500}
    )
    chunk_length_sec: int = 30
    max_upload_mb: float = 25.0
    max_duration_sec: float = 300.0
    max_loaded_models: int = 1
    download_root: str | None = None
    local_files_only: bool = False


def _resolve_max_loaded_models(configured: int = 1) -> int:
    """Resolve max_loaded_models from MAX_LOADED_ASR_MODELS env var or config."""
    env_val = os.environ.get("MAX_LOADED_ASR_MODELS")
    if env_val is not None and env_val.strip() != "":
        value = int(env_val)
    else:
        value = int(configured)
    if value < 1:
        raise ValueError(f"max_loaded_models must be >= 1, got {value}.")
    return value


def load_speech_config(config_path: str | Path | None = None) -> SpeechServiceConfig:
    """Load SpeechServiceConfig from YAML, falling back to defaults if absent."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.is_file():
        logger.warning(
            "Config file %s not found; using default SpeechServiceConfig.", path
        )
        return SpeechServiceConfig(
            max_loaded_models=_resolve_max_loaded_models(1),
        )

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    asr_cfg = raw.get("asr", {})
    audio_cfg = raw.get("audio", {})

    return SpeechServiceConfig(
        default_model_size=str(asr_cfg.get("default_model_size", "tamil-small")),
        language=str(asr_cfg.get("language", "ta")),
        default_task=str(asr_cfg.get("default_task", "transcribe")),
        device=str(asr_cfg.get("device", "cpu")),
        compute_type=str(asr_cfg.get("compute_type", "int8")),
        cpu_threads=int(asr_cfg.get("cpu_threads", 4)),
        num_workers=int(asr_cfg.get("num_workers", 1)),
        beam_size=int(asr_cfg.get("beam_size", 5)),
        vad_filter=bool(asr_cfg.get("vad_filter", True)),
        vad_parameters=dict(
            asr_cfg.get("vad_parameters", {"min_silence_duration_ms": 500})
        ),
        chunk_length_sec=int(asr_cfg.get("chunk_length_sec", 30)),
        max_upload_mb=float(audio_cfg.get("max_upload_mb", 25.0)),
        max_duration_sec=float(audio_cfg.get("max_duration_sec", 300.0)),
        max_loaded_models=_resolve_max_loaded_models(
            int(asr_cfg.get("max_loaded_models", 1))
        ),
    )


class SpeechService:
    """Thread-safe Faster-Whisper wrapper optimized for CPU Tamil speech recognition."""

    def __init__(self, config: SpeechServiceConfig | None = None) -> None:
        if config is None:
            self.config = SpeechServiceConfig(
                max_loaded_models=_resolve_max_loaded_models(1),
            )
        else:
            if config.max_loaded_models < 1:
                raise ValueError(
                    f"max_loaded_models must be >= 1, got {config.max_loaded_models}."
                )
            self.config = config
        self._validate_model_size(self.config.default_model_size)
        self._models: OrderedDict[str, WhisperModel] = OrderedDict()
        self._registry_lock = threading.Lock()
        self._model_locks: dict[str, threading.Lock] = {}

    @classmethod
    def from_config(cls, config_path: str | Path | None = None) -> SpeechService:
        """Instantiate SpeechService from a YAML configuration file."""
        return cls(config=load_speech_config(config_path))

    @staticmethod
    def _validate_model_size(model_size: str) -> str:
        if model_size not in SUPPORTED_MODEL_SIZES:
            supported = ", ".join(SUPPORTED_MODEL_SIZES)
            raise ValueError(
                f"Unsupported Whisper model_size '{model_size}'. Choose from: {supported}."
            )
        return model_size

    @staticmethod
    def _validate_task(task: str) -> str:
        if task not in SUPPORTED_TASKS:
            supported = ", ".join(SUPPORTED_TASKS)
            raise ValueError(
                f"Unsupported Whisper task '{task}'. Choose from: {supported}."
            )
        return task

    def _get_model_lock(self, model_size: str) -> threading.Lock:
        """Return the per-model lock, creating it under _registry_lock if absent."""
        with self._registry_lock:
            lock = self._model_locks.get(model_size)
            if lock is None:
                lock = threading.Lock()
                self._model_locks[model_size] = lock
            return lock

    def is_loaded(self, model_size: str | None = None) -> bool:
        """Return True if the specified (or default) model size is already loaded."""
        target = model_size or self.config.default_model_size
        with self._registry_lock:
            return target in self._models

    def _resolve_model_source(self, model_size: str) -> str:
        """Resolve a model_size key to a Faster-Whisper model ID or local CT2 directory."""
        if model_size == "tamilvoice-finetuned":
            env_dir = os.environ.get("TAMILVOICE_FINETUNED_DIR")
            target_dir = Path(env_dir) if env_dir else DEFAULT_FINETUNED_DIR
            if (target_dir / "model.bin").is_file():
                return str(target_dir)
            raise FileNotFoundError(
                f"Fine-tuned model not found at {target_dir}. "
                "Run scripts/finetune_whisper.py --export-ct2-dir to generate it."
            )

        if model_size != "tamil-small":
            return model_size

        env_dir = os.environ.get("TAMILVOICE_TAMIL_SMALL_DIR")
        target_dir = Path(env_dir) if env_dir else DEFAULT_TAMIL_SMALL_DIR
        if (target_dir / "model.bin").is_file():
            return str(target_dir)

        logger.info(
            "Converting %s to CTranslate2 (%s) at %s...",
            TAMIL_SMALL_HF_ID,
            self.config.compute_type,
            target_dir,
        )
        from ctranslate2.converters import TransformersConverter
        from transformers import WhisperProcessor

        target_dir.mkdir(parents=True, exist_ok=True)
        converter = TransformersConverter(TAMIL_SMALL_HF_ID)
        converter.convert(
            str(target_dir),
            quantization=self.config.compute_type,
            force=True,
        )
        proc = WhisperProcessor.from_pretrained(TAMIL_SMALL_HF_ID)
        proc.save_pretrained(target_dir)
        return str(target_dir)

    def load_model(self, model_size: str | None = None) -> WhisperModel:
        """Lazily load and cache a Faster-Whisper model with per-model locks and LRU eviction."""
        resolved_size = self._validate_model_size(
            model_size or self.config.default_model_size
        )
        with self._registry_lock:
            if resolved_size in self._models:
                self._models.move_to_end(resolved_size)
                return self._models[resolved_size]

        model_lock = self._get_model_lock(resolved_size)
        with model_lock:
            with self._registry_lock:
                if resolved_size in self._models:
                    self._models.move_to_end(resolved_size)
                    return self._models[resolved_size]

            model_source = self._resolve_model_source(resolved_size)
            logger.info(
                "Loading Faster-Whisper model '%s' (device=%s, compute_type=%s, threads=%d)",
                resolved_size,
                self.config.device,
                self.config.compute_type,
                self.config.cpu_threads,
            )
            model = WhisperModel(
                model_source,
                device=self.config.device,
                compute_type=self.config.compute_type,
                cpu_threads=self.config.cpu_threads,
                num_workers=self.config.num_workers,
                download_root=self.config.download_root,
                local_files_only=self.config.local_files_only,
            )

            with self._registry_lock:
                self._models[resolved_size] = model
                self._models.move_to_end(resolved_size)
                while len(self._models) > self.config.max_loaded_models:
                    evicted_size, _evicted_model = self._models.popitem(last=False)
                    logger.info(
                        "Evicted LRU Whisper model '%s' (max_loaded_models=%d).",
                        evicted_size,
                        self.config.max_loaded_models,
                    )
                return model

    def _prepare_audio(
        self, audio: str | Path | np.ndarray
    ) -> tuple[np.ndarray, float]:
        """Normalize input file path or numpy array to 16 kHz mono float32 samples."""
        if isinstance(audio, np.ndarray):
            arr = np.asarray(audio, dtype=np.float32)
            if arr.ndim == 2:
                arr = arr.mean(axis=1, dtype=np.float32)
            elif arr.ndim != 1:
                raise ValueError(f"Expected 1D or 2D audio array, got {arr.ndim}D.")
            if arr.size == 0:
                raise ValueError("Audio array is empty.")
            duration_sec = float(arr.shape[0]) / float(TARGET_SAMPLE_RATE)
            return arr, duration_sec

        processed = load_audio(
            audio,
            target_sr=TARGET_SAMPLE_RATE,
            max_upload_mb=self.config.max_upload_mb,
            max_duration_sec=self.config.max_duration_sec,
        )
        return processed.samples, processed.duration_sec

    def transcribe(
        self,
        audio: str | Path | np.ndarray,
        *,
        model_size: str | None = None,
        beam_size: int | None = None,
        vad_filter: bool | None = None,
        language: str | None = None,
        task: str | None = None,
    ) -> TranscriptionResult:
        """Transcribe Tamil speech (or translate directly to English when task='translate')."""
        resolved_task = self._validate_task(task or self.config.default_task)
        requested_size = model_size or self.config.default_model_size
        if resolved_task == "translate" and requested_size in {
            "tamil-small",
            "tamilvoice-finetuned",
        }:
            requested_size = "small"
        resolved_size = self._validate_model_size(requested_size)
        resolved_lang = language or self.config.language
        resolved_beam = beam_size if beam_size is not None else self.config.beam_size
        resolved_vad = vad_filter if vad_filter is not None else self.config.vad_filter

        samples, duration_sec = self._prepare_audio(audio)
        model = self.load_model(resolved_size)

        t0 = time.perf_counter()
        transcribe_kwargs: dict[str, Any] = {
            "language": resolved_lang,
            "task": resolved_task,
            "beam_size": resolved_beam,
            "vad_filter": resolved_vad,
            "chunk_length": self.config.chunk_length_sec,
            "condition_on_previous_text": False,
        }
        if (
            resolved_task == "transcribe"
            and resolved_lang == "ta"
            and resolved_size not in {"tamil-small", "tamilvoice-finetuned"}
        ):
            transcribe_kwargs["initial_prompt"] = "தமிழ் உரையாடல்."
        if resolved_vad:
            transcribe_kwargs["vad_parameters"] = self.config.vad_parameters

        segments_iter, _info = model.transcribe(samples, **transcribe_kwargs)
        segments: list[TranscriptionSegment] = []
        texts: list[str] = []
        for idx, seg in enumerate(segments_iter):
            clean_text = seg.text.strip()
            if not clean_text:
                continue
            segments.append(
                TranscriptionSegment(
                    id=idx,
                    start=round(float(seg.start), 3),
                    end=round(float(seg.end), 3),
                    text=clean_text,
                )
            )
            texts.append(clean_text)

        processing_time_sec = round(time.perf_counter() - t0, 4)
        joined_text = " ".join(texts).strip()

        tamil_text = joined_text if resolved_task == "transcribe" else None
        english_text = joined_text if resolved_task == "translate" else None

        return TranscriptionResult(
            tamil_text=tamil_text,
            english_text=english_text,
            segments=segments,
            duration_sec=round(duration_sec, 4),
            processing_time_sec=processing_time_sec,
            model_used=f"faster-whisper-{resolved_size}",
            language=resolved_lang,
            task=resolved_task,
        )

    def translate_direct(
        self,
        audio: str | Path | np.ndarray,
        *,
        model_size: str | None = None,
        beam_size: int | None = None,
        vad_filter: bool | None = None,
    ) -> TranscriptionResult:
        """Translate Tamil speech directly to English via Whisper task='translate'."""
        return self.transcribe(
            audio,
            model_size=model_size,
            beam_size=beam_size,
            vad_filter=vad_filter,
            language=self.config.language,
            task="translate",
        )

    def translate_audio_to_english(
        self,
        audio: str | Path | np.ndarray,
        *,
        model_size: str | None = None,
        beam_size: int | None = None,
        vad_filter: bool | None = None,
    ) -> TranscriptionResult:
        """Convenience helper for Whisper direct Tamil-audio-to-English translation."""
        return self.translate_direct(
            audio,
            model_size=model_size,
            beam_size=beam_size,
            vad_filter=vad_filter,
        )
