"""Tamil-to-English text and audio translation service for TamilVoice AI."""

from __future__ import annotations

import inspect
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import yaml

logger = logging.getLogger(__name__)

SUPPORTED_STRATEGIES = ("cascade", "whisper_direct", "both")
DEFAULT_LANGUAGE_CODES: dict[str, str] = {
    "ta": "tam_Taml",
    "en": "eng_Latn",
    "tam_Taml": "tam_Taml",
    "eng_Latn": "eng_Latn",
}


class TranslationError(Exception):
    """Domain error raised when translation input validation or inference fails."""

    def __init__(
        self,
        message: str,
        error_code: str = "TRANSLATION_ERROR",
        status_code: int = 500,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.status_code = status_code


class ASRSegmentProtocol(Protocol):
    """Structural protocol matching an ASR transcript segment."""

    id: int
    start: float
    end: float
    text: str


class ASRResultProtocol(Protocol):
    """Structural protocol matching SpeechService's TranscriptionResult or legacy ASRResult."""

    segments: list[Any]
    language: str
    duration_sec: float
    model_used: str


class ASRServiceProtocol(Protocol):
    """Structural protocol matching SpeechService / ASR service adapters."""

    def transcribe(
        self,
        audio: str | Path | Any,
        *,
        model_size: str | None = None,
        beam_size: int | None = None,
        vad_filter: bool | None = None,
    ) -> ASRResultProtocol: ...

    def translate_direct(
        self,
        audio: str | Path | Any,
        *,
        model_size: str | None = None,
        beam_size: int | None = None,
        vad_filter: bool | None = None,
    ) -> ASRResultProtocol: ...


@dataclass(frozen=True)
class TranslationConfig:
    """Configuration for Tamil-to-English neural machine translation."""

    model_id: str = "Helsinki-NLP/opus-mt-dra-en"
    source_lang: str = "tam_Taml"
    target_lang: str = "eng_Latn"
    device: str = "cpu"
    torch_dtype: str = "float32"
    low_cpu_mem_usage: bool = True
    lazy_load: bool = True
    max_new_tokens: int = 256
    num_beams: int = 1
    no_repeat_ngram_size: int = 3
    early_stopping: bool = False
    max_input_chars: int = 5000
    batch_size: int = 8
    language_codes: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_LANGUAGE_CODES))

    @classmethod
    def from_yaml(cls, config_path: Path) -> TranslationConfig:
        """Load translation configuration from a YAML file."""
        if not config_path.exists():
            raise FileNotFoundError(f"Translation config not found: {config_path}")

        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        model_cfg = raw.get("model", {})
        gen_cfg = raw.get("generation", {})
        limits_cfg = raw.get("limits", {})
        lang_cfg = raw.get("language_codes", {})

        merged_langs = dict(DEFAULT_LANGUAGE_CODES)
        for key, value in lang_cfg.items():
            merged_langs[str(key)] = str(value)

        return cls(
            model_id=str(model_cfg.get("model_id", cls.model_id)),
            source_lang=str(model_cfg.get("source_lang", cls.source_lang)),
            target_lang=str(model_cfg.get("target_lang", cls.target_lang)),
            device=str(model_cfg.get("device", cls.device)),
            torch_dtype=str(model_cfg.get("torch_dtype", cls.torch_dtype)),
            low_cpu_mem_usage=bool(model_cfg.get("low_cpu_mem_usage", cls.low_cpu_mem_usage)),
            lazy_load=bool(model_cfg.get("lazy_load", cls.lazy_load)),
            max_new_tokens=int(gen_cfg.get("max_new_tokens", cls.max_new_tokens)),
            num_beams=int(gen_cfg.get("num_beams", cls.num_beams)),
            no_repeat_ngram_size=int(gen_cfg.get("no_repeat_ngram_size", cls.no_repeat_ngram_size)),
            early_stopping=bool(gen_cfg.get("early_stopping", cls.early_stopping)),
            max_input_chars=int(limits_cfg.get("max_input_chars", cls.max_input_chars)),
            batch_size=int(limits_cfg.get("batch_size", cls.batch_size)),
            language_codes=merged_langs,
        )


@dataclass(frozen=True)
class TextTranslationResult:
    """Structured result for Tamil-to-English text translation."""

    tamil_text: str
    english_text: str
    source_lang: str
    target_lang: str
    processing_time_sec: float
    translation_model_used: str


@dataclass(frozen=True)
class TranslatedSegment:
    """Timestamped segment keeping Tamil and English outputs strictly separate."""

    id: int
    start: float
    end: float
    tamil_text: str | None
    english_text: str


@dataclass(frozen=True)
class AudioTranslationResult:
    """Structured result for Tamil audio-to-English translation."""

    strategy: str
    language: str
    tamil_text: str | None
    english_text: str
    whisper_direct_english: str | None
    segments: list[TranslatedSegment]
    duration_sec: float
    processing_time_sec: float
    asr_model_used: str
    translation_model_used: str


class TamilTranslatorService:
    """CPU-friendly Tamil-to-English translation service using MarianMT / NLLB-200."""

    def __init__(self, config: TranslationConfig | None = None) -> None:
        self.config = config or TranslationConfig()
        self._lock = threading.Lock()
        self._model: Any = None
        self._tokenizer: Any = None

    @property
    def is_loaded(self) -> bool:
        """Return True when both tokenizer and model are loaded in memory."""
        return self._model is not None and self._tokenizer is not None

    @property
    def model_name(self) -> str:
        """Return configured Hugging Face model identifier."""
        return self.config.model_id

    def load(self) -> None:
        """Load tokenizer and Seq2Seq translation model in a thread-safe manner."""
        if self.is_loaded:
            return

        with self._lock:
            if self.is_loaded:
                return
            try:
                import torch
                import transformers
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

                dtype_map = {
                    "float32": torch.float32,
                    "fp32": torch.float32,
                    "float16": torch.float16,
                    "fp16": torch.float16,
                    "bfloat16": torch.bfloat16,
                    "bf16": torch.bfloat16,
                }
                torch_dtype = dtype_map.get(self.config.torch_dtype.lower(), torch.float32)

                logger.info("Loading translation model: %s", self.config.model_id)
                revision = (
                    "refs/pr/3"
                    if self.config.model_id == "Helsinki-NLP/opus-mt-dra-en"
                    else None
                )
                tok_kwargs: dict[str, Any] = {}
                if revision:
                    tok_kwargs["revision"] = revision
                tokenizer = AutoTokenizer.from_pretrained(self.config.model_id, **tok_kwargs)
                if hasattr(tokenizer, "src_lang"):
                    tokenizer.src_lang = self.config.source_lang

                sig = inspect.signature(AutoModelForSeq2SeqLM.from_pretrained)
                model_kwargs: dict[str, Any] = {
                    "low_cpu_mem_usage": self.config.low_cpu_mem_usage,
                }
                if revision:
                    model_kwargs["revision"] = revision
                    model_kwargs["use_safetensors"] = True
                if "dtype" in sig.parameters:
                    model_kwargs["dtype"] = torch_dtype
                elif "torch_dtype" in sig.parameters:
                    model_kwargs["torch_dtype"] = torch_dtype
                else:
                    major_version = int(transformers.__version__.split(".", 1)[0])
                    dtype_key = "dtype" if major_version >= 5 else "torch_dtype"
                    model_kwargs[dtype_key] = torch_dtype

                model = AutoModelForSeq2SeqLM.from_pretrained(
                    self.config.model_id,
                    **model_kwargs,
                )
                if self.config.device and self.config.device != "cpu":
                    model = model.to(self.config.device)
                if getattr(model, "generation_config", None) is not None:
                    model.generation_config.max_length = None
                model.eval()

                self._tokenizer = tokenizer
                self._model = model
                logger.info("Loaded translation model: %s", self.config.model_id)
            except Exception as exc:
                logger.exception("Failed to load translation model %s", self.config.model_id)
                raise TranslationError(
                    "Translation model is currently unavailable.",
                    error_code="MODEL_UNAVAILABLE",
                    status_code=503,
                ) from exc

    def _resolve_lang_code(self, lang: str) -> str:
        """Map short ISO codes ('ta', 'en') or NLLB codes to configured codes."""
        normalized = lang.strip()
        resolved = self.config.language_codes.get(normalized)
        if resolved is None:
            raise TranslationError(
                f"Unsupported language code: {lang!r}",
                error_code="INVALID_INPUT",
                status_code=400,
            )
        return resolved

    def _validate_text(self, text: str) -> str:
        """Validate and normalize input text before translation."""
        if not isinstance(text, str):
            raise TranslationError(
                "Input text must be a string.",
                error_code="INVALID_INPUT",
                status_code=400,
            )
        cleaned = text.strip()
        if not cleaned:
            raise TranslationError(
                "Input text must not be empty.",
                error_code="INVALID_INPUT",
                status_code=400,
            )
        if len(cleaned) > self.config.max_input_chars:
            raise TranslationError(
                f"Input text exceeds max length of {self.config.max_input_chars} characters.",
                error_code="INVALID_INPUT",
                status_code=400,
            )
        return cleaned

    def translate(
        self,
        text: str,
        source_lang: str = "ta",
        target_lang: str = "en",
    ) -> str:
        """Translate a single Tamil string to English."""
        results = self.translate_batch([text], source_lang=source_lang, target_lang=target_lang)
        return results[0]

    def translate_batch(
        self,
        texts: list[str],
        source_lang: str = "ta",
        target_lang: str = "en",
    ) -> list[str]:
        """Translate a list of Tamil strings to English."""
        if not texts:
            raise TranslationError(
                "Input text list must not be empty.",
                error_code="INVALID_INPUT",
                status_code=400,
            )

        src_code = self._resolve_lang_code(source_lang)
        tgt_code = self._resolve_lang_code(target_lang)
        if src_code == tgt_code:
            raise TranslationError(
                "Source and target languages must be different.",
                error_code="INVALID_INPUT",
                status_code=400,
            )

        cleaned_texts = [self._validate_text(item) for item in texts]

        if not self.is_loaded:
            self.load()

        try:
            import torch

            assert self._tokenizer is not None
            assert self._model is not None

            # Expand any oversized (> 400 tokens) text items so nothing is silently truncated.
            expanded_texts: list[str] = []
            group_sizes: list[int] = []
            for item in cleaned_texts:
                sub_chunks = self._chunk_text_by_tokens(item, max_tokens=400)
                expanded_texts.extend(sub_chunks)
                group_sizes.append(len(sub_chunks))

            raw_outputs: list[str] = []
            batch_size = max(1, self.config.batch_size)
            for start in range(0, len(expanded_texts), batch_size):
                chunk = expanded_texts[start : start + batch_size]
                forced_bos_token_id: int | None = None
                with self._lock:
                    if hasattr(self._tokenizer, "src_lang"):
                        self._tokenizer.src_lang = src_code
                        vocab = self._tokenizer.get_vocab()
                        if tgt_code in vocab:
                            forced_bos_token_id = self._tokenizer.convert_tokens_to_ids(tgt_code)
                    encoded = self._tokenizer(
                        chunk,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=512,
                    )

                if self.config.device and self.config.device != "cpu":
                    encoded = {k: v.to(self.config.device) for k, v in encoded.items()}

                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": self.config.max_new_tokens,
                    "num_beams": self.config.num_beams,
                    "no_repeat_ngram_size": self.config.no_repeat_ngram_size,
                }
                if forced_bos_token_id is not None:
                    gen_kwargs["forced_bos_token_id"] = forced_bos_token_id
                if self.config.num_beams > 1:
                    gen_kwargs["early_stopping"] = self.config.early_stopping

                with torch.inference_mode():
                    generated = self._model.generate(**encoded, **gen_kwargs)
                decoded = self._tokenizer.batch_decode(generated, skip_special_tokens=True)
                raw_outputs.extend(item.strip() for item in decoded)

            outputs: list[str] = []
            offset = 0
            for count in group_sizes:
                outputs.append(" ".join(raw_outputs[offset : offset + count]).strip())
                offset += count
            return outputs
        except TranslationError:
            raise
        except Exception as exc:
            logger.exception("Translation inference failed")
            raise TranslationError(
                f"Translation inference failed: {exc}",
                error_code="MODEL_UNAVAILABLE",
                status_code=503,
            ) from exc

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        """Split long Tamil text on sentence boundaries to prevent token truncation."""
        parts = [p.strip() for p in re.split(r"(?<=[.!?।\n])\s+", text) if p.strip()]
        return parts or [text]

    def _count_tokens(self, text: str) -> int:
        """Count tokens using the loaded tokenizer, or estimate by word count."""
        if self._tokenizer is not None and hasattr(self._tokenizer, "encode"):
            with self._lock:
                return len(self._tokenizer.encode(text, add_special_tokens=False))
        return len(text.split()) * 2

    def _chunk_text_by_tokens(self, text: str, max_tokens: int = 400) -> list[str]:
        """Split text by sentence boundaries and pack/split into <= max_tokens chunks."""
        sentences = self._split_sentences(text)
        chunks: list[str] = []
        current_parts: list[str] = []

        def _flush() -> None:
            if current_parts:
                chunks.append(" ".join(current_parts))
                current_parts.clear()

        for sentence in sentences:
            if self._count_tokens(sentence) <= max_tokens:
                candidate = " ".join([*current_parts, sentence]) if current_parts else sentence
                if current_parts and self._count_tokens(candidate) > max_tokens:
                    _flush()
                current_parts.append(sentence)
                continue

            _flush()
            words = sentence.split()
            word_buf: list[str] = []
            for word in words:
                candidate_words = " ".join([*word_buf, word]) if word_buf else word
                if word_buf and self._count_tokens(candidate_words) > max_tokens:
                    chunks.append(" ".join(word_buf))
                    word_buf = [word]
                else:
                    word_buf.append(word)
            if word_buf:
                chunks.append(" ".join(word_buf))

        _flush()
        return chunks or [text]

    def translate_text(
        self,
        text: str,
        source_lang: str = "ta",
        target_lang: str = "en",
    ) -> TextTranslationResult:
        """Translate Tamil text and return a structured result payload."""
        cleaned = self._validate_text(text)
        t0 = time.perf_counter()
        chunks = self._chunk_text_by_tokens(cleaned, max_tokens=400)
        if len(chunks) > 1:
            translated_chunks = self.translate_batch(
                chunks, source_lang=source_lang, target_lang=target_lang
            )
            english_text = " ".join(translated_chunks).strip()
        else:
            english_text = self.translate(cleaned, source_lang=source_lang, target_lang=target_lang)
        elapsed = round(time.perf_counter() - t0, 4)
        return TextTranslationResult(
            tamil_text=cleaned,
            english_text=english_text,
            source_lang=source_lang,
            target_lang=target_lang,
            processing_time_sec=elapsed,
            translation_model_used=self.model_name,
        )

    @staticmethod
    def _extract_asr_text(result: Any, *, prefer: str) -> str:
        """Extract text from TranscriptionResult (.tamil_text/.english_text) or legacy (.text)."""
        preferred = getattr(result, prefer, None)
        if preferred is not None:
            return str(preferred).strip()
        fallback = getattr(result, "text", None)
        return str(fallback or "").strip()

    @staticmethod
    def _call_asr_direct(
        asr_service: ASRServiceProtocol,
        wav_path: Path,
        *,
        model_size: str,
        beam_size: int,
        vad_filter: bool,
    ) -> ASRResultProtocol:
        """Call translate_direct or SpeechService.translate_audio_to_english."""
        if hasattr(asr_service, "translate_direct"):
            return asr_service.translate_direct(
                wav_path,
                model_size=model_size,
                beam_size=beam_size,
                vad_filter=vad_filter,
            )
        return asr_service.translate_audio_to_english(  # type: ignore[attr-defined]
            wav_path,
            model_size=model_size,
            beam_size=beam_size,
            vad_filter=vad_filter,
        )

    def translate_audio(
        self,
        audio_path: Path | str,
        asr_service: ASRServiceProtocol,
        strategy: str = "cascade",
        model_size: str = "small",
        beam_size: int = 5,
        vad_filter: bool = True,
    ) -> AudioTranslationResult:
        """Coordinate Tamil audio-to-English translation via cascade, whisper_direct, or both.

        Keeps `tamil_text`, `english_text` (cascade MT), and `whisper_direct_english`
        strictly separate.
        """
        if strategy not in SUPPORTED_STRATEGIES:
            raise TranslationError(
                f"Invalid translation strategy {strategy!r}. "
                f"Must be one of {SUPPORTED_STRATEGIES}.",
                error_code="INVALID_STRATEGY",
                status_code=400,
            )

        wav_path = Path(audio_path)
        t0 = time.perf_counter()

        if strategy == "whisper_direct":
            direct_res = self._call_asr_direct(
                asr_service,
                wav_path,
                model_size=model_size,
                beam_size=beam_size,
                vad_filter=vad_filter,
            )
            segments = [
                TranslatedSegment(
                    id=int(seg.id),
                    start=float(seg.start),
                    end=float(seg.end),
                    tamil_text=None,
                    english_text=str(seg.text).strip(),
                )
                for seg in direct_res.segments
            ]
            elapsed = round(time.perf_counter() - t0, 4)
            return AudioTranslationResult(
                strategy="whisper_direct",
                language=direct_res.language or "ta",
                tamil_text=None,
                english_text=self._extract_asr_text(direct_res, prefer="english_text"),
                whisper_direct_english=None,
                segments=segments,
                duration_sec=float(direct_res.duration_sec),
                processing_time_sec=elapsed,
                asr_model_used=direct_res.model_used,
                translation_model_used=direct_res.model_used,
            )

        # strategy is "cascade" or "both"
        asr_res = asr_service.transcribe(
            wav_path,
            model_size=model_size,
            beam_size=beam_size,
            vad_filter=vad_filter,
        )
        tamil_text = self._extract_asr_text(asr_res, prefer="tamil_text")
        if not tamil_text:
            raise TranslationError(
                "ASR produced empty Tamil transcription; cannot translate.",
                error_code="INVALID_INPUT",
                status_code=400,
            )

        translated_segments: list[TranslatedSegment] = []
        non_empty_segs = [seg for seg in asr_res.segments if str(seg.text).strip()]
        if non_empty_segs:
            seg_translations = self.translate_batch(
                [str(seg.text).strip() for seg in non_empty_segs],
                source_lang="ta",
                target_lang="en",
            )
            english_text = " ".join(seg_translations).strip()
            for seg, seg_en in zip(non_empty_segs, seg_translations, strict=True):
                translated_segments.append(
                    TranslatedSegment(
                        id=int(seg.id),
                        start=float(seg.start),
                        end=float(seg.end),
                        tamil_text=str(seg.text).strip(),
                        english_text=seg_en,
                    )
                )
        else:
            english_text = self.translate(tamil_text, source_lang="ta", target_lang="en")

        whisper_direct_english: str | None = None
        if strategy == "both":
            direct_res = self._call_asr_direct(
                asr_service,
                wav_path,
                model_size=model_size,
                beam_size=beam_size,
                vad_filter=vad_filter,
            )
            whisper_direct_english = self._extract_asr_text(direct_res, prefer="english_text")

        elapsed = round(time.perf_counter() - t0, 4)
        return AudioTranslationResult(
            strategy=strategy,
            language=asr_res.language or "ta",
            tamil_text=tamil_text,
            english_text=english_text,
            whisper_direct_english=whisper_direct_english,
            segments=translated_segments,
            duration_sec=float(asr_res.duration_sec),
            processing_time_sec=elapsed,
            asr_model_used=asr_res.model_used,
            translation_model_used=self.model_name,
        )


TranslationService = TamilTranslatorService
