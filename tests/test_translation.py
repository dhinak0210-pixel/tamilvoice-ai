"""Unit and integration tests for TamilVoice AI translation service."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from tamilvoice.translation import (
    AudioTranslationResult,
    TamilTranslatorService,
    TextTranslationResult,
    TranslationConfig,
    TranslationError,
    TranslationService,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "translation_config.yaml"


@dataclass
class _StubASRSegment:
    id: int
    start: float
    end: float
    text: str


@dataclass
class _StubASRResult:
    text: str
    segments: list[_StubASRSegment]
    language: str
    duration_sec: float
    model_used: str


class _StubASRService:
    """Deterministic stub matching Agent 2's WhisperASRService interface."""

    def __init__(self, tamil_text: str, direct_english: str) -> None:
        self._tamil_text = tamil_text
        self._direct_english = direct_english
        self.transcribe_calls: int = 0
        self.translate_direct_calls: int = 0

    def transcribe(
        self,
        wav_path: Path,
        model_size: str = "small",
        beam_size: int = 5,
        vad_filter: bool = True,
    ) -> _StubASRResult:
        self.transcribe_calls += 1
        return _StubASRResult(
            text=self._tamil_text,
            segments=[
                _StubASRSegment(id=0, start=0.0, end=2.5, text=self._tamil_text),
            ],
            language="ta",
            duration_sec=2.5,
            model_used=f"faster-whisper-{model_size}",
        )

    def translate_direct(
        self,
        wav_path: Path,
        model_size: str = "small",
        beam_size: int = 5,
        vad_filter: bool = True,
    ) -> _StubASRResult:
        self.translate_direct_calls += 1
        return _StubASRResult(
            text=self._direct_english,
            segments=[
                _StubASRSegment(id=0, start=0.0, end=2.5, text=self._direct_english),
            ],
            language="ta",
            duration_sec=2.5,
            model_used=f"faster-whisper-{model_size}",
        )


def test_config_loads_from_yaml() -> None:
    cfg = TranslationConfig.from_yaml(DEFAULT_CONFIG_PATH)
    assert cfg.model_id == "Helsinki-NLP/opus-mt-dra-en"
    assert cfg.source_lang == "tam_Taml"
    assert cfg.target_lang == "eng_Latn"
    assert cfg.device == "cpu"
    assert cfg.num_beams == 1
    assert cfg.max_new_tokens == 256
    assert cfg.batch_size == 8
    assert cfg.language_codes["ta"] == "tam_Taml"
    assert cfg.language_codes["en"] == "eng_Latn"
    assert TranslationService is TamilTranslatorService


def test_input_validation_errors() -> None:
    svc = TamilTranslatorService(TranslationConfig(max_input_chars=20))

    with pytest.raises(TranslationError) as empty_exc:
        svc.translate("   ")
    assert empty_exc.value.error_code == "INVALID_INPUT"
    assert empty_exc.value.status_code == 400

    with pytest.raises(TranslationError) as long_exc:
        svc.translate("அ" * 21)
    assert long_exc.value.error_code == "INVALID_INPUT"

    with pytest.raises(TranslationError) as lang_exc:
        svc.translate("வணக்கம்", source_lang="xx", target_lang="en")
    assert lang_exc.value.error_code == "INVALID_INPUT"

    with pytest.raises(TranslationError) as same_lang_exc:
        svc.translate("வணக்கம்", source_lang="ta", target_lang="ta")
    assert same_lang_exc.value.error_code == "INVALID_INPUT"

    with pytest.raises(TranslationError) as batch_exc:
        svc.translate_batch([])
    assert batch_exc.value.error_code == "INVALID_INPUT"


def test_audio_translation_strategies_separation_mocked(tmp_path: Path) -> None:
    wav_path = tmp_path / "sample.wav"
    wav_path.write_bytes(b"RIFF")

    svc = TamilTranslatorService()
    svc.translate = MagicMock(return_value="Hello, how are you?")  # type: ignore[method-assign]
    svc.translate_batch = MagicMock(return_value=["Hello, how are you?"])  # type: ignore[method-assign]

    asr = _StubASRService(
        tamil_text="வணக்கம், நீங்கள் எப்படி இருக்கிறீர்கள்?",
        direct_english="Hello, how are you doing?",
    )

    # 1. Cascade: Tamil text + MT English, no whisper_direct_english
    cascade_res = svc.translate_audio(wav_path, asr, strategy="cascade")
    assert isinstance(cascade_res, AudioTranslationResult)
    assert cascade_res.strategy == "cascade"
    assert cascade_res.tamil_text == "வணக்கம், நீங்கள் எப்படி இருக்கிறீர்கள்?"
    assert cascade_res.english_text == "Hello, how are you?"
    assert cascade_res.whisper_direct_english is None
    assert cascade_res.segments[0].tamil_text == "வணக்கம், நீங்கள் எப்படி இருக்கிறீர்கள்?"
    assert cascade_res.segments[0].english_text == "Hello, how are you?"

    # 2. Whisper direct: no Tamil text, Whisper English in english_text
    direct_res = svc.translate_audio(wav_path, asr, strategy="whisper_direct")
    assert direct_res.strategy == "whisper_direct"
    assert direct_res.tamil_text is None
    assert direct_res.english_text == "Hello, how are you doing?"
    assert direct_res.whisper_direct_english is None
    assert direct_res.segments[0].tamil_text is None
    assert direct_res.segments[0].english_text == "Hello, how are you doing?"

    # 3. Both: all three outputs kept strictly separate
    both_res = svc.translate_audio(wav_path, asr, strategy="both")
    assert both_res.strategy == "both"
    assert both_res.tamil_text == "வணக்கம், நீங்கள் எப்படி இருக்கிறீர்கள்?"
    assert both_res.english_text == "Hello, how are you?"
    assert both_res.whisper_direct_english == "Hello, how are you doing?"

    # 4. Invalid strategy
    with pytest.raises(TranslationError) as strat_exc:
        svc.translate_audio(wav_path, asr, strategy="unknown")
    assert strat_exc.value.error_code == "INVALID_STRATEGY"
    assert strat_exc.value.status_code == 400


def test_chunk_text_by_tokens_splits_unpunctuated_long_text() -> None:
    svc = TamilTranslatorService()
    mock_tokenizer = MagicMock()
    # 1 token per whitespace-separated word for deterministic testing
    mock_tokenizer.encode.side_effect = lambda text, add_special_tokens=False: list(
        range(len(text.split()))
    )
    svc._tokenizer = mock_tokenizer

    unpunctuated = " ".join(["வணக்கம்"] * 600)
    chunks = svc._chunk_text_by_tokens(unpunctuated, max_tokens=400)
    assert len(chunks) == 2
    for chunk in chunks:
        assert len(mock_tokenizer.encode(chunk, add_special_tokens=False)) <= 400
    assert " ".join(chunks) == unpunctuated


def test_translate_batch_marian_vs_nllb_tokenizer() -> None:
    import torch

    # 1. MarianMT-style tokenizer: no src_lang attribute, no eng_Latn in vocab
    marian_tok = MagicMock(spec=["__call__", "batch_decode", "get_vocab"])
    marian_tok.return_value = {"input_ids": torch.tensor([[1, 2]])}
    marian_tok.batch_decode.return_value = ["Hello"]
    marian_tok.get_vocab.return_value = {"<pad>": 0}

    marian_model = MagicMock()
    marian_model.generate.return_value = torch.tensor([[1, 2]])

    svc = TamilTranslatorService()
    svc._tokenizer = marian_tok
    svc._model = marian_model

    out = svc.translate_batch(["வணக்கம்"])
    assert out == ["Hello"]
    _, gen_kwargs = marian_model.generate.call_args
    assert "forced_bos_token_id" not in gen_kwargs

    # 2. NLLB-style tokenizer: has src_lang and eng_Latn in vocab
    nllb_tok = MagicMock(
        spec=["__call__", "batch_decode", "get_vocab", "convert_tokens_to_ids", "src_lang"]
    )
    nllb_tok.return_value = {"input_ids": torch.tensor([[1, 2]])}
    nllb_tok.batch_decode.return_value = ["Hello"]
    nllb_tok.get_vocab.return_value = {"eng_Latn": 256047}
    nllb_tok.convert_tokens_to_ids.return_value = 256047

    nllb_model = MagicMock()
    nllb_model.generate.return_value = torch.tensor([[1, 2]])

    svc._tokenizer = nllb_tok
    svc._model = nllb_model

    out_nllb = svc.translate_batch(["வணக்கம்"])
    assert out_nllb == ["Hello"]
    assert nllb_tok.src_lang == "tam_Taml"
    _, nllb_gen_kwargs = nllb_model.generate.call_args
    assert nllb_gen_kwargs["forced_bos_token_id"] == 256047


def test_translate_audio_with_speech_service_shape(tmp_path: Path) -> None:
    @dataclass
    class _SpeechResult:
        tamil_text: str | None
        english_text: str | None
        segments: list[_StubASRSegment]
        duration_sec: float
        processing_time_sec: float
        model_used: str
        language: str = "ta"
        task: str = "transcribe"

    class _SpeechServiceLike:
        def transcribe(
            self,
            audio: str | Path,
            *,
            model_size: str | None = None,
            beam_size: int | None = None,
            vad_filter: bool | None = None,
        ) -> _SpeechResult:
            return _SpeechResult(
                tamil_text="வணக்கம்",
                english_text=None,
                segments=[_StubASRSegment(id=0, start=0.0, end=1.0, text="வணக்கம்")],
                duration_sec=1.0,
                processing_time_sec=0.1,
                model_used=f"faster-whisper-{model_size or 'small'}",
            )

        def translate_audio_to_english(
            self,
            audio: str | Path,
            *,
            model_size: str | None = None,
            beam_size: int | None = None,
            vad_filter: bool | None = None,
        ) -> _SpeechResult:
            return _SpeechResult(
                tamil_text=None,
                english_text="Hello",
                segments=[_StubASRSegment(id=0, start=0.0, end=1.0, text="Hello")],
                duration_sec=1.0,
                processing_time_sec=0.1,
                model_used=f"faster-whisper-{model_size or 'small'}",
                task="translate",
            )

    wav_path = tmp_path / "sample.wav"
    wav_path.write_bytes(b"RIFF")

    svc = TamilTranslatorService()
    svc.translate_batch = MagicMock(return_value=["Greetings"])  # type: ignore[method-assign]

    res = svc.translate_audio(wav_path, _SpeechServiceLike(), strategy="both")
    assert res.tamil_text == "வணக்கம்"
    assert res.english_text == "Greetings"
    assert res.whisper_direct_english == "Hello"


@pytest.fixture(scope="module")
def real_translator() -> TamilTranslatorService:
    """Load the actual configured translation model once on CPU for bilingual tests."""
    cfg = TranslationConfig.from_yaml(DEFAULT_CONFIG_PATH)
    svc = TamilTranslatorService(cfg)
    svc.load()
    return svc


REVIEWED_BILINGUAL_CASES: list[tuple[str, tuple[str, ...]]] = [
    ("வணக்கம், நீங்கள் எப்படி இருக்கிறீர்கள்?", ("hello", "hi", "how are you")),
    ("இன்று வானிலை மிகவும் நன்றாக உள்ளது.", ("weather", "today")),
    ("எனக்கு தமிழ் மொழி மிகவும் பிடிக்கும்.", ("tamil", "language", "like", "love")),
    ("ரயில் நிலையம் எங்கே இருக்கிறது?", ("train", "railway", "station", "where")),
    ("நான் நாளை சென்னைக்குச் செல்கிறேன்.", ("chennai", "tomorrow")),
]


@pytest.mark.integration
def test_real_tamil_text_to_english_bilingual_cases(
    real_translator: TamilTranslatorService,
) -> None:
    assert real_translator.is_loaded
    for tamil_text, expected_keywords in REVIEWED_BILINGUAL_CASES:
        res = real_translator.translate_text(tamil_text)
        assert isinstance(res, TextTranslationResult)
        assert res.tamil_text == tamil_text
        assert res.english_text
        lowered = res.english_text.lower()
        assert any(kw in lowered for kw in expected_keywords), (
            f"Expected one of {expected_keywords} in {res.english_text!r} for {tamil_text!r}"
        )


@pytest.mark.integration
def test_real_audio_to_english_integration(
    real_translator: TamilTranslatorService,
    tmp_path: Path,
) -> None:
    wav_path = tmp_path / "tamil_greeting.wav"
    wav_path.write_bytes(b"RIFF")

    asr = _StubASRService(
        tamil_text="ரயில் நிலையம் எங்கே இருக்கிறது?",
        direct_english="Where is the railway station?",
    )

    cascade_res = real_translator.translate_audio(wav_path, asr, strategy="both")
    assert cascade_res.tamil_text == "ரயில் நிலையம் எங்கே இருக்கிறது?"
    assert "station" in cascade_res.english_text.lower()
    assert cascade_res.whisper_direct_english == "Where is the railway station?"
    assert cascade_res.tamil_text != cascade_res.english_text


def test_concurrent_translate_text_thread_safety() -> None:
    """Verify concurrent translate_text calls guard tokenizer.src_lang and tokenization."""
    from concurrent.futures import ThreadPoolExecutor

    class _ThreadCheckingTokenizer:
        def __init__(self) -> None:
            self.src_lang = ""
            self.unk_token_id = 0

        def get_vocab(self) -> dict[str, int]:
            return {"eng_Latn": 100}

        def convert_tokens_to_ids(self, token: str) -> int:
            return 100 if token == "eng_Latn" else 0

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [1] * max(1, len(text.split()))

        def __call__(self, texts: list[str], **_kwargs: object) -> dict[str, object]:
            import torch

            assert self.src_lang == "tam_Taml"
            return {"input_ids": torch.ones((len(texts), 4), dtype=torch.long)}

        def batch_decode(
            self, generated: object, skip_special_tokens: bool = True
        ) -> list[str]:
            return ["Translated"] * len(generated)  # type: ignore[arg-type]

    class _FakeModel:
        def generate(self, **kwargs: object) -> list[list[int]]:
            return [[1, 2]] * len(kwargs["input_ids"])  # type: ignore[arg-type]

    svc = TamilTranslatorService(TranslationConfig(lazy_load=True))
    svc._tokenizer = _ThreadCheckingTokenizer()
    svc._model = _FakeModel()

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(
            pool.map(
                lambda i: svc.translate_text(f"வணக்கம் {i}"),
                range(12),
            )
        )
    assert len(results) == 12
    assert all(r.english_text == "Translated" for r in results)
