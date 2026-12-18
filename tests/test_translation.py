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
    assert cfg.model_id == "facebook/nllb-200-distilled-600M"
    assert cfg.source_lang == "tam_Taml"
    assert cfg.target_lang == "eng_Latn"
    assert cfg.device == "cpu"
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


@pytest.fixture(scope="module")
def real_translator() -> TamilTranslatorService:
    """Load the actual configured NLLB-200 model once on CPU for bilingual tests."""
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
