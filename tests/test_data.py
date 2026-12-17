"""Unit tests for TamilVoice AI data validation and dataset pipeline."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from tamilvoice.data.data_pipeline import (
    assert_zero_speaker_overlap,
    guard_against_public_upload,
    is_private_path,
    load_common_voice_tsv,
    load_dataset_config,
    load_manifest_jsonl,
    normalize_audio_file,
    normalize_tamil_text,
    prepare_bilingual_eval_examples,
    prepare_manifest_pipeline,
    resample_audio,
    speaker_disjoint_split,
    to_mono,
)
from tamilvoice.data.validate_audio import (
    AudioValidationConfig,
    validate_audio_array,
    validate_audio_extension,
    validate_audio_file,
)


def _sine_wave(
    duration_sec: float,
    sample_rate: int = 16000,
    amplitude: float = 0.25,
    channels: int = 1,
) -> np.ndarray:
    t = np.linspace(0.0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    mono = (amplitude * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    if channels == 1:
        return mono
    return np.column_stack([mono] * channels).astype(np.float32)


def test_validate_audio_file_valid_wav(tmp_path: Path) -> None:
    wav_path = tmp_path / "valid.wav"
    sf.write(str(wav_path), _sine_wave(1.2, 16000), 16000, subtype="PCM_16")

    result = validate_audio_file(wav_path)
    assert result.is_valid is True
    assert result.sample_rate == 16000
    assert result.channels == 1
    assert result.duration_sec == pytest.approx(1.2, abs=0.01)
    assert result.issues == []


def test_validate_audio_rejects_short_long_silence_and_clipping() -> None:
    cfg = AudioValidationConfig(min_duration_sec=0.5, max_duration_sec=2.0)

    short_res = validate_audio_array(_sine_wave(0.2, 16000), 16000, config=cfg)
    assert short_res.is_valid is False
    assert "duration_too_short" in short_res.issues

    long_res = validate_audio_array(_sine_wave(2.5, 16000), 16000, config=cfg)
    assert long_res.is_valid is False
    assert "duration_too_long" in long_res.issues

    silent_res = validate_audio_array(np.zeros(16000, dtype=np.float32), 16000, config=cfg)
    assert silent_res.is_valid is False
    assert "silence_detected" in silent_res.issues

    clipped = np.ones(16000, dtype=np.float32)
    clipped_res = validate_audio_array(clipped, 16000, config=cfg)
    assert clipped_res.is_valid is False
    assert "clipping_detected" in clipped_res.issues


def test_validate_audio_extension_and_corrupted_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unsupported audio format"):
        validate_audio_extension("notes.txt")

    txt_file = tmp_path / "bad.txt"
    txt_file.write_text("not audio", encoding="utf-8")
    assert validate_audio_file(txt_file).issues == ["unsupported_extension"]

    corrupt_wav = tmp_path / "corrupt.wav"
    corrupt_wav.write_bytes(b"RIFF_CORRUPTED_HEADER")
    res = validate_audio_file(corrupt_wav)
    assert res.is_valid is False
    assert res.issues == ["decode_error"]


def test_16khz_mono_normalization(tmp_path: Path) -> None:
    stereo_44k = _sine_wave(1.5, sample_rate=44100, channels=2)
    mono = to_mono(stereo_44k)
    assert mono.ndim == 1
    assert mono.shape[0] == stereo_44k.shape[0]

    resampled = resample_audio(stereo_44k, orig_sr=44100, target_sr=16000)
    assert resampled.ndim == 1
    assert abs(resampled.shape[0] - int(1.5 * 16000)) <= 2

    in_wav = tmp_path / "stereo_44k.wav"
    out_wav = tmp_path / "out" / "mono_16k.wav"
    sf.write(str(in_wav), stereo_44k, 44100, subtype="PCM_16")

    sr, dur = normalize_audio_file(in_wav, out_wav)
    assert sr == 16000
    assert dur == pytest.approx(1.5, abs=0.01)

    loaded, loaded_sr = sf.read(str(out_wav), dtype="float32", always_2d=False)
    assert loaded_sr == 16000
    assert loaded.ndim == 1


def test_tamil_nfc_normalization() -> None:
    # Decompose a Tamil string to NFD and add extra whitespace
    tamil_sample = "  வணக்கம்,\t  நீங்கள்   எப்படி இருக்கிறீர்கள்? \n"
    decomposed = unicodedata.normalize("NFD", tamil_sample)
    cleaned = normalize_tamil_text(decomposed)

    assert cleaned == "வணக்கம், நீங்கள் எப்படி இருக்கிறீர்கள்?"
    assert unicodedata.is_normalized("NFC", cleaned) is True


def test_speaker_disjoint_split_zero_overlap() -> None:
    records = [
        {"audio": f"clip_{spk}_{i}.wav", "sentence": "வணக்கம்", "speaker_id": f"spk_{spk}"}
        for spk in range(10)
        for i in range(3)
    ]

    splits = speaker_disjoint_split(
        records,
        speaker_key="speaker_id",
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42,
    )

    assert set(splits.keys()) == {"train", "validation", "test"}
    assert sum(len(v) for v in splits.values()) == len(records)

    train_spk = {r["speaker_id"] for r in splits["train"]}
    val_spk = {r["speaker_id"] for r in splits["validation"]}
    test_spk = {r["speaker_id"] for r in splits["test"]}

    assert train_spk.isdisjoint(val_spk)
    assert train_spk.isdisjoint(test_spk)
    assert val_spk.isdisjoint(test_spk)


def test_speaker_overlap_and_insufficient_speakers_raise() -> None:
    bad_splits = {
        "train": [{"speaker_id": "spk_1"}],
        "validation": [{"speaker_id": "spk_1"}],
        "test": [{"speaker_id": "spk_2"}],
    }
    with pytest.raises(ValueError, match="Speaker overlap"):
        assert_zero_speaker_overlap(bad_splits)

    too_few = [
        {"audio": "a.wav", "sentence": "வணக்கம்", "speaker_id": "spk_1"},
        {"audio": "b.wav", "sentence": "நன்றி", "speaker_id": "spk_2"},
    ]
    with pytest.raises(ValueError, match="At least 3 distinct speakers"):
        speaker_disjoint_split(too_few)


def test_private_recording_protection(tmp_path: Path) -> None:
    private_root = tmp_path / "data" / "private"
    private_file = private_root / "secret_clip.wav"
    public_file = tmp_path / "data" / "processed" / "public_clip.wav"

    assert is_private_path(private_file, private_root=private_root) is True
    assert is_private_path(public_file, private_root=private_root) is False

    with pytest.raises(PermissionError, match="disabled by privacy policy"):
        guard_against_public_upload([public_file], allow_push=False, private_root=private_root)

    with pytest.raises(PermissionError, match="must never be pushed"):
        guard_against_public_upload([private_file], allow_push=True, private_root=private_root)


def test_prepare_manifest_pipeline_and_bilingual_eval(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    manifest_path = tmp_path / "manifest.jsonl"

    rows = []
    for spk in range(6):
        wav_path = raw_dir / f"spk_{spk}.wav"
        sf.write(str(wav_path), _sine_wave(1.0, 22050, channels=2), 22050, subtype="PCM_16")
        rows.append(
            {
                "audio": str(wav_path),
                "sentence": unicodedata.normalize("NFD", "தமிழ்   மொழி"),
                "speaker_id": f"spk_{spk}",
            }
        )

    # Add one invalid silent clip that must be filtered out
    silent_wav = raw_dir / "silent.wav"
    sf.write(str(silent_wav), np.zeros(16000, dtype=np.float32), 16000, subtype="PCM_16")
    rows.append({"audio": str(silent_wav), "sentence": "வணக்கம்", "speaker_id": "spk_99"})

    manifest_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "processed"
    summary = prepare_manifest_pipeline(
        manifest_path=manifest_path,
        output_dir=out_dir,
        normalize_audio=True,
        seed=42,
    )

    assert summary["total_input"] == 7
    assert summary["total_valid"] == 6
    assert summary["total_rejected"] == 1
    assert sum(summary["split_counts"].values()) == 6

    train_rows = load_manifest_jsonl(out_dir / "train.jsonl")
    assert all(r["sample_rate"] == 16000 for r in train_rows)
    assert all(r["sentence"] == "தமிழ் மொழி" for r in train_rows)

    bilingual = prepare_bilingual_eval_examples(
        [
            {
                "id": "bi_1",
                "tamil_text": "  வணக்கம்  ",
                "english_text": " Hello ",
                "speaker_id": "spk_0",
            }
        ]
    )
    assert bilingual[0]["tamil_text"] == "வணக்கம்"
    assert bilingual[0]["english_text"] == "Hello"


def test_common_voice_tsv_loader_and_config(tmp_path: Path) -> None:
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    tsv_path = tmp_path / "validated.tsv"
    tsv_path.write_text(
        "client_id\tpath\tsentence\tlocale\n"
        "spk_a\taudio_1.wav\tவணக்கம்\tta\n"
        "spk_b\taudio_2.wav\t\tta\n",
        encoding="utf-8",
    )

    loaded = load_common_voice_tsv(tsv_path, clips_dir)
    assert len(loaded) == 1
    assert loaded[0]["speaker_id"] == "spk_a"
    assert loaded[0]["audio"] == str(clips_dir / "audio_1.wav")

    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "dataset_config.yaml"
    cfg = load_dataset_config(cfg_path)
    assert cfg["audio"]["target_sample_rate"] == 16000
    assert cfg["datasets"]["fleurs"]["license"] == "cc-by-4.0"
    assert cfg["privacy"]["allow_push_private_to_hub"] is False
