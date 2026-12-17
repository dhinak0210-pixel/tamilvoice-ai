"""Dataset preparation, 16 kHz mono normalization, Tamil NFC cleaning, and splitting."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import yaml
from scipy.signal import resample_poly
from sklearn.model_selection import GroupShuffleSplit

from tamilvoice.data.validate_audio import AudioValidationConfig, validate_audio_file

TARGET_SAMPLE_RATE = 16000
TARGET_SUBTYPE = "PCM_16"
DEFAULT_PRIVATE_DIR = Path("data/private")
_WHITESPACE_RE = re.compile(r"\s+")


def load_dataset_config(config_path: str | Path = "configs/dataset_config.yaml") -> dict[str, Any]:
    """Load dataset pipeline YAML configuration."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise TypeError("Dataset config must be a YAML mapping.")
    return data


def normalize_tamil_text(text: str, collapse_whitespace: bool = True) -> str:
    """Normalize Tamil text to Unicode NFC and clean surrounding whitespace."""
    normalized = unicodedata.normalize("NFC", text).strip()
    if collapse_whitespace:
        normalized = _WHITESPACE_RE.sub(" ", normalized)
    return normalized


def to_mono(samples: np.ndarray) -> np.ndarray:
    """Convert 1D or 2D (frames, channels) audio array to 1D float32 mono."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        raise ValueError("Cannot convert empty audio array to mono.")
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        return arr.mean(axis=1, dtype=np.float32)
    raise ValueError(f"Expected 1D or 2D audio array, got {arr.ndim}D.")


def resample_audio(
    samples: np.ndarray,
    orig_sr: int,
    target_sr: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """Convert audio to mono and resample to target_sr using polyphase filtering."""
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError("Sample rates must be positive integers.")

    mono = to_mono(samples)
    if orig_sr == target_sr:
        return mono

    divisor = math.gcd(orig_sr, target_sr)
    up = target_sr // divisor
    down = orig_sr // divisor
    resampled = resample_poly(mono, up=up, down=down)
    return np.asarray(resampled, dtype=np.float32)


def normalize_audio_file(
    input_path: str | Path,
    output_path: str | Path,
    target_sr: int = TARGET_SAMPLE_RATE,
    subtype: str = TARGET_SUBTYPE,
) -> tuple[int, float]:
    """Read an audio file, normalize to 16 kHz mono WAV, and return (sr, duration_sec)."""
    samples, orig_sr = sf.read(str(input_path), dtype="float32", always_2d=False)
    normalized = resample_audio(samples, orig_sr=orig_sr, target_sr=target_sr)
    clipped = np.clip(normalized, -1.0, 1.0)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), clipped, samplerate=target_sr, subtype=subtype, format="WAV")
    duration_sec = float(clipped.shape[0] / target_sr)
    return target_sr, duration_sec


def is_private_path(
    path: str | Path,
    private_root: str | Path = DEFAULT_PRIVATE_DIR,
) -> bool:
    """Return True if path resides inside the private audio directory."""
    resolved_path = Path(path).resolve()
    resolved_root = Path(private_root).resolve()
    try:
        resolved_path.relative_to(resolved_root)
        return True
    except ValueError:
        return False


def guard_against_public_upload(
    paths: list[str | Path],
    allow_push: bool = False,
    private_root: str | Path = DEFAULT_PRIVATE_DIR,
) -> None:
    """Prevent accidental public upload of private recordings."""
    if not allow_push:
        raise PermissionError("Public upload is disabled by privacy policy.")
    for item in paths:
        if is_private_path(item, private_root=private_root):
            raise PermissionError("Private recordings under data/private/ must never be pushed.")


def load_manifest_jsonl(manifest_path: str | Path) -> list[dict[str, Any]]:
    """Load and validate a UTF-8 JSONL speech manifest."""
    path = Path(manifest_path)
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "audio" not in row or "sentence" not in row:
                raise ValueError(f"Missing required 'audio' or 'sentence' key at line {line_no}")
            row["sentence"] = normalize_tamil_text(str(row["sentence"]))
            records.append(row)
    return records


def load_common_voice_tsv(
    tsv_path: str | Path,
    clips_dir: str | Path,
) -> list[dict[str, Any]]:
    """Load a Mozilla Common Voice Tamil TSV (e.g., validated.tsv) into manifest records."""
    tsv = Path(tsv_path)
    clips_root = Path(clips_dir)
    records: list[dict[str, Any]] = []

    with tsv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            rel_audio = (row.get("path") or "").strip()
            sentence = normalize_tamil_text(row.get("sentence") or "")
            speaker_id = (row.get("client_id") or "").strip()
            if not rel_audio or not sentence or not speaker_id:
                continue
            records.append(
                {
                    "audio": str(clips_root / rel_audio),
                    "sentence": sentence,
                    "speaker_id": speaker_id,
                    "locale": (row.get("locale") or "ta").strip(),
                    "source": "common_voice_ta",
                }
            )
    return records


def save_manifest_jsonl(records: list[dict[str, Any]], output_path: str | Path) -> Path:
    """Write records to a UTF-8 JSONL manifest with ensure_ascii=False."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for row in records:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out


def assert_zero_speaker_overlap(
    splits: dict[str, list[dict[str, Any]]],
    speaker_key: str = "speaker_id",
) -> None:
    """Verify no speaker appears in more than one split."""
    seen: dict[str, set[str]] = {}
    for split_name, rows in splits.items():
        speakers = {str(r[speaker_key]) for r in rows}
        for prev_name, prev_speakers in seen.items():
            overlap = speakers & prev_speakers
            if overlap:
                raise ValueError(
                    f"Speaker overlap detected between '{prev_name}' and '{split_name}' "
                    f"({len(overlap)} shared speakers)."
                )
        seen[split_name] = speakers


def speaker_disjoint_split(
    records: list[dict[str, Any]],
    speaker_key: str = "speaker_id",
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Split records into speaker-disjoint train, validation, and test sets."""
    total_ratio = train_ratio + val_ratio + test_ratio
    if not math.isclose(total_ratio, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio:.6f}")
    if min(train_ratio, val_ratio, test_ratio) <= 0.0:
        raise ValueError("All split ratios must be strictly positive.")
    if not records:
        raise ValueError("Cannot split an empty record list.")

    groups = [str(r.get(speaker_key, "")).strip() for r in records]
    if any(not g for g in groups):
        raise ValueError(f"All records must contain a non-empty '{speaker_key}' value.")

    unique_speakers = set(groups)
    if len(unique_speakers) < 3:
        raise ValueError(
            f"At least 3 distinct speakers are required for 3-way speaker-disjoint splitting "
            f"(found {len(unique_speakers)})."
        )

    indices = np.arange(len(records))
    holdout_ratio = val_ratio + test_ratio
    gss_train = GroupShuffleSplit(n_splits=1, test_size=holdout_ratio, random_state=seed)
    train_idx, holdout_idx = next(gss_train.split(indices, groups=groups))

    holdout_groups = [groups[i] for i in holdout_idx]
    relative_test_ratio = test_ratio / holdout_ratio
    gss_val_test = GroupShuffleSplit(n_splits=1, test_size=relative_test_ratio, random_state=seed)
    val_rel_idx, test_rel_idx = next(gss_val_test.split(holdout_idx, groups=holdout_groups))

    val_idx = holdout_idx[val_rel_idx]
    test_idx = holdout_idx[test_rel_idx]

    splits = {
        "train": [records[int(i)] for i in train_idx],
        "validation": [records[int(i)] for i in val_idx],
        "test": [records[int(i)] for i in test_idx],
    }
    assert_zero_speaker_overlap(splits, speaker_key=speaker_key)
    return splits


def prepare_bilingual_eval_examples(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize and validate bilingual Tamil-English evaluation examples."""
    prepared: list[dict[str, Any]] = []
    for idx, row in enumerate(records):
        tamil_raw = row.get("tamil_text") or row.get("sentence") or ""
        tamil_text = normalize_tamil_text(str(tamil_raw))
        if not tamil_text:
            continue

        english_raw = row.get("english_text")
        english_text = (
            _WHITESPACE_RE.sub(" ", str(english_raw).strip())
            if english_raw is not None and str(english_raw).strip()
            else None
        )

        prepared.append(
            {
                "id": str(row.get("id") or f"eval_{idx:04d}"),
                "audio": str(row["audio"]) if row.get("audio") else None,
                "tamil_text": tamil_text,
                "english_text": english_text,
                "speaker_id": str(row["speaker_id"]) if row.get("speaker_id") else None,
                "source": str(row.get("source") or "curated_eval"),
                "domain": str(row.get("domain") or "general"),
            }
        )
    return prepared


def prepare_manifest_pipeline(
    manifest_path: str | Path,
    output_dir: str | Path,
    normalize_audio: bool = False,
    validation_config: AudioValidationConfig | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Validate, optionally standardize audio to 16 kHz mono, and create speaker-disjoint splits."""
    records = load_manifest_jsonl(manifest_path)
    cfg = validation_config or AudioValidationConfig()
    out_root = Path(output_dir)
    audio_out_dir = out_root / "audio_16k"

    valid_records: list[dict[str, Any]] = []
    rejected_count = 0

    for idx, row in enumerate(records):
        if not row["sentence"]:
            rejected_count += 1
            continue

        result = validate_audio_file(row["audio"], config=cfg)
        if not result.is_valid:
            rejected_count += 1
            continue

        updated = dict(row)
        if normalize_audio:
            target_wav = audio_out_dir / f"clip_{idx:06d}.wav"
            sr, duration_sec = normalize_audio_file(row["audio"], target_wav)
            updated["audio"] = str(target_wav)
            updated["sample_rate"] = sr
            updated["duration_sec"] = round(duration_sec, 4)
        else:
            updated["sample_rate"] = result.sample_rate
            updated["duration_sec"] = round(result.duration_sec or 0.0, 4)

        valid_records.append(updated)

    splits = speaker_disjoint_split(valid_records, seed=seed)
    for split_name, split_rows in splits.items():
        save_manifest_jsonl(split_rows, out_root / f"{split_name}.jsonl")

    return {
        "total_input": len(records),
        "total_valid": len(valid_records),
        "total_rejected": rejected_count,
        "split_counts": {k: len(v) for k, v in splits.items()},
    }


def print_dataset_info() -> None:
    """Print verified dataset coverage, licenses, and download instructions."""
    print(
        "TamilVoice AI — Verified Tamil Dataset Sources\n"
        "1. google/fleurs (config: ta_in)\n"
        "   - License: cc-by-4.0 (verified on HF Hub card_data)\n"
        "   - Gated: False\n"
        "   - Official splits: train=2,367 | validation=377 | test=591 (total 3,335)\n"
        "   - Load: datasets.load_dataset('google/fleurs', 'ta_in')\n\n"
        "2. Mozilla Common Voice Tamil (ta)\n"
        "   - HF Hub status: Redirected Oct 2025; HF repos contain README redirect only.\n"
        "   - Source: Mozilla Data Collective (https://datacollective.mozillafoundation.org)\n"
        "   - Usage: Download Tamil archive from Mozilla Data Collective, verify license terms,\n"
        "     and ingest validated.tsv + clips/ via load_common_voice_tsv().\n\n"
        "3. Private Local Recordings\n"
        "   - Store raw audio in data/private/ (gitignored) and never push to public Hub."
    )


def build_cli_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for TamilVoice data pipeline."""
    parser = argparse.ArgumentParser(description="TamilVoice AI Data Pipeline CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("info", help="Show verified Tamil dataset sources and download steps.")

    prep = subparsers.add_parser(
        "prepare-manifest",
        help="Validate audio, normalize Tamil NFC text, and create speaker-disjoint splits.",
    )
    prep.add_argument("--manifest", required=True, help="Path to input UTF-8 JSONL manifest.")
    prep.add_argument("--output-dir", required=True, help="Output directory for split JSONLs.")
    prep.add_argument(
        "--normalize-audio",
        action="store_true",
        help="Resample and convert valid clips to 16 kHz mono PCM_16 WAV.",
    )
    prep.add_argument("--seed", type=int, default=42, help="Random seed for splitting.")

    val = subparsers.add_parser("validate", help="Validate audio files listed in a JSONL manifest.")
    val.add_argument("--manifest", required=True, help="Path to input UTF-8 JSONL manifest.")

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    if args.command == "info":
        print_dataset_info()
        return 0

    if args.command == "prepare-manifest":
        summary = prepare_manifest_pipeline(
            manifest_path=args.manifest,
            output_dir=args.output_dir,
            normalize_audio=args.normalize_audio,
            seed=args.seed,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "validate":
        records = load_manifest_jsonl(args.manifest)
        valid = 0
        invalid = 0
        for row in records:
            res = validate_audio_file(row["audio"])
            if res.is_valid and bool(row["sentence"]):
                valid += 1
            else:
                invalid += 1
        print(json.dumps({"total": len(records), "valid": valid, "invalid": invalid}, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
