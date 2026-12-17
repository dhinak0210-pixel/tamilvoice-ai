"""Evaluate Faster-Whisper models on a held-out public Tamil ASR test split."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import unicodedata
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import jiwer
from datasets import Audio, load_dataset

# Ensure local src/ is importable when invoked directly as `python scripts/evaluate_asr.py`.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from tamilvoice.asr.speech_service import (  # noqa: E402
    SUPPORTED_MODEL_SIZES,
    SpeechService,
    SpeechServiceConfig,
    load_speech_config,
)
from tamilvoice.audio.audio_processor import (  # noqa: E402
    ProcessedAudio,
    load_audio,
    load_audio_bytes,
)

logger = logging.getLogger(__name__)

NORMALIZATION_DESCRIPTION = (
    "Unicode NFC normalization (unicodedata.normalize('NFC', text)), "
    "replacement of Unicode punctuation characters (category 'P*') with spaces, "
    "and whitespace collapsing (' '.join(text.split()).strip())."
)


@dataclass(frozen=True)
class EvalSample:
    """Single decoded held-out evaluation sample."""

    sample_id: str
    reference_raw: str
    reference_norm: str
    audio: ProcessedAudio


def normalize_tamil_text(text: str) -> str:
    """Normalize Tamil text with Unicode NFC, punctuation removal, and whitespace collapse."""
    nfc = unicodedata.normalize("NFC", text)
    no_punct = "".join(
        " " if unicodedata.category(ch).startswith("P") else ch for ch in nfc
    )
    return " ".join(no_punct.split()).strip()


def load_heldout_samples(
    *,
    dataset_name: str,
    config_name: str,
    split: str,
    limit: int | None,
    text_field: str,
) -> tuple[list[EvalSample], int]:
    """Stream held-out test samples and decode audio via audio_processor."""
    logger.info(
        "Streaming dataset '%s' (%s, split=%s, limit=%s)...",
        dataset_name,
        config_name,
        split,
        limit,
    )
    ds = load_dataset(dataset_name, config_name, split=split, streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))

    samples: list[EvalSample] = []
    skipped_empty_refs = 0

    for idx, row in enumerate(ds):
        if limit is not None and limit > 0 and len(samples) >= limit:
            break

        raw_ref = str(row.get(text_field) or row.get("transcription") or "").strip()
        norm_ref = normalize_tamil_text(raw_ref)
        if not norm_ref:
            skipped_empty_refs += 1
            continue

        audio_info = row["audio"]
        audio_bytes = audio_info.get("bytes")
        audio_path = audio_info.get("path") or f"sample_{idx}.wav"

        if audio_bytes is not None:
            processed = load_audio_bytes(
                audio_bytes,
                filename=Path(str(audio_path)).name,
            )
        elif audio_path:
            processed = load_audio(str(audio_path))
        else:
            raise ValueError(f"Row {idx} has neither audio bytes nor audio path.")

        sample_id = str(row.get("id", idx))
        samples.append(
            EvalSample(
                sample_id=sample_id,
                reference_raw=raw_ref,
                reference_norm=norm_ref,
                audio=processed,
            )
        )

    return samples, skipped_empty_refs


def evaluate_model(
    service: SpeechService,
    model_size: str,
    samples: list[EvalSample],
    *,
    beam_size: int,
    vad_filter: bool,
) -> dict[str, Any]:
    """Run transcription on all samples for a single model size and compute WER/CER."""
    load_t0 = time.perf_counter()
    service.load_model(model_size)
    model_load_time_sec = round(time.perf_counter() - load_t0, 4)

    refs: list[str] = []
    hyps: list[str] = []
    sample_records: list[dict[str, Any]] = []
    total_audio_sec = 0.0
    total_infer_sec = 0.0

    eval_t0 = time.perf_counter()
    for sample in samples:
        result = service.transcribe(
            sample.audio.samples,
            model_size=model_size,
            beam_size=beam_size,
            vad_filter=vad_filter,
            language="ta",
            task="transcribe",
        )
        hyp_raw = (result.tamil_text or "").strip()
        hyp_norm = normalize_tamil_text(hyp_raw)

        refs.append(sample.reference_norm)
        hyps.append(hyp_norm)

        total_audio_sec += sample.audio.duration_sec
        total_infer_sec += result.processing_time_sec

        sample_records.append(
            {
                "id": sample.sample_id,
                "duration_sec": round(sample.audio.duration_sec, 4),
                "processing_time_sec": result.processing_time_sec,
                "reference_raw": sample.reference_raw,
                "hypothesis_raw": hyp_raw,
                "reference_norm": sample.reference_norm,
                "hypothesis_norm": hyp_norm,
            }
        )

    wall_time_sec = round(time.perf_counter() - eval_t0, 4)
    wer_pct = round(100.0 * float(jiwer.wer(refs, hyps)), 4)
    cer_pct = round(100.0 * float(jiwer.cer(refs, hyps)), 4)
    rtf = (
        round(total_infer_sec / total_audio_sec, 4) if total_audio_sec > 0 else 0.0
    )

    return {
        "model_id": f"faster-whisper-{model_size}",
        "model_size": model_size,
        "num_samples": len(samples),
        "wer_percent": wer_pct,
        "cer_percent": cer_pct,
        "model_load_time_sec": model_load_time_sec,
        "total_audio_duration_sec": round(total_audio_sec, 4),
        "total_inference_time_sec": round(total_infer_sec, 4),
        "wall_time_sec": wall_time_sec,
        "real_time_factor": rtf,
        "samples": sample_records,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate Faster-Whisper Tamil ASR on a held-out public test split."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["tiny", "base"],
        choices=SUPPORTED_MODEL_SIZES,
        help="Faster-Whisper model sizes to evaluate.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Maximum number of held-out test samples to evaluate (0 for full split).",
    )
    parser.add_argument(
        "--dataset",
        default="google/fleurs",
        help="Hugging Face dataset identifier.",
    )
    parser.add_argument(
        "--config-name",
        default="ta_in",
        help="Dataset configuration/language subset.",
    )
    parser.add_argument(
        "--split",
        default="test",
        help="Held-out dataset split (must not be training data).",
    )
    parser.add_argument(
        "--text-field",
        default="raw_transcription",
        choices=("raw_transcription", "transcription"),
        help="Reference text column in the dataset.",
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=5,
        help="Whisper beam search width.",
    )
    parser.add_argument(
        "--no-vad-filter",
        action="store_true",
        help="Disable Silero VAD filtering during transcription.",
    )
    parser.add_argument(
        "--config-path",
        type=Path,
        default=None,
        help="Optional path to model_config.yaml.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("reports/asr_eval_results.json"),
        help="Path to save structured JSON evaluation results.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run held-out Tamil ASR evaluation and write structured JSON results."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args(argv)

    config: SpeechServiceConfig = (
        load_speech_config(args.config_path)
        if args.config_path is not None
        else load_speech_config()
    )
    service = SpeechService(config=config)
    vad_filter = not args.no_vad_filter

    limit = args.limit if args.limit and args.limit > 0 else None
    samples, skipped_empty_refs = load_heldout_samples(
        dataset_name=args.dataset,
        config_name=args.config_name,
        split=args.split,
        limit=limit,
        text_field=args.text_field,
    )
    if not samples:
        raise RuntimeError("No valid evaluation samples loaded from dataset.")

    logger.info(
        "Loaded %d held-out samples (skipped_empty_refs=%d).",
        len(samples),
        skipped_empty_refs,
    )

    model_results: list[dict[str, Any]] = []
    for model_size in args.models:
        logger.info("Evaluating model '%s'...", model_size)
        res = evaluate_model(
            service,
            model_size,
            samples,
            beam_size=args.beam_size,
            vad_filter=vad_filter,
        )
        logger.info(
            "Model=%s | N=%d | WER=%.2f%% | CER=%.2f%% | RTF=%.3f | Infer=%.2fs",
            res["model_id"],
            res["num_samples"],
            res["wer_percent"],
            res["cer_percent"],
            res["real_time_factor"],
            res["total_inference_time_sec"],
        )
        model_results.append(res)

    payload: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": args.dataset,
            "config": args.config_name,
            "split": args.split,
            "text_field": args.text_field,
            "num_samples": len(samples),
            "skipped_empty_refs": skipped_empty_refs,
        },
        "normalization": NORMALIZATION_DESCRIPTION,
        "asr_config": {
            **asdict(config),
            "beam_size": args.beam_size,
            "vad_filter": vad_filter,
        },
        "results": model_results,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("Saved evaluation results to %s", args.output_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
