"""CLI for Whisper PEFT LoRA fine-tuning and before/after evaluation on Tamil FLEURS."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from datasets import Audio, load_dataset

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from tamilvoice.asr.finetune import (  # noqa: E402
    NORMALIZATION_DESCRIPTION,
    build_lora_whisper_model,
    evaluate_model_on_features,
    load_finetune_config,
    normalize_tamil_text,
    run_finetuning,
)
from tamilvoice.audio.audio_processor import load_audio, load_audio_bytes  # noqa: E402

logger = logging.getLogger(__name__)


def load_fleurs_split_features(
    *,
    dataset_name: str,
    config_name: str,
    split: str,
    text_field: str,
    processor: Any,
    limit: int | None,
) -> tuple[list[dict[str, Any]], list[str], int]:
    """Stream FLEURS split with Audio(decode=False), decode via audio_processor, and featurize."""
    logger.info(
        "Streaming %s (%s, split=%s, limit=%s)...",
        dataset_name,
        config_name,
        split,
        limit,
    )
    ds = load_dataset(dataset_name, config_name, split=split, streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))

    features: list[dict[str, Any]] = []
    references: list[str] = []
    skipped_empty = 0

    for idx, row in enumerate(ds):
        if limit is not None and limit > 0 and len(features) >= limit:
            break

        raw_ref = str(row.get(text_field) or row.get("transcription") or "").strip()
        if not normalize_tamil_text(raw_ref):
            skipped_empty += 1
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

        input_feats = processor.feature_extractor(
            processed.samples,
            sampling_rate=processed.sample_rate,
        ).input_features[0]
        labels = processor.tokenizer(raw_ref).input_ids

        features.append(
            {
                "input_features": input_feats,
                "labels": labels,
            }
        )
        references.append(raw_ref)

    return features, references, skipped_empty


def load_local_cached_features(
    *,
    cache_dir: Path,
    split: str,
    processor: Any,
    limit: int | None,
) -> tuple[list[dict[str, Any]], list[str], int]:
    """Load cached WAV paths and transcripts from <cache_dir>/<split>.json."""
    rows = json.loads((cache_dir / f"{split}.json").read_text(encoding="utf-8"))
    features: list[dict[str, Any]] = []
    references: list[str] = []
    skipped_empty = 0

    for row in rows:
        if limit is not None and limit > 0 and len(features) >= limit:
            break
        raw_ref = str(row.get("transcription") or "").strip()
        if not normalize_tamil_text(raw_ref):
            skipped_empty += 1
            continue
        processed = load_audio(row["audio_path"])
        input_feats = processor.feature_extractor(
            processed.samples,
            sampling_rate=processed.sample_rate,
        ).input_features[0]
        labels = processor.tokenizer(raw_ref).input_ids
        features.append({"input_features": input_feats, "labels": labels})
        references.append(raw_ref)

    return features, references, skipped_empty


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune Whisper with PEFT LoRA on Tamil FLEURS and evaluate before/after WER & CER."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/finetune_config.yaml"),
        help="Path to fine-tuning YAML config.",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=None,
        help="Hugging Face Whisper model ID (e.g., openai/whisper-tiny, openai/whisper-small).",
    )
    parser.add_argument("--dataset-name", type=str, default="google/fleurs")
    parser.add_argument("--dataset-config", type=str, default="ta_in")
    parser.add_argument("--train-split", type=str, default="train")
    parser.add_argument("--eval-split", type=str, default="test")
    parser.add_argument("--text-field", type=str, default="transcription")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--report-path", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--local-cache-dir",
        type=Path,
        default=None,
        help="Optional local cache dir containing <train_split>.json and <eval_split>.json.",
    )
    parser.add_argument(
        "--export-ct2-dir",
        type=Path,
        default=None,
        help="Optional directory to export merged LoRA weights as a CTranslate2 model.",
    )
    parser.add_argument("--ct2-quantization", type=str, default="int8")
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    cfg = load_finetune_config(args.config)

    cfg = replace(
        cfg,
        model_id=args.model_id or cfg.model_id,
        max_steps=args.max_steps if args.max_steps is not None else cfg.max_steps,
        per_device_train_batch_size=(
            args.batch_size if args.batch_size is not None else cfg.per_device_train_batch_size
        ),
        per_device_eval_batch_size=(
            args.eval_batch_size
            if args.eval_batch_size is not None
            else cfg.per_device_eval_batch_size
        ),
        learning_rate=(
            args.learning_rate if args.learning_rate is not None else cfg.learning_rate
        ),
        output_dir=str(args.output_dir) if args.output_dir is not None else cfg.output_dir,
        report_path=str(args.report_path) if args.report_path is not None else cfg.report_path,
        seed=args.seed if args.seed is not None else cfg.seed,
    )

    model, processor = build_lora_whisper_model(
        cfg.model_id,
        lora=cfg.lora,
        language=cfg.language,
        task=cfg.task,
        gradient_checkpointing=cfg.gradient_checkpointing,
    )

    if args.local_cache_dir is not None:
        eval_features, eval_refs, eval_skipped = load_local_cached_features(
            cache_dir=args.local_cache_dir,
            split=args.eval_split,
            processor=processor,
            limit=args.max_eval_samples,
        )
    else:
        eval_features, eval_refs, eval_skipped = load_fleurs_split_features(
            dataset_name=args.dataset_name,
            config_name=args.dataset_config,
            split=args.eval_split,
            text_field=args.text_field,
            processor=processor,
            limit=args.max_eval_samples,
        )
    if not eval_features:
        raise RuntimeError("No valid evaluation samples loaded.")

    logger.info("Evaluating baseline model on N=%d %s samples...", len(eval_features), args.eval_split)
    baseline_metrics, baseline_hyps = evaluate_model_on_features(
        model,
        processor,
        eval_features,
        references=eval_refs,
        language=cfg.language,
        task=cfg.task,
        batch_size=cfg.per_device_eval_batch_size,
        generation_max_length=cfg.generation_max_length,
    )
    logger.info(
        "Baseline (N=%d): WER=%.2f%% | CER=%.2f%%",
        len(eval_features),
        baseline_metrics["wer"],
        baseline_metrics["cer"],
    )

    if args.local_cache_dir is not None:
        train_features, _, train_skipped = load_local_cached_features(
            cache_dir=args.local_cache_dir,
            split=args.train_split,
            processor=processor,
            limit=args.max_train_samples,
        )
    else:
        train_features, _, train_skipped = load_fleurs_split_features(
            dataset_name=args.dataset_name,
            config_name=args.dataset_config,
            split=args.train_split,
            text_field=args.text_field,
            processor=processor,
            limit=args.max_train_samples,
        )
    if not train_features:
        raise RuntimeError("No valid training samples loaded.")

    logger.info(
        "Starting LoRA fine-tuning on %d train samples (max_steps=%d, batch_size=%d)...",
        len(train_features),
        cfg.max_steps,
        cfg.per_device_train_batch_size,
    )
    finetune_result = run_finetuning(
        model=model,
        processor=processor,
        train_dataset=train_features,
        eval_dataset=None,
        config=cfg,
    )

    logger.info("Evaluating fine-tuned model on N=%d %s samples...", len(eval_features), args.eval_split)
    finetuned_metrics, finetuned_hyps = evaluate_model_on_features(
        model,
        processor,
        eval_features,
        references=eval_refs,
        language=cfg.language,
        task=cfg.task,
        batch_size=cfg.per_device_eval_batch_size,
        generation_max_length=cfg.generation_max_length,
    )
    logger.info(
        "Fine-tuned (N=%d): WER=%.2f%% | CER=%.2f%%",
        len(eval_features),
        finetuned_metrics["wer"],
        finetuned_metrics["cer"],
    )

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": cfg.model_id,
        "language": cfg.language,
        "task": cfg.task,
        "dataset": {
            "name": args.dataset_name,
            "config_name": args.dataset_config,
            "train_split": args.train_split,
            "eval_split": args.eval_split,
            "train_samples": len(train_features),
            "train_skipped_empty": train_skipped,
            "eval_samples": len(eval_features),
            "eval_skipped_empty": eval_skipped,
        },
        "lora": {
            "r": cfg.lora.r,
            "lora_alpha": cfg.lora.lora_alpha,
            "target_modules": list(cfg.lora.target_modules),
            "lora_dropout": cfg.lora.lora_dropout,
            "bias": cfg.lora.bias,
        },
        "training": finetune_result.to_dict(),
        "normalization": NORMALIZATION_DESCRIPTION,
        "baseline_eval": baseline_metrics,
        "finetuned_eval": finetuned_metrics,
        "sample_predictions": [
            {
                "reference": ref,
                "baseline_hypothesis": base_hyp,
                "finetuned_hypothesis": ft_hyp,
            }
            for ref, base_hyp, ft_hyp in zip(
                eval_refs[:5],
                baseline_hyps[:5],
                finetuned_hyps[:5],
                strict=True,
            )
        ],
    }

    report_path = Path(cfg.report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Saved fine-tuning report to %s", report_path)

    if args.export_ct2_dir is not None:
        import tempfile

        from ctranslate2.converters import TransformersConverter

        ct2_dir = Path(args.export_ct2_dir).expanduser()
        ct2_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Merging LoRA weights and exporting CTranslate2 (%s) to %s...", args.ct2_quantization, ct2_dir)
        merged_model = model.merge_and_unload()
        with tempfile.TemporaryDirectory(prefix="tamilvoice_merged_") as tmp_dir:
            merged_model.save_pretrained(tmp_dir)
            processor.save_pretrained(tmp_dir)
            converter = TransformersConverter(tmp_dir)
            converter.convert(str(ct2_dir), quantization=args.ct2_quantization, force=True)
        processor.save_pretrained(ct2_dir)
        logger.info("Exported merged CTranslate2 model to %s", ct2_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
