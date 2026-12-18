"""Evaluate Tamil-to-English translation quality and latency on CPU."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil
import sacrebleu

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tamilvoice.translation.translation_service import (  # noqa: E402
    TamilTranslatorService,
    TranslationConfig,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BilingualExample:
    """A single reviewed Tamil-English evaluation pair."""

    id: str
    domain: str
    tamil: str
    reference_english: str


@dataclass(frozen=True)
class EvaluatedExample:
    """Translation prediction, latency, and human-review checklist slot for one item."""

    id: str
    domain: str
    tamil_input: str
    reference_english: str
    predicted_english: str
    latency_sec: float
    sentence_chrf: float
    human_review: dict[str, Any]


def load_bilingual_eval_set(eval_path: Path) -> tuple[str, list[BilingualExample]]:
    """Load reviewed Tamil-English evaluation pairs from JSON."""
    if not eval_path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {eval_path}")

    payload = json.loads(eval_path.read_text(encoding="utf-8"))
    dataset_name = str(payload.get("dataset_name", eval_path.stem))
    raw_examples = payload.get("examples", [])
    if not raw_examples:
        raise ValueError(f"No examples found in evaluation dataset: {eval_path}")

    examples = [
        BilingualExample(
            id=str(item["id"]),
            domain=str(item.get("domain", "general")),
            tamil=str(item["tamil"]),
            reference_english=str(item["reference_english"]),
        )
        for item in raw_examples
    ]
    return dataset_name, examples


def build_human_review_checklist() -> dict[str, Any]:
    """Return a structured human-review checklist for meaning and fluency."""
    return {
        "meaning_preservation": {
            "scale": "1-5 (1=completely wrong, 3=partial meaning, 5=exact meaning)",
            "score": None,
        },
        "fluency": {
            "scale": "1-5 (1=incoherent, 3=understandable with errors, 5=natural English)",
            "score": None,
        },
        "terminology_and_named_entities_ok": None,
        "review_status": "pending_human_review",
        "notes": "",
    }


def evaluate_translation(
    eval_path: Path,
    config_path: Path,
    output_path: Path,
    device: str = "cpu",
) -> dict[str, Any]:
    """Run Tamil-to-English NLLB-200 evaluation and save structured JSON results."""
    dataset_name, examples = load_bilingual_eval_set(eval_path)

    base_cfg = (
        TranslationConfig.from_yaml(config_path) if config_path.exists() else TranslationConfig()
    )
    cfg = TranslationConfig(
        model_id=base_cfg.model_id,
        source_lang="tam_Taml",
        target_lang="eng_Latn",
        device=device,
        torch_dtype=base_cfg.torch_dtype,
        low_cpu_mem_usage=base_cfg.low_cpu_mem_usage,
        lazy_load=base_cfg.lazy_load,
        max_new_tokens=base_cfg.max_new_tokens,
        num_beams=base_cfg.num_beams,
        no_repeat_ngram_size=base_cfg.no_repeat_ngram_size,
        early_stopping=base_cfg.early_stopping,
        max_input_chars=base_cfg.max_input_chars,
        batch_size=base_cfg.batch_size,
        language_codes=base_cfg.language_codes,
    )

    service = TamilTranslatorService(config=cfg)
    process = psutil.Process()
    peak_rss_mb = process.memory_info().rss / (1024**2)

    logger.info("Loading model %s on device=%s...", cfg.model_id, cfg.device)
    load_start = time.perf_counter()
    service.load()
    load_time_sec = round(time.perf_counter() - load_start, 4)
    peak_rss_mb = max(peak_rss_mb, process.memory_info().rss / (1024**2))
    logger.info("Model loaded in %.4f s", load_time_sec)

    evaluated: list[EvaluatedExample] = []
    hypotheses: list[str] = []
    references: list[str] = []
    latencies: list[float] = []

    for idx, ex in enumerate(examples, start=1):
        res = service.translate_text(ex.tamil, source_lang="ta", target_lang="en")
        peak_rss_mb = max(peak_rss_mb, process.memory_info().rss / (1024**2))
        pred = res.english_text
        latency = res.processing_time_sec
        sent_chrf = round(
            float(sacrebleu.sentence_chrf(pred, [ex.reference_english]).score),
            4,
        )

        hypotheses.append(pred)
        references.append(ex.reference_english)
        latencies.append(latency)

        evaluated.append(
            EvaluatedExample(
                id=ex.id,
                domain=ex.domain,
                tamil_input=ex.tamil,
                reference_english=ex.reference_english,
                predicted_english=pred,
                latency_sec=latency,
                sentence_chrf=sent_chrf,
                human_review=build_human_review_checklist(),
            )
        )
        logger.info("[%d/%d] %s (%.4f s): %s", idx, len(examples), ex.id, latency, pred)

    bleu_result = sacrebleu.corpus_bleu(hypotheses, [references])
    chrf_result = sacrebleu.corpus_chrf(hypotheses, [references])

    total_latency_sec = round(sum(latencies), 4)
    mean_latency_sec = round(total_latency_sec / len(latencies), 4)
    min_latency_sec = round(min(latencies), 4)
    max_latency_sec = round(max(latencies), 4)

    report: dict[str, Any] = {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "dataset_name": dataset_name,
            "eval_file": str(eval_path),
            "model_id": cfg.model_id,
            "source_lang": cfg.source_lang,
            "target_lang": cfg.target_lang,
            "device": cfg.device,
            "num_beams": cfg.num_beams,
            "max_new_tokens": cfg.max_new_tokens,
            "num_examples": len(examples),
        },
        "metrics": {
            "sacrebleu": round(float(bleu_result.score), 4),
            "sacrebleu_signature": str(bleu_result),
            "chrf": round(float(chrf_result.score), 4),
            "chrf_signature": str(chrf_result),
        },
        "latency": {
            "model_load_sec": load_time_sec,
            "total_inference_sec": total_latency_sec,
            "mean_per_example_sec": mean_latency_sec,
            "min_per_example_sec": min_latency_sec,
            "max_per_example_sec": max_latency_sec,
            "peak_rss_mb": round(peak_rss_mb, 2),
        },
        "human_review_checklist_rubric": {
            "criteria": [
                "Meaning preservation (1-5): Does the English output preserve the full Tamil meaning without omissions or hallucinations?",
                "Fluency (1-5): Is the English output grammatical and natural?",
                "Terminology & named entities: Are names, places, and domain terms translated or transliterated accurately?",
            ],
            "total_items": len(examples),
            "reviewed_items": 0,
        },
        "examples": [asdict(item) for item in evaluated],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info("Saved evaluation results to %s", output_path)
    return report


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for translation evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate Tamil-to-English NLLB-200 translation on CPU."
    )
    parser.add_argument(
        "--eval-file",
        "--input-json",
        dest="eval_file",
        type=Path,
        default=PROJECT_ROOT / "configs" / "bilingual_eval.json",
        help="Path to bilingual Tamil-English evaluation JSON.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "translation_config.yaml",
        help="Path to translation YAML config.",
    )
    parser.add_argument(
        "--output",
        "--output-json",
        dest="output",
        type=Path,
        default=PROJECT_ROOT / "reports" / "translation_eval_results.json",
        help="Path to save structured JSON evaluation results.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Inference device (default: cpu).",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for Tamil-to-English translation evaluation."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    evaluate_translation(
        eval_path=args.eval_file,
        config_path=args.config,
        output_path=args.output,
        device=args.device,
    )


if __name__ == "__main__":
    main()
