"""Whisper PEFT LoRA fine-tuning utilities for low-resource Tamil ASR."""

from __future__ import annotations

import logging
import time
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import jiwer
import torch
import yaml
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

logger = logging.getLogger(__name__)

DEFAULT_FINETUNE_CONFIG_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "finetune_config.yaml"
)

NORMALIZATION_DESCRIPTION = (
    "Unicode NFC normalization (unicodedata.normalize('NFC', text)), "
    "replacement of Unicode punctuation characters (category 'P*') with spaces, "
    "and whitespace collapsing (' '.join(text.split()).strip())."
)


@dataclass(frozen=True)
class LoraSettings:
    """PEFT LoRA hyperparameters."""

    r: int = 16
    lora_alpha: int = 32
    target_modules: tuple[str, ...] = ("q_proj", "v_proj")
    lora_dropout: float = 0.05
    bias: str = "none"


@dataclass(frozen=True)
class FinetuneConfig:
    """Resolved fine-tuning configuration."""

    model_id: str = "openai/whisper-small"
    language: str = "ta"
    task: str = "transcribe"
    lora: LoraSettings = LoraSettings()
    output_dir: str = "outputs/whisper-ta-lora"
    report_path: str = "reports/finetune_results.json"
    per_device_train_batch_size: int = 8
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 2
    learning_rate: float = 1e-4
    warmup_steps: int = 50
    max_steps: int = 500
    gradient_checkpointing: bool = True
    fp16: bool | str = "auto"
    eval_steps: int = 100
    save_steps: int = 100
    logging_steps: int = 25
    generation_max_length: int = 225
    seed: int = 42


@dataclass(frozen=True)
class FinetuneResult:
    """Observed metrics and parameter counts from a LoRA fine-tuning run."""

    model_id: str
    output_dir: str
    device: str
    fp16: bool
    trainable_params: int
    total_params: int
    trainable_pct: float
    train_loss: float
    train_runtime_sec: float
    global_step: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_fp16(fp16_setting: bool | str) -> bool:
    """Resolve automatic mixed precision: fp16 on CUDA, fp32 on CPU."""
    if isinstance(fp16_setting, bool):
        return fp16_setting and torch.cuda.is_available()
    if str(fp16_setting).lower() == "auto":
        return torch.cuda.is_available()
    return False


def load_finetune_config(config_path: str | Path | None = None) -> FinetuneConfig:
    """Load FinetuneConfig from YAML, falling back to defaults if missing."""
    path = Path(config_path) if config_path else DEFAULT_FINETUNE_CONFIG_PATH
    if not path.exists():
        return FinetuneConfig()

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    model_cfg = raw.get("model", {})
    lora_cfg = raw.get("lora", {})
    train_cfg = raw.get("training", {})

    lora = LoraSettings(
        r=int(lora_cfg.get("r", 16)),
        lora_alpha=int(lora_cfg.get("lora_alpha", 32)),
        target_modules=tuple(lora_cfg.get("target_modules", ["q_proj", "v_proj"])),
        lora_dropout=float(lora_cfg.get("lora_dropout", 0.05)),
        bias=str(lora_cfg.get("bias", "none")),
    )

    return FinetuneConfig(
        model_id=str(model_cfg.get("default_model_id", "openai/whisper-small")),
        language=str(model_cfg.get("language", "ta")),
        task=str(model_cfg.get("task", "transcribe")),
        lora=lora,
        output_dir=str(train_cfg.get("output_dir", "outputs/whisper-ta-lora")),
        report_path=str(train_cfg.get("report_path", "reports/finetune_results.json")),
        per_device_train_batch_size=int(train_cfg.get("per_device_train_batch_size", 8)),
        per_device_eval_batch_size=int(train_cfg.get("per_device_eval_batch_size", 4)),
        gradient_accumulation_steps=int(train_cfg.get("gradient_accumulation_steps", 2)),
        learning_rate=float(train_cfg.get("learning_rate", 1e-4)),
        warmup_steps=int(train_cfg.get("warmup_steps", 50)),
        max_steps=int(train_cfg.get("max_steps", 500)),
        gradient_checkpointing=bool(train_cfg.get("gradient_checkpointing", True)),
        fp16=train_cfg.get("fp16", "auto"),
        eval_steps=int(train_cfg.get("eval_steps", 100)),
        save_steps=int(train_cfg.get("save_steps", 100)),
        logging_steps=int(train_cfg.get("logging_steps", 25)),
        generation_max_length=int(train_cfg.get("generation_max_length", 225)),
        seed=int(train_cfg.get("seed", 42)),
    )


def normalize_tamil_text(text: str) -> str:
    """Normalize Tamil text with Unicode NFC, P* punctuation removal, and space collapse."""
    nfc = unicodedata.normalize("NFC", text)
    no_punct = "".join(
        " " if unicodedata.category(ch).startswith("P") else ch for ch in nfc
    )
    return " ".join(no_punct.split()).strip()


def compute_wer_cer_metrics(
    references: list[str],
    hypotheses: list[str],
) -> dict[str, float]:
    """Compute WER (%) and CER (%) with Tamil NFC + P* punctuation normalization."""
    if len(references) != len(hypotheses):
        raise ValueError(
            f"Length mismatch: {len(references)} references vs {len(hypotheses)} hypotheses."
        )

    norm_refs: list[str] = []
    norm_hyps: list[str] = []
    skipped = 0

    for ref, hyp in zip(references, hypotheses, strict=True):
        clean_ref = normalize_tamil_text(ref)
        if not clean_ref:
            skipped += 1
            continue
        norm_refs.append(clean_ref)
        norm_hyps.append(normalize_tamil_text(hyp))

    if not norm_refs:
        raise ValueError("All reference strings are empty after normalization.")

    wer_pct = round(100.0 * float(jiwer.wer(norm_refs, norm_hyps)), 4)
    cer_pct = round(100.0 * float(jiwer.cer(norm_refs, norm_hyps)), 4)
    return {
        "wer": wer_pct,
        "cer": cer_pct,
        "evaluated_samples": float(len(norm_refs)),
        "skipped_empty_refs": float(skipped),
    }


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """Pad Whisper input_features and labels, masking pad tokens with -100."""

    processor: Any
    decoder_start_token_id: int | None = None

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(
            input_features,
            return_tensors="pt",
        )

        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(
            label_features,
            return_tensors="pt",
        )

        labels = labels_batch["input_ids"].masked_fill(
            labels_batch["attention_mask"].ne(1),
            -100,
        )

        if (
            labels.size(1) > 0
            and self.decoder_start_token_id is not None
            and (labels[:, 0] == self.decoder_start_token_id).all().cpu().item()
        ):
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


def build_lora_config(lora: LoraSettings | None = None) -> LoraConfig:
    """Create a PEFT LoraConfig for Whisper attention projections."""
    settings = lora or LoraSettings()
    return LoraConfig(
        r=settings.r,
        lora_alpha=settings.lora_alpha,
        target_modules=list(settings.target_modules),
        lora_dropout=settings.lora_dropout,
        bias=settings.bias,
    )


def count_parameters(model: torch.nn.Module) -> tuple[int, int]:
    """Return (trainable_params, total_params) for a PyTorch model."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def apply_lora_to_whisper(
    model: WhisperForConditionalGeneration,
    *,
    lora: LoraSettings | None = None,
    language: str = "ta",
    task: str = "transcribe",
    gradient_checkpointing: bool = True,
) -> PeftModel:
    """Configure Whisper generation settings and wrap with PEFT LoRA adapters."""
    if not getattr(model.generation_config, "lang_to_id", None):
        try:
            from transformers import GenerationConfig

            model.generation_config = GenerationConfig.from_pretrained(
                "openai/whisper-small"
            )
        except Exception:
            model.generation_config.language = None
            model.generation_config.task = None
    if getattr(model.generation_config, "lang_to_id", None):
        model.generation_config.language = language
        model.generation_config.task = task
        model.generation_config.forced_decoder_ids = None

    if gradient_checkpointing:
        model.config.use_cache = False
        model.enable_input_require_grads()

    lora_config = build_lora_config(lora)
    peft_model = get_peft_model(model, lora_config)
    return peft_model


def build_lora_whisper_model(
    model_id: str,
    *,
    lora: LoraSettings | None = None,
    language: str = "ta",
    task: str = "transcribe",
    gradient_checkpointing: bool = True,
) -> tuple[PeftModel, WhisperProcessor]:
    """Load Whisper checkpoint + processor and attach PEFT LoRA adapters."""
    logger.info("Loading Whisper model and processor '%s' (lang=%s, task=%s)", model_id, language, task)
    processor = WhisperProcessor.from_pretrained(model_id, language=language, task=task)
    base_model = WhisperForConditionalGeneration.from_pretrained(model_id)
    peft_model = apply_lora_to_whisper(
        base_model,
        lora=lora,
        language=language,
        task=task,
        gradient_checkpointing=gradient_checkpointing,
    )
    trainable, total = count_parameters(peft_model)
    pct = (100.0 * trainable / total) if total > 0 else 0.0
    logger.info(
        "LoRA model ready: trainable=%d / total=%d (%.4f%%)",
        trainable,
        total,
        pct,
    )
    return peft_model, processor


def make_compute_metrics(tokenizer: Any):
    """Build a Seq2SeqTrainer compute_metrics callback using Tamil WER/CER."""

    def compute_metrics(pred: Any) -> dict[str, float]:
        pred_ids = pred.predictions
        label_ids = pred.label_ids.copy()
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        label_ids[label_ids == -100] = pad_id

        pred_str = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = tokenizer.batch_decode(label_ids, skip_special_tokens=True)
        metrics = compute_wer_cer_metrics(label_str, pred_str)
        return {"wer": metrics["wer"], "cer": metrics["cer"]}

    return compute_metrics


def evaluate_model_on_features(
    model: torch.nn.Module,
    processor: WhisperProcessor,
    eval_features: list[dict[str, Any]],
    *,
    references: list[str],
    language: str = "ta",
    task: str = "transcribe",
    batch_size: int = 4,
    generation_max_length: int = 225,
) -> tuple[dict[str, float], list[str]]:
    """Run greedy/beam generation on preprocessed eval features and score WER/CER."""
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    was_training = model.training
    prev_use_cache = getattr(model.config, "use_cache", None)
    model.eval()
    if prev_use_cache is not None:
        model.config.use_cache = True

    has_lang_to_id = bool(
        getattr(getattr(model, "generation_config", None), "lang_to_id", None)
    )
    gen_kwargs: dict[str, Any] = {"max_new_tokens": generation_max_length}
    if has_lang_to_id:
        gen_kwargs["language"] = language
        gen_kwargs["task"] = task
    else:
        gen_kwargs["forced_decoder_ids"] = processor.get_decoder_prompt_ids(
            language=language, task=task
        )

    hypotheses: list[str] = []
    try:
        with torch.no_grad():
            for start in range(0, len(eval_features), batch_size):
                batch = eval_features[start : start + batch_size]
                padded = processor.feature_extractor.pad(
                    [{"input_features": row["input_features"]} for row in batch],
                    return_tensors="pt",
                )
                input_features = padded["input_features"].to(device=device, dtype=dtype)
                generated_ids = model.generate(
                    input_features=input_features,
                    **gen_kwargs,
                )
                decoded = processor.tokenizer.batch_decode(
                    generated_ids,
                    skip_special_tokens=True,
                )
                hypotheses.extend(decoded)
    finally:
        if prev_use_cache is not None:
            model.config.use_cache = prev_use_cache
        if was_training:
            model.train()

    metrics = compute_wer_cer_metrics(references, hypotheses)
    return metrics, hypotheses


def run_finetuning(
    *,
    model: PeftModel,
    processor: WhisperProcessor,
    train_dataset: Any,
    eval_dataset: Any | None,
    config: FinetuneConfig,
) -> FinetuneResult:
    """Run Seq2SeqTrainer LoRA fine-tuning and save adapter + processor."""
    use_fp16 = resolve_fp16(config.fp16)
    device_name = "cuda" if torch.cuda.is_available() else "cpu"
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    eval_strategy = "steps" if eval_dataset is not None else "no"
    save_strategy = "steps" if config.save_steps > 0 else "no"
    grad_ckpt_kwargs = {"use_reentrant": False} if config.gradient_checkpointing else None

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        warmup_steps=min(config.warmup_steps, max(1, config.max_steps // 2)),
        max_steps=config.max_steps,
        gradient_checkpointing=config.gradient_checkpointing,
        gradient_checkpointing_kwargs=grad_ckpt_kwargs,
        fp16=use_fp16,
        eval_strategy=eval_strategy,
        eval_steps=config.eval_steps if eval_dataset is not None else None,
        save_strategy=save_strategy,
        save_steps=config.save_steps,
        predict_with_generate=True,
        generation_max_length=config.generation_max_length,
        logging_steps=min(config.logging_steps, max(1, config.max_steps)),
        save_total_limit=2,
        remove_unused_columns=False,
        label_names=["labels"],
        seed=config.seed,
        report_to=["none"],
    )

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        compute_metrics=make_compute_metrics(processor.tokenizer) if eval_dataset is not None else None,
        processing_class=processor.feature_extractor,
    )

    trainable, total = count_parameters(model)
    trainable_pct = round((100.0 * trainable / total) if total > 0 else 0.0, 4)

    t0 = time.perf_counter()
    train_output = trainer.train()
    elapsed_sec = round(time.perf_counter() - t0, 2)

    trainer.save_model(str(output_dir))
    processor.save_pretrained(str(output_dir))

    train_loss = float(getattr(train_output, "training_loss", 0.0))
    global_step = int(getattr(train_output, "global_step", config.max_steps))

    return FinetuneResult(
        model_id=config.model_id,
        output_dir=str(output_dir),
        device=device_name,
        fp16=use_fp16,
        trainable_params=trainable,
        total_params=total,
        trainable_pct=trainable_pct,
        train_loss=round(train_loss, 6),
        train_runtime_sec=elapsed_sec,
        global_step=global_step,
    )
