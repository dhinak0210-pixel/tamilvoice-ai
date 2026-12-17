"""Fast offline unit tests for Whisper PEFT LoRA fine-tuning utilities."""

from __future__ import annotations

import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from transformers import WhisperConfig, WhisperForConditionalGeneration

from tamilvoice.asr.finetune import (
    DataCollatorSpeechSeq2SeqWithPadding,
    LoraSettings,
    apply_lora_to_whisper,
    build_lora_config,
    compute_wer_cer_metrics,
    count_parameters,
    load_finetune_config,
    normalize_tamil_text,
    resolve_fp16,
)


class _DummyFeatureExtractor:
    def pad(
        self,
        features: list[dict[str, Any]],
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        assert return_tensors == "pt"
        stacked = torch.stack(
            [torch.as_tensor(item["input_features"], dtype=torch.float32) for item in features]
        )
        return {"input_features": stacked}


class _DummyTokenizer:
    def __init__(self, pad_token_id: int = 0) -> None:
        self.pad_token_id = pad_token_id

    def pad(
        self,
        features: list[dict[str, Any]],
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        assert return_tensors == "pt"
        max_len = max(len(item["input_ids"]) for item in features)
        padded_ids: list[list[int]] = []
        masks: list[list[int]] = []
        for item in features:
            ids = list(item["input_ids"])
            pad_len = max_len - len(ids)
            padded_ids.append(ids + [self.pad_token_id] * pad_len)
            masks.append([1] * len(ids) + [0] * pad_len)
        return {
            "input_ids": torch.tensor(padded_ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
        }


class _DummyProcessor:
    def __init__(self, pad_token_id: int = 0) -> None:
        self.feature_extractor = _DummyFeatureExtractor()
        self.tokenizer = _DummyTokenizer(pad_token_id=pad_token_id)


def test_data_collator_masks_padding_with_minus_100() -> None:
    processor = _DummyProcessor(pad_token_id=0)
    collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=50258,
    )
    features = [
        {
            "input_features": np.ones((80, 10), dtype=np.float32),
            "labels": [50258, 11, 22, 33],
        },
        {
            "input_features": np.zeros((80, 10), dtype=np.float32),
            "labels": [50258, 44],
        },
    ]

    batch = collator(features)

    assert batch["input_features"].shape == (2, 80, 10)
    # Leading decoder_start_token_id (50258) should be stripped from both rows
    assert batch["labels"].shape == (2, 3)
    assert batch["labels"][0].tolist() == [11, 22, 33]
    assert batch["labels"][1].tolist() == [44, -100, -100]


def test_normalize_tamil_text_nfc_and_punctuation() -> None:
    text_nfc = "வணக்கம், தமிழ்!"
    text_nfd = unicodedata.normalize("NFD", "வணக்கம்,   தமிழ்?")
    assert normalize_tamil_text(text_nfc) == "வணக்கம் தமிழ்"
    assert normalize_tamil_text(text_nfd) == normalize_tamil_text(text_nfc)


def test_compute_wer_cer_metrics_exact_and_mismatch() -> None:
    exact = compute_wer_cer_metrics(["தமிழ் வணக்கம்!"], ["தமிழ் வணக்கம்"])
    assert exact["wer"] == 0.0
    assert exact["cer"] == 0.0
    assert exact["evaluated_samples"] == 1.0

    mismatch = compute_wer_cer_metrics(["தமிழ் வணக்கம்"], ["தமிழ் நன்றி"])
    assert mismatch["wer"] == pytest.approx(50.0, abs=1e-3)
    assert mismatch["cer"] > 0.0

    with pytest.raises(ValueError, match="empty"):
        compute_wer_cer_metrics(["   !!!  "], ["தமிழ்"])


def test_lora_config_and_trainable_param_count_offline() -> None:
    tiny_cfg = WhisperConfig(
        vocab_size=128,
        num_mel_bins=80,
        d_model=16,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=32,
        decoder_ffn_dim=32,
        max_source_positions=10,
        max_target_positions=16,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        decoder_start_token_id=1,
    )
    base_model = WhisperForConditionalGeneration(tiny_cfg)
    lora_settings = LoraSettings(
        r=4,
        lora_alpha=8,
        target_modules=("q_proj", "v_proj"),
        lora_dropout=0.05,
        bias="none",
    )
    lora_cfg = build_lora_config(lora_settings)
    assert lora_cfg.r == 4
    assert lora_cfg.lora_alpha == 8
    assert set(lora_cfg.target_modules) == {"q_proj", "v_proj"}

    peft_model = apply_lora_to_whisper(
        base_model,
        lora=lora_settings,
        language="ta",
        task="transcribe",
        gradient_checkpointing=True,
    )
    trainable, total = count_parameters(peft_model)
    assert trainable > 0
    assert trainable < total
    assert peft_model.config.use_cache is False
    assert peft_model.generation_config.language == "ta"
    assert peft_model.generation_config.task == "transcribe"


def test_load_finetune_config_and_fp16_resolution() -> None:
    cfg = load_finetune_config(Path("configs/finetune_config.yaml"))
    assert cfg.language == "ta"
    assert cfg.task == "transcribe"
    assert cfg.lora.r == 16
    assert cfg.lora.lora_alpha == 32
    assert cfg.lora.target_modules == ("q_proj", "v_proj")
    assert resolve_fp16("auto") == torch.cuda.is_available()
    assert resolve_fp16(False) is False
