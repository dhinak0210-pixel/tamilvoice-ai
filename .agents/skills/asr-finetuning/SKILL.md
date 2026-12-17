---
name: asr-finetuning
description: >-
  Guides zero-budget Whisper fine-tuning for low-resource Tamil ASR using Hugging Face
  Seq2SeqTrainer, PEFT LoRA, gradient checkpointing, and PyTorch mixed precision. Use when
  adapting Whisper checkpoints on Tamil speech datasets under tight GPU/VRAM budgets.
---

# ASR Fine-Tuning (TamilVoice AI)

Fine-tune Whisper on low-resource Tamil speech within zero-budget constraints (single consumer/Colab T4 GPU or CPU dry-run) using `transformers.Seq2SeqTrainer` and `peft` LoRA.

## Activation Conditions

Activate this skill when:
- Setting up or modifying Whisper fine-tuning scripts for Tamil.
- Configuring `DataCollatorSpeechSeq2SeqWithPadding`, `Seq2SeqTrainingArguments`, or `LoraConfig`.
- Debugging VRAM OOM, loss divergence, or `use_cache` / gradient checkpointing warnings.

## Workflow

1. **Feature & Label Preparation**:
   - Extract log-Mel spectrograms via `WhisperFeatureExtractor` (`input_features`) and tokenize Tamil text via `WhisperTokenizer(..., language="ta", task="transcribe")` (`labels`).
   - Replace padding token IDs in `labels` with `-100` in the data collator so padding is ignored by cross-entropy loss.
2. **Zero-Budget Parameter-Efficient Fine-Tuning (LoRA)**:
   - Use `peft.LoraConfig` targeting attention projections (`target_modules=["q_proj", "v_proj"]`) to cut trainable parameters and VRAM dramatically.
   - Enable `model.config.use_cache = False` when `gradient_checkpointing=True`.
   - Use `fp16=True` on CUDA GPUs, small `per_device_train_batch_size` (e.g., `4` or `8`), and `gradient_accumulation_steps` to reach effective batch size `16`–`32`.
3. **Training & Checkpointing**:
   - Set `predict_with_generate=True` and `metric_for_best_model="wer"`, `greater_is_better=False`.
   - Save checkpoints locally in `outputs/checkpoints/` (gitignored). Never upload private-data-trained adapters publicly without explicit consent.
4. **Honest Reporting**:
   - Record only actual observed training loss, step counts, and validation WER—never extrapolate or invent metrics.

## Commands

```bash
# Verify PyTorch CUDA availability and free VRAM before training
python3 -c '
import torch
print("CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("Device:", torch.cuda.get_device_name(0))
'

# Run a 2-step dry-run smoke test before full fine-tuning
python3 -m src.train --max_steps 2 --output_dir outputs/smoke_test
```

## Examples

### PEFT LoRA + Seq2SeqTrainingArguments Skeleton

```python
from peft import LoraConfig, get_peft_model
from transformers import Seq2SeqTrainingArguments

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
)

training_args = Seq2SeqTrainingArguments(
    output_dir="outputs/whisper-small-ta-lora",
    per_device_train_batch_size=8,
    gradient_accumulation_steps=2,
    learning_rate=1e-4,
    warmup_steps=50,
    max_steps=500,
    gradient_checkpointing=True,
    fp16=True,
    evaluation_strategy="steps",
    eval_steps=100,
    save_steps=100,
    predict_with_generate=True,
    generation_max_length=225,
    logging_steps=25,
    report_to=["none"],
)
```

## Error Handling

- **CUDA OOM during training**: Reduce `per_device_train_batch_size` to `2` or `4`, increase `gradient_accumulation_steps`, enable `gradient_checkpointing=True`, or use `openai/whisper-tiny`/`base`.
- **`use_cache=True` incompatible with gradient checkpointing**: Explicitly set `model.config.use_cache = False`.
- **Evaluation hangs or runs slowly**: Set `per_device_eval_batch_size=4` and cap `generation_max_length=225`.

## Verification

- Smoke run (`--max_steps 2`) completes with finite training loss and saves a checkpoint directory.
- `model.print_trainable_parameters()` confirms only LoRA adapter weights are trainable when PEFT is enabled.
