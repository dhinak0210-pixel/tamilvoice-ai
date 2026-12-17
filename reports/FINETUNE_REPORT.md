# TamilVoice AI — Whisper LoRA Fine-Tuning Report

**Timestamp (UTC):** `2026-12-17T13:57:03.119130+00:00`  
**Script:** [`scripts/finetune_whisper.py`](../scripts/finetune_whisper.py)  
**Config:** [`configs/finetune_config.yaml`](../configs/finetune_config.yaml)  
**Raw Results JSON:** [`reports/finetune_results.json`](./finetune_results.json)  
**Saved Adapter:** `outputs/whisper-tiny-ta-lora`

## 1. Run Configuration

- **Model:** `openai/whisper-tiny` (`language="ta"`, `task="transcribe"`)
- **Dataset:** `google/fleurs` (`ta_in`), streamed with `Audio(decode=False)` and decoded to 16 kHz mono float32 via `tamilvoice.audio.audio_processor.load_audio_bytes`
  - `train` split: `16` samples (`skipped_empty = 0`)
  - `test` split: `10` samples (`skipped_empty = 0`)
- **LoRA Configuration:**
  - `r`: `16`
  - `lora_alpha`: `32`
  - `target_modules`: `["q_proj", "v_proj"]`
  - `lora_dropout`: `0.05`
  - `bias`: `"none"`
- **Hardware / Precision:** `device = cpu`, `fp16 = false` (fp32 on CPU; `fp16` enabled automatically on CUDA)
- **Training Hyperparameters:** `max_steps = 10`, `per_device_train_batch_size = 4`, `gradient_accumulation_steps = 2`, `learning_rate = 1e-4`, `gradient_checkpointing = true`

## 2. Observed Training Metrics

| Metric | Observed Value |
| --- | ---: |
| Trainable Parameters | `294,912` |
| Total Parameters | `38,055,552` |
| Trainable Parameter Share | `0.775%` |
| Global Steps | `10` |
| Training Loss | `2.157404` |
| Training Runtime | `73.0s` |

## 3. Before / After Evaluation (`N = 10`, Held-Out `google/fleurs` `ta_in` `test`)

**Normalization:** Unicode NFC (`unicodedata.normalize("NFC", text)`), replacement of Unicode punctuation characters (`category.startswith("P")`) with spaces, and whitespace collapsing (`" ".join(text.split()).strip()`).

| Stage | Model | N | WER (%) | CER (%) |
| --- | --- | ---: | ---: | ---: |
| Baseline (Before LoRA) | `openai/whisper-tiny` | 10 | `141.3580%` | `88.0056%` |
| Fine-Tuned (After 10-Step LoRA) | `openai/whisper-tiny` + LoRA | 10 | `103.0864%` | `66.8061%` |

## 4. Full `whisper-small` Fine-Tuning Command (Free-Tier GPU)

On a single CUDA GPU (e.g., Colab T4 / Kaggle GPU), `configs/finetune_config.yaml` automatically enables `fp16=True` and `gradient_checkpointing=True`:

```bash
.venv/bin/python scripts/finetune_whisper.py \
  --model-id openai/whisper-small \
  --max-eval-samples 100 \
  --max-steps 500 \
  --batch-size 8 \
  --output-dir outputs/whisper-small-ta-lora
```
