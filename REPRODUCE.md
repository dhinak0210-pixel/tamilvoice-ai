# Reproduction Guide — TamilVoice AI

Follow these exact steps to reproduce all **TamilVoice AI** results, evaluations, tests, and container builds on a zero-budget local machine.

## 1. Environment & Tests

```bash
.venv/bin/python -m ruff check src/ scripts/ tests/
.venv/bin/python -m pytest -m "not integration" -v
```

## 2. Reproduce ASR Evaluation (`google/fleurs` `ta_in`, held-out `test` split)

```bash
.venv/bin/python scripts/evaluate_asr.py \
  --limit 10 \
  --models tiny base \
  --output-json reports/asr_eval_results.json
```

Outputs:
- [reports/asr_eval_results.json](reports/asr_eval_results.json)
- [reports/ASR_REPORT.md](reports/ASR_REPORT.md)

## 3. Reproduce Translation Evaluation (`configs/bilingual_eval.json`)

```bash
.venv/bin/python scripts/evaluate_translation.py \
  --input-json configs/bilingual_eval.json \
  --output-json reports/translation_eval_results.json
```

Outputs:
- [reports/translation_eval_results.json](reports/translation_eval_results.json)
- [reports/TRANSLATION_REPORT.md](reports/TRANSLATION_REPORT.md)

## 4. Reproduce Whisper PEFT LoRA Fine-Tuning (CPU Smoke Run)

```bash
.venv/bin/python scripts/finetune_whisper.py \
  --model-id openai/whisper-tiny \
  --max-train-samples 16 \
  --max-eval-samples 10 \
  --max-steps 10 \
  --batch-size 4 \
  --seed 42 \
  --output-dir outputs/whisper-tiny-ta-lora
```

Outputs:
- [reports/finetune_results.json](reports/finetune_results.json)
- [reports/FINETUNE_REPORT.md](reports/FINETUNE_REPORT.md)

For full `openai/whisper-small` fine-tuning on a free-tier GPU (e.g., Colab T4), pass `--model-id openai/whisper-small --max-train-samples 0 --max-eval-samples 100 --max-steps 500 --batch-size 8`.

## 5. Reproduce Docker Build & Local Container Run

```bash
docker build -t tamilvoice-ai:local .
docker compose up -d
curl -sf http://127.0.0.1:8000/api/health
```
