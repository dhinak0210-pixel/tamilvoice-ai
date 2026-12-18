# TamilVoice AI — Model Evaluation Report (Phase 1.3)

## 1. Exact Evaluation Commands

```bash
.venv/bin/python scripts/evaluate_asr.py --limit 20 --models tamil-small --output-json reports/asr_eval_results.json
.venv/bin/python scripts/evaluate_translation.py --input-json configs/bilingual_eval.json --output-json reports/translation_eval_results.json
```

## 2. Tamil ASR Evaluation (`N = 20`, `google/fleurs` `ta_in` `test`)

| Model | N | WER (%) | CER (%) | Avg Latency (s) | RTF | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `faster-whisper-tamil-small` (`vasista22/whisper-tamil-small`, `int8`, CPU) | 20 | 28.5714 | 11.5617 | 18.2242 | 1.3155 | 989.63 |

- **Baseline Clarification (`N = 10`):** In `reports/tamilvoice_finetuned_results.json`, the unadapted `vasista22/whisper-tamil-small` baseline already achieved `22.2222%` WER (`5.5788%` CER) on `N = 10` `google/fleurs` `ta_in` `test` samples; the 8-step LoRA run also measured `22.2222%` WER (`5.6485%` CER) and did not produce the `22.22%` WER result.

## 3. Tamil-to-English Translation Evaluation (`N = 15`, `configs/bilingual_eval.json`)

| Model | N | SacreBLEU | chrF | Avg Latency (s) | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Helsinki-NLP/opus-mt-dra-en` (CPU) | 15 | 25.5277 | 52.1349 | 0.2894 | 760.35 |
