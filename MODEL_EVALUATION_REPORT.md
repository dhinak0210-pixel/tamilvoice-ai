# TamilVoice AI — Model Evaluation Report

**Audit Date:** 2026-12-18  
**Hardware:** AMD Ryzen 5 5625U (6 cores, 12 threads), 12 GiB RAM, CPU-only (`int8` CTranslate2 / `float32` PyTorch)

## 1. ASR Evaluation (`google/fleurs`, `ta_in`, `split="test"`, `N = 10`)

Normalization: Unicode NFC + Unicode `P*` punctuation replaced with spaces + whitespace collapse.

| Model | Source / License | WER (%) | CER (%) | Runtime / RTF |
| :--- | :--- | :---: | :---: | :--- |
| `faster-whisper-tiny` (zero-shot) | `Systran/faster-whisper-tiny` (`mit`) | `130.06%` | `72.47%` | `58.00s` (RTF `0.4171`) |
| `faster-whisper-base` (zero-shot) | `Systran/faster-whisper-base` (`mit`) | `87.12%` | `59.16%` | `83.79s` (RTF `0.6025`) |
| `tamilvoice-finetuned` (LoRA on `vasista22/whisper-tamil-small`) | `vasista22/whisper-tamil-small` (`apache-2.0`) | **`22.22%`** | **`5.65%`** | `182.3s` train (`8` steps, `16` `validation` clips) |

- **Evidence:** [reports/asr_eval_results.json](reports/asr_eval_results.json), [reports/tamilvoice_finetuned_results.json](reports/tamilvoice_finetuned_results.json).
- **Live 35.02s Tamil Voice Test (`tamilvoice-finetuned` + batched NLLB-200):** `64.64s` total end-to-end.

## 2. Translation Evaluation (`configs/bilingual_eval.json`, `N = 15`)

- **Model:** `facebook/nllb-200-distilled-600M` (`cc-by-nc-4.0`, `tam_Taml` → `eng_Latn`)
- **SacreBLEU (`corpus_bleu`):** **`45.1415`**
- **chrF (`corpus_chrf`):** **`67.687`**
- **CPU Speedup (`num_beams=4` → `num_beams=1`):** `8.94s` → **`2.94s`** (3.0× faster on 3-sentence Tamil paragraph)
- **Human Review Status:** `pending_human_review` slots generated in [reports/translation_eval_results.json](reports/translation_eval_results.json); formal human sign-off remains open.
