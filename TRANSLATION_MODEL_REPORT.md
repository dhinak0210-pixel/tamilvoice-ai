# TamilVoice AI — Translation Model Evaluation & Selection Report

## 1. Objective & Hardware Constraints

Select and integrate an open-source **Tamil (`ta` / `tam_Taml`) → English (`en` / `eng_Latn`)** translation model that runs reliably on a zero-budget CPU-only machine:

- **CPU**: AMD Ryzen 5 5625U (6 cores, 12 threads)
- **RAM**: 12 GiB total (~6.2 GiB available at baseline), 4.0 GiB swap
- **GPU**: None (`torch 2.14.1+cpu`, `transformers 5.27.1`, `sentencepiece 0.2.3`)
- **Python**: `3.14.4`

## 2. Candidate Models Comparison (Verified via Hugging Face Hub API)

All metadata, gating status, licenses, and file sizes below were queried directly from the Hugging Face Hub API (`huggingface_hub.HfApi.model_info`).

| Model ID | Verified License | Gated | Custom Code (`trust_remote_code`) | PyTorch Weights Size | Total Repo Size | Notes |
|---|---|---|---|---|---|---|
| `facebook/nllb-200-distilled-600M` | `cc-by-nc-4.0` | No (`False`) | No | `2346.48 MiB` (`pytorch_model.bin`) + `4.63 MiB` (`sentencepiece.bpe.model`) | `2367.6 MiB` | Native `transformers` (`M2M100ForConditionalGeneration`), `tam_Taml` → `eng_Latn`, non-commercial license |
| `Helsinki-NLP/opus-mt-dra-en` | `apache-2.0` | No (`False`) | No | `293.6 MiB` (`pytorch_model.bin`) | `591.8 MiB` | Native `transformers` (`MarianMTModel`), Dravidian (`ta`, `kn`, `ml`, `te`, `dra`) → `en`, permissive license |
| `Helsinki-NLP/opus-mt-mul-en` | `apache-2.0` | No (`False`) | No | `296.01 MiB` (`pytorch_model.bin`) | `595.3 MiB` | Native `transformers` (`MarianMTModel`), 100+ languages → `en`, lower per-language capacity for Tamil |
| `ai4bharat/indictrans2-indic-en-dist-200M` | `mit` | Yes (`auto`) | Yes (`modeling_indictrans.py`, `tokenization_indictrans.py`) | `871.04 MiB` (`model.safetensors`) | `1750.0 MiB` | Requires HF auth + gated acceptance + custom code + `IndicTransToolkit` |
| `Systran/faster-whisper-small` *(audio direct)* | `mit` | No (`False`) | No | — | — | Used only for `whisper_direct` (`task="translate"`), not text-to-text MT |

*(Note: `openai/whisper-small` on Hugging Face Hub lists `license: apache-2.0`.)*

## 3. Selected Model & Rationale

**Selected Primary Model**: `facebook/nllb-200-distilled-600M` (`tam_Taml` → `eng_Latn`)

1. **Zero-friction setup**: Not gated (`gated: False`), no `HF_TOKEN` required, and natively supported by `transformers` + `sentencepiece` without `trust_remote_code=True`.
2. **Fits within 12 GiB RAM budget**: Observed process RSS after loading with `low_cpu_mem_usage=True` is **`1648.8 MiB`** (`+1630.2 MiB` delta over Python baseline). Combined with lazy loading (`lazy_load: true` in `configs/translation_config.yaml`), ASR-only requests incur zero translation memory overhead.
3. **Commercial licensing caveat**: `facebook/nllb-200-distilled-600M` is licensed under **CC-BY-NC-4.0** (non-commercial). For any future commercial deployment, `configs/translation_config.yaml` can be swapped to `Helsinki-NLP/opus-mt-dra-en` (`apache-2.0`) or `ai4bharat/indictrans2-indic-en-dist-200M` (`mit`, with HF token).

## 4. Audio-to-English Coordination & Output Separation

`TamilTranslatorService.translate_audio()` in `src/tamilvoice/translation/translation_service.py` supports three explicit strategies while keeping fields strictly separate:

- **`cascade`**: Runs ASR (`task="transcribe"`, `language="ta"`) → `tamil_text`, then NLLB-200 MT → `english_text` (`whisper_direct_english` is `None`). Also translates individual timestamped segments.
- **`whisper_direct`**: Runs ASR (`task="translate"`, `language="ta"`) → `english_text` (`tamil_text` is `None`, `whisper_direct_english` is `None`).
- **`both`**: Runs `cascade` + `whisper_direct`, returning `tamil_text`, `english_text` (cascade MT), and `whisper_direct_english` (Whisper direct) in separate fields.

## 5. Observed CPU Benchmark & Bilingual Test Results

Measured locally on CPU (`torch 2.14.1+cpu`, `facebook/nllb-200-distilled-600M`, `num_beams=4`):

- **Local Cache Load Time**: `9.95 s`
- **Process RSS (Before → After Load)**: `18.6 MiB` → `1648.8 MiB` (Delta: `+1630.2 MiB`)
- **Batch Latency (5 sentences)**: `5.88 s` (`1.18 s/sentence`)
- **Single-Sentence Latency**: `4.40 s`

### Reviewed Bilingual Tamil → English Outputs

| Tamil Input (`tam_Taml`) | Observed NLLB-200 English Output (`eng_Latn`) |
|---|---|
| `வணக்கம், நீங்கள் எப்படி இருக்கிறீர்கள்?` | `Hi, how are you?` |
| `இன்று வானிலை மிகவும் நன்றாக உள்ளது.` | `Today the weather is very good.` |
| `எனக்கு தமிழ் மொழி மிகவும் பிடிக்கும்.` | `I love the Tamil language.` |
| `ரயில் நிலையம் எங்கே இருக்கிறது?` | `Where is the train station?` |
| `நான் நாளை சென்னைக்குச் செல்கிறேன்.` | `I am going to Chennai tomorrow.` |
| `தமிழ்நாடு இந்தியாவின் தென்பகுதியில் உள்ள ஒரு மாநிலம் ஆகும்.` | `Tamil Nadu is a state in southern India.` |
