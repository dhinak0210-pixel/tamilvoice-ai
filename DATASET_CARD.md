# TamilVoice AI — Dataset Card

## 1. Overview

This dataset card documents the Tamil speech datasets, preprocessing standards, speaker-disjoint splitting rules, bilingual evaluation format, and privacy protections used by **TamilVoice AI**.

---

## 2. Public Tamil Dataset Sources (Verified Metadata)

### 2.1 Google FLEURS (`google/fleurs`, config `ta_in`)

Verified via `huggingface_hub.HfApi().dataset_info("google/fleurs")` and `datasets.load_dataset_builder("google/fleurs", "ta_in")`:

- **Hugging Face Repository**: `google/fleurs` (configuration: `ta_in`)
- **Access**: Public (`gated: False`, `private: False`)
- **License**: `cc-by-4.0` (Creative Commons Attribution 4.0 International, verified in HF `card_data.license` and `README.md`)
- **Official Splits & Example Counts**:
  - `train`: `2,367` examples (~2.00 GB)
  - `validation`: `377` examples (~289 MB)
  - `test`: `591` examples (~492 MB)
  - **Total**: `3,335` examples
- **Schema Features**: `id`, `num_samples`, `path`, `audio` (`16,000 Hz`), `transcription`, `raw_transcription`, `gender` (`male`/`female`/`other`), `lang_id` (`ta_in`), `language`, `lang_group_id` (`south_asian_sa`).
- **Notes & Usage Conditions**:
  - Requires attribution under CC-BY-4.0.
  - The Hugging Face `google/fleurs` schema does not expose a `speaker_id` column; use the official `train` / `validation` / `test` splits directly rather than re-splitting randomly.

#### Download & Load (`google/fleurs`)

```python
from datasets import load_dataset

fleurs_ta = load_dataset("google/fleurs", "ta_in")
```

---

### 2.2 Mozilla Common Voice Tamil (`ta`)

Verified via `huggingface_hub.HfApi().dataset_info(...)` and `README.md` inspection:

- **Hugging Face Hub Status**: Both `mozilla-foundation/common_voice_17_0` and `mozilla-foundation/common_voice_13_0` on Hugging Face Hub now contain only `.gitattributes` and `README.md` (no audio/TSV data files). Their `README.md` states:
  > *"Effective October 2025, Mozilla Common Voice datasets are now exclusively available through Mozilla Data Collective (https://datacollective.mozillafoundation.org)."*
- **License Status**: Because the Hugging Face Hub mirrors no longer host the dataset or license metadata (`card_data.license` is absent), users **must** verify the active license and usage terms directly on [Mozilla Data Collective](https://datacollective.mozillafoundation.org) when downloading the Tamil (`ta`) archive.
- **Speaker Metadata**: Common Voice TSV files (`validated.tsv`) include `client_id` (anonymized speaker identifier), `path` (audio filename under `clips/`), and `sentence` (Tamil transcript).

#### Download & Local Ingestion (Common Voice `ta`)

1. Download the Tamil (`ta`) dataset archive from [Mozilla Data Collective](https://datacollective.mozillafoundation.org) after reviewing its license/terms.
2. Extract it locally into a non-committed directory (e.g., `data/raw/common_voice_ta/`).
3. Ingest `validated.tsv` + `clips/` using `tamilvoice.data.load_common_voice_tsv()` and run speaker-disjoint splitting via `speaker_disjoint_split()`.

---

## 3. Audio & Text Standardization

All audio and text records processed by `src/tamilvoice/data/data_pipeline.py` and `src/tamilvoice/data/validate_audio.py` follow:

- **Audio Format**: `16,000 Hz`, mono (`1` channel), `16-bit PCM WAV` (`PCM_16`).
- **Polyphase Resampling**: Multi-channel audio is averaged to mono and resampled with `scipy.signal.resample_poly`.
- **Quality & Safety Filters**:
  - Allowed extensions: `.wav`, `.flac`, `.mp3`, `.ogg`, `.m4a`, `.webm`
  - Maximum file size: `25.0 MB`
  - Duration bounds: `0.5s <= duration <= 30.0s` (Whisper 30s receptive window)
  - Silence rejection: `RMS < 1e-4`
  - Clipping rejection: `> 1%` of samples with `|x| >= 0.999`
- **Tamil Text Hygiene**:
  - Unicode normalization to **NFC** (`unicodedata.normalize("NFC", text)`) so Tamil vowel signs (உயிர்மெய்) are represented consistently.
  - Whitespace stripping and collapsing; empty transcripts are dropped.

---

## 4. Speaker-Disjoint Splitting Rules

To prevent speaker memorization and optimistic evaluation leakage:

- **Grouping Key**: `speaker_id` (mapped from `client_id` in Common Voice or speaker metadata in local manifests).
- **Algorithm**: Two-stage `sklearn.model_selection.GroupShuffleSplit` (`80%` train / `10%` validation / `10%` test, default `seed=42`).
- **Minimum Speakers**: At least `3` distinct speakers are required for a 3-way split; `speaker_disjoint_split()` raises `ValueError` otherwise.
- **Verification**: `assert_zero_speaker_overlap()` is called automatically after splitting to guarantee zero shared speakers across `train`, `validation`, and `test`.

---

## 5. Bilingual Evaluation Examples

Reviewed Tamil–English evaluation examples are normalized via `prepare_bilingual_eval_examples()` using the following JSONL schema:

```json
{
  "id": "eval_0001",
  "audio": "data/processed/eval/eval_0001.wav",
  "tamil_text": "வணக்கம், நீங்கள் எப்படி இருக்கிறீர்கள்?",
  "english_text": "Hello, how are you?",
  "speaker_id": "spk_01",
  "source": "curated_eval",
  "domain": "conversational"
}
```

---

## 6. Private Recording & Privacy Policy

- **Storage**: Raw private Tamil recordings must be placed exclusively under `data/private/` (gitignored and excluded from Docker build contexts).
- **No Public Redistribution**: `guard_against_public_upload()` blocks any upload when `allow_push=False` or when any file resides under `data/private/`.
- **Log Hygiene**: Validation and pipeline logs report aggregate counts and standardized issue codes only—never raw transcripts, speaker IDs, or full local file paths containing usernames/PII.
- **Inference Ephemerality**: Uploaded audio in the FastAPI service is processed in per-request temporary directories and deleted immediately after transcription/translation.
