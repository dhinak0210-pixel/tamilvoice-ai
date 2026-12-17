---
name: speech-dataset-preparation
description: >-
  Guides loading, cleaning, resampling to 16 kHz mono, and splitting Tamil speech datasets using
  Hugging Face datasets and torchaudio/soundfile. Use when preparing Common Voice, FLEURS, or
  private local Tamil audio datasets for ASR training or evaluation.
---

# Speech Dataset Preparation (TamilVoice AI)

Prepare reproducible, privacy-safe 16 kHz mono Tamil speech datasets using Hugging Face `datasets` (`huggingface.co/docs/datasets`) and PyTorch `torchaudio`.

## Activation Conditions

Activate this skill when:
- Loading public Tamil ASR datasets (e.g., `mozilla-foundation/common_voice_*`, `google/fleurs`) or local private audio manifests (CSV/JSONL).
- Resampling audio to 16,000 Hz mono, filtering corrupted/empty clips, or normalizing Tamil UTF-8 transcripts.
- Creating speaker-disjoint or stratified train/validation/test splits.

## Workflow

1. **License & Provenance Check**:
   - Inspect the dataset card and `LICENSE` on Hugging Face before downloading or redistributing. Never invent or assume a license.
   - For private local recordings, keep raw audio in `data/private/` (gitignored) and never push to public Hub repos.
2. **Audio Standardization (16 kHz Mono)**:
   - Cast audio columns with `datasets.Audio(sampling_rate=16000)` or resample via `torchaudio.functional.resample(..., orig_freq, 16000)`.
   - Convert multi-channel audio to mono by averaging channels (`waveform.mean(dim=0, keepdim=True)`).
3. **Filtering & Tamil Text Hygiene**:
   - Drop clips with empty transcripts, duration `< 0.5s`, or duration `> 30.0s` (Whisper's 30s receptive window).
   - Normalize Unicode to NFC (`unicodedata.normalize("NFC", text).strip()`) so Tamil vowel signs (உயிர்மெய்) are consistent.
4. **Zero-Budget Caching & Disk Hygiene**:
   - Use `dataset.map(..., num_proc=2)` or streaming (`streaming=True`) on low-RAM machines to avoid OOM.
   - Save processed Arrow datasets to `data/processed/` locally.

## Commands

```bash
# Inspect dataset metadata without downloading full audio
python3 -c '
from datasets import load_dataset_builder
b = load_dataset_builder("google/fleurs", "ta_in")
print(b.info.description[:300], "\nLicense:", b.info.license)
'

# Validate local manifest JSONL encoding & required keys
python3 -c '
import json
from pathlib import Path
for i, line in enumerate(Path("data/private/manifest.jsonl").read_text(encoding="utf-8").splitlines(), 1):
    row = json.loads(line)
    assert "audio" in row and "sentence" in row, f"Missing keys at line {i}"
print("Manifest valid:", i, "rows")
'
```

## Examples

### Loading & Resampling Local Private Manifest Safely

```python
import unicodedata
from datasets import Audio, Dataset


def load_local_tamil_dataset(manifest_path: str) -> Dataset:
    ds = Dataset.from_json(manifest_path)
    ds = ds.cast_column("audio", Audio(sampling_rate=16000))

    def clean_example(batch: dict) -> dict:
        batch["sentence"] = unicodedata.normalize("NFC", batch["sentence"]).strip()
        return batch

    ds = ds.map(clean_example)
    return ds.filter(lambda x: len(x["sentence"]) > 0)
```

## Error Handling

- **`torchcodec` / `soundfile` / `ffmpeg` missing**: Install `soundfile` and `librosa` or system `ffmpeg` (`sudo apt-get install -y ffmpeg libsndfile1`).
- **Out-of-memory during `.map()`**: Lower `num_proc=1`, set `writer_batch_size=100`, or use `IterableDataset` (`streaming=True`).
- **Gated dataset access error (401/403)**: Ask the user to accept the dataset terms on Hugging Face and authenticate via `HF_TOKEN` without hardcoding it.

## Verification

- Sampled examples have `sampling_rate == 16000`, non-empty NFC-normalized Tamil `sentence`, and `0.5 <= duration <= 30.0` seconds.
- `data/private/` remains untracked by git (`git status` shows no raw audio files).
