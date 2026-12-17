---
name: wer-evaluation
description: >-
  Guides objective evaluation of Tamil ASR models using Word Error Rate (WER) and Character Error
  Rate (CER) via jiwer and Hugging Face evaluate. Use when benchmarking Whisper checkpoints,
  normalizing Tamil text before scoring, or generating reproducible evaluation reports.
---

# WER & CER Evaluation (TamilVoice AI)

Measure ASR accuracy honestly and reproducibly using `jiwer` and Hugging Face `evaluate` (`huggingface.co/spaces/evaluate-metric/wer`).

## Activation Conditions

Activate this skill when:
- Computing WER or CER on Tamil validation/test splits.
- Comparing baseline Whisper vs. fine-tuned checkpoints.
- Writing `compute_metrics` for `Seq2SeqTrainer` or standalone evaluation scripts.

## Workflow

1. **Tamil Text Normalization**:
   - Normalize both reference and hypothesis strings with `unicodedata.normalize("NFC", text)`.
   - Strip leading/trailing whitespace and collapse repeated spaces.
   - Apply consistent punctuation removal if evaluating unpunctuated ASR; document the exact normalization applied.
   - **Important**: Do NOT use Whisper's English-only `BasicTextNormalizer` without verifying Tamil vowel-sign preservation—prefer explicit Unicode NFC + regex punctuation stripping.
2. **Compute WER and CER**:
   - Use `jiwer.wer` / `jiwer.cer` or `evaluate.load("wer")` / `evaluate.load("cer")`.
   - Always report **both** WER and CER for Tamil (agglutinative morphology makes CER especially informative when a single suffix character differs).
3. **Strict Metric Integrity**:
   - Never invent, round up favorably, or extrapolate WER/CER numbers.
   - Always report: model ID, dataset name & split, sample count `N`, normalization rule, and exact measured WER (%) and CER (%).

## Commands

```bash
# Quick WER & CER calculation on a JSONL predictions file
python3 -c '
import json, unicodedata
from pathlib import Path
import jiwer

refs, hyps = [], []
for line in Path("outputs/preds.jsonl").read_text(encoding="utf-8").splitlines():
    row = json.loads(line)
    refs.append(unicodedata.normalize("NFC", row["reference"]).strip())
    hyps.append(unicodedata.normalize("NFC", row["hypothesis"]).strip())

print(f"N={len(refs)} | WER={jiwer.wer(refs, hyps)*100:.2f}% | CER={jiwer.cer(refs, hyps)*100:.2f}%")
'
```

## Examples

### `compute_metrics` for `Seq2SeqTrainer`

```python
import unicodedata
import jiwer


def normalize_tamil(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).strip().split())


def compute_asr_metrics(references: list[str], hypotheses: list[str]) -> dict[str, float]:
    norm_refs = [normalize_tamil(r) for r in references]
    norm_hyps = [normalize_tamil(h) for h in hypotheses]
    return {
        "wer": 100.0 * jiwer.wer(norm_refs, norm_hyps),
        "cer": 100.0 * jiwer.cer(norm_refs, norm_hyps),
    }
```

## Error Handling

- **`ValueError: reference cannot be empty` in `jiwer`**: Filter out or flag empty reference strings before calling `jiwer.wer` and report the skipped count explicitly.
- **Artificially high WER due to Unicode decomposition (NFD vs NFC)**: Ensure both `reference` and `hypothesis` pass through `unicodedata.normalize("NFC", ...)` before comparison.

## Verification

- `compute_asr_metrics(["தமிழ் வணக்கம்"], ["தமிழ் வணக்கம்"])` returns `{"wer": 0.0, "cer": 0.0}`.
- Evaluation report logs exact `N`, model checkpoint, split name, and unedited `WER`/`CER` values.
