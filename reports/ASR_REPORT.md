# TamilVoice AI — Held-Out Tamil ASR Evaluation Report

**Timestamp (UTC):** `2026-12-17T03:32:00.284181+00:00`  
**Evaluation Script:** [`scripts/evaluate_asr.py`](../scripts/evaluate_asr.py)  
**Raw Results JSON:** [`reports/asr_eval_results.json`](./asr_eval_results.json)

## 1. Evaluation Setup

- **Dataset:** `google/fleurs` (`ta_in`, `split="test"`, streamed with `Audio(decode=False)` and decoded to 16 kHz mono float32 via `tamilvoice.audio.audio_processor.load_audio_bytes`)
- **Reference Field:** `raw_transcription`
- **Sample Count (`N`):** `10` (`skipped_empty_refs = 0`, total audio duration = `139.06s`)
- **Runtime Configuration:**
  - `device`: `cpu`
  - `compute_type`: `int8`
  - `cpu_threads`: `4`
  - `num_workers`: `1`
  - `language`: `ta`
  - `task`: `transcribe`
  - `beam_size`: `5`
  - `vad_filter`: `true` (`min_silence_duration_ms: 500`)
  - `chunk_length_sec`: `30`

## 2. Text Normalization Rules

Both reference and hypothesis strings were normalized identically before scoring with `jiwer`:

1. Unicode NFC normalization (`unicodedata.normalize("NFC", text)`).
2. Replacement of all Unicode punctuation characters (`unicodedata.category(ch).startswith("P")`) with spaces (preserving Tamil vowel signs and combining marks).
3. Whitespace collapsing (`" ".join(text.split()).strip()`).

## 3. Measured Results (`N = 10`, Held-Out `google/fleurs` `ta_in` `test`)

| Model ID | Model Size | N | WER (%) | CER (%) | Model Load Time (s) | Inference Time (s) | Wall Time (s) | Audio Duration (s) | RTF |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `faster-whisper-tiny` | `tiny` | 10 | 130.06% (`130.0613`) | 72.47% (`72.4739`) | 0.7976 | 57.9969 | 57.9979 | 139.06 | 0.4171 |
| `faster-whisper-base` | `base` | 10 | 87.12% (`87.1166`) | 59.16% (`59.1638`) | 0.8637 | 83.7900 | 83.7910 | 139.06 | 0.6025 |

## 4. Observations

- **Zero-shot `tiny` vs `base`:** Upgrading from `faster-whisper-tiny` to `faster-whisper-base` reduced WER by `42.94` percentage points (`130.06%` → `87.12%`) and CER by `13.31` percentage points (`72.47%` → `59.16%`), while remaining faster than real-time on CPU (`RTF = 0.6025`).
- **Failure modes:** Both zero-shot models exhibited occasional repetition loops on longer utterances (e.g., sample IDs `1666`, `1730`, `1852`, which caused `tiny` WER to exceed `100%`) and occasional script/phonetic substitutions (e.g., non-Tamil characters in sample IDs `1672` and `1891`).
- **Scope note:** These metrics are measured on `N = 10` streamed `google/fleurs` `ta_in` `test` samples for `tiny` and `base` models; `small` and larger sample counts can be evaluated with the same script (`--models tiny base small --limit 0`).
