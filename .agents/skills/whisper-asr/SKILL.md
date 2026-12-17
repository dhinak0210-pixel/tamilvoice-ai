---
name: whisper-asr
description: >-
  Guides zero-budget Tamil speech transcription using Hugging Face Transformers Whisper models
  (openai/whisper-tiny, whisper-small, whisper-medium) on CPU or single GPU. Use when implementing
  inference pipelines, batch transcription, or audio chunking for Tamil speech.
---

# Whisper ASR Inference (TamilVoice AI)

Run reliable Tamil speech-to-text inference using official Hugging Face `transformers` (`huggingface.co/docs/transformers/model_doc/whisper`) and PyTorch.

## Activation Conditions

Activate this skill when:
- Implementing or debugging Whisper transcription for Tamil (`language="ta"`, `task="transcribe"`).
- Choosing a zero-budget model checkpoint (`openai/whisper-tiny`, `openai/whisper-base`, `openai/whisper-small`) for CPU or single-GPU inference.
- Handling long-form Tamil audio (`> 30s`) via chunked `pipeline("automatic-speech-recognition")`.

## Workflow

1. **Select Zero-Budget Checkpoint**:
   - CPU-only / minimal RAM: `openai/whisper-tiny` or `openai/whisper-base`.
   - Free-tier GPU (e.g., T4 16 GB) / better Tamil accuracy: `openai/whisper-small` or fine-tuned LoRA/merged checkpoint.
2. **Configure Tamil Decoding Explicitly**:
   - Always pass `generate_kwargs={"language": "tamil", "task": "transcribe"}` (or `forced_decoder_ids` via `processor.get_decoder_prompt_ids(language="ta", task="transcribe")`) so Whisper does not misdetect language or translate to English.
3. **Device & Precision**:
   - Use `torch.float16` on CUDA GPUs and `torch.float32` on CPU.
   - Wrap inference in `with torch.inference_mode():` to minimize memory overhead.
4. **Long-Form Audio**:
   - For audio `> 30s`, configure `chunk_length_s=30` and `stride_length_s=5` in `transformers.pipeline`.

## Commands

```bash
# Quick local transcription test on a 16 kHz WAV file
python3 -c '
import torch
from transformers import pipeline

device = "cuda:0" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if torch.cuda.is_available() else torch.float32
asr = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-small",
    torch_dtype=dtype,
    device=device,
)
out = asr("sample_ta.wav", generate_kwargs={"language": "ta", "task": "transcribe"})
print(out["text"])
'
```

## Examples

### Reusable Whisper Inference Wrapper

```python
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline


def build_tamil_asr_pipeline(model_id: str = "openai/whisper-small"):
    has_cuda = torch.cuda.is_available()
    device = "cuda:0" if has_cuda else "cpu"
    dtype = torch.float16 if has_cuda else torch.float32

    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()

    return pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        chunk_length_s=30,
        torch_dtype=dtype,
        device=device,
    )
```

## Error Handling

- **Whisper outputs English translation instead of Tamil**: Explicitly set `generate_kwargs={"language": "ta", "task": "transcribe"}` and ensure `task` is not `"translate"`.
- **CUDA Out of Memory (OOM)**: Switch to a smaller checkpoint (`whisper-tiny`/`whisper-base`), set `batch_size=1`, or fall back to `device="cpu"` with `torch.float32`.
- **Deprecation warning on `forced_decoder_ids`**: Use `generate_kwargs={"language": "ta", "task": "transcribe"}` with `transformers >= 4.41`.

## Verification

- Inference on a known Tamil 16 kHz audio sample returns UTF-8 Tamil script without crashing.
- GPU/CPU memory stays within target hardware limits (`torch.cuda.max_memory_allocated()` if on CUDA).
