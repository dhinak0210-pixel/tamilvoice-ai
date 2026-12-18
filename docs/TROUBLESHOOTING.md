# Troubleshooting — TamilVoice AI

1. **First request takes 30–60s or times out:** The first call downloads/loads `tamilvoice-finetuned` / `nllb-200-distilled-600M` into RAM. Subsequent requests are much faster (`~1.5s` for text translation). Frontend timeout is set to `300s` for audio.
2. **`HF_TOKEN` / `LocalTokenNotFoundError` when deploying to HF Spaces:** Run `huggingface-cli login` locally or set `HF_TOKEN` in GitHub Secrets + `HF_SPACE_REPO` in GitHub Variables.
3. **Render Free OOM (512 MB limit):** Expected when loading ~3.3 GB combined Whisper + NLLB-200 models. Use Hugging Face Spaces (16 GB RAM Free) or local + Cloudflare Tunnel instead.
4. **Browser microphone recording blocked:** `MediaRecorder` requires `https://` or `http://127.0.0.1` / `localhost`. Use the `https://*.trycloudflare.com` URL or `127.0.0.1:8000`.
