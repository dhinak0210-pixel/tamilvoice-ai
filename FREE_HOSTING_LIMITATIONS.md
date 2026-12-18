# Free Hosting Limitations — TamilVoice AI

1. **Cloudflare Quick Tunnel (`trycloudflare.com`)**: URL is ephemeral and active only while the local Uvicorn + `cloudflared` processes are running on your machine.
2. **Render Free (512 MB RAM)**: Cannot load Faster-Whisper + NLLB-200 (~3.3 GB combined RSS) without OOM.
3. **Hugging Face Spaces (Free CPU Basic, 16 GB RAM)**: Sleeps after inactivity (cold-start reload ~10–30s on first request); ephemeral container disk.
4. **CPU Inference Latency**: On 6-core CPU, 35s audio transcription + translation takes ~65s end-to-end; 3-sentence text translation takes ~2.9s (`num_beams=1`).
