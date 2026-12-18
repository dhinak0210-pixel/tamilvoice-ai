# Deployment Architecture — TamilVoice AI

```text
User Browser (HTTPS)
   │
   ├──► Static Frontend Option: GitHub Pages (.github/workflows/deploy-frontend.yml)
   │
   └──► Full-Stack Public URL: Cloudflare Tunnel (https://bathrooms-prison-overseas-rooms.trycloudflare.com)
           │
           ▼
        FastAPI + Uvicorn (0.0.0.0:${PORT:-8000})
           ├── GET  /                    → frontend/ (index.html, styles.css, app.js)
           ├── GET  /api/health          → Health & model status
           ├── POST /api/transcribe      → Faster-Whisper (tamilvoice-finetuned, int8)
           ├── POST /api/translate/audio → Cascade / Whisper Direct / Both
           └── POST /api/translate/text  → NLLB-200 (num_beams=1)
```
