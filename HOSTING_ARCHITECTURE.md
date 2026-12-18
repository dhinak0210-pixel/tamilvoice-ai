# Free Hosting Architecture — TamilVoice AI

## 1. Free-Tier Evaluation

| Provider | Free RAM / CPU | ML Compatibility | Payment Card? | Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **Cloudflare Quick Tunnel** | Uses local 12 GiB RAM | Full (`tamilvoice-finetuned` + NLLB-200) | No | **Active Now** (instant HTTPS public URL) |
| **Hugging Face Spaces (Docker)** | 16 GB RAM, 2 vCPU | Full (`Dockerfile` supported) | No | **Recommended Permanent Free Cloud** |
| **GitHub Pages** | Static only | Frontend only | No | **Configured** (`deploy-frontend.yml`) |
| **Render Free** | 512 MB RAM | **Incompatible** (~3.3 GB RSS OOMs) | No | Not selected for full ML backend |
| **Oracle Cloud Always Free** | Up to 24 GB ARM | Compatible | **Yes (card required)** | Skipped per zero-billing-risk rule |

## 2. Architecture Diagram

```text
User Browser (HTTPS)
   │
   ▼
Cloudflare Tunnel (https://*.trycloudflare.com)  [or GitHub Pages + HF Spaces]
   │
   ▼
FastAPI + Uvicorn (0.0.0.0:${PORT:-8000})
   ├── GET  /                  → Responsive Frontend (frontend/)
   ├── GET  /api/health        → Health & Model Status
   ├── POST /api/transcribe    → Faster-Whisper (tamilvoice-finetuned, int8)
   ├── POST /api/translate/audio → Cascade / Whisper Direct / Both
   └── POST /api/translate/text  → NLLB-200 (num_beams=1)
```
