# Free Hosting Comparison — TamilVoice AI

| Provider | Free Tier RAM / CPU | Storage / Sleep | Payment Card? | ML Compatibility | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Cloudflare Quick Tunnel** | Uses local 12 GiB RAM | Active while local process runs | No | Full (`tamilvoice-finetuned` + NLLB-200) | **Active Public URL** |
| **GitHub Pages** | Static CDN only | 1 GB site / 100 GB/mo | No | Frontend static assets only | **Enabled (`deploy-frontend.yml`)** |
| **Hugging Face Spaces (CPU Basic)** | 16 GB RAM, 2 vCPU | Sleeps after inactivity; ephemeral disk | No | Full Docker ML inference | **Best Permanent Free Cloud** |
| **Render Free** | 512 MB RAM, 0.1 CPU | Sleeps after 15 min idle | No | **Incompatible** (~3.3 GB RSS OOMs) | Rejected for full ML |
| **Cloudflare Workers** | 128 MB RAM | Serverless JS/Wasm | No | Incompatible with PyTorch/CT2 | Rejected for ML backend |
| **Oracle Cloud Always Free** | Up to 24 GB ARM | Persistent | **Yes (card required)** | Compatible | Skipped (zero-card rule) |
