# Free Hosting Comparison — TamilVoice AI

| Provider | Free Tier RAM / CPU | Storage / Sleep | Payment / Subscription? | ML Compatibility | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Cloudflare Quick Tunnel** | Uses local 12 GiB RAM | Active while local process runs | No | Full (`tamil-small` + `opus-mt-dra-en`) | **Active Public Full-Stack URL** |
| **GitHub Pages** | Static CDN only | 1 GB site / 100 GB/mo | No | Frontend static assets only | **Deployed (`https://dhinak0210-pixel.github.io/tamilvoice-ai/`)** |
| **Hugging Face Spaces (Docker/Gradio)** | 16 GB RAM, 2 vCPU | — | **Yes (`402 Payment Required` — PRO subscription required)** | — | Blocked on ₹0 budget (Static Spaces remain free) |
| **Render Free** | 512 MB RAM, 0.1 CPU | Sleeps after 15 min idle | No | **Incompatible** (~1.7–3.3 GB RSS OOMs) | Rejected for full ML |
| **Cloudflare Workers** | 128 MB RAM | Serverless JS/Wasm | No | Incompatible with PyTorch/CT2 | Rejected for ML backend |
| **Oracle Cloud Always Free** | Up to 24 GB ARM | Persistent | **Yes (card required)** | Compatible | Skipped (zero-card rule) |
