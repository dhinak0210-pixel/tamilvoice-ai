# Deployment Guide — TamilVoice AI

## 1. Local + Instant Public HTTPS URL (Zero Cost)

```bash
# 1. Start backend & frontend
.venv/bin/python -m uvicorn tamilvoice.api.main:app --host 127.0.0.1 --port 8000

# 2. Expose publicly via Cloudflare Quick Tunnel (in another terminal)
cloudflared tunnel --url http://127.0.0.1:8000
```

## 2. Docker Deployment

```bash
docker build -t tamilvoice-ai .
docker run --rm -p 8000:8000 tamilvoice-ai
# Or with persistent HF cache:
docker compose up -d
```

## 3. Permanent Free Cloud Deployment (Hugging Face Spaces)
1. Create a free **Docker Space** on Hugging Face (`CPU basic · 2 vCPU · 16 GB · FREE`).
2. Add `HF_TOKEN` (Repository Secret) and `HF_SPACE_REPO` (`username/space-name`, Repository Variable) in GitHub Settings.
3. Run the **Deploy Backend (Zero-Cost Docker / HF Spaces)** workflow in GitHub Actions.

## 4. Rollback Procedure
- **Local / Git:** `git revert <commit_sha>` or `git checkout <previous_tag>` and restart Uvicorn / `docker compose up -d --build`.
- **GitHub Pages / HF Spaces:** Re-run the previous green workflow in GitHub Actions or `git push --force <space-remote> <last-good-sha>:main`.
