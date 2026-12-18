# CI/CD Documentation — TamilVoice AI

All workflows live under `.github/workflows/` with least-privilege `permissions` and zero paid services:

1. **`ci.yml`**: Triggers on `push` / `pull_request` to `main`/`master`; installs `ffmpeg`, `libsndfile1`, and Python deps; runs `ruff check src/ scripts/ tests/`, `pytest -m "not integration" -v`, and secret-pattern scan.
2. **`deploy-frontend.yml`**: Deploys `frontend/` to **GitHub Pages** (`actions/deploy-pages@v4`) on changes to `frontend/**`.
3. **`deploy-backend.yml`**: Manual `workflow_dispatch` to push the Dockerized app to **Hugging Face Spaces** when `vars.HF_SPACE_REPO` and `secrets.HF_TOKEN` are configured.
4. **`security.yml`**: Runs secret-pattern scan and `pip-audit -r requirements.txt` on `push`/`pull_request`.
