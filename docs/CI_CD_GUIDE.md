# CI/CD Guide — TamilVoice AI

Workflows in `.github/workflows/`:
1. **`ci.yml`**: Runs on `push` / `pull_request` (`main`, `master`) — installs CPU PyTorch + deps, runs `ruff check src/ scripts/ tests/`, runs `pytest -m "not integration" -v`, scans for secrets, and builds the Docker image (`docker build -t tamilvoice-ai:ci .`).
2. **`deploy-frontend.yml`**: Deploys `frontend/` to GitHub Pages via `actions/deploy-pages@v4`.
3. **`deploy-backend.yml`**: Manual `workflow_dispatch` to push to Hugging Face Spaces when `HF_SPACE_REPO` and `HF_TOKEN` are configured.
4. **`security.yml`**: Runs secret-pattern scan and `pip-audit -r requirements.txt`.
