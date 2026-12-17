---
name: mlops-pipeline
description: >-
  Guides zero-budget local MLOps workflows for TamilVoice AI including experiment tracking with
  JSON/MLflow local logs, deterministic seeds, artifact versioning, and GitHub Actions CI. Use when
  automating data prep, training, evaluation, or CI checks without paid cloud MLOps services.
---

# MLOps Pipeline (TamilVoice AI)

Run reproducible, zero-budget ML pipelines locally and in free GitHub Actions CI without paid MLOps platforms.

## Activation Conditions

Activate this skill when:
- Structuring end-to-end `prepare -> train -> evaluate` pipelines or CLI orchestrators.
- Logging experiment parameters, seeds, git commit hashes, and measured WER/CER locally.
- Setting up GitHub Actions workflows for linting and unit tests.

## Workflow

1. **Deterministic Reproducibility**:
   - Set `random.seed(seed)`, `numpy.random.seed(seed)`, and `torch.manual_seed(seed)` at pipeline start.
   - Record `git rev-parse --short HEAD`, Python/PyTorch/Transformers versions, dataset split, and hyperparameters alongside every run.
2. **Zero-Budget Local Tracking**:
   - Write structured `metrics.json` / `run_config.json` per experiment under `outputs/runs/<run_id>/` (or use local file-backed `mlflow` with `sqlite:///mlruns.db` / `./mlruns`).
   - Do not require paid Weights & Biases teams, Vertex AI, or managed MLflow servers.
3. **Artifact & Privacy Governance**:
   - Keep raw audio and private checkpoints out of git (`outputs/`, `data/private/` in `.gitignore`).
   - Never log raw private transcripts or speaker IDs in CI artifacts or tracking JSONs.
4. **CI Automation**:
   - Run `ruff check`, `ruff format --check`, and `pytest -m "not slow"` on every push/PR via GitHub Actions.

## Commands

```bash
# Run local end-to-end pipeline stage (example)
python3 -m src.pipeline --config configs/whisper_small_ta.yaml --seed 42

# Capture environment & git metadata for an experiment run
python3 -c '
import json, subprocess, torch, transformers
meta = {
    "git_sha": subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip(),
    "torch": torch.__version__,
    "transformers": transformers.__version__,
}
print(json.dumps(meta, indent=2))
'
```

## Examples

### Local Experiment Run Logger

```python
import json
from datetime import datetime, timezone
from pathlib import Path


def save_run_metrics(run_dir: Path, config: dict, metrics: dict) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "metrics": metrics,
    }
    out_path = run_dir / "metrics.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path
```

## Error Handling

- **Not inside a git repo (`git rev-parse` fails)**: Catch `subprocess.CalledProcessError` and record `"git_sha": "untracked"` rather than crashing the training run.
- **Disk space exhaustion from checkpoints**: Set `save_total_limit=2` in `Seq2SeqTrainingArguments` and prune intermediate optimizer states after evaluation.

## Verification

- Pipeline run produces `metrics.json` with valid JSON, exact measured metrics, and run config.
- CI workflow runs `ruff` and `pytest` cleanly with zero paid external services.
