# TamilVoice AI — Agent Skills Library

A reusable, zero-budget Agent Skills library for **TamilVoice AI** (low-resource Tamil speech transcription), structured under `.agents/skills/` with YAML frontmatter and progressive-disclosure runbooks.

## Core Principles

- **Official Standards**: Grounded in official Python, Hugging Face (`transformers`, `datasets`, `peft`, `evaluate`), PyTorch, FastAPI, Docker, and `pytest` documentation.
- **Zero-Budget Constraints**: Designed for local CPU/single-GPU or free-tier environments using open-source tooling (`whisper-tiny`/`small`, LoRA/PEFT, `jiwer`, `ruff`, `uvicorn`, local Docker).
- **Factual Integrity**: Never invent dataset/model licenses or fabricate WER/CER/latency metrics—always inspect upstream cards and report exact measured outputs.
- **Private Recording Protection**: Keep raw/private Tamil voice recordings out of git, container images, public Hugging Face Hub repos, and application logs.

## Skills Index

| Skill | Purpose | Link |
| :--- | :--- | :--- |
| `python-engineering` | Python 3.10+ typing, `pathlib`, `dataclasses`, `venv`, and `ruff` linting/formatting | [SKILL.md](./python-engineering/SKILL.md) |
| `speech-dataset-preparation` | 16 kHz mono resampling, Tamil NFC normalization, and private manifest handling | [SKILL.md](./speech-dataset-preparation/SKILL.md) |
| `whisper-asr` | Zero-budget Tamil Whisper inference (`language="ta"`, `task="transcribe"`) and chunking | [SKILL.md](./whisper-asr/SKILL.md) |
| `asr-finetuning` | PEFT LoRA + `Seq2SeqTrainer` fine-tuning with gradient checkpointing and FP16 | [SKILL.md](./asr-finetuning/SKILL.md) |
| `wer-evaluation` | Reproducible Tamil WER and CER scoring with `jiwer` and `evaluate` | [SKILL.md](./wer-evaluation/SKILL.md) |
| `mlops-pipeline` | Deterministic seeds, local JSON experiment tracking, and free GitHub Actions CI | [SKILL.md](./mlops-pipeline/SKILL.md) |
| `fastapi-development` | Lifespan model loading, upload validation, temp-file cleanup, and Pydantic schemas | [SKILL.md](./fastapi-development/SKILL.md) |
| `docker-deployment` | Slim non-root Dockerfiles with `ffmpeg`/`libsndfile1`, `.dockerignore`, and healthchecks | [SKILL.md](./docker-deployment/SKILL.md) |
| `pytest-testing` | Fast offline `pytest` suites using `tmp_path`, mocks, and synthetic 16 kHz tensors | [SKILL.md](./pytest-testing/SKILL.md) |
| `documentation` | Accurate READMEs, docstrings, and model/dataset cards without guessed licenses/metrics | [SKILL.md](./documentation/SKILL.md) |
| `security-review` | Privacy and security audits for raw audio, tokens, upload limits, and containers | [SKILL.md](./security-review/SKILL.md) |

## Structure

Each skill follows the Antigravity workspace skill layout:

```text
.agents/skills/<skill-name>/
└── SKILL.md   # YAML frontmatter (name, description) + Activation, Workflow, Commands, Examples, Error Handling, Verification
```

## Validation

Validate all YAML frontmatter blocks and required sections locally:

```bash
python3 -c '
import yaml
from pathlib import Path

skills_dir = Path(".agents/skills")
required_sections = ["Activation Conditions", "Workflow", "Commands", "Examples", "Error Handling", "Verification"]

for skill_md in sorted(skills_dir.glob("*/SKILL.md")):
    text = skill_md.read_text(encoding="utf-8")
    _, fm_raw, body = text.split("---", 2)
    fm = yaml.safe_load(fm_raw)
    assert fm["name"] == skill_md.parent.name, f"Name mismatch in {skill_md}"
    assert isinstance(fm["description"], str) and len(fm["description"]) > 20
    for sec in required_sections:
        assert f"## {sec}" in body, f"Missing {sec} in {skill_md}"
    print("OK:", fm["name"])
'
```
