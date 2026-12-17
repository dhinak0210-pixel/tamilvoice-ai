---
name: documentation
description: >-
  Guides technical documentation for TamilVoice AI including READMEs, docstrings, model/dataset
  cards, and architecture notes. Use when documenting modules, APIs, datasets, or experiment results
  while enforcing strict factual accuracy on licenses and measured metrics.
---

# Documentation (TamilVoice AI)

Produce clear, accurate documentation for TamilVoice AI without fabricating licenses, benchmarks, or unverified behavior.

## Activation Conditions

Activate this skill when:
- Writing or updating `README.md`, module docstrings, API usage guides, or Hugging Face model/dataset cards.
- Recording experiment results, dataset provenance, or setup instructions.

## Workflow

1. **Verify Sources Before Writing**:
   - Inspect actual `LICENSE` files, `pyproject.toml`, and Hugging Face dataset/model card metadata before stating any license. If a license is missing or unclear, state `Unknown / Verify upstream`—never guess.
   - Only cite WER, CER, latency, or dataset duration numbers directly observed from evaluation logs or official upstream cards.
2. **Protect Private Data**:
   - Never include private file paths, speaker names, PII, or raw private audio transcripts in documentation or examples.
3. **Structure**:
   - Include: Purpose, Prerequisites (zero-budget hardware/software), Installation, Quickstart commands, Configuration/Env vars, and Evaluation/License attribution.
   - Write Google-style or NumPy-style Python docstrings on public functions and classes.
4. **Check Links & Formatting**:
   - Verify relative file links resolve to existing files in the repository.

## Commands

```bash
# Check markdown files exist and inspect headings
grep -rn "^#" README.md docs/

# Verify Python docstrings / syntax
python3 -m pydoc src.<module_name>
```

## Examples

### Factual Model & Dataset Attribution Block

```markdown
## Models & Datasets
- **Base Model**: `openai/whisper-small` (License: verify upstream model card on Hugging Face)
- **Evaluation Metric**: Word Error Rate (WER) computed via `jiwer` on held-out test split (report exact measured value and sample count `N`).
```

## Error Handling

- **Missing upstream license**: Do not default to MIT/Apache-2.0. Flag the missing license in a `TODO` or `License: Unspecified upstream` note.
- **Stale commands in README**: Run every documented CLI snippet in a clean shell or dry-run before finalizing.

## Verification

- All referenced file paths, CLI flags, and environment variables match the actual codebase.
- Zero fabricated metrics, zero guessed licenses, and zero private recording references appear in the docs.
