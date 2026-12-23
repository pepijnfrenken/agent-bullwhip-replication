# Contributing

This repository is the replication and extension of arXiv:2605.17036: LLM agents playing a
four-echelon MIT Beer Game, with pre-registered specs, audits, tracked results, and a manuscript.
Read `README.md` and `docs/README.md` before proposing a change.

## What fits

- Fixes that make an existing result, gate, or audit recomputable from the tracked artifacts.
- Corrections to scripts or documentation supported by a tracked artifact.
- Tests that pin behavior or claims the repository already makes.

## What will not be merged

- New results, sweeps, or headline claims without a pre-registered spec and on-disk artifact.
- Changes to numbers, gates, or verdicts that cannot be recomputed from `results/`.
- Model weights, LoRA adapters, credentials, or generated bulk artifacts.
- Rewrites of audit records or archived documents to hide old mistakes.
- Style-only churn or framework rewrites unrelated to a reported defect.

## Reporting a bug

Open an issue with evidence, not a summary: the exact command and commit (`git rev-parse HEAD`),
expected and actual output, the failing test or traceback, and the relevant file or `results/`
artifact path. If the bug concerns a wave or gate, name the spec and gate.

## Tests

Run the project's test command before opening a pull request:

```bash
uv run python -m pytest -q
```

Use `python -m pytest`; bare `uv run pytest` fails at collection. Tests covering the change must
pass before review. Name any known pre-existing failures from `README.md` that you hit.

## Pull requests

Keep each pull request to one focused change. Explain what you changed, why, and which check you
ran with its result.

## Licence

Contributions are accepted only under the repository licence, [LICENSE](LICENSE): MIT + NO CLAUDE
License (MITNC-1.0), SPDX identifier `LicenseRef-MITNC-1.0` (MIT terms for everyone except
Anthropic, PBC, source-available and not OSI-approved; https://github.com/the-shop/mitnc).
Inbound contributions are licensed outbound under the same terms (inbound = outbound). The
manuscript, supplement, and figures remain CC BY 4.0.
