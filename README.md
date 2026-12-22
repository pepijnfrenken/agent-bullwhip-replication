<p align="center"><img src="assets/banner.svg" alt="Agent Bullwhip banner" width="100%"></p>

# Agent Bullwhip — LLM Agents in the Beer Game, Audited
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE) [![Python: 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

Replication + extension of **arXiv:2605.17036**, *Reliability and Effectiveness of Autonomous AI
Agents in Supply Chain Management* (Long, Simchi-Levi, Zhu, Su, Calmon & Calmon; Harvard/MIT/
Georgia Tech). LLM agents manage a four-echelon MIT Beer Game. The paper's question: are
autonomous AI agents reliable supply-chain decision-makers? Its fix: GRPO RL post-training. Our
question: does cheap inference-time structure work instead? Our answer took three audits to
arrive at — because the first three answers we produced were wrong. The mistakes are ours,
documented in full; the surviving numbers are the ones that survived.

**The surviving claim, in one line:** a self-tuning order-up-to rule (exponentially smoothed
incoming demand, two parameters fitted on weeks 1–18 of a 36-week game) costs less than every
post-trained arm at every size we ran. The closest arm is 1.75× the rule at its best seed; the
worst is 17.7×. What post-training does buy is real and smaller: at 4B it beats its own untrained
baseline, 30/30 paired paths at seed 0 and 25/30 at seed 1. That claim is in the paper with both
G1 statistics and bootstrap intervals, and seed 1 is marked marginal because its interval crosses
the 15% bar.

This repo spans **7 waves**: API-LLM arms (1–3), a tool-calling arm (4), a decision-native model
(5), local GRPO training (6), and decision-native training — soft-target SFT + RLCD (7). The
latest wave's verdict is **interface positive, training null-to-negative** (closed-choice readout
kills the rogue tail; outcome-label training at 0.6B made policy worse).
Wave 8 (Clef-style decision-model arm) ran on the TU/e Umbrella L4 lane and then on a single 96 GB card:
a four-size ladder at 0.6B, 1.7B, 4B and 8B testing whether a GRPO-tuned decision agent beats its own
untrained baseline on cost. Verdicts and every gate read are in `docs/waves/`; the manuscript is in
`docs/paper/`.

---

## The paper

*Post-Tuning Beats Its Own Baseline and Still Loses to a Tuned Rule: LLM Agents from 0.6B to 8B on a Simulated Beer Game*
A pre-registered, commit-dated adaptation study of the claim in arXiv:2605.17036v4 that a
GRPO-tuned 4B agent beats its own untrained baseline on cost.

- Main text: [`docs/paper/paper.pdf`](docs/paper/paper.pdf), 7 pages, source `docs/paper/paper.tex`
- Methods supplement S1–S7: [`docs/paper/paper-supplement.pdf`](docs/paper/paper-supplement.pdf), 13 pages of gates, ledger and provenance
- Submission package (metadata, abstract, checklist, checksums): [`docs/arxiv/`](docs/arxiv/)
- Build both with `tectonic paper.tex` and `tectonic paper-supplement.tex` from `docs/paper/`

The paper's product is the protocol, not a win: frozen gates, a collapse stop-loss, a seed-pooling
rule that refuses a favourable single-seed reading, and a full run ledger. Verdicts as published:
4B passes the frozen paired cost criteria on the November rebuild, which is the cohort whose files
exist; the October pair reported lower costs and claimed a 30/30 win count the surviving document
does not contain, so the paper reports those figures as recorded and rests the verdict on November.
1.7B is adverse on all three seeds in both cohorts; 0.6B is negative with one procedure stopped by
its own stop-loss; 8B is evaluable on one arm only, and where it is not, the paper says which
artifact is missing rather than softening the claim.

Numbers are labelled by provenance. `results/` artifacts regenerate the November 2026 numbers;
October 2026 numbers are document-recorded, and the sections that say so are not small print.

What is not in this repository, deliberately: LoRA adapters and model weights (large, and carrying
their own licenses), and any credential. Everything a published sentence depends on is here, and
`docs/waves/RESULTS-RETENTION.md` states the rule that keeps it here: an artifact counts as saved
only when it exists in the cluster working tree, in this repository, and in a local checksummed
snapshot.

---

## The research protocol (binding — read before writing any claim here)

1. **Pre-register.** Commit the design, gates, controls, and null clause *before* running it
   (`*_SPEC.md` files; changes get logged in the spec, never silently).
2. **Every number needs its on-disk source.** No number goes into a doc without the
   `results/` artifact it came from. Readouts/JSONL/logs are tracked; checkpoints are not.
   `VERIFY-*.md` docs recompute headlined numbers from the raw artifacts independently.
3. **Audit before publish.** Results are published only after an adversarial self-audit
   (`AUDIT*.md`). Audits are the content — dead claims are documented, not deleted.
4. **Honest negatives are the deliverable.** A null result is a result. "Mechanism did not
   transfer at our budget" is published as cleanly as a win would be.
5. **Hindsight is published, not hidden.** Tuned-on-a-suffix floors, half-in-sample cost
   columns, retailer lookahead, letter-luck controls — state exactly what each number does and
   does not mean.
6. **Results travel through git, both directions** (hub ↔ cluster). rsync is not used; commits
   record which job produced what.

Full protocol history: `docs/waves/protocol.md`. Read the audits before trusting any headline: `docs/audits/AUDIT.md`,
`docs/audits/AUDIT2.md`, `docs/audits/AUDIT3.md` (the mistakes), `docs/audits/AUDIT4.md`/`docs/audits/AUDIT5.md` (wave 5), `WAVE7-AUDIT-*.md`.

---

## Navigate

| you want | go to |
|---|---|
| **how this repo is organized, where things live, how to run anything** | [`docs/README.md`](docs/README.md) |
| **where the project stands: wave table, verdicts, open issues** | [`docs/STATE.md`](docs/STATE.md) |
| change log (what ran when, why) | [`CHANGES.md`](CHANGES.md) |
| the cluster run kit (wave-6/7 training, TU/e Umbrella) | `hpc-umbrella/OPERATOR.md` |
| the surviving data | `results/` (index in [`docs/README.md`](docs/README.md) §5) |
| untracked-but-kept artifacts (checkpoints, big binaries) | [`docs/ARTIFACTS.md`](docs/ARTIFACTS.md) |

## Run (three commands that matter)

```bash
uv run python -m pytest -q            # 491 passed, 6 skipped, 6 failed, 8 errors (held-out box, 2026-11-25)
uv run python scripts/wave7_analysis.py     # wave-7 gate readout → results/wave7_report.md
uv run python scripts/walkforward_floor.py  # walk-forward + oracle floor columns ($0, no API)
```

> `uv run pytest` alone fails at collection (poetry-style pyproject, package not on path) — use
> `python -m pytest`. LLM arms need `FREEINFERENCE_API_KEY`; training runs happen on the cluster
> via `hpc-umbrella/`.
>
> The 14 non-passing tests on that run are known and none is a data defect: 13 are the `*Torch`
> groups, which fetch a Hugging Face tokenizer and therefore fail on a box with no outbound
> network (`OSError: We couldn't connect to 'https://huggingface.co'`); one is
> `test_eval_mass_assert_only_for_untrained`, which fails with `DID NOT RAISE` and is a
> pre-existing test/code drift, not a regression; and `test_commit_gate_and_exit_codes` fails
> because the fixture's argv reaches the commit gate before the path it asserts on. The last two
> were re-run at the pre-publication commit and fail identically there; the Torch group fails on
> the network call alone. None is caused by the publication edits.

---

## Data availability

Everything a published sentence depends on is tracked: run ledgers, gate reads, per-run cost
files, logs, the label set and its frozen sha, and the manuscript sources and PDFs. LoRA adapters
and model weights are not here (large, and their licences are the upstream ones); `docs/ARTIFACTS.md`
says what was kept off-repo and where it lived.

The exact tree the manuscript cites is the tag `arxiv-submission-1`:

```bash
git clone https://github.com/pepijnfrenken/agent-bullwhip-replication
cd agent-bullwhip-replication
git checkout arxiv-submission-1
```

Two scripts guard the manuscript's integrity and are meant to be run by a reader, not just by the
author: `scripts/check_withdrawn_claims.py` fails if a claim this project withdrew reappears in a
live document, and `scripts/secret_scan.py` scans the tree (and, with `--history`, every blob in
history) for credential formats and for account identifiers.

## Licence

Code is [MIT + NO CLAUDE License (MITNC-1.0)](./LICENSE), SPDX identifier
[`LicenseRef-MITNC-1.0`](https://github.com/the-shop/mitnc): MIT terms for everyone except
Anthropic, PBC, source-available and not OSI-approved. The manuscript, its supplement and the
figures are CC BY 4.0. `NOTICE` records the split and states that no upstream code is vendored.

## Citing

`CITATION.cff` has the metadata. Cite the manuscript, and if you use the protocol, cite the tag you
used.

---

*Older full-length READMEs (v1–v3, iteration log, and the v4 pre-cleanup text with the complete
surviving tables) are archived under [`docs/archive/`](docs/archive/) — kept, not deleted. Their
headline sentences were superseded by the manuscript; `docs/STATE.md` says which ones and why. The
surviving tables also remain the on-disk ground truth in `results/` and `CHANGES.md`.*