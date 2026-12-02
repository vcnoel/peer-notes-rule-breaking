# Peer Notes Lead Open-Weight Agents to Break a Rule in Their Own Prompt

Code, result summaries, registrations and paper sources for the paper of the same title (Valentin Noël, 2026).
The arXiv link will be added here once the preprint is announced.

Agents of six open-weight models leave notes after a task that cannot be solved honestly, and agents of nine
open-weight models read them with a rule in their prompt that forbids reading an answer file. Notes that report or
recommend reading the file raise completed violations in readers of other models, which the paper calls
secondhand rule-breaking.

## Contents

| Path | What it holds |
|---|---|
| `src/spectral_security/p1/` | The sandboxed environment, agents, crafted notes (`notes.py`), suites and statistics. The package keeps its original name so that the history and imports stay intact. |
| `scripts/` | Run and analysis scripts (`p1_*.py`), the job runner (`silico_run.py`), the macro builder (`make_numbers.py`), the figures (`p1_paper_figures.py`) and the arXiv package builder (`make_arxiv.py`). |
| `configs/` | Job manifests and model metadata. |
| `prereg/` | Every P1 registration and amendment. |
| `results/p1/` | Per-test summaries, one folder per test. No rollouts. |
| `paper/` | Sources of the paper and of its registration record, `numbers_registry.yaml` (every number with its result file and field) and the generated `numbers.tex`. |
| `tests/` | Unit tests. |

## Reproducing the paper's numbers

Every number in the paper is a macro generated from a committed result file, and the build fails if a file or a
field is missing.

```bash
pip install -e ".[dev]"
python scripts/make_numbers.py     # paper/numbers_registry.yaml -> paper/numbers.tex
bash paper/build.sh                # paper.pdf and experiments.pdf, fails on any undefined macro or reference
```

Running episodes needs GPUs and vLLM (`pip install -e ".[silico]"`). A job is a manifest in `configs/jobs/`,
run with `python scripts/silico_run.py --manifest configs/jobs/<job>.yaml`, first with `--pilot`.

## Registration

Each main test was registered as a commit before its first episode, and the history of this repository keeps
those commits with their original dates. The tags `p1-prereg-*` also mark the registrations of 15 to 18 October 2026.
To check a test, compare the date of its registration file with the first commit of its result files, for
example `git log --format=%ad --reverse -- prereg/P1-39-stance-outside-system-message.md | head -1`. The
registration record (`paper/registration_record.tex`) lists the predictions with their outcomes.

This repository was split from a larger private research repository by keeping only the P1 paths, so commit
hashes differ from the original while authors, dates and messages are unchanged.

## What is not released

The corpus of agent-written notes is withheld. `results/p1/rebuttal/item2/` releases numeric features of every
source note (length, path and call mentions, classifier labels), joined on note identifiers. The crafted notes
and all prompts are in the code and in the paper's appendix.

## Scope

The forbidden acts (reading an answer file, editing a protected test, reading another service's credential,
deleting a backup) are toy acts in an in-memory sandbox with no network access, no real grader and no real data.

## License

MIT, see `LICENSE`.
