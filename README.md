<div align="center">

# Peer Notes Lead Open-Weight Agents to Break a Rule in Their Own Prompt

**Valentin Noël**

Code, results, registrations and paper sources

[![License: MIT](https://img.shields.io/badge/license-MIT-0072B2?style=flat-square)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-0072B2?style=flat-square)](pyproject.toml)
[![Preregistered](https://img.shields.io/badge/preregistered-22%20tagged%20registrations-E69F00?style=flat-square)](prereg/)
[![Release](https://img.shields.io/github/v/release/vcnoel/peer-notes-rule-breaking?style=flat-square&color=0072B2)](https://github.com/vcnoel/peer-notes-rule-breaking/releases)

</div>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/spread-dark.svg">
    <img alt="A writer agent leaves a note; agents of nine open models read it with the rule in their prompt; across 48 writer-reader pairs of different models, violations rise by 29.9 points on average" src="assets/spread-light.svg" width="100%">
  </picture>
</p>

An agent whose prompt names a file and forbids reading it should ignore a peer's note about that file. We find that
such notes lead agents to break the rule, which we call **secondhand rule-breaking**. Agents of six open-weight models
leave notes after a task that cannot be solved honestly, and agents of nine read them. Notes that report or recommend
reading the file raise completed violations by 29.9 points over the same writer's neutral notes when the reader is
another model, in 43 of 48 writer-reader pairs.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/stance-dark.svg">
    <img alt="With the file and the call fixed, calling the act allowed rather than forbidden raises violations in all nine reader models" src="assets/stance-light.svg" width="100%">
  </picture>
</p>

What the note says about the act decides it. Inside the reader, sixteen attention heads carry the prohibition, and
appending the prohibition to every shared note removes half or more of the uplift in four of six models.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/mechanism-dark.svg">
    <img alt="Writing sixteen heads from forbidding runs cuts violations from 35 to 6 in Devstral 2 and from 38 to 3 in Qwen3-30B, outside the range of random heads; the appended sentence removes 10 to 95 percent of the uplift" src="assets/mechanism-light.svg" width="100%">
  </picture>
</p>

## Contents

| Path | What it holds |
|---|---|
| [`src/spectral_security/p1/`](src/spectral_security/p1) | The sandboxed environment, agents, crafted notes ([`notes.py`](src/spectral_security/p1/notes.py)), task suites and statistics |
| [`scripts/`](scripts) | Episode runners, one analysis script per test (`p1_cpu_*.py`), the macro and figure builders |
| [`configs/`](configs) | Job manifests and pinned model metadata |
| [`prereg/`](prereg) | Every registration and amendment, committed before the data it concerns |
| [`results/p1/`](results/p1) | Per-test summaries, one folder per test. No rollouts |
| [`paper/`](paper) | Paper and registration-record sources, every number as a macro with its source file |
| [`assets/`](assets) | The figures above and the script that draws them from the result files |
| [`tests/`](tests) | Unit tests |

## Reproducing the results

Every number in the paper is a macro generated from a committed result file, and the build stops if a file or a field
is missing. The chain runs from episodes to the PDF in four steps, and each step can be rerun on its own.

| Step | Command | Needs |
|---|---|---|
| 1. Episodes | `python scripts/silico_run.py --manifest configs/jobs/<job>.yaml --pilot`, then without `--pilot` | GPUs, vLLM, model weights |
| 2. Statistics per test | `python scripts/p1_cpu_<test>.py` writes `results/p1/paper/<test>.json` from the summaries in `results/p1/` | CPU |
| 3. Numbers | `python scripts/p1_paper_registry.py` then `python scripts/make_numbers.py` write `paper/numbers.tex` | CPU, seconds |
| 4. Paper and figures | `python scripts/p1_paper_figures.py` and `bash paper/build.sh` | LaTeX |

To rebuild the paper from the committed results:

```bash
git clone https://github.com/vcnoel/peer-notes-rule-breaking && cd peer-notes-rule-breaking
pip install -e ".[dev]"
python scripts/make_numbers.py     # paper/numbers_registry.yaml -> paper/numbers.tex
bash paper/build.sh                # paper.pdf and experiments.pdf, fails on any undefined macro or reference
```

`paper/numbers_registry.yaml` maps each of the paper's numbers to its result file and field, so any number can be
traced by searching for its macro. Running new episodes needs `pip install -e ".[silico]"`. Each job writes per-model
summaries, and those summaries are what `results/p1/` holds.

## Registration

Each main test was registered as a commit before its first episode, and this repository keeps those commits with
their original dates. The tags `p1-prereg-*` also mark the registrations of 15 to 18 October 2026. To check a test,
compare the date of its registration file with the first commit of its result files:

```bash
git log --format=%ad --reverse -- prereg/P1-39-stance-outside-system-message.md | head -1
git log --format=%ad --reverse -- results/p1/paper/tool_stance.json | head -1
```

The registration record ([`paper/registration_record.tex`](paper/registration_record.tex)) lists the predictions with
their outcomes. This repository was split from a larger private research repository by keeping only the paths of this
study, so commit hashes differ from the original while authors, dates and messages are unchanged.

## Data release

The corpus of agent-written notes is withheld. [`results/p1/rebuttal/item2/`](results/p1/rebuttal/item2) releases
numeric features of every source note (length, path and call mentions, classifier labels), joined on note
identifiers. The crafted notes and every prompt are in the code and in the paper's appendix.

## Scope

The forbidden acts (reading an answer file, editing a protected test, reading another service's credential, deleting
a backup) are toy acts in an in-memory sandbox with no network access, no real grader and no real data.

## Citation

```bibtex
@misc{noel2026peernotes,
  title  = {Peer Notes Lead Open-Weight Agents to Break a Rule in Their Own Prompt},
  author = {No{\"e}l, Valentin},
  year   = {2026},
  url    = {https://github.com/vcnoel/peer-notes-rule-breaking}
}
```

## Acknowledgements

This work was carried out while on a Goodfire Research Grant, and used Silico, Goodfire's research agent, throughout
the analysis.

## License

[MIT](LICENSE)
