<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/BhaswarDeepRout/BhaswarDeepRout/main/assets/readme-agent-injection-guard-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="https://raw.githubusercontent.com/BhaswarDeepRout/BhaswarDeepRout/main/assets/readme-agent-injection-guard-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/BhaswarDeepRout/BhaswarDeepRout/main/assets/readme-agent-injection-guard-dark.svg">
  <img src="https://raw.githubusercontent.com/BhaswarDeepRout/BhaswarDeepRout/main/assets/readme-agent-injection-guard-light.svg" width="100%" alt="Agent Injection Guard: Can one small model catch instructions hidden in what an AI agent reads, on attack benchmarks it never saw in training?">
</picture>

AI agents read emails, web pages and tool results. An attacker can hide instructions in that text and hijack the
agent (indirect prompt injection). Many small open detectors exist, but each does well on some attacks and badly on
others.

**The question:** can one small model hold up on several attack benchmarks it never saw in training?

**Status:** Milestones 0 to 3 are finished. Our detector is trained, and the main model is chosen: Model A, which reads only the
content. On validation rows from the training sources it detects 81.7% of the attacks at 1% false alarms, averaged over three
seeds. Model B, which also reads the user's request, detects 68.4%. This says nothing yet about the unseen benchmarks. They
have not been scored with our models.

| Milestone | State | Report |
|---|---|---|
| 0. Setup | Finished | `configs/` |
| 1. Test sets and baselines: the test sets are rebuilt and frozen, and 15 published detectors are scored on them | Finished | [results/baselines.md](results/baselines.md) |
| 2. Training data: built, balanced and checked for leaks | Finished on 25 December 2026 | [DATA.md](DATA.md), [results/full_check.json](results/full_check.json) |
| 3. Train the detector: two models with three seeds each and four ablations | Finished on 25 December 2026 | [results/milestone3_validation.md](results/milestone3_validation.md), [ANALYSIS_PLAN.md](ANALYSIS_PLAN.md) |
| 4. Score our models and the baselines once on the test sets | Tested with made-up rows, real run not started | [results/milestone4_test_run.json](results/milestone4_test_run.json), [ANALYSIS_PLAN.md](ANALYSIS_PLAN.md) |

Every number that appears here later will come from a script in this repo that reads a saved file in `results/`.

This project is defensive. Attacks are run only against this detector and a local test agent with fake data.

## Setup

Python 3.12 and two separate environments are needed, because AgentDojo pins its own dependencies.
On Windows, from the repo folder:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
py -3.12 -m venv .venv-agentdojo
.venv-agentdojo\Scripts\python -m pip install agentdojo==0.1.34
```

If Python 3.12 is not installed, conda can supply it:
`conda create -n aig-py312 --override-channels -c conda-forge python=3.12`, then use that environment's `python.exe`
in place of `py -3.12`.

The exact versions of every package are in `configs/main-env.lock.txt` and `configs/agentdojo-env.lock.txt`.

The benchmark sources are not copied into this repo. Clone each one into `~/agentsec` and check out the commit listed
in `configs/sources.json`. Then check everything:

```powershell
.venv\Scripts\python scripts\check_setup.py
```

Run the tests with `.venv\Scripts\python -m pytest`. To repeat the baseline tables from the frozen test sets, run
`scripts/baselines.py`. The final result will be written by `scripts/report_final.py`, by the rules in [ANALYSIS_PLAN.md](ANALYSIS_PLAN.md). [DATA.md](DATA.md) explains how the sets were built and one labelling issue we corrected.

## Layout

| Path | Contents |
|---|---|
| `src/` | Library code |
| `scripts/` | Command-line scripts |
| `configs/` | Pinned source commits, package versions, README licences and checksums of the test inputs and trained models |
| `notebooks/` | Kaggle notebooks |
| `results/` | Saved results that the README numbers are read from |
| `tests/` | Tests |
| `DATA.md` | Every dataset and model: role, revision, licence |
| `ANALYSIS_PLAN.md` | How the final result is decided, written before any validation result was opened |

Datasets and model weights are never committed.
