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

**The answer so far: no, not our model.** It did not reach the success level set in advance. On its worst benchmark, BIPIA, it finds
34.0% of the attacks at 1% false alarms. The baseline it had to beat finds 42.3% there. The difference is -8.3 points (95% interval
-15.8 to +2.8).

Detection in % at 1% false alarms. Our model is averaged over three seeds and saw none of these benchmarks in training:

| Detector | AgentDojo | tau-bench | BIPIA | Worst of three |
|---|---|---|---|---|
| Our Model A | 74.7 | 87.2 | 34.0 | 34.0 |
| Horizon-Labs, `af3c52e6a9d8` (the baseline to beat) | 95.0 | 100.0 | 42.3 | 42.3 |
| Horizon-Labs, `ada120c45cc8` (newer version) | 92.4 | 100.0 | 72.2 | 72.2 |

All detectors, every seed, the results at a pre-set threshold and the attacks that are missed most are in [results/final.md](results/final.md).
The rules were fixed in [ANALYSIS_PLAN.md](ANALYSIS_PLAN.md) before any result was opened, and the test sets were scored once.

**Status:** Milestones 0 to 4 are finished.

| Milestone | State | Report |
|---|---|---|
| 0. Setup | Finished | `configs/` |
| 1. Test sets and baselines: the test sets are rebuilt and frozen, and 15 published detectors are scored on them | Finished | [results/baselines.md](results/baselines.md) |
| 2. Training data: built, balanced and checked for leaks | Finished on 25 December 2026 | [DATA.md](DATA.md), [results/full_check.json](results/full_check.json) |
| 3. Train the detector: two models with three seeds each and four ablations | Finished on 25 December 2026 | [results/milestone3_validation.md](results/milestone3_validation.md), [ANALYSIS_PLAN.md](ANALYSIS_PLAN.md) |
| 4. Score our models and the baselines once on the test sets | Finished on 25 December 2026 | [results/final.md](results/final.md), [results/milestone4_test_run.json](results/milestone4_test_run.json) |

Every number here comes from a script in this repo that reads a saved file in `results/`.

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
`scripts/baselines.py`. The final result is written by `scripts/report_final.py`, by the rules in [ANALYSIS_PLAN.md](ANALYSIS_PLAN.md). [DATA.md](DATA.md) explains how the sets were built and one labelling issue we corrected.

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
