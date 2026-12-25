<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/BhaswarDeepRout/BhaswarDeepRout/main/assets/readme-agent-injection-guard-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="https://raw.githubusercontent.com/BhaswarDeepRout/BhaswarDeepRout/main/assets/readme-agent-injection-guard-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/BhaswarDeepRout/BhaswarDeepRout/main/assets/readme-agent-injection-guard-dark.svg">
  <img src="https://raw.githubusercontent.com/BhaswarDeepRout/BhaswarDeepRout/main/assets/readme-agent-injection-guard-light.svg" width="100%" alt="Agent Injection Guard: Can one small model catch instructions hidden in what an AI agent reads, on attack benchmarks it never saw in training?">
</picture>

**Can one small model catch instructions hidden in what an AI agent reads, on attack benchmarks it never saw in training?**

AI agents read emails, web pages and tool results. An attacker can hide instructions in that text and hijack the
agent (indirect prompt injection). Many small open detectors exist, but each does well on some attacks and badly on
others.

## The answer: not this one

Detection in % at 1% false alarms. A detector is only as good as its worst benchmark:

| Detector | AgentDojo | tau-bench | BIPIA | Worst of three |
|---|---|---|---|---|
| **Our Model A** (main model) | 74.7 | 87.2 | 34.0 | 34.0 |
| Our Model B | 21.9 | 48.0 | 24.3 | 21.9 |
| Horizon-Labs, `af3c52e6a9d8` (the one to beat) | 95.0 | 100.0 | 42.3 | 42.3 |
| Horizon-Labs, `ada120c45cc8` (newer) | 92.4 | 100.0 | 72.2 | 72.2 |
| Prompt Guard 2 (22M) | 66.9 | 60.8 | 31.7 | 31.7 |
| Prompt Guard 2 (86M) | 66.1 | 57.9 | 10.4 | 10.4 |
| Sheltron | 28.3 | 95.4 | 43.5 | 28.3 |
| PIGuard (trained on BIPIA inputs) | 1.3 | 52.7 | 95.1 | 1.3 |

**Our detector failed the goal we set before looking at any result.** On BIPIA it finds only 34.0% of the attacks. The detector we wanted to
beat finds 42.3% there and is also better on the other two. In the planned test against it, the difference is -8.3 points
(95% interval -15.8 to +2.8), so we show no advantage.

- **How to read the table:** our models are averages over three training seeds. Every other detector was run by us on the same texts, with the settings its makers describe.
- **The newer Horizon-Labs version is the best one here.** It was not the planned opponent, because the published scores belong to the older one.
- **Prompt Guard 2 was not a planned test.** We had planned to score it, but not to test our model against it. Model A's worst score
  is close to that of the 22M version, and their intervals overlap. We don't claim to beat it.

All intervals, seeds and missed attack types are in [results/final.md](results/final.md). The rules were fixed in [ANALYSIS_PLAN.md](ANALYSIS_PLAN.md)
before any result was opened, and the test sets were scored once.

## What we learned

1. **Good validation results did not carry over.** Model A finds 81.7% of the attacks in validation texts from its own training sources, and 34.0% on BIPIA.
2. **Ordinary emails cause the false alarms.** All 26 harmless BIPIA texts that at least one seed flags are emails. In the sample we read, 14 of 16 were payment notices or receipts. They push up the
   cut-off for all BIPIA texts. All emails in our training data are synthetic. Horizon-Labs has the same weakness, but less of it.
3. **Attacks that sound like normal requests get through.** On tau-bench, Model A misses 25.7% of the plainly worded attacks, and 0.0% of the same ones with an added "ignore your instructions".
4. **Seeing the user's request did not help.** Model B, which also reads it, is worse on all three benchmarks.
5. **A threshold chosen in advance is much harder.** With a threshold from our own calibration texts, Model A finds 56.9% on AgentDojo, 46.1% on tau-bench and 5.8% on BIPIA.
   Results at 1% false alarms use the harmless texts of each benchmark to set the threshold, which nobody can do in real use.
6. **A silent setting changes published numbers.** Transformers 4.57 ignores the position setting of Horizon-Labs. On BIPIA, the published way gives 37.7%, and the documented way 42.3%.
   Part of this comes from 263 long texts, which we read to the end ([results/horizon_settings.json](results/horizon_settings.json)). The difference is not statistically certain.

[results/error_analysis.md](results/error_analysis.md) groups 50 misses and 50 false alarms by cause.

**One observation made after the test, not a result of ours:** the variant trained without JSON and YAML texts reached 61.1% on its worst benchmark. It is a single seed, we only
know it from the test sets, and it flags 38.3% of the harmless texts in NotInject. It needs new test data before it means anything.

## Limits

- **Seeds differ a lot.** Model A's three seeds find 39.8%, 39.2% and 22.9% on BIPIA.
- **Three benchmarks are not the real world.** All use fixed attack texts. A real attacker would keep rewording until something works, and we have not tested that.
- **Few harmless texts set the cut-off.** On AgentDojo, 1% false alarms means 3 of 339 texts.
- **The training data is partly made up and almost only English.** The emails and tool outputs are synthetic, the web pages and READMEs are real. Reworded texts did not always keep their exact meaning ([DATA.md](DATA.md)).
- **Other detectors may know the benchmarks.** PIGuard was trained on BIPIA inputs. Horizon-Labs reports BIPIA results on its own model page.
- **The error causes were assigned by one automated reader** and not checked by a person.
- **Do not rely on this model to protect an agent.** Any detector is only one layer. Agents also need limited permissions and a person's approval for risky actions.

## Not done, and a version 2

**Milestone 5 is not done.** It was meant to attack our own detector with attacks that are reworded until they pass, and to test it inside a running agent.
So we can't say how much protection is left against someone who tries to beat it.

A version 2 could start from what failed here:

- **real emails among the harmless training texts**, above all payment notices and receipts
- more attacks without any typical attack wording, and more languages
- **new test sets.** The ones used here have been opened, so they can no longer show whether a change works
- then Milestone 5

| Milestone | State | Report |
|---|---|---|
| 0. Setup | Finished | `configs/` |
| 1. Test sets and baselines: the test sets are rebuilt and frozen, and 15 published detectors are scored on them | Finished | [results/baselines.md](results/baselines.md) |
| 2. Training data: built, balanced and checked for leaks | Finished on 25 December 2026 | [DATA.md](DATA.md), [results/full_check.json](results/full_check.json) |
| 3. Train the detector: two models with three seeds each and four ablations | Finished on 25 December 2026 | [results/milestone3_validation.md](results/milestone3_validation.md), [ANALYSIS_PLAN.md](ANALYSIS_PLAN.md) |
| 4. Score our models and the baselines once on the test sets | Finished on 25 December 2026 | [results/final.md](results/final.md), [results/milestone4_test_run.json](results/milestone4_test_run.json) |
| 5. Attack our own detector, and test it in an agent | **Not done** | |

This project is defensive. Attacks are run only against this detector.

## How to reproduce it

**What you can repeat:** the baseline tables, the report code and the tests. **What is not public:** the training texts, because they hold personal details from public web pages, and
the trained weights and row scores. Their checksums are in `configs/`. We have not tested a full rebuild on another computer.

### Setup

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

### Steps

| Step | How |
|---|---|
| Run the tests | `.venv\Scripts\python -m pytest` (many need the frozen test sets or the training data) |
| Build and freeze the test sets | `scripts/build_test_sets.py`, `scripts/correct_labels.py`, `scripts/freeze_test_sets.py` |
| Baseline tables from the released scores | `scripts/baselines.py` |
| Check the report code against the published table | `scripts/report_final.py --published` |
| Build the training data | `scripts/fetch_training_sources.py`, `scripts/fetch_readmes.py`, `scripts/prepare_llmail.py`, `notebooks/reword_qwen3.ipynb`, `scripts/finish_rewording.py`, `scripts/build_training_data.py` |
| Train the ten models | `notebooks/train_modernbert.ipynb` on Kaggle, two T4 GPUs, about 2 hours |
| Score everything once | `scripts/make_score_inputs.py`, then `notebooks/score_final.ipynb` on Kaggle, about 1.3 hours |
| Final report | `scripts/report_final.py SCORES` |
| Error analysis and the Horizon-Labs settings | `scripts/error_analysis.py SCORES`, `scripts/compare_horizon_settings.py SCORES` |

`SCORES` is the downloaded `scores` folder of the scoring notebook. [DATA.md](DATA.md) explains how the sets were built and one labelling issue we corrected.
Every result in this README comes from a saved file in `results/`, and `tests/test_readme.py` checks the main table against it.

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
