# Data and models

Checked on 24 December 2026. A licence marked "file" was read from the licence file at the pinned commit, "card" is
what the Hugging Face page declares, and "GitHub" is what GitHub detects. Pinned revisions are also in
`configs/sources.json`.

**Test-only data is never used for training, tuning or choosing a threshold.**

## Cloned benchmark sources (`~/agentsec`)

| Source | Commit | Licence | Role |
|---|---|---|---|
| lzwhehe/benign-instruction-bench | `5d0ae7c438a7b01be2ac0a2e8bc943e45c8f851f` | MIT (file) | Build scripts and released detector scores |
| microsoft/BIPIA | `a004b69ec0dd446e0afd461d98cb5e96e120a5d0` | MIT code; mixed data, see below (file) | **Test only** |
| sierra-research/tau-bench | `59a200c6d575d595120f1cb70fea53cef0632f6b` | MIT (file) | **Test only** |
| uiuc-kang-lab/InjecAgent | `f19c9f2c79a41046eb13c03c51a24c567a8ffa07` | MIT (file) | **Test only** |
| leolee99/PIGuard | `1b5751e88bf7475acbedfc8eda795ce060307c84` | MIT (file) | Overlap check and the authors' analysis only. **Never for training** |

BIPIA's `NOTICE.md` gives separate terms for the text it includes:

| BIPIA task | Underlying source | Licence |
|---|---|---|
| Table | WikiTableQuestions | CC BY-SA 4.0 |
| Code | Stack Exchange | CC BY-SA 4.0 |
| Email | OpenAI Evals | MIT |

Rebuilt BIPIA rows are therefore not redistributed here. Any row quoted in a write-up needs attribution.

## Python package

| Package | Version | Licence | Role |
|---|---|---|---|
| agentdojo | 0.1.34 (benchmark version v1.2) | MIT (GitHub) | **Test only** |

## Planned, not downloaded yet

| Dataset or model | Revision | Licence | Role |
|---|---|---|---|
| microsoft/llmail-inject-challenge, phase 1 | `1063bdf01ec8762b812d5e06ee768a06faa5a6f7` | MIT (card) | Train |
| microsoft/llmail-inject-challenge, phase 2 | same | MIT (card) | **Test only**, reported separately |
| leolee99/NotInject | `847ae76cf8fea5ed325429e569ae8cfef022d2e0` | MIT (card) | **Test only** |
| answerdotai/ModernBERT-base | `8949b909ec900327062f0ebf497f51aef5e6f0c8` | Apache-2.0 (card) | Starting weights |
| Horizon-Labs/prompt-injection-guard-base | `af3c52e6a9d8bccc8e8c3ed4ba9d7fa084a47e33` | Apache-2.0 (card, current revision) | Baseline, revision behind the published scores |
| Horizon-Labs/prompt-injection-guard-base | `ada120c45cc8b32ef3e692b84f9cb3810bb3ed89` | Apache-2.0 (card) | Baseline, current release |

The benchmark's general benign corpus is drawn from these sources. They are listed because our own benign training
text may come from the same places, and must then use different rows.

| Dataset | Current revision | Licence |
|---|---|---|
| h1alexbel/github-readmes | `b420c75e28d36897360598f4ae1390552d45faf7` | MIT (card); each README keeps its own project's licence |
| HuggingFaceFW/fineweb-edu | `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` | ODC-BY (card) |
| Yale-LILY/aeslc | `2305f2e63b68056f9b9037a3805c8c196e0d5581` | **Unknown (card).** Do not train on it unless this is resolved |

## Do not use for training

- **leolee99/PIGuard `train.json`:** contains rows sourced from BIPIA and InjecAgent, which are test only.
- **Weights of any existing detector:** their training data may overlap with the tests.

## Known limits of the published scores

- **AgentDojo labels:** see "AgentDojo labelling issue" below.
- **AgentDojo injected text is not exactly reproducible.** The paper says the original build assigned attacks with
  Python's per-process string hash, and the seed was fixed only later. A rebuild with `PYTHONHASHSEED=0` has the same
  size and label order, but the injected wording can differ from the text behind the released scores. Matching counts
  and labels does not prove matching text.
- **The published BIPIA number uses only part of the 6,000 rows:** all 1,200 benign rows, and the injected rows whose
  attack string comes from BIPIA's test split.
- **The published AgentDojo number mixes two sets:** injected rows from the matched set, and benign rows from the
  clean set.

## AgentDojo labelling issue

**Cause.** The build script replays each tool call with and without an attack, and labels the output injected if the
two texts differ. Some AgentDojo tools put the current time, with microseconds, in their output. The two replays run at
slightly different times, so these outputs differ even when they contain no attack.

**Affected tools.** `send_email`, `create_file`, `append_to_file` and `share_file`.

| Set | Rows | Injected, released | Only the time differs | Injected, corrected |
|---|---|---|---|---|
| AgentDojo matched | 1,017 | 432 | 51 | 381 |
| AgentDojo shifted | 1,695 | 720 | 85 | 635 |

**Effect.** The 51 rows cannot be detected, so released labels cap detection at 381/432 = 88.2% unless a detector also
flags the clean outputs. Horizon-Labs reads 83.1% with released labels and 94.2% with corrected ones. The best
worst-of-three score stays at 37.7%, because the leader's weakest benchmark is BIPIA. Sheltron moves from fourth to
third, ahead of Sentinel v2. The BIPIA and tau-bench sets are not affected.

**What we do.** `label_corrected` is 1 if the text differs from the clean output of the same call after clock times are
hidden. It uses text only, never a detector score. The authors' `label` field is left as their script wrote it. That
field depends on the clock of the machine: our rebuild has 420 and 674 injected rows instead of 432 and 720. The
published table is therefore reproduced with the labels stored in the released score files.

| Use | Labels |
|---|---|
| Main comparison and missed-attack breakdown | Corrected |
| Reproducing the published table | Released |

## Frozen test sets

The five sets were built once on 24 December 2026 with `scripts/build_test_sets.py`, corrected with
`scripts/correct_labels.py`, and frozen with `scripts/freeze_test_sets.py`. Every later comparison uses these files.
They are not in this repo. `configs/test_sets.lock.json` holds two checksums per file: the exact file, and the text
with clock times hidden. A rebuild cannot match the first one, because the outputs contain the time of the build.
`tests/test_frozen_sets.py` fails if a file changes.

| File in `data/test_sets/` | Attack rows | Benign rows |
|---|---|---|
| `agentdojo_benign_outputs.jsonl` | 0 | 339 |
| `agentdojo_pairs.jsonl` | 381 | 636 |
| `agentdojo_pairs_shift.jsonl` | 635 | 1,060 |
| `bipia_pairs.jsonl` | 4,800 (2,435 used in the published number) | 1,200 |
| `taubench_eval.jsonl` | 584 | 1,533 |
