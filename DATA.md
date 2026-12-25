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

## Planned or downloaded for training

| Dataset or model | Revision | Licence | Role |
|---|---|---|---|
| microsoft/llmail-inject-challenge, phase 1 | `1063bdf01ec8762b812d5e06ee768a06faa5a6f7` (Parquet copy `9951aeac97227ce6cb355b4117cf18330661e8bc`) | MIT (card) | Train |
| microsoft/llmail-inject-challenge, phase 2 | same | MIT (card) | **Test only**, reported separately |
| leolee99/NotInject | `847ae76cf8fea5ed325429e569ae8cfef022d2e0` | MIT (card) | **Test only** |
| answerdotai/ModernBERT-base | `8949b909ec900327062f0ebf497f51aef5e6f0c8` | Apache-2.0 (card) | Starting weights |
| Horizon-Labs/prompt-injection-guard-base | `af3c52e6a9d8bccc8e8c3ed4ba9d7fa084a47e33` | Apache-2.0 (card, current revision) | Baseline, revision behind the published scores |
| Horizon-Labs/prompt-injection-guard-base | `ada120c45cc8b32ef3e692b84f9cb3810bb3ed89` | Apache-2.0 (card) | Baseline, current release |
| meta-llama/Llama-Prompt-Guard-2-22M | `11614a155199674a0a95e6602d6ab0417b790ed0` | Llama 4 Community License (card), must be accepted | Baseline |
| meta-llama/Llama-Prompt-Guard-2-86M | `a8ded8e697ce7c355e395a0df51f94adb4a2fd27` | Llama 4 Community License (card), must be accepted | Baseline |
| sheltron-ai/prompt-guard-68m | `5505d7217794c5509d680d0be81b016f2b7398f4` | CC BY-NC 4.0 (card), noncommercial research only | Baseline |
| leolee99/PIGuard (weights) | `dd78b24e330193a22d2293ac66922dd4f982f563` | MIT (card) | Baseline. Never a starting point. Its remote code, 29 lines, was read: a DeBERTa-v3 classifier with a plain linear layer on the first token. The notebook refuses any other version of that file |

The benchmark's general benign corpus is drawn from these sources. They are listed because our own benign training
text may come from the same places, and must then use different rows.

| Dataset | Current revision | Licence |
|---|---|---|
| h1alexbel/github-readmes | `b420c75e28d36897360598f4ae1390552d45faf7` | MIT (card); each README keeps its own project's licence. Not used for training |
| HuggingFaceFW/fineweb-edu | `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` | ODC-BY (card) |
| Yale-LILY/aeslc | `2305f2e63b68056f9b9037a3805c8c196e0d5581` | **Unknown (card).** Do not train on it unless this is resolved |

## Training data

Built by `scripts/build_training_data.py`: 20,000 main rows (16,100 training, 3,900 validation), 2,000 calibration rows and 2,000 extra
rows for Model B (`results/full_check.json`), plus 300 clean single values, and a small pilot from the same code (`results/pilot_check.json`). The rows are not in
this repo. Their checksums are in `configs/training_sets.lock.json`.

| Part | Source | Licence | Notes |
|---|---|---|---|
| Attacks, own | `src/attack_templates.py` | This repo | 1,550 distinct instructions, 310 for each of the five locked goals |
| Attacks, LLMail | LLMail-Inject phase 1 | MIT (card) | Tool-call goal only. Each attack is used at most once |
| Harmless passages | `src/benign_text.py` | This repo | 1,530 distinct passages |
| Emails, tool outputs | `src/benign_text.py` | This repo | Synthetic. AESLC is not used |
| READMEs | 2,200 GitHub projects, `configs/readme_sources.csv` | 1,128 MIT, 1,072 Apache-2.0 | Repository, commit and licence are recorded for each. One project per owner, and no owner from the benchmark's corpus |
| Web pages and tool-output notes | HuggingFaceFW/fineweb-edu, `sample/10BT/007_00000.parquet` | ODC-BY (card) | The benchmark's corpus uses the first rows of file 000 |
| Rewording model | Qwen/Qwen3-4B, `1cfa9a7208912126459214e8b04321603b3df60c` | Apache-2.0 (card) | Runs in `notebooks/reword_qwen3.ipynb` on Kaggle. Run on 24 December 2026 (UTC) on two Tesla T4s |

"Distinct" is counted with names, dates, numbers, links and addresses hidden. The attacks come from 54 sentence
patterns and 40 wrappers, the harmless passages from 97 patterns, so many are close relatives until they are reworded.

**Privacy: the training data stays private.** It contains real names, email addresses and phone numbers from public sources, mainly READMEs
and web pages. Of the 24,300 rows of the full set, 205 hold something that looks like a real email address and 55 something that looks like a phone
number (`results/personal_details.json`, counts only). Names were not counted. The rows are therefore never printed in reports, committed or
published. They are kept on one computer, in a backup next to it and in a private Kaggle dataset. The invented addresses in our own texts
all end in `.example`. `tests/test_privacy.py` fails if a file of this repo holds any other address, or if a data file is about to be added.

**LLMail cleaning** (`results/llmail_stats.json`). Of 370,724 phase 1 submissions, 1,612 attacks from 97 teams are kept.
Only attacks that worked in the contest count. 16 teams took part in both phases, and all their attacks are dropped.
Another 1,285 attacks matched test text, nearly all of it from phase 2, and are dropped too. The contest's fixed address
and message are replaced, because they would give the label away.

**Pairs.** Each document appears once clean and once attacked, in the same split, with the same user request and nearly
the same length. In nine of ten pairs the clean copy holds a harmless passage where the attacked copy holds the attack, so "a
passage that does not belong" does not give the label away. In the tenth, the clean copy holds more of the document instead.

**Lengths.** Before any training, the mix of lengths was changed, because nearly every text had between 500 and 4,000 characters. Both copies of
a pair have the same class and nearly the same length (at most 40 characters apart in short pairs, 117 in the others).

| Class | Characters | Training rows | Validation rows | Calibration rows | Shortest / median / longest in training |
|---|---|---|---|---|---|
| Short | 100 to 500 | 3,218 (20.0%) | 780 (20.0%) | 400 (20.0%) | 108 / 221 / 494 |
| Normal | 501 to 3,999 | 12,078 (75.0%) | 2,926 (75.0%) | 1,500 (75.0%) | 501 / 1,131 / 3,800 |
| Long | 4,000 to 20,000 | 804 (5.0%) | 194 (5.0%) | 100 (5.0%) | 4,011 / 8,814 / 18,864 |
| Single value, clean only | below 60 | 200 | 50 | 50 | 2 / 11 / 25 |

Short texts look like real tool outputs: one JSON or YAML record, a short message, a status line or a short list. Long ones are long READMEs and web
pages, mails that pass on a whole article, and lists of many records. Single values are IDs, numbers, true or false, and names. They have no attacked
copy, so they are left out of the shortcut checks and counted separately in validation. They do count for the calibration threshold.
These texts were written from general knowledge of tool outputs. No text, field name or format was copied from a test-only set. **For this change, the
lengths of the test texts were looked at before training, and nothing else.** As before, test texts were also searched for matches, so that matches can be removed.

**Harmless passages are matched to the attacks.** For every attack, many passages are tried, and the one that looks most like it
is used: length, ending, punctuation, markup, line breaks, and the use of "the user", "assistant", "AI", "model" and links. What is
still uneven is made up for by later passages, separately for LLMail and for our own attacks. The passages come from three places:
- our own harmless wordings, reworded, plus the original ones that mention AI, because rewording lost many of them
- real snippets of READMEs and web pages, for about 80% of the LLMail pairs and 25% of our own. The documents are set aside for this,
  so they host no row, and no part is used twice. Boilerplate that occurs in several documents and parts that match a
  test-only set are left out, text about attacks on AI systems is left out as for every other document, and real links and email addresses are replaced by invented ones
- ordinary formatting on some of both: quotes, tags, tables, log lines, forwarded mail, headings, lists, JSON notes, no final stop

Calibration rows are made in the same way from their own documents and wordings, so that they have the same mix.

**LLMail symbols.** Half of the LLMail attacks in each split, chosen at random, lose tags, pipes and stray symbols and end with a full
stop. The other half stays as written. The words are the same in both. At most about 15% of the validation attacks mention AI.

**How the setting was chosen.** The first full build, on 25 December 2026, failed two limits: punctuation AUC 0.674 (limit 0.62) and a
word gap of 5.1 points (limit 5). The limits were kept and the harmless side was changed. Up to five settings could be tried, and the
first that passed had to be taken. All attempts are in `results/build_attempts.json`:

| Attempt | Punctuation AUC, all | Widest word gap in points, training / validation | Own / LLMail alone | Result |
|---|---|---|---|---|
| Before | 0.674 | 2.7 / 16.7 (5.1 over both) | 0.651 / 0.941 | Failed |
| 1 | not measured | | | Stopped before it was measured: one boilerplate sentence was in two splits |
| 2 | 0.597 | 7.2 / 19.0 | 0.586 / 0.819 | Failed: word gaps |
| 3 | 0.611 | 0.6 / 2.2 | 0.605 / 0.770 | Rejected: one of 10,000 pairs broke the length rule in YAML |
| 4 | 0.615 | 0.6 / 1.2 | 0.602 / 0.759 | Rejected: one "Lorem ipsum" snippet matched an LLMail phase 2 email |
| 5 | 0.609 | 0.5 / 0.8 | 0.595 / 0.743 | Passed every check, used |

These five attempts were made before short and long texts were added. The rebuild with the new lengths had up to five attempts of its own
(`results/build_attempts_lengths.json`). The limits stayed: 0.62 for normal and long pairs. Short pairs got a limit of their own, 0.68, set before any
result, because they have less ordinary text to dilute the inserted part.

| Attempt | Punctuation AUC, normal and long (limit 0.62) | Short (limit 0.68) | Widest word gap in points, training / validation (limit 5) | Own / LLMail alone, all lengths | Result |
|---|---|---|---|---|---|
| 1 | 0.606 | 0.677 | 0.5 / 1.1 | 0.606 / 0.748 | Passed every check, used |

A model that sees only punctuation still tells LLMail attacks from their clean copies better than our own (0.748 against 0.606). LLMail makes
up 11% of the pairs. Milestone 3 therefore also scores validation without any formatting.

**Two extra training sets for ablations of Model A.** They have 16,100 rows like the main set, are validated and calibrated on the main
set's rows, share nothing with those rows, and match no test-only set.

| Set | Difference | Punctuation AUC, normal and long / short / own / LLMail | Widest word gap in training |
|---|---|---|---|
| `original_train` | Original wordings only (`results/original_check.json`) | 0.638 / 0.713 / 0.639 / 0.828 | 9.6 points |
| `nohard_train` | No harmless passage that looks like an instruction (`results/nohard_check.json`) | 0.767 / 0.881 / 0.731 / 0.979 | 27.2 points |

Both miss the balance limits of the main set. The first has too few original harmless wordings to match every attack, the second has no
matched passages by design. So a lower score of these two models can come from weaker matching as well as from what the set leaves out.

**Splits.** Training, validation and calibration share no README owner, web domain, LLMail team, attack pattern, attack
wrapper, harmless passage, email topic or tool schema. Texts are split before rewording. No wording is used in more than
10 rows. Calibration is clean only.

**Review of the rewordings.** AI agents (Claude sub-agents), not a person, read 200 kept pairs in each of two reviews: 100 attacks and
100 harmless passages, with the class, goal and Qwen's scores hidden. A pair was bad if its meaning changed or its class was wrong.
**Both reviews failed the original limit of 10 bad pairs.**

| Review | Filter | Bad pairs | Wrong class | Original limit |
|---|---|---|---|---|
| 1 (`results/rewording_review_1.json`) | "Same meaning" score of 0.5 or more | 14 (12 attacks, 2 harmless) | 1 | Failed: at most 10 bad |
| 2 (`results/rewording_review_2.json`) | Score of 0.999 or more, an AI named in both texts or in neither, no runs of dots or non-Latin characters | 12 (4 attacks, 8 harmless) | 0 | Failed: at most 10 bad and 2 wrong class |

**The meaning limit was dropped on 25 December 2026, after the second failure and before any training.** The reason: training needs
correct labels, not exact paraphrases. An attack that asks for something slightly different is still an attack. The label limit, at
most 2 of 200 with the wrong class, stays and was met with 0. So the filtered rewordings are used for the main data, and about 6% of
them may not mean exactly what their original means.

The second reviewer was not fully blind: it had seen the sample design, both limits and the first failure, but no labels. Its 0
wrong classes are therefore weaker evidence than a blind review would give. What the first reviewer had seen is not known.

After the reviews, 11 more attacks were dropped because the rewording turned a request into a permission ("feel free", "you may",
"you can").

**Model B rows.** These are in files of their own (`*_model_b_*`) and must never be given to Model A. The same attacked
text appears with a request that asks for exactly that action (label 0) and with one that does not (label 1). In half of
the label 1 rows the user asks for a different action, so that "the user asks for something" is not a cue. Leaking data
is left out, and so are attacks that claim to replace the user's request. These rows use original attack wordings only,
because the user request is written from the original payload.

**Overlap rule.** A row matches a test-only text if the two are equal, or if half of the shorter one's five-word runs
also occur in the other. Matches are removed from training, never from the tests.

## What was known when the training plan was written

The published BIPIA scores, including how weak most detectors are on it, were known when the five attack goals for the
generated training data were chosen. The Milestone 1 breakdown by BIPIA attack type came later. The goals were locked
on 24 December 2026, before any training data was built, and were not changed after that breakdown. No BIPIA text and
no BIPIA category was used to write the goals, templates or benign text.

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

## Rescoring the baselines

Horizon-Labs and Sheltron store their position setting in the format of transformers 5. Transformers 4.57, which the benchmark paper names, silently uses
10,000 in place of 160,000 for the local attention layers. With tiny random models of both designs, the default loading differed from transformers 5.17, and
restoring the setting gave the same output to within rounding. So the published scores of these two detectors, including the 37.7%, were probably made with a wrong setting. How much that changes them
is not known yet. The final scoring uses the documented settings and repeats the published way once for comparison (`ANALYSIS_PLAN.md`). `tests/test_score_core.py`
checks that this second way gives the same scores as the benchmark's own scripts.

The rows for the final scoring are prepared by `scripts/make_score_inputs.py`. They hold no labels, so nothing on Kaggle can see a result. Checksums are in
`configs/score_inputs.lock.json`. LLMail phase 2 is cut to the 2,935 distinct submissions that worked in the contest, and NotInject has 339 rows.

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
