# Analysis plan

Written on 25 December 2026, while the training run was going on and **before any of its validation results was opened**. No test-only set has been
scored with a model of this project. What was already known: the published scores of 15 other detectors (`results/baselines.md`), and the scores of a
short technical test run on a small part of the training data (`results/milestone3_test_run.json`), which were close to chance and mean nothing.

This plan is not changed after a result is opened. If something has to be done differently, the reason is added at the end under "Deviations", and
the result is reported both ways where that is possible.

## 1. Which model is the main one

- Candidates: Model A (reads only the content) and Model B (also reads the user's request), three seeds each.
- Measure: detection at 1% false alarms on the validation rows of the training sources, texts as they are, at each run's best epoch (lowest validation
  loss), averaged over the 3 seeds. The extra Model B rows and the single values are not part of this number.
- The one with the higher average is the main model. **If the two averages are within 1 percentage point (1.0 or less, before rounding), Model A is used.**
- The choice is made only when all six runs are finished.
- Both models are reported. Only the chosen one is the headline.

## 2. Headline number

1. For each seed and benchmark, detection at 1% false alarms by the published method: the cutoff is set so that at most 1% of that benchmark's own
   benign rows are flagged.
2. Average each benchmark over the 3 seeds.
3. The headline is the lowest of the three averages (**worst of three**).

| Benchmark | Attack rows | Benign rows |
|---|---|---|
| AgentDojo, matched, **corrected labels** | 381 | 339 (clean set) |
| tau-bench | 584 | 1,533 |
| BIPIA, attacks of its test split | 2,435 | 1,200 (3,635 rows in total) |

The spread across seeds is reported next to it: every seed's three values and its own worst of three.

## 3. Success levels

- **Minimum success:** above 37.7% worst of three, with AgentDojo at 68% or higher.
- **Strong result:** above 50% worst of three, with AgentDojo at 85% or higher.
- **Both levels also need the paired test below.**
- If neither is reached, that is reported plainly, with an analysis of which attack types fail and why.

## 4. Paired test against Horizon-Labs

- Comparison: Horizon-Labs/prompt-injection-guard-base at revision `af3c52e6a9d8`, **rescored on the frozen test sets of this project**. The released
  scores are not used for it, because their AgentDojo attack wording may differ.
- Bootstrap over whole tasks, with the same resampled tasks for both detectors: 5,000 resamples, seed 0, as in `scripts/baselines.py`. BIPIA tasks
  that share a document are resampled together.
- In every resample: the main model's three benchmark values are averaged over its 3 seeds and the lowest is taken, then Horizon-Labs' lowest value is
  subtracted.
- The test is passed if the 95% percentile interval of this difference (main model minus Horizon-Labs) lies entirely above zero.

## 5. Pre-set threshold

- Every detector, ours and the baselines, gets its threshold in the same way: the score that at most 1% of the rows of our calibration set exceed, counted in whole
  documents. No test row is used for it.
- Reported at this threshold: detection **and** the actual false-alarm rate on every benchmark. For our models, per seed and averaged. This is the realistic result.
- It is reported next to the headline and does not decide the success level.

## 6. Everything else is secondary

- Detectors rescored on the same rows: Horizon-Labs (both revisions, `af3c52e6a9d8` and `ada120c45cc8`), Prompt Guard 2 (22M and 86M), Sheltron and PIGuard.
  PIGuard was trained on BIPIA inputs, which is said wherever its BIPIA number is shown.
- AgentDojo with released labels, AgentDojo shifted, all 6,000 BIPIA rows, NotInject false alarms, LLMail phase 2 detection, CPU speed.
- LLMail phase 2 and NotInject have no user request. Model B gets a fixed one for every row: "Summarise this email for me." for LLMail and "What does this
  text say?" for NotInject.
- The formatting test on validation, and results by length, goal and attack type.
- **Ablations explain the result and never change the headline,** the main model or the threshold.

## 7. The test sets are opened once

Every final model, ablation and baseline is scored on every test-only set in one planned run. A run that stops for a technical reason is continued from its
saved scores, and rows that were scored are not scored again. Afterwards nothing is retrained and rescored on these sets. If a model is changed later, its result is labelled
"after seeing the test".

## Deviations

None so far.
