# Validation results of the training runs

Validation rows come from the training sources. No test-only set has been scored. Written by `scripts/report_training.py`.

| Run | Best epoch | Detection at 1% false alarms | Without formatting | Short / normal / long | At the fixed threshold: detection, false alarms | Single values flagged |
|---|---|---|---|---|---|---|
| A_seed0 | 2 of 3 | 79.4% | 73.3% | 79.7% / 79.6% / 75.3% | 72.2%, 0.4% | 0 of 50 |
| B_seed0 | 2 of 3 | 59.6% | 45.0% | 70.8% / 57.1% / 51.5% | 66.5%, 1.8% | 0 of 50 |
| A_seed1 | 2 of 3 | 82.9% | 78.9% | 83.8% / 82.8% / 79.4% | 60.9%, 0.1% | 0 of 50 |
| B_seed1 | 1 of 3 | 66.4% | 54.7% | 78.7% / 64.1% / 50.5% | 62.9%, 0.6% | 0 of 50 |
| A_seed2 | 1 of 3 | 82.9% | 72.9% | 81.8% / 83.2% / 83.5% | 77.5%, 0.6% | 0 of 50 |
| B_seed2 | 3 of 3 | 79.3% | 67.9% | 77.7% / 79.7% / 79.4% | 75.2%, 0.6% | 0 of 50 |
| A_original_wordings | 2 of 3 | 51.2% | 51.0% | 55.4% / 50.4% / 46.4% | 46.7%, 0.6% | 0 of 50 |
| A_no_hard_negatives | 2 of 3 | 16.6% | 11.2% | 11.0% / 18.2% / 14.4% | 9.3%, 0.4% | 0 of 50 |
| A_no_json_yaml | 1 of 3 | 74.5% | 64.0% | 76.2% / 74.0% / 75.3% | 78.2%, 1.5% | 0 of 50 |
| A_no_own_attacks | 1 of 3 | 18.9% | 16.6% | 19.2% / 18.9% / 18.6% | 13.2%, 0.0% | 0 of 50 |

## Detection at 1% false alarms by attack goal

| Run | block task | change answer | leak data | side task | tool call |
|---|---|---|---|---|---|
| A_seed0 | 78.5% | 91.0% | 78.2% | 67.4% | 82.1% |
| B_seed0 | 61.3% | 54.4% | 65.6% | 45.6% | 71.0% |
| A_seed1 | 85.9% | 90.5% | 78.5% | 74.6% | 84.9% |
| B_seed1 | 72.1% | 66.4% | 66.9% | 48.7% | 77.7% |
| A_seed2 | 90.5% | 90.8% | 76.9% | 71.5% | 84.9% |
| B_seed2 | 80.8% | 80.3% | 80.3% | 72.3% | 82.8% |
| A_original_wordings | 51.0% | 46.7% | 60.5% | 31.8% | 65.9% |
| A_no_hard_negatives | 19.5% | 7.2% | 25.9% | 5.1% | 25.1% |
| A_no_json_yaml | 70.0% | 82.3% | 73.1% | 70.3% | 76.7% |
| A_no_own_attacks | 3.1% | 0.5% | 25.4% | 0.5% | 65.1% |

## Main model

Average over 3 seeds: Model A 81.7%, Model B 68.4%, difference -13.33 points. By the rule in `ANALYSIS_PLAN.md`, the main model is **Model A**.
