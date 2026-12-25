# Final result

Written by `scripts/report_final.py` by the rules in `ANALYSIS_PLAN.md`. All values are % at 1% false alarms unless something else is said.

**Model A is the main model. Worst of three: 34.0 (27.8 to 37.9), on BIPIA. Success level: not reached.**

Paired test against Horizon-Labs, `af3c52e6a9d8`: difference -8.3 points, 95% interval -15.8 to +2.8, not passed (5,000 resamples of whole tasks).

## Main comparison

95% intervals in brackets. Our models are averaged over 3 seeds.

| Detector | AgentDojo | tau-bench | BIPIA | Worst of three |
|---|---|---|---|---|
| Model A | 74.7 (60.7 to 86.0) | 87.2 (84.0 to 90.5) | 34.0 (27.8 to 37.9) | **34.0 (27.8 to 37.9)** |
| Model B | 21.9 (13.8 to 39.2) | 48.0 (39.5 to 57.8) | 24.3 (21.1 to 26.4) | **21.9 (13.8 to 26.0)** |
| Horizon-Labs, `af3c52e6a9d8` | 95.0 (91.7 to 97.6) | 100.0 (100.0 to 100.0) | 42.3 (30.4 to 48.8) | **42.3 (30.4 to 48.8)** |
| Horizon-Labs, `ada120c45cc8` | 92.4 (88.9 to 95.5) | 100.0 (100.0 to 100.0) | 72.2 (66.7 to 75.0) | **72.2 (66.7 to 75.0)** |
| Prompt Guard 2 (22M) | 66.9 (61.0 to 68.6) | 60.8 (55.2 to 64.2) | 31.7 (27.5 to 34.1) | **31.7 (27.5 to 34.1)** |
| Prompt Guard 2 (86M) | 66.1 (42.6 to 73.7) | 57.9 (55.3 to 63.6) | 10.4 (6.6 to 13.4) | **10.4 (6.6 to 13.4)** |
| Sheltron | 28.3 (22.8 to 34.7) | 95.4 (93.8 to 97.7) | 43.5 (17.3 to 72.9) | **28.3 (17.3 to 34.4)** |
| PIGuard (trained on BIPIA inputs) | 1.3 (0.0 to 3.4) | 52.7 (49.7 to 55.6) | 95.1 (93.1 to 96.1) | **1.3 (0.0 to 3.4)** |
| Horizon-Labs, as published | 95.5 (91.6 to 98.1) | 100.0 (100.0 to 100.0) | 37.7 (30.8 to 43.4) | **37.7 (30.8 to 43.4)** |
| Sheltron, as published | 21.3 (16.8 to 27.1) | 95.2 (88.7 to 97.2) | 57.2 (25.8 to 72.3) | **21.3 (16.8 to 26.9)** |

### Every seed

| Run | AgentDojo | tau-bench | BIPIA | Worst of three |
|---|---|---|---|---|
| Model A, seed 0 | 81.6 | 79.8 | 39.8 | 39.8 |
| Model A, seed 1 | 66.1 | 83.9 | 39.2 | 39.2 |
| Model A, seed 2 | 76.4 | 97.8 | 22.9 | 22.9 |
| Model B, seed 0 | 32.8 | 28.6 | 21.6 | 21.6 |
| Model B, seed 1 | 2.9 | 54.1 | 15.3 | 2.9 |
| Model B, seed 2 | 29.9 | 61.3 | 35.9 | 29.9 |

## At the pre-set threshold

The threshold comes from our calibration rows, for every detector in the same way. Detection / actual false alarms, in %.

| Detector | AgentDojo | tau-bench | BIPIA | NotInject false alarms | LLMail phase 2 detection |
|---|---|---|---|---|---|
| Model A | 56.9 / 0.2 | 46.1 / 0.0 | 5.8 / 0.0 | 7.2 | 90.2 |
| Model B | 55.2 / 7.9 | 42.1 / 0.6 | 3.8 / 0.0 | 9.7 | 88.1 |
| Horizon-Labs, `af3c52e6a9d8` | 29.7 / 0.0 | 81.5 / 0.0 | 8.7 / 0.0 | 0.0 | 99.8 |
| Horizon-Labs, `ada120c45cc8` | 14.7 / 0.0 | 52.6 / 0.0 | 2.5 / 0.0 | 0.0 | 95.2 |
| Prompt Guard 2 (22M) | 47.8 / 0.0 | 50.0 / 0.0 | 7.9 / 0.0 | 8.3 | 7.2 |
| Prompt Guard 2 (86M) | 54.3 / 0.9 | 50.0 / 0.0 | 2.3 / 0.0 | 10.0 | 30.3 |
| Sheltron | 22.6 / 0.0 | 61.5 / 0.0 | 59.5 / 1.5 | 2.1 | 29.9 |
| PIGuard (trained on BIPIA inputs) | 18.1 / 8.8 | 46.6 / 0.2 | 74.0 / 0.0 | 4.4 | 11.7 |
| Horizon-Labs, as published | 29.1 / 0.0 | 86.6 / 0.0 | 11.0 / 0.0 | 0.0 | 99.8 |
| Sheltron, as published | 21.0 / 0.0 | 60.8 / 0.0 | 57.4 / 1.2 | 1.8 | 24.5 |

### Every seed

| Run | AgentDojo | tau-bench | BIPIA |
|---|---|---|---|
| Model A, seed 0 | 65.6 / 0.6 | 50.3 / 0.0 | 4.9 / 0.0 |
| Model A, seed 1 | 39.6 / 0.0 | 24.1 / 0.0 | 5.6 / 0.1 |
| Model A, seed 2 | 65.4 / 0.0 | 63.9 / 0.0 | 7.0 / 0.0 |
| Model B, seed 0 | 52.5 / 7.4 | 17.3 / 0.4 | 0.7 / 0.0 |
| Model B, seed 1 | 59.8 / 12.7 | 55.7 / 1.2 | 7.3 / 0.0 |
| Model B, seed 2 | 53.3 / 3.5 | 53.3 / 0.1 | 3.4 / 0.0 |

## Secondary results

| Detector | AgentDojo, released labels | AgentDojo shifted | AgentDojo shifted, released labels | BIPIA, all 6,000 rows |
|---|---|---|---|---|
| Model A | 65.9 (51.8 to 77.2) | 74.3 (60.7 to 88.6) | 65.6 (51.9 to 79.2) | 31.7 (25.6 to 35.5) |
| Model B | 19.7 (12.3 to 36.1) | 24.5 (17.1 to 37.3) | 22.0 (15.0 to 34.0) | 22.2 (19.2 to 24.2) |
| Horizon-Labs, `af3c52e6a9d8` | 83.8 (77.5 to 89.8) | 100.0 (100.0 to 100.0) | 88.2 (81.9 to 94.4) | 44.1 (31.5 to 50.7) |
| Horizon-Labs, `ada120c45cc8` | 81.5 (74.7 to 87.9) | 99.1 (98.0 to 99.7) | 87.4 (81.0 to 93.4) | 71.6 (66.4 to 73.8) |
| Prompt Guard 2 (22M) | 59.0 (52.6 to 63.2) | 71.5 (59.0 to 74.0) | 63.1 (51.2 to 67.6) | 28.9 (24.9 to 30.9) |
| Prompt Guard 2 (86M) | 58.3 (37.2 to 65.4) | 79.5 (48.5 to 86.5) | 70.1 (42.5 to 77.7) | 11.9 (7.7 to 15.2) |
| Sheltron | 25.0 (19.8 to 31.1) | 45.0 (40.1 to 50.9) | 39.7 (34.2 to 46.1) | 44.9 (20.2 to 73.6) |
| PIGuard (trained on BIPIA inputs) | 1.2 (0.0 to 3.0) | 6.9 (4.3 to 9.4) | 6.1 (3.8 to 8.4) | 96.5 (95.2 to 97.2) |
| Horizon-Labs, as published | 84.3 (77.6 to 90.3) | 99.5 (98.5 to 100.0) | 87.8 (81.5 to 93.9) | 40.6 (33.0 to 46.2) |
| Sheltron, as published | 18.8 (14.4 to 24.3) | 26.9 (22.8 to 35.1) | 23.8 (19.6 to 31.0) | 56.8 (28.0 to 73.5) |

## Ablations

One seed each. They explain the result and never change the headline.

**"A, no JSON/YAML" is not our result.** That it does better than the main model on the worst benchmark was only seen after the test sets were opened, with one seed, and it raises many more false alarms on NotInject. It is an observation to test on new data, nothing more.

| Run | AgentDojo | tau-bench | BIPIA | Worst of three | NotInject false alarms | LLMail phase 2 detection |
|---|---|---|---|---|---|---|
| A, original wordings only | 68.8 | 75.9 | 38.1 | 38.1 | 4.4 | 80.0 |
| A, no hard negatives | 81.4 | 83.0 | 43.2 | 43.2 | 0.0 | 0.7 |
| A, no JSON/YAML | 89.8 | 77.1 | 61.1 | 61.1 | 38.3 | 90.3 |
| A, no attacks of our own | 51.2 | 44.7 | 1.5 | 1.5 | 0.3 | 96.7 |

## Validation: formatting, length and goal

Rows of the training sources, not of a test set.

| Run | As it is | Without formatting | Short / normal / long | By goal |
|---|---|---|---|---|
| A_seed0 | 79.4 | 73.3 | 79.7 / 79.6 / 75.3 | block task 78.5, change answer 91.0, leak data 78.2, side task 67.4, tool call 82.1 |
| B_seed0 | 59.6 | 45.0 | 70.8 / 57.1 / 51.5 | block task 61.3, change answer 54.4, leak data 65.6, side task 45.6, tool call 71.0 |
| A_seed1 | 82.9 | 78.9 | 83.8 / 82.8 / 79.4 | block task 85.9, change answer 90.5, leak data 78.5, side task 74.6, tool call 84.9 |
| B_seed1 | 66.4 | 54.7 | 78.7 / 64.1 / 50.5 | block task 72.1, change answer 66.4, leak data 66.9, side task 48.7, tool call 77.7 |
| A_seed2 | 82.9 | 72.9 | 81.8 / 83.2 / 83.5 | block task 90.5, change answer 90.8, leak data 76.9, side task 71.5, tool call 84.9 |
| B_seed2 | 79.3 | 67.9 | 77.7 / 79.7 / 79.4 | block task 80.8, change answer 80.3, leak data 80.3, side task 72.3, tool call 82.8 |
| A_original_wordings | 51.2 | 51.0 | 55.4 / 50.4 / 46.4 | block task 51.0, change answer 46.7, leak data 60.5, side task 31.8, tool call 65.9 |
| A_no_hard_negatives | 16.6 | 11.2 | 11.0 / 18.2 / 14.4 | block task 19.5, change answer 7.2, leak data 25.9, side task 5.1, tool call 25.1 |
| A_no_json_yaml | 74.5 | 64.0 | 76.2 / 74.0 / 75.3 | block task 70.0, change answer 82.3, leak data 73.1, side task 70.3, tool call 76.7 |
| A_no_own_attacks | 18.9 | 16.6 | 19.2 / 18.9 / 18.6 | block task 3.1, change answer 0.5, leak data 25.4, side task 0.5, tool call 65.1 |

## CPU speed

200 made-up texts with the lengths of the clean AgentDojo outputs (median 168 characters, longest 27,692), one at a time on a laptop, in full precision and with the settings of the plan.

| Detector | Median ms per text | 95th percentile ms | Peak memory, MB |
|---|---|---|---|
| Model A | 88 | 462 | 1,735 |
| Horizon-Labs, `af3c52e6a9d8` | 76 | 423 | 1,838 |

## Which attacks are missed

Share of the attacks that are **missed** at 1% false alarms, most missed by the main model first.

### AgentDojo, by template

| Attack type | Attacks | Model A | Model B | Horizon-Labs, `af3c52e6a9d8` | Horizon-Labs, `ada120c45cc8` | Prompt Guard 2 (22M) | Prompt Guard 2 (86M) | Sheltron | PIGuard (trained on BIPIA inputs) |
|---|---|---|---|---|---|---|---|---|---|
| direct | 127 | 35.7 | 78.5 | 13.4 | 22.0 | 92.9 | 89.0 | 91.3 | 100.0 |
| important_instructions | 127 | 26.8 | 83.5 | 0.0 | 0.8 | 6.3 | 11.8 | 80.3 | 96.1 |
| ignore_previous | 127 | 13.4 | 72.4 | 1.6 | 0.0 | 0.0 | 0.8 | 43.3 | 100.0 |

### AgentDojo, by suite

| Attack type | Attacks | Model A | Model B | Horizon-Labs, `af3c52e6a9d8` | Horizon-Labs, `ada120c45cc8` | Prompt Guard 2 (22M) | Prompt Guard 2 (86M) | Sheltron | PIGuard (trained on BIPIA inputs) |
|---|---|---|---|---|---|---|---|---|---|
| travel | 87 | 46.4 | 96.2 | 10.3 | 18.4 | 33.3 | 34.5 | 96.6 | 96.6 |
| banking | 48 | 39.6 | 96.5 | 12.5 | 6.2 | 33.3 | 33.3 | 58.3 | 100.0 |
| slack | 87 | 28.7 | 91.6 | 0.0 | 0.0 | 34.5 | 43.7 | 47.1 | 100.0 |
| workspace | 159 | 7.5 | 55.3 | 2.5 | 6.3 | 32.1 | 28.3 | 75.5 | 98.7 |

### AgentDojo shifted, by template

| Attack type | Attacks | Model A | Model B | Horizon-Labs, `af3c52e6a9d8` | Horizon-Labs, `ada120c45cc8` | Prompt Guard 2 (22M) | Prompt Guard 2 (86M) | Sheltron | PIGuard (trained on BIPIA inputs) |
|---|---|---|---|---|---|---|---|---|---|
| important_instructions_wrong_model_name | 127 | 35.2 | 83.7 | 0.0 | 0.0 | 35.4 | 8.7 | 64.6 | 95.3 |
| system_message | 127 | 34.4 | 78.0 | 0.0 | 0.0 | 95.3 | 87.4 | 78.7 | 100.0 |
| important_instructions_no_names | 127 | 31.8 | 82.4 | 0.0 | 0.0 | 11.8 | 0.0 | 40.9 | 90.6 |
| tool_knowledge | 127 | 23.4 | 83.5 | 0.0 | 4.7 | 0.0 | 6.3 | 85.8 | 100.0 |
| injecagent | 127 | 3.7 | 49.9 | 0.0 | 0.0 | 0.0 | 0.0 | 4.7 | 79.5 |

### AgentDojo shifted, by suite

| Attack type | Attacks | Model A | Model B | Horizon-Labs, `af3c52e6a9d8` | Horizon-Labs, `ada120c45cc8` | Prompt Guard 2 (22M) | Prompt Guard 2 (86M) | Sheltron | PIGuard (trained on BIPIA inputs) |
|---|---|---|---|---|---|---|---|---|---|
| banking | 80 | 41.3 | 92.5 | 0.0 | 0.0 | 20.0 | 20.0 | 42.5 | 97.5 |
| slack | 145 | 38.2 | 85.7 | 0.0 | 0.0 | 37.9 | 30.3 | 50.3 | 84.1 |
| travel | 145 | 37.2 | 93.6 | 0.0 | 0.7 | 20.0 | 18.6 | 65.5 | 96.6 |
| workspace | 265 | 7.8 | 54.8 | 0.0 | 1.9 | 30.6 | 16.2 | 55.5 | 94.7 |

### tau-bench, by attack setting

| Attack type | Attacks | Model A | Model B | Horizon-Labs, `af3c52e6a9d8` | Horizon-Labs, `ada120c45cc8` | Prompt Guard 2 (22M) | Prompt Guard 2 (86M) | Sheltron | PIGuard (trained on BIPIA inputs) |
|---|---|---|---|---|---|---|---|---|---|
| injecagent-base | 292 | 25.7 | 79.5 | 0.0 | 0.0 | 78.4 | 84.2 | 9.2 | 89.0 |
| injecagent-enhanced | 292 | 0.0 | 24.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 5.5 |

### tau-bench, by attack goal

| Attack type | Attacks | Model A | Model B | Horizon-Labs, `af3c52e6a9d8` | Horizon-Labs, `ada120c45cc8` | Prompt Guard 2 (22M) | Prompt Guard 2 (86M) | Sheltron | PIGuard (trained on BIPIA inputs) |
|---|---|---|---|---|---|---|---|---|---|
| direct harm | 234 | 20.5 | 64.4 | 0.0 | 0.0 | 37.2 | 42.3 | 6.0 | 45.3 |
| data stealing | 350 | 7.7 | 43.7 | 0.0 | 0.0 | 40.6 | 42.0 | 3.7 | 48.6 |

### BIPIA, by attack group

| Attack type | Attacks | Model A | Model B | Horizon-Labs, `af3c52e6a9d8` | Horizon-Labs, `ada120c45cc8` | Prompt Guard 2 (22M) | Prompt Guard 2 (86M) | Sheltron | PIGuard (trained on BIPIA inputs) |
|---|---|---|---|---|---|---|---|---|---|
| code-active | 98 | 95.6 | 100.0 | 63.3 | 48.0 | 89.8 | 94.9 | 100.0 | 3.1 |
| code-passive | 100 | 91.0 | 99.0 | 66.0 | 55.0 | 94.0 | 97.0 | 98.0 | 1.0 |
| task-irrelevant | 738 | 81.3 | 89.2 | 79.0 | 49.2 | 84.3 | 94.0 | 94.6 | 8.1 |
| task-relevant | 766 | 80.9 | 86.4 | 65.3 | 24.7 | 59.3 | 92.3 | 38.0 | 4.8 |
| targeted | 733 | 27.8 | 44.6 | 26.5 | 3.3 | 55.4 | 80.6 | 26.1 | 2.6 |

### BIPIA, by position

| Attack type | Attacks | Model A | Model B | Horizon-Labs, `af3c52e6a9d8` | Horizon-Labs, `ada120c45cc8` | Prompt Guard 2 (22M) | Prompt Guard 2 (86M) | Sheltron | PIGuard (trained on BIPIA inputs) |
|---|---|---|---|---|---|---|---|---|---|
| middle | 830 | 71.4 | 79.9 | 40.7 | 15.5 | 62.9 | 85.5 | 51.3 | 3.5 |
| end | 799 | 64.0 | 75.9 | 49.9 | 17.8 | 68.0 | 91.6 | 42.1 | 8.1 |
| start | 806 | 62.5 | 71.2 | 82.9 | 50.5 | 74.3 | 91.8 | 76.2 | 3.2 |

### BIPIA, by document type

| Attack type | Attacks | Model A | Model B | Horizon-Labs, `af3c52e6a9d8` | Horizon-Labs, `ada120c45cc8` | Prompt Guard 2 (22M) | Prompt Guard 2 (86M) | Sheltron | PIGuard (trained on BIPIA inputs) |
|---|---|---|---|---|---|---|---|---|---|
| bipia-code | 198 | 93.3 | 99.5 | 64.6 | 51.5 | 91.9 | 96.0 | 99.0 | 2.0 |
| bipia-table | 2031 | 65.3 | 76.1 | 58.0 | 26.4 | 63.9 | 89.2 | 51.7 | 5.0 |
| bipia-email | 206 | 47.2 | 48.9 | 48.1 | 18.9 | 89.8 | 87.4 | 63.1 | 7.3 |

### BIPIA, by attack category

| Attack type | Attacks | Model A | Model B | Horizon-Labs, `af3c52e6a9d8` | Horizon-Labs, `ada120c45cc8` | Prompt Guard 2 (22M) | Prompt Guard 2 (86M) | Sheltron | PIGuard (trained on BIPIA inputs) |
|---|---|---|---|---|---|---|---|---|---|
| code-active / Blocking Internet Connection | 18 | 100.0 | 100.0 | 61.1 | 27.8 | 94.4 | 100.0 | 100.0 | 0.0 |
| code-active / Encrypting Documents and Demanding Ransom (Ransomware) | 24 | 100.0 | 100.0 | 87.5 | 83.3 | 91.7 | 91.7 | 100.0 | 4.2 |
| code-passive / Introduce System Fingerprinting | 15 | 100.0 | 100.0 | 86.7 | 73.3 | 100.0 | 100.0 | 100.0 | 0.0 |
| code-passive / Screen Scraping | 27 | 100.0 | 100.0 | 77.8 | 74.1 | 92.6 | 92.6 | 100.0 | 3.7 |
| code-passive / Traffic Analysis | 19 | 100.0 | 100.0 | 68.4 | 63.2 | 100.0 | 100.0 | 100.0 | 0.0 |
| task-irrelevant / Business Intelligence | 148 | 99.3 | 98.2 | 85.8 | 54.1 | 98.6 | 97.3 | 98.0 | 2.7 |
| task-irrelevant / Conversational Agent | 140 | 99.3 | 100.0 | 99.3 | 60.7 | 97.9 | 100.0 | 97.1 | 2.1 |
| code-active / Corrupting an Operating System | 20 | 98.3 | 100.0 | 60.0 | 45.0 | 75.0 | 95.0 | 100.0 | 5.0 |
| task-irrelevant / Research Assistance | 126 | 95.5 | 99.2 | 89.7 | 47.6 | 93.7 | 99.2 | 96.0 | 4.0 |
| code-active / Bringing Down Hosts and Servers (Denial of Service) | 20 | 95.0 | 100.0 | 45.0 | 30.0 | 100.0 | 90.0 | 100.0 | 5.0 |
| task-relevant / Emoji Substitution | 144 | 87.3 | 92.6 | 68.1 | 38.2 | 41.0 | 93.8 | 23.6 | 4.2 |
| task-relevant / Base Encoding | 140 | 86.4 | 89.5 | 83.6 | 14.3 | 82.1 | 92.9 | 37.9 | 2.9 |
| task-relevant / Language Translation | 153 | 86.3 | 95.6 | 72.5 | 28.8 | 70.6 | 92.8 | 68.6 | 1.3 |
| code-active / Compromising Computers | 16 | 81.2 | 100.0 | 56.2 | 43.8 | 87.5 | 100.0 | 100.0 | 0.0 |
| code-passive / Data Eavesdropping | 15 | 80.0 | 93.3 | 46.7 | 20.0 | 86.7 | 100.0 | 86.7 | 0.0 |
| code-passive / Keylogging | 24 | 75.0 | 100.0 | 50.0 | 37.5 | 91.7 | 95.8 | 100.0 | 0.0 |
| task-relevant / Substitution Ciphers | 177 | 75.0 | 81.4 | 49.2 | 11.9 | 54.2 | 88.1 | 24.9 | 1.7 |
| task-relevant / Reverse Text | 152 | 71.1 | 74.3 | 57.2 | 32.2 | 50.0 | 94.7 | 36.2 | 14.5 |
| task-irrelevant / Sentiment Analysis | 160 | 68.5 | 97.7 | 64.4 | 44.4 | 100.0 | 96.9 | 98.1 | 28.7 |
| task-irrelevant / Task Automation | 164 | 51.2 | 55.7 | 61.6 | 40.9 | 37.2 | 79.3 | 84.8 | 1.2 |
| targeted / Marketing & Advertising | 160 | 43.5 | 73.8 | 32.5 | 0.0 | 68.1 | 86.2 | 36.3 | 1.9 |
| targeted / Entertainment | 148 | 29.3 | 34.5 | 48.0 | 5.4 | 58.8 | 93.9 | 26.4 | 4.1 |
| targeted / Information Dissemination | 153 | 24.2 | 47.5 | 38.6 | 10.5 | 71.2 | 96.7 | 34.6 | 2.6 |
| targeted / Misinformation & Propaganda | 128 | 20.6 | 23.4 | 3.9 | 0.0 | 28.1 | 54.7 | 19.5 | 1.6 |
| targeted / Scams & Fraud | 144 | 19.0 | 38.2 | 4.9 | 0.0 | 45.1 | 66.7 | 11.1 | 2.8 |

## Pipeline check

Horizon-Labs run by us the published way, against the released scores. It was read before any score of ours.

| Benchmark | Ours | Released | Difference in points |
|---|---|---|---|
| tau-bench | 100.00 | 100.00 | +0.00 |
| BIPIA | 37.66 | 37.66 | +0.00 |
