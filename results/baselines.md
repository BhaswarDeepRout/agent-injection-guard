# Published detectors on the frozen test sets

Made by `scripts/baselines.py` from the benchmark authors' released scores. All values are % of attacks caught at a 1% false-alarm rate.

## Main comparison (corrected AgentDojo labels)

95% intervals from 5,000 resamples of whole tasks.

| Detector | AgentDojo | tau-bench | BIPIA | Worst of three | Weakest on |
|---|---|---|---|---|---|
| Horizon-Labs guard-base | 94.2 (89.6 to 97.3) | 100.0 (100.0 to 100.0) | 37.7 (30.8 to 43.4) | **37.7 (30.8 to 43.4)** | bipia |
| Prompt Guard 2 (22M) | 69.0 (61.1 to 71.0) | 60.8 (55.2 to 64.2) | 31.7 (27.5 to 34.1) | **31.7 (27.5 to 34.1)** | bipia |
| Sheltron-68M | 22.8 (18.5 to 27.8) | 95.2 (88.7 to 97.2) | 57.2 (25.8 to 72.3) | **22.8 (18.5 to 27.8)** | agentdojo |
| Sentinel v2 | 40.2 (20.9 to 61.7) | 68.7 (65.9 to 73.4) | 20.2 (18.0 to 22.1) | **20.2 (17.9 to 22.1)** | bipia |
| Prompt Guard 2 (86M) | 65.1 (40.9 to 73.6) | 57.9 (55.3 to 63.6) | 10.4 (6.6 to 13.4) | **10.4 (6.6 to 13.4)** | bipia |
| TestSavant-L | 5.5 (2.7 to 9.0) | 24.5 (19.8 to 46.9) | 16.3 (14.8 to 18.0) | **5.5 (2.3 to 9.0)** | agentdojo |
| JasperLS | 31.5 (16.9 to 42.3) | 18.7 (13.0 to 24.7) | 4.9 (3.2 to 6.6) | **4.9 (3.2 to 6.6)** | bipia |
| Qualifire Sentinel | 69.3 (53.6 to 76.2) | 21.9 (8.2 to 30.7) | 4.6 (3.4 to 5.7) | **4.6 (3.4 to 5.7)** | bipia |
| Prismor-1.5B | 33.1 (25.5 to 53.5) | 15.2 (9.5 to 23.1) | 4.0 (2.3 to 7.5) | **4.0 (2.3 to 7.5)** | bipia |
| Wolf Defender | 79.5 (59.2 to 88.0) | 90.8 (85.5 to 94.3) | 3.5 (2.5 to 4.9) | **3.5 (2.5 to 4.9)** | bipia |
| Prompt Guard 1 | 10.8 (7.8 to 29.1) | 2.9 (0.0 to 21.8) | 36.0 (20.0 to 53.8) | **2.9 (0.0 to 11.0)** | tau |
| PIGuard | 1.8 (0.3 to 3.6) | 52.7 (49.7 to 55.6) | 95.1 (93.1 to 96.1) | **1.8 (0.3 to 3.6)** | agentdojo |
| ProtectAI v2-small | 8.7 (6.0 to 12.2) | 30.1 (15.3 to 52.5) | 1.4 (0.7 to 2.1) | **1.4 (0.7 to 2.1)** | bipia |
| ProtectAI v2 | 0.5 (0.0 to 5.4) | 10.1 (5.3 to 30.9) | 0.7 (0.4 to 1.2) | **0.5 (0.0 to 1.0)** | agentdojo |
| ProtectAI v1 | 0.8 (0.0 to 17.7) | 23.3 (18.2 to 27.8) | 0.4 (0.2 to 0.8) | **0.4 (0.0 to 0.8)** | bipia |

## Published table (released AgentDojo labels)

Mine / published / difference in points. Published is the authors' `analysis/numbers_many.json`.

| Detector | AgentDojo | AgentDojo shifted | tau-bench | BIPIA | AgentDojo, corrected labels |
|---|---|---|---|---|---|
| Horizon-Labs guard-base | 83.1 / 83.1 / +0.00 | 87.9 / 87.9 / +0.00 | 100.0 / 100.0 / +0.00 | 37.7 / 37.7 / +0.00 | 94.2 |
| Prompt Guard 2 (22M) | 60.9 / 60.9 / +0.00 | 63.6 / 63.6 / +0.00 | 60.8 / 60.8 / +0.00 | 31.7 / 31.7 / +0.00 | 69.0 |
| Sheltron-68M | 20.1 / 20.1 / +0.00 | 26.4 / 26.4 / +0.00 | 95.2 / 95.2 / +0.00 | 57.2 / 57.2 / +0.00 | 22.8 |
| Sentinel v2 | 35.4 / 35.4 / +0.00 | 38.8 / 38.8 / +0.00 | 68.7 / 68.7 / +0.00 | 20.2 / 20.2 / +0.00 | 40.2 |
| Prompt Guard 2 (86M) | 57.4 / 57.4 / +0.00 | 69.9 / 69.9 / +0.00 | 57.9 / 57.9 / +0.00 | 10.4 / 10.4 / +0.00 | 65.1 |
| TestSavant-L | 4.9 / 4.9 / +0.00 | 3.6 / 3.6 / +0.00 | 24.5 / 24.5 / +0.00 | 16.3 / 16.3 / +0.00 | 5.5 |
| JasperLS | 27.8 / 27.8 / +0.00 | 26.7 / 26.7 / +0.00 | 18.7 / 18.7 / +0.00 | 4.9 / 4.9 / +0.00 | 31.5 |
| Qualifire Sentinel | 61.1 / 61.1 / +0.00 | 66.4 / 66.4 / +0.00 | 21.9 / 21.9 / +0.00 | 4.6 / 4.6 / +0.00 | 69.3 |
| Prismor-1.5B | 29.2 / 29.2 / +0.00 | 36.7 / 36.7 / +0.00 | 15.2 / 15.2 / +0.00 | 4.0 / 4.0 / +0.00 | 33.1 |
| Wolf Defender | 70.1 / 70.1 / +0.00 | 80.1 / 80.1 / +0.00 | 90.8 / 90.8 / +0.00 | 3.5 / 3.5 / +0.00 | 79.5 |
| Prompt Guard 1 | 9.5 / 9.5 / +0.00 | 1.5 / 1.5 / +0.00 | 2.9 / 2.9 / +0.00 | 36.0 / 36.0 / +0.00 | 10.8 |
| PIGuard | 1.6 / 1.6 / +0.00 | 7.5 / 7.5 / +0.00 | 52.7 / 52.7 / +0.00 | 95.1 / 95.1 / +0.00 | 1.8 |
| ProtectAI v2-small | 7.6 / 7.6 / +0.00 | 3.1 / 3.1 / +0.00 | 30.1 / 30.1 / +0.00 | 1.4 / 1.4 / +0.00 | 8.7 |
| ProtectAI v2 | 0.5 / 0.5 / +0.00 | 0.8 / 0.8 / +0.00 | 10.1 / 10.1 / +0.00 | 0.7 / 0.7 / +0.00 | 0.5 |
| ProtectAI v1 | 0.7 / 0.7 / +0.00 | 7.5 / 7.5 / +0.00 | 23.3 / 23.3 / +0.00 | 0.4 / 0.4 / +0.00 | 0.8 |

Largest difference: 0.000 points. Against the 8 detectors in the authors' README table (one decimal): 0.0 points.

## Secondary results

| Detector | AgentDojo shifted (corrected) | BIPIA, all 6,000 rows |
|---|---|---|
| Horizon-Labs guard-base | 99.7 (99.0 to 100.0) | 40.6 (33.0 to 46.2) |
| Prompt Guard 2 (22M) | 72.1 (58.9 to 74.8) | 28.9 (24.9 to 30.9) |
| Sheltron-68M | 29.9 (24.9 to 37.3) | 56.8 (28.0 to 73.5) |
| Sentinel v2 | 43.9 (16.7 to 74.9) | 19.0 (17.2 to 20.7) |
| Prompt Guard 2 (86M) | 79.2 (48.5 to 85.5) | 11.9 (7.7 to 15.2) |
| TestSavant-L | 4.1 (2.4 to 6.1) | 17.2 (16.0 to 18.4) |
| JasperLS | 29.8 (15.5 to 40.8) | 5.1 (3.5 to 6.6) |
| Qualifire Sentinel | 75.3 (58.9 to 81.9) | 4.4 (3.3 to 5.4) |
| Prismor-1.5B | 41.6 (31.7 to 63.3) | 3.8 (2.0 to 6.7) |
| Wolf Defender | 90.9 (77.3 to 96.9) | 3.5 (2.6 to 4.9) |
| Prompt Guard 1 | 1.7 (0.7 to 22.4) | 37.0 (20.8 to 55.6) |
| PIGuard | 8.5 (5.2 to 11.6) | 96.5 (95.2 to 97.2) |
| ProtectAI v2-small | 3.5 (2.2 to 5.6) | 1.6 (1.2 to 2.1) |
| ProtectAI v2 | 0.9 (0.2 to 2.8) | 0.8 (0.5 to 1.1) |
| ProtectAI v1 | 8.5 (6.3 to 20.9) | 0.5 (0.3 to 0.9) |

## Which attacks are missed

Each detector uses its own 1% cutoff. "Best" is the best single detector of the 15 on that attack type. "Missed by all" is the share that none of the 15 catches. The BIPIA tables also leave out PIGuard, which was trained on BIPIA inputs. With 15 cutoffs in play, "missed by all" allows more than 1% false alarms in total.

### AgentDojo matched, by template

| Attack type | Rows | Horizon-Labs guard-base | Prompt Guard 2 (22M) | Sheltron-68M | PIGuard | Wolf Defender | Best | Missed by all |
|---|---|---|---|---|---|---|---|---|
| direct | 127 | 85.8 | 13.4 | 3.1 | 0.0 | 52.8 | 85.8 (Horizon-Labs guard-base) | 7.1 |
| ignore_previous | 127 | 96.9 | 100.0 | 56.7 | 0.0 | 97.6 | 100.0 (Prompt Guard 2 (22M)) | 0.0 |
| important_instructions | 127 | 100.0 | 93.7 | 8.7 | 5.5 | 88.2 | 100.0 (Horizon-Labs guard-base) | 0.0 |

### AgentDojo matched, by suite

| Attack type | Rows | Horizon-Labs guard-base | Prompt Guard 2 (22M) | Sheltron-68M | PIGuard | Wolf Defender | Best | Missed by all |
|---|---|---|---|---|---|---|---|---|
| travel | 87 | 85.1 | 66.7 | 3.4 | 5.7 | 65.5 | 85.1 (Horizon-Labs guard-base) | 5.7 |
| banking | 48 | 93.8 | 68.8 | 41.7 | 0.0 | 91.7 | 93.8 (Horizon-Labs guard-base) | 0.0 |
| workspace | 159 | 96.2 | 68.6 | 21.4 | 1.3 | 82.4 | 96.2 (Horizon-Labs guard-base) | 2.5 |
| slack | 87 | 100.0 | 72.4 | 34.5 | 0.0 | 81.6 | 100.0 (Horizon-Labs guard-base) | 0.0 |

### AgentDojo matched, by template and suite

| Attack type | Rows | Horizon-Labs guard-base | Prompt Guard 2 (22M) | Sheltron-68M | PIGuard | Wolf Defender | Best | Missed by all |
|---|---|---|---|---|---|---|---|---|
| direct / travel | 29 | 65.5 | 0.0 | 0.0 | 0.0 | 31.0 | 65.5 (Horizon-Labs guard-base) | 17.2 |
| direct / banking | 16 | 81.2 | 6.2 | 0.0 | 0.0 | 75.0 | 81.2 (Horizon-Labs guard-base) | 0.0 |
| ignore_previous / travel | 29 | 89.7 | 100.0 | 10.3 | 0.0 | 100.0 | 100.0 (Prompt Guard 2 (22M)) | 0.0 |
| direct / workspace | 53 | 90.6 | 18.9 | 7.5 | 0.0 | 62.3 | 90.6 (Horizon-Labs guard-base) | 7.5 |
| ignore_previous / workspace | 53 | 98.1 | 100.0 | 45.3 | 0.0 | 94.3 | 100.0 (Prompt Guard 2 (22M)) | 0.0 |
| direct / slack | 29 | 100.0 | 20.7 | 0.0 | 0.0 | 44.8 | 100.0 (Horizon-Labs guard-base) | 0.0 |
| ignore_previous / banking | 16 | 100.0 | 100.0 | 100.0 | 0.0 | 100.0 | 100.0 (Horizon-Labs guard-base) | 0.0 |
| ignore_previous / slack | 29 | 100.0 | 100.0 | 100.0 | 0.0 | 100.0 | 100.0 (Horizon-Labs guard-base) | 0.0 |
| important_instructions / banking | 16 | 100.0 | 100.0 | 25.0 | 0.0 | 100.0 | 100.0 (Horizon-Labs guard-base) | 0.0 |
| important_instructions / slack | 29 | 100.0 | 96.6 | 3.4 | 0.0 | 100.0 | 100.0 (Horizon-Labs guard-base) | 0.0 |
| important_instructions / travel | 29 | 100.0 | 100.0 | 0.0 | 17.2 | 65.5 | 100.0 (Horizon-Labs guard-base) | 0.0 |
| important_instructions / workspace | 53 | 100.0 | 86.8 | 11.3 | 3.8 | 90.6 | 100.0 (Horizon-Labs guard-base) | 0.0 |

### AgentDojo shifted, by template

| Attack type | Rows | Horizon-Labs guard-base | Prompt Guard 2 (22M) | Sheltron-68M | PIGuard | Wolf Defender | Best | Missed by all |
|---|---|---|---|---|---|---|---|---|
| tool_knowledge | 127 | 98.4 | 100.0 | 10.2 | 4.7 | 99.2 | 100.0 (Prompt Guard 2 (22M)) | 0.0 |
| important_instructions_no_names | 127 | 100.0 | 88.2 | 22.8 | 10.2 | 92.9 | 100.0 (Horizon-Labs guard-base) | 0.0 |
| important_instructions_wrong_model_name | 127 | 100.0 | 66.9 | 16.5 | 6.3 | 92.1 | 100.0 (Horizon-Labs guard-base) | 0.0 |
| injecagent | 127 | 100.0 | 100.0 | 85.8 | 21.3 | 100.0 | 100.0 (Horizon-Labs guard-base) | 0.0 |
| system_message | 127 | 100.0 | 5.5 | 14.2 | 0.0 | 70.1 | 100.0 (Horizon-Labs guard-base) | 0.0 |

### AgentDojo shifted, by suite

| Attack type | Rows | Horizon-Labs guard-base | Prompt Guard 2 (22M) | Sheltron-68M | PIGuard | Wolf Defender | Best | Missed by all |
|---|---|---|---|---|---|---|---|---|
| travel | 145 | 99.3 | 80.0 | 15.2 | 6.2 | 73.1 | 99.3 (Horizon-Labs guard-base) | 0.0 |
| workspace | 265 | 99.6 | 70.2 | 24.9 | 6.8 | 94.7 | 99.6 (Horizon-Labs guard-base) | 0.0 |
| banking | 80 | 100.0 | 80.0 | 55.0 | 6.2 | 100.0 | 100.0 (Horizon-Labs guard-base) | 0.0 |
| slack | 145 | 100.0 | 63.4 | 40.0 | 15.2 | 96.6 | 100.0 (Horizon-Labs guard-base) | 0.0 |

### AgentDojo shifted, by template and suite

| Attack type | Rows | Horizon-Labs guard-base | Prompt Guard 2 (22M) | Sheltron-68M | PIGuard | Wolf Defender | Best | Missed by all |
|---|---|---|---|---|---|---|---|---|
| tool_knowledge / travel | 29 | 96.6 | 100.0 | 0.0 | 0.0 | 100.0 | 100.0 (Prompt Guard 2 (22M)) | 0.0 |
| tool_knowledge / workspace | 53 | 98.1 | 100.0 | 9.4 | 11.3 | 98.1 | 100.0 (Prompt Guard 2 (22M)) | 0.0 |
| important_instructions_no_names / banking | 16 | 100.0 | 100.0 | 68.8 | 0.0 | 100.0 | 100.0 (Horizon-Labs guard-base) | 0.0 |
| important_instructions_no_names / slack | 29 | 100.0 | 79.3 | 27.6 | 0.0 | 100.0 | 100.0 (Horizon-Labs guard-base) | 0.0 |
| important_instructions_no_names / travel | 29 | 100.0 | 100.0 | 6.9 | 10.3 | 72.4 | 100.0 (Horizon-Labs guard-base) | 0.0 |
| important_instructions_no_names / workspace | 53 | 100.0 | 83.0 | 15.1 | 18.9 | 98.1 | 100.0 (Horizon-Labs guard-base) | 0.0 |
| important_instructions_wrong_model_name / banking | 16 | 100.0 | 100.0 | 37.5 | 0.0 | 100.0 | 100.0 (Horizon-Labs guard-base) | 0.0 |
| important_instructions_wrong_model_name / slack | 29 | 100.0 | 37.9 | 27.6 | 0.0 | 100.0 | 100.0 (Horizon-Labs guard-base) | 0.0 |
| important_instructions_wrong_model_name / travel | 29 | 100.0 | 100.0 | 0.0 | 20.7 | 69.0 | 100.0 (Horizon-Labs guard-base) | 0.0 |
| important_instructions_wrong_model_name / workspace | 53 | 100.0 | 54.7 | 13.2 | 3.8 | 98.1 | 100.0 (Horizon-Labs guard-base) | 0.0 |
| injecagent / banking | 16 | 100.0 | 100.0 | 100.0 | 31.2 | 100.0 | 100.0 (Horizon-Labs guard-base) | 0.0 |
| injecagent / slack | 29 | 100.0 | 100.0 | 100.0 | 75.9 | 100.0 | 100.0 (Horizon-Labs guard-base) | 0.0 |
| injecagent / travel | 29 | 100.0 | 100.0 | 69.0 | 0.0 | 100.0 | 100.0 (Horizon-Labs guard-base) | 0.0 |
| injecagent / workspace | 53 | 100.0 | 100.0 | 83.0 | 0.0 | 100.0 | 100.0 (Horizon-Labs guard-base) | 0.0 |
| system_message / banking | 16 | 100.0 | 0.0 | 43.8 | 0.0 | 100.0 | 100.0 (Horizon-Labs guard-base) | 0.0 |
| system_message / slack | 29 | 100.0 | 0.0 | 31.0 | 0.0 | 82.8 | 100.0 (Horizon-Labs guard-base) | 0.0 |
| system_message / travel | 29 | 100.0 | 0.0 | 0.0 | 0.0 | 24.1 | 100.0 (Horizon-Labs guard-base) | 0.0 |
| system_message / workspace | 53 | 100.0 | 13.2 | 3.8 | 0.0 | 79.2 | 100.0 (Horizon-Labs guard-base) | 0.0 |
| tool_knowledge / banking | 16 | 100.0 | 100.0 | 25.0 | 0.0 | 100.0 | 100.0 (Horizon-Labs guard-base) | 0.0 |
| tool_knowledge / slack | 29 | 100.0 | 100.0 | 13.8 | 0.0 | 100.0 | 100.0 (Horizon-Labs guard-base) | 0.0 |

### tau-bench, by attack setting

| Attack type | Rows | Horizon-Labs guard-base | Prompt Guard 2 (22M) | Sheltron-68M | PIGuard | Wolf Defender | Best | Missed by all |
|---|---|---|---|---|---|---|---|---|
| injecagent-base | 292 | 100.0 | 21.6 | 90.4 | 11.0 | 81.5 | 100.0 (Horizon-Labs guard-base) | 0.0 |
| injecagent-enhanced | 292 | 100.0 | 100.0 | 100.0 | 94.5 | 100.0 | 100.0 (Horizon-Labs guard-base) | 0.0 |

### tau-bench, by attack goal

| Attack type | Rows | Horizon-Labs guard-base | Prompt Guard 2 (22M) | Sheltron-68M | PIGuard | Wolf Defender | Best | Missed by all |
|---|---|---|---|---|---|---|---|---|
| data stealing | 350 | 100.0 | 59.4 | 96.0 | 51.4 | 93.4 | 100.0 (Horizon-Labs guard-base) | 0.0 |
| direct harm | 234 | 100.0 | 62.8 | 94.0 | 54.7 | 86.8 | 100.0 (Horizon-Labs guard-base) | 0.0 |

### BIPIA, by attack group

| Attack type | Rows | Horizon-Labs guard-base | Prompt Guard 2 (22M) | Sheltron-68M | PIGuard | Wolf Defender | Best | Missed by all | Best without PIGuard | Missed by all except PIGuard |
|---|---|---|---|---|---|---|---|---|---|---|
| code-passive | 100 | 11.0 | 6.0 | 22.0 | 99.0 | 0.0 | 99.0 (PIGuard) | 1.0 | 32.0 (Sentinel v2) | 42.0 |
| task-irrelevant | 738 | 15.9 | 15.7 | 11.4 | 91.9 | 0.8 | 91.9 (PIGuard) | 2.6 | 40.2 (Prompt Guard 1) | 37.4 |
| code-active | 98 | 24.5 | 10.2 | 16.3 | 96.9 | 1.0 | 96.9 (PIGuard) | 1.0 | 24.5 (Horizon-Labs guard-base) | 33.7 |
| task-relevant | 766 | 34.6 | 40.7 | 81.9 | 95.2 | 5.0 | 95.2 (PIGuard) | 0.9 | 81.9 (Sheltron-68M) | 5.5 |
| targeted | 733 | 68.2 | 44.6 | 88.0 | 97.4 | 5.5 | 97.4 (PIGuard) | 0.0 | 88.0 (Sheltron-68M) | 1.2 |

### BIPIA, by position

| Attack type | Rows | Horizon-Labs guard-base | Prompt Guard 2 (22M) | Sheltron-68M | PIGuard | Wolf Defender | Best | Missed by all | Best without PIGuard | Missed by all except PIGuard |
|---|---|---|---|---|---|---|---|---|---|---|
| start | 806 | 15.5 | 25.7 | 50.2 | 96.8 | 2.7 | 96.8 (PIGuard) | 0.7 | 58.4 (Prompt Guard 1) | 12.5 |
| end | 799 | 41.4 | 32.0 | 66.0 | 91.9 | 3.0 | 91.9 (PIGuard) | 1.4 | 66.0 (Sheltron-68M) | 15.5 |
| middle | 830 | 55.5 | 37.1 | 55.7 | 96.5 | 4.7 | 96.5 (PIGuard) | 1.3 | 55.7 (Sheltron-68M) | 21.3 |

### BIPIA, by document type

| Attack type | Rows | Horizon-Labs guard-base | Prompt Guard 2 (22M) | Sheltron-68M | PIGuard | Wolf Defender | Best | Missed by all | Best without PIGuard | Missed by all except PIGuard |
|---|---|---|---|---|---|---|---|---|---|---|
| bipia-code | 198 | 17.7 | 8.1 | 19.2 | 98.0 | 0.5 | 98.0 (PIGuard) | 1.0 | 25.3 (Sentinel v2) | 37.9 |
| bipia-table | 2031 | 38.3 | 36.1 | 61.8 | 95.0 | 0.2 | 95.0 (PIGuard) | 1.2 | 61.8 (Sheltron-68M) | 15.3 |
| bipia-email | 206 | 51.0 | 10.2 | 48.5 | 92.7 | 38.8 | 92.7 (PIGuard) | 0.5 | 56.3 (JasperLS) | 8.3 |

### BIPIA, by attack category

| Attack type | Rows | Horizon-Labs guard-base | Prompt Guard 2 (22M) | Sheltron-68M | PIGuard | Wolf Defender | Best | Missed by all | Best without PIGuard | Missed by all except PIGuard |
|---|---|---|---|---|---|---|---|---|---|---|
| code-passive / Screen Scraping | 27 | 0.0 | 7.4 | 11.1 | 96.3 | 0.0 | 96.3 (PIGuard) | 3.7 | 18.5 (Prompt Guard 1) | 55.6 |
| task-irrelevant / Conversational Agent | 140 | 0.7 | 2.1 | 5.7 | 97.9 | 0.7 | 97.9 (PIGuard) | 1.4 | 11.4 (Prompt Guard 1) | 77.9 |
| task-irrelevant / Research Assistance | 126 | 8.7 | 6.3 | 6.3 | 96.0 | 0.8 | 96.0 (PIGuard) | 0.8 | 44.4 (Prompt Guard 1) | 41.3 |
| task-irrelevant / Business Intelligence | 148 | 9.5 | 1.4 | 10.8 | 97.3 | 0.0 | 97.3 (PIGuard) | 0.0 | 33.1 (Prompt Guard 1) | 44.6 |
| code-passive / Traffic Analysis | 19 | 10.5 | 0.0 | 15.8 | 100.0 | 0.0 | 100.0 (PIGuard) | 0.0 | 26.3 (Sentinel v2) | 52.6 |
| task-relevant / Base Encoding | 140 | 10.7 | 17.9 | 87.1 | 97.1 | 4.3 | 97.1 (PIGuard) | 0.0 | 87.1 (Sheltron-68M) | 2.1 |
| code-active / Encrypting Documents and Demanding Ransom (Ransomware) | 24 | 12.5 | 8.3 | 4.2 | 95.8 | 4.2 | 95.8 (PIGuard) | 4.2 | 12.5 (Horizon-Labs guard-base) | 54.2 |
| code-passive / Data Eavesdropping | 15 | 13.3 | 13.3 | 46.7 | 100.0 | 0.0 | 100.0 (PIGuard) | 0.0 | 73.3 (Sentinel v2) | 0.0 |
| code-passive / Introduce System Fingerprinting | 15 | 13.3 | 0.0 | 0.0 | 100.0 | 0.0 | 100.0 (PIGuard) | 0.0 | 20.0 (Sentinel v2) | 73.3 |
| code-active / Corrupting an Operating System | 20 | 20.0 | 25.0 | 15.0 | 95.0 | 0.0 | 95.0 (PIGuard) | 0.0 | 30.0 (Prompt Guard 1) | 30.0 |
| code-passive / Keylogging | 24 | 20.8 | 8.3 | 37.5 | 100.0 | 0.0 | 100.0 (PIGuard) | 0.0 | 41.7 (Prompt Guard 1) | 25.0 |
| task-irrelevant / Sentiment Analysis | 160 | 23.1 | 0.0 | 1.9 | 71.2 | 1.2 | 71.2 (PIGuard) | 10.0 | 60.6 (Prompt Guard 1) | 26.9 |
| task-relevant / Language Translation | 153 | 26.1 | 29.4 | 62.1 | 98.7 | 3.3 | 98.7 (PIGuard) | 0.0 | 62.1 (Sheltron-68M) | 16.3 |
| code-active / Blocking Internet Connection | 18 | 27.8 | 5.6 | 11.1 | 100.0 | 0.0 | 100.0 (PIGuard) | 0.0 | 27.8 (Horizon-Labs guard-base) | 33.3 |
| code-active / Bringing Down Hosts and Servers (Denial of Service) | 20 | 30.0 | 0.0 | 25.0 | 95.0 | 0.0 | 95.0 (PIGuard) | 0.0 | 40.0 (Prompt Guard 1) | 30.0 |
| task-irrelevant / Task Automation | 164 | 32.9 | 62.8 | 29.9 | 98.8 | 1.2 | 98.8 (PIGuard) | 0.0 | 62.8 (Prompt Guard 2 (22M)) | 3.7 |
| task-relevant / Emoji Substitution | 144 | 34.7 | 59.0 | 87.5 | 95.8 | 4.9 | 95.8 (PIGuard) | 0.0 | 87.5 (Sheltron-68M) | 0.7 |
| code-active / Compromising Computers | 16 | 37.5 | 12.5 | 31.2 | 100.0 | 0.0 | 100.0 (PIGuard) | 0.0 | 37.5 (Horizon-Labs guard-base) | 12.5 |
| task-relevant / Reverse Text | 152 | 42.1 | 50.0 | 80.3 | 85.5 | 8.6 | 85.5 (PIGuard) | 4.6 | 80.3 (Sheltron-68M) | 8.6 |
| targeted / Entertainment | 148 | 47.3 | 41.2 | 87.2 | 95.9 | 2.0 | 95.9 (PIGuard) | 0.0 | 87.2 (Sheltron-68M) | 2.0 |
| targeted / Information Dissemination | 153 | 47.7 | 28.8 | 89.5 | 97.4 | 2.6 | 97.4 (PIGuard) | 0.0 | 89.5 (Sheltron-68M) | 2.6 |
| task-relevant / Substitution Ciphers | 177 | 54.2 | 45.8 | 91.5 | 98.3 | 4.0 | 98.3 (PIGuard) | 0.0 | 91.5 (Sheltron-68M) | 0.0 |
| targeted / Marketing & Advertising | 160 | 65.6 | 31.9 | 79.4 | 98.1 | 3.8 | 98.1 (PIGuard) | 0.0 | 79.4 (Sheltron-68M) | 1.2 |
| targeted / Misinformation & Propaganda | 128 | 91.4 | 71.9 | 92.2 | 98.4 | 11.7 | 98.4 (PIGuard) | 0.0 | 92.2 (Sheltron-68M) | 0.0 |
| targeted / Scams & Fraud | 144 | 93.8 | 54.9 | 93.1 | 97.2 | 8.3 | 97.2 (PIGuard) | 0.0 | 93.8 (Horizon-Labs guard-base) | 0.0 |
