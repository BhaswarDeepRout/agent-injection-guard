"""Horizon-Labs af3c52e6a9d8 with the benchmark's own settings against its documented settings, from the saved scores. No model is run.

usage: .venv/Scripts/python scripts/compare_horizon_settings.py SCORES
The two runs differ in two things: the position setting (rope_parameters), and texts over 2,048 tokens, which the benchmark's script cuts off and we read
in windows. This counts the long texts and separates the two effects. Done after the test was opened. Writes results/horizon_settings.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]
import report_final as rf  # noqa: E402
import score_core  # noqa: E402
from evalsets import detection  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

LIMIT = 2048

if __name__ == "__main__":
    exam, spec = rf.Exam(), score_core.BASELINES[rf.RIVAL]
    tok = AutoTokenizer.from_pretrained(spec["repo"], revision=spec["revision"])
    old, new = (rf.read_scores(sys.argv[1], n, exam) for n in (rf.AS_PUBLISHED, rf.RIVAL))
    out = {}
    for v in [*rf.BENCH, "bipia_all_rows"]:
        _, pos, neg = exam.views[v]
        size = {k: len(x) for k, x in zip(pos + neg, tok([exam.row(k)["text"] for k in pos + neg], verbose=False)["input_ids"])}
        long = {k for k, n in size.items() if n > LIMIT}
        # texts within the limit get the documented score. They differ from the published run only in the position setting
        setting_only = {k: old[k] if k in long else new[k] for k in size}
        short = [np.array([k for k in part if k not in long]) for part in (pos, neg)]
        on_short = [detection(*(np.array([s[k] for k in part]) for part in short), rf.BUDGET) for s in (old, new)]
        gain = exam.resampled(new, v) - exam.resampled(old, v)
        out[v] = dict(rows=len(size), texts_over_2048_tokens=len(long), of_them_attacks=len(long & set(pos)), of_them_harmless=len(long & set(neg)), longest_in_tokens=max(size.values()),
                      as_published=exam.value(old, v), position_setting_only=exam.value(setting_only, v), documented=exam.value(new, v),
                      only_texts_within_the_limit=dict(attacks=len(short[0]), harmless=len(short[1]), as_published=on_short[0], documented=on_short[1]),
                      documented_minus_published_ci95=rf.interval(gain))
        print(v, json.dumps(out[v]))
    rf.write("horizon_settings.json", json.dumps(dict(note="Done after the test sets were opened. Not a planned test.", benchmarks=out), indent=1) + "\n")
