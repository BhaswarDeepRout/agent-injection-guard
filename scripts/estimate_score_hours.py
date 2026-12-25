"""Rough GPU time for the final scoring, from text lengths only. The notebook's test run replaces it with a measured one.

usage: .venv/Scripts/python scripts/estimate_score_hours.py
Basis: the speed of ModernBERT-base in half precision on a T4, measured in the training test run (results/milestone3_test_run.json). Tokens are
estimated from characters. The baselines run in full precision, which is assumed to be slower by the factors below, and time grows with the parameters.
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import score_core as core  # noqa: E402

CHARS = 3.6  # characters per token, assumed
MILLIONS = dict(ours=149, horizon=307, promptguard2_22m=71, promptguard2_86m=279, sheltron=68, piguard=184)  # parameters from file sizes. Word tables count too, so this errs on the high side
SLOWER = dict(fast=2.0, middle=3.5, slow=7.0)  # full precision and another architecture, against ModernBERT in half precision

lock = json.loads((REPO / "configs/score_inputs.lock.json").read_text(encoding="utf-8"))
lengths = {f: np.array(v["lengths"]) / CHARS for f, v in lock.items()}
run = json.loads((REPO / "results/milestone3_test_run.json").read_text(encoding="utf-8"))["runs"]["A_seed0"]
windows_per_second = run["speed"]["eval_windows"] / run["speed"]["eval_seconds"]
per_window = float(np.mean(np.minimum(lengths["calibration.jsonl"], 510)))  # the validation rows have the lengths of the calibration rows
tokens_per_second = windows_per_second * per_window


def tokens(spec):
    total = 0.0
    for f, v in lock.items():
        n = lengths[f] + 2
        if spec["kind"] == "ours":
            n = np.where(n > 512, n * 512 / 384, n)
        elif spec["kind"] == "first":
            n = np.minimum(n, spec["max_length"])
        elif spec["kind"] == "sheltron":
            n = np.where(n > 1024, n * 1024 / 768, n)
        else:
            n = np.where(n > spec["max_length"], n * spec["max_length"] / (spec["max_length"] - spec["overlap"]), n)
        total += float(n.mean()) * v["rows"]
    return total


hours = {}
for name in core.ORDER:
    spec = core.DETECTORS[name]
    size = MILLIONS["ours" if spec["kind"] == "ours" else next(k for k in MILLIONS if name.startswith(k))] / MILLIONS["ours"]
    base = tokens(spec) * size / tokens_per_second / 3600
    hours[name] = {k: round((base if spec["kind"] == "ours" else base * x) * (1.5 if k == "slow" else 1) + 1.5 / 60, 3) for k, x in SLOWER.items()}  # 1.5 minutes to load


def session(k, gpus):
    load = [0.0] * gpus
    for h in hours.values():
        load[load.index(min(load))] += h[k]
    return round(max(load), 2)


out = dict(rows=sum(v["rows"] for v in lock.values()), tokens_per_second_measured=round(tokens_per_second), assumed_slowdown_of_baselines=SLOWER, hours_per_detector=hours,
           session_hours_two_t4={k: session(k, 2) for k in SLOWER}, session_hours_one_t4={k: session(k, 1) for k in SLOWER})
(REPO / "results/milestone4_gpu_estimate.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
print(json.dumps(out))
