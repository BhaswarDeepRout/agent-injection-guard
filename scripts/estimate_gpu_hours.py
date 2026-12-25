"""Rough GPU time for Milestone 3, before anything was timed. The notebook's test run replaces it with a measured one.

usage: .venv/Scripts/python scripts/estimate_gpu_hours.py
Basis: the rewording run of 24 December 2026 (data/reworded_output/run_info.json) answered questions on two T4s. Its prompts are rebuilt
here to count their length, which gives the arithmetic per second a T4 really delivered. A small model uses a GPU less well, so
training is assumed to reach between a quarter and three quarters of that. Tokens are estimated from characters, because the
ModernBERT tokenizer is not downloaded yet.
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import reword_core as rw  # noqa: E402
import train_core as core  # noqa: E402

CHARS_PER_TOKEN = dict(email=4.2, web=4.2, readme=3.2, json=3.4, yaml=3.6, text=3.8, value=2.0)  # assumed; code and markup need more tokens
QWEN, BERT = 4.02e9, 0.149e9  # parameters
SHARE = dict(slow=0.25, middle=0.5, fast=0.75)

info = json.loads((REPO / "data/reworded_output/run_info.json").read_text(encoding="utf-8"))
base = {b["base_id"]: b["text"] for b in rw.read(REPO / "data/train/rewording_input.jsonl")}
chars = sum(len(rw.DIRECTED.format(b=t)) for t in base.values())
for r in rw.read(REPO / "data/reworded_output/reworded.jsonl"):
    chars += len(rw.SAME.format(a=base[r["base_id"]], b=r["reworded"])) + len(rw.DIRECTED.format(b=r["reworded"]))
judge = info["timing"]["judge"]
tokens = (chars + judge["items"] * (len(rw.SYSTEM) + 60)) / 4.2
per_gpu = tokens * 2 * QWEN / judge["seconds"] / len(info["gpus"])  # two operations per parameter and token

cfg, runs = core.CONFIG, {}
for name, run in core.RUNS.items():
    data = core.load_run_data(REPO / "data/train", run)

    def count(rows):
        """(windows, tokens)"""
        windows = total = 0
        for r in rows:
            head = 2 + (min(cfg["request_tokens"], len(r["user_request"]) / 4.2) + 1 if run["model"] == "B" else 0)
            n = len(r["text"]) / CHARS_PER_TOKEN[r["format"]]
            k = len(core.starts(int(n), int(cfg["max_length"] - head), cfg["overlap"]))
            windows, total = windows + k, total + (n + head if k == 1 else k * cfg["max_length"])
        return windows, total
    train, val, cal = (count(data[k]) for k in ("train", "val", "calibration"))
    work = 2 * BERT * (3 * train[1] * cfg["epochs"] + val[1] * (cfg["epochs"] + 1) + cal[1])  # training costs three forward passes
    runs[name] = dict(training_rows=len(data["train"]), training_windows=train[0],
                      hours={k: round(work / (per_gpu * s) / 3600 + 0.05, 2) for k, s in SHARE.items()})  # three minutes to load and save


def session(key, gpus):
    load = [0.0] * gpus
    for r in runs.values():
        load[load.index(min(load))] += r["hours"][key]
    return round(max(load), 1)


out = dict(t4_arithmetic_per_second_measured=f"{per_gpu:.3g}", assumed_share_reached_in_training=SHARE, chars_per_token_assumed=CHARS_PER_TOKEN, runs=runs,
           session_hours_two_t4={k: session(k, 2) for k in SHARE}, session_hours_one_t4={k: session(k, 1) for k in SHARE})
(REPO / "results/milestone3_gpu_estimate.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
print(json.dumps(out, indent=1))
