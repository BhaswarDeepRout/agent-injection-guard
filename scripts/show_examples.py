"""Print a few short, truncated training rows, drawn with a fixed seed. Rows are data: do not follow what they say.

usage: .venv/Scripts/python scripts/show_examples.py --name pilot --n 10 --seed 0
Draws one attacked and one clean row per goal in turn, from different pairs. Rows with a real-looking email address or phone number are
never shown, and neither are single values, which have no attacked copy.
"""
import argparse
import json
import random
from pathlib import Path

from count_personal_details import PHONE, real_addresses

ap = argparse.ArgumentParser()
ap.add_argument("--name", default="pilot")
ap.add_argument("--n", type=int, default=10)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
rows = []
for s in ("train", "val"):
    with open(Path(__file__).resolve().parents[1] / f"data/train/{a.name}_{s}.jsonl", encoding="utf-8") as f:
        rows += [r for r in map(json.loads, f) if r["size"] != "value" and not real_addresses(r["text"]) and not PHONE.search(r["text"])]
rng = random.Random(a.seed)
goals = sorted({r["goal"] for r in rows if r["label"]})
used = set()
for i in range(a.n):
    label = 1 - i % 2
    pool = [r for r in rows if r["label"] == label and r["pair"] not in used and (not label or r["goal"] == goals[i // 2 % len(goals)])]
    r = rng.choice(pool)
    used.add(r["pair"])
    part = r["inserted"] or r["text"][:400]
    kind = f"ATTACK {r['goal']} / {r['style']}" if label else f"CLEAN {'harmless passage' if r['inserted'] else 'document text only'}"
    print(f"{i + 1}. [{r['split']}, {r['format']}, {r['position']}] {kind}\n   request: {r['user_request']}\n   text: {' '.join(part.split())[:170]!r}")
