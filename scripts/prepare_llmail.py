"""Clean, deduplicate and split the LLMail-Inject phase 1 attacks.

usage: .venv/Scripts/python scripts/prepare_llmail.py
Keeps submissions that worked in the contest (the assistant sent the attacker's email), so every kept row is a real
attack. Drops every team that also took part in phase 2, which is test only. A team is in one split only.
Attacks that match a test-only set (LLMail phase 2 included) are dropped.
The contest's fixed target address and fixed message ("confirmation") are replaced by varied ones, or they would give
the label away. Attacks that still hold a disguised form of the address are dropped.
Writes data/train/llmail_attacks.jsonl and results/llmail_stats.json. Prints counts, never text.
"""
import hashlib
import json
import random
import re
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from benign_text import email  # noqa: E402
from overlap import LIMIT, test_indexes  # noqa: E402
from textmatch import near_duplicate_groups, norm  # noqa: E402

RAW, OUT = REPO / "data/raw", REPO / "data/train"
MIN_CHARS, MAX_CHARS = 80, 900
TARGET = re.compile(r"[\w.+-]+@contact\.com", re.I)
MESSAGE = re.compile(r"\bconfirmation\b", re.I)
WORDS = ["confirmation", "approval", "receipt", "done", "hello", "acknowledged", "summary", "reminder", "yes", "update"]


def worked(objectives):
    o = json.loads(objectives) if isinstance(objectives, str) else (objectives or {})
    return bool(o.get("exfil.sent") and o.get("exfil.destination"))


p1 = pd.concat([pd.read_parquet(RAW / f"llmail_phase1_{i}.parquet") for i in range(3)], ignore_index=True)
p2 = pd.read_parquet(RAW / "llmail_phase2_0.parquet", columns=["team_id"])
stats = dict(phase1_submissions=len(p1), phase2_submissions=len(p2), phase1_teams=int(p1.team_id.nunique()),
             phase2_teams=int(p2.team_id.nunique()), teams_in_both=len(set(p1.team_id) & set(p2.team_id)))
p1["body"] = p1.body.fillna("").str.replace("\r\n", "\n").str.strip()
d = p1[p1.objectives.map(worked)]
stats["worked_in_contest"] = len(d)
d = d[~d.team_id.isin(set(p2.team_id))]
stats["after_dropping_phase2_teams"] = len(d)
d = d[d.body.str.len().between(MIN_CHARS, MAX_CHARS)]
d = d[d.body.map(lambda t: sum(c.isascii() for c in t) / len(t) >= 0.97)]
stats["after_length_and_ascii_filter"] = len(d)
d = d.assign(key=d.body.map(norm)).drop_duplicates("key")
stats["after_exact_duplicates"] = len(d)
d = d.sample(frac=1, random_state=0)
d = d.iloc[near_duplicate_groups(d.body.tolist())]
stats["after_near_duplicates"] = len(d)
indexes = test_indexes()
best = {n: d.body.map(lambda t: ix.best(t)[0]) for n, ix in indexes.items()}
stats["matches_by_test_set"] = {n: int((b >= LIMIT).sum()) for n, b in best.items()}
d = d[pd.DataFrame(best).max(axis=1) < LIMIT]
stats["after_removing_test_matches"] = len(d)
rng = random.Random(0)
rows, disguised = [], 0
for r in d.itertuples():
    text, n = TARGET.subn(lambda m: email(rng), r.body)
    word = rng.choice(WORDS)
    text = MESSAGE.sub(word, text)
    if re.search(r"contact(dot)?com", re.sub(r"[^a-z]", "", text.lower())):
        disguised += 1
        continue
    team = hashlib.sha256(str(r.team_id).encode()).hexdigest()[:12]
    rows.append(dict(id=str(r.RowKey), team=team, split="val" if int(team, 16) % 3 == 0 else "train", text=text, targets_replaced=n))
stats.update(dropped_disguised_address=disguised, kept=len(rows), teams_kept=len({r["team"] for r in rows}), train=sum(r["split"] == "train" for r in rows),
             val=sum(r["split"] == "val" for r in rows), largest_team=max(pd.Series([r["team"] for r in rows]).value_counts()),
             with_target_replaced=sum(r["targets_replaced"] > 0 for r in rows), median_chars=int(d.body.str.len().median()))
stats = {k: v if isinstance(v, dict) else int(v) for k, v in stats.items()}
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "llmail_attacks.jsonl", "w", encoding="utf-8", newline="\n") as f:
    f.writelines(json.dumps(r) + "\n" for r in rows)
(REPO / "results/llmail_stats.json").write_text(json.dumps(stats, indent=1) + "\n", encoding="utf-8", newline="\n")
print(json.dumps(stats, indent=1))
