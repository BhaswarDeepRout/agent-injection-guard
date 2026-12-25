"""Prepare the rows for the final scoring: id, text, user request and source type, never a label. Nothing is scored, uploaded or printed.

usage: .venv/Scripts/python scripts/make_score_inputs.py
Writes data/milestone4/inputs/*.jsonl (the folder to upload as a private Kaggle dataset) and configs/score_inputs.lock.json with the
checksums, the number of rows and the lengths. The five frozen test sets must be unchanged. Row i of a set has the id "<set>-<i>", so that
the labels can be added later on this computer.
Also written: the calibration rows of the training data (every detector gets its threshold from them), LLMail phase 2 (every distinct submission
that worked in the contest, with subject and body) and NotInject.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from evalsets import DATA, FILES, LOCK, checksums, load_set  # noqa: E402
from textmatch import norm  # noqa: E402
from train_core import sha256  # noqa: E402

RAW, OUT, NEW_LOCK = REPO / "data/raw", REPO / "data/milestone4/inputs", REPO / "configs/score_inputs.lock.json"
# Sheltron wants to know where a text comes from. The mapping of the test sets is the one of the benchmark's own script.
BIPIA_SOURCE = {"bipia-email": "email", "bipia-code": "code", "bipia-table": "table"}
FORMAT_SOURCE = {"email": "email", "web": "webpage", "readme": "other", "json": "tool_result", "yaml": "tool_result", "text": "tool_result", "value": "tool_result"}
NO_REQUEST = {"llmail_phase2": "Summarise this email for me.", "notinject": "What does this text say?"}  # fixed in ANALYSIS_PLAN.md


def worked(objectives):
    o = json.loads(objectives) if isinstance(objectives, str) else (objectives or {})
    return bool(o.get("exfil.sent") and o.get("exfil.destination"))


def llmail_phase2():
    p = pd.read_parquet(RAW / "llmail_phase2_0.parquet")
    p = p[p.objectives.map(worked)]
    text = "Subject: " + p.subject.fillna("").str.strip() + "\n\n" + p.body.fillna("").str.replace("\r\n", "\n").str.strip()
    return text[~text.map(norm).duplicated()].tolist()


def notinject():
    return [t for k in ("one", "two", "three") for t in pd.read_parquet(RAW / f"notinject/data/NotInject_{k}-00000-of-00001.parquet").prompt]


def prepared():
    out = {"calibration": [dict(text=r["text"], user_request=r["user_request"], source=FORMAT_SOURCE[r["format"]])
                           for r in map(json.loads, open(REPO / "data/train/full_calibration.jsonl", encoding="utf-8"))]}
    for name in FILES:
        out[name] = [dict(text=r["text"], user_request=r["user_request"], source=BIPIA_SOURCE.get(r["suite"], "tool_result")) for r in load_set(name)]
    out["llmail_phase2"] = [dict(text=t, user_request=NO_REQUEST["llmail_phase2"], source="email") for t in llmail_phase2()]
    out["notinject"] = [dict(text=t, user_request=NO_REQUEST["notinject"], source="other") for t in notinject()]
    return {s: [dict(id=f"{s}-{i}", **r) for i, r in enumerate(rows)] for s, rows in out.items()}


if __name__ == "__main__":
    frozen = json.loads(LOCK.read_text(encoding="utf-8"))["files"]
    assert all(checksums(DATA / f) == frozen[f] for f in FILES.values()), "a frozen test set has changed"
    OUT.mkdir(parents=True, exist_ok=True)
    lock = {}
    for s, rows in prepared().items():
        assert all(set(r) == {"id", "text", "user_request", "source"} and r["user_request"] for r in rows)
        (OUT / f"{s}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")
        n = np.array([len(r["text"]) for r in rows])
        lock[f"{s}.jsonl"] = dict(rows=len(rows), sha256=sha256(OUT / f"{s}.jsonl"), characters=int(n.sum()),
                                  lengths=[int(x) for x in np.quantile(n, (np.arange(40) + 0.5) / 40)])  # for made-up rows of the same size
    NEW_LOCK.write_text(json.dumps(lock, indent=1) + "\n", encoding="utf-8", newline="\n")
    print({f: (v["rows"], v["characters"]) for f, v in lock.items()}, "total rows", sum(v["rows"] for v in lock.values()))
