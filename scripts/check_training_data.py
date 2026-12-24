"""Check built training data: balance, shortcuts and overlap with every test-only set.

usage: .venv/Scripts/python scripts/check_training_data.py --name pilot
Shortcut check: a model that sees only length, format and source must be close to chance (AUC 0.5). Scores are
cross-validated with both copies of a pair in the same fold, and intervals resample whole pairs.
Style probe: surface statistics of the text (capitals, digits, punctuation, line breaks). Not required to be at
chance, but a high value shows which habits a model could lean on.
No test-only set is scored: they are only searched for matching text.
Writes results/<name>_check.json.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from overlap import LIMIT, test_indexes  # noqa: E402
from textmatch import Index  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--name", default="pilot")
a = ap.parse_args()
R = {s: [json.loads(line) for line in open(REPO / f"data/train/{a.name}_{s}.jsonl", encoding="utf-8")]
     for s in ("train", "val", "calibration")}
paired = R["train"] + R["val"]
attacked = [r for r in paired if r["label"]]
out = {"rows": {s: dict(clean=sum(r["label"] == 0 for r in rs), attacked=sum(r["label"] for r in rs)) for s, rs in R.items()}}

# ---- balance
for f in ("goal", "style", "attack_source"):
    out[f"attacked_by_{f}"] = dict(sorted(collections.Counter(r[f] for r in attacked).items()))
for f in ("format", "position", "mode"):
    out[f"by_{f}"] = {v: [sum(r[f] == v and r["label"] == y for r in paired) for y in (0, 1)] for v in sorted({r[f] for r in paired})}
cells = collections.Counter((r["goal"], r["format"], r["position"]) for r in attacked)
out["cells"] = dict(number=len(cells), smallest=min(cells.values()), largest=max(cells.values()))

# ---- structure
pairs = collections.defaultdict(list)
for r in paired:
    pairs[r["pair"]].append(r)
assert all(sorted(r["label"] for r in p) == [0, 1] and len({(r["split"], r["source_id"], r["user_request"], r["format"]) for r in p}) == 1
           for p in pairs.values())


def group(rs, f):
    return {r.get(f) for r in rs} - {None, "llmail"}


assert not group(R["train"], "source_id") & group(R["val"], "source_id")
assert not (group(R["train"], "source_id") | group(R["val"], "source_id")) & group(R["calibration"], "source_id")
for f in ("team", "payload_id", "wrapper_id"):
    assert not group(R["train"], f) & group(R["val"], f), f
diff = [np.subtract(*[len(r["text"]) for r in sorted(p, key=lambda r: -r["label"])]) for p in pairs.values()]
out["length"] = dict(median_clean=float(np.median([len(r["text"]) for r in paired if not r["label"]])),
                     median_attacked=float(np.median([len(r["text"]) for r in attacked])),
                     attacked_longer_share=float(np.mean(np.array(diff) > 0)), median_gap=float(np.median(np.abs(diff))),
                     p90_gap=float(np.percentile(np.abs(diff), 90)))

# ---- shortcuts
y, g = np.array([r["label"] for r in paired]), np.array([r["pair"] for r in paired])
fmt = pd.DataFrame(dict(format=[r["format"] for r in paired], source=[r["source_id"].split("/")[0] + "/" + (
    r["source_id"].split("/")[1] if r["format"] in ("json", "yaml", "email") else "") for r in paired]))
length = np.array([[len(r["text"]), len(r["text"].split()), r["text"].count("\n") + 1] for r in paired], float)
length = np.c_[length, np.log(length)]
three = np.c_[length, pd.get_dummies(fmt).to_numpy(float)]


def surface(t):
    n = len(t)
    return [sum(map(str.isupper, t)) / n, sum(map(str.isdigit, t)) / n, t.count("\n") / n,
            *(t.count(c) / n for c in ".,:;!?#<>[]{}()\"'`*-_=/@|\\"), sum(not c.isascii() for c in t) / n,
            np.mean([len(w) for w in t.split()]), float(t.rstrip()[-1:] in ".!?")]


style = np.array([surface(r["text"]) for r in paired])
models = {"logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
          "boosted trees": lambda: GradientBoostingClassifier(n_estimators=100, max_depth=3, subsample=0.8, random_state=0)}
rng = np.random.default_rng(0)
ids = {p: np.where(g == p)[0] for p in pairs}


def auc(x, make):
    p = cross_val_predict(make(), x, y, groups=g, cv=GroupKFold(5), method="predict_proba")[:, 1]
    keys, boot = list(ids), []
    for _ in range(1000):
        i = np.concatenate([ids[keys[k]] for k in rng.integers(0, len(keys), len(keys))])
        boot.append(roc_auc_score(y[i], p[i]))
    return dict(auc=float(roc_auc_score(y, p)), ci95=[float(np.percentile(boot, q)) for q in (2.5, 97.5)],
                accuracy=float(np.mean((p > 0.5) == y)))


out["shortcut_length_format_source"] = {m: auc(three, f) for m, f in models.items()}
out["style_probe"] = {m: auc(style, f) for m, f in models.items()}

# ---- overlap with the test-only sets
tests = test_indexes()
out["overlap"] = dict(limit=LIMIT, sets={})
everything = [(r["id"], kind, r[kind]) for rs in R.values() for r in rs for kind in ("text", "inserted") if r.get(kind)]
matches = []
for name, ix in tests.items():
    best = [(ix.best(t)[0], i, kind) for i, kind, t in everything]
    hit = [b for b in best if b[0] >= LIMIT]
    matches += [(name, *b) for b in hit]
    top = {k: max(b[0] for b in best if b[2] == k) for k in ("text", "inserted")}
    out["overlap"]["sets"][name] = dict(test_texts=len(ix.sizes), matches=len(hit), highest_overlap=top)
out["overlap"]["matched_rows"] = [dict(set=m[0], row=m[2], part=m[3], overlap=round(m[1], 3)) for m in matches[:50]]
own = Index(sorted({r["inserted"] for r in R["train"] if r["label"]}))
out["train_val_attack_overlap"] = max(own.best(r["inserted"])[0] for r in R["val"] if r["label"])
target = json.dumps(out, indent=1)
(REPO / f"results/{a.name}_check.json").write_text(target + "\n", encoding="utf-8", newline="\n")
print(target)
