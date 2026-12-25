"""Check built training data: balance, shortcuts and overlap with every test-only set.

usage: .venv/Scripts/python scripts/check_training_data.py --name pilot [--quick]
Shortcut check: a model that sees only length, format and source must be close to chance (AUC 0.5). Scores are
cross-validated with both copies of a pair in the same fold, and intervals resample whole pairs.
Style probe: surface statistics of the text (capitals, digits, punctuation, line breaks). Not required to be at
chance, but a high value shows which habits a model could lean on.
No test-only set is scored: they are only searched for matching text.
TF-IDF: a word model trained on the training rows and tested on the validation rows of this data.
Word rates: how often harmless passages and attacks use "the user", "assistant", "AI" and "model".
Lengths: short pairs (100 to 500 characters) have a punctuation limit of their own, 0.68, set on 25 December 2026 before any
result, because they have less ordinary text to dilute the inserted part. For normal and long pairs it stays at 0.62.
Single values (clean rows without an attacked copy) are counted and searched for overlap, and left out of everything else.
Limits: "limits" holds a pass or fail for each condition that was fixed before the reworded data was built.
Writes results/<name>_check.json. With --quick, only the word rates and the style probe are measured, and nothing is written.
"""
import argparse
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from attack_templates import attack_bank  # noqa: E402
from benign_text import BALANCED  # noqa: E402
from overlap import LIMIT, highest_overlaps, test_texts  # noqa: E402
from slots import is_filled  # noqa: E402
from textmatch import Index, words  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--name", default="pilot")
ap.add_argument("--quick", action="store_true")
a = ap.parse_args()
R = {s: [json.loads(line) for line in open(REPO / f"data/train/{a.name}_{s}.jsonl", encoding="utf-8")]
     for s in ("train", "val", "calibration")}
B = {s: [json.loads(line) for line in open(REPO / f"data/train/{a.name}_model_b_{s}.jsonl", encoding="utf-8")]
     for s in ("train", "val")}
values = {s: [r for r in rs if r["size"] == "value"] for s, rs in R.items()}
R_all, R = R, {s: [r for r in rs if r["size"] != "value"] for s, rs in R.items()}
paired = R["train"] + R["val"]
attacked = [r for r in paired if r["label"]]
out = {"rows": {s: dict(clean=sum(r["label"] == 0 for r in rs), attacked=sum(r["label"] for r in rs)) for s, rs in R.items()}}

# ---- lengths
BOUNDS = dict(short=(100, 500), normal=(501, 3999), long=(4000, 20000))


def spread(rs):
    n = [len(r["text"]) for r in rs]
    return dict(rows=len(n), **{k: int(np.percentile(n, q)) for k, q in (("shortest", 0), ("p5", 5), ("median", 50), ("p95", 95), ("longest", 100))}) if n else dict(rows=0)


out["lengths"] = {s: {k: dict(share=round(np.mean([r["size"] == k for r in rs]), 4), **spread([r for r in rs if r["size"] == k])) for k in BOUNDS} for s, rs in R.items()}
out["single_values"] = {s: dict(spread(rs), distinct=len({r["text"] for r in rs}), by_kind=dict(sorted(collections.Counter(r["source_id"].split("/")[1] for r in rs).items())))
                        for s, rs in values.items()}
for rs in R.values():
    assert all(BOUNDS[r["size"]][0] <= len(r["text"]) <= BOUNDS[r["size"]][1] for r in rs), "a text has the wrong length for its class"
for rs in values.values():
    assert all(len(r["text"]) < 60 and r["label"] == 0 and r["inserted"] is None for r in rs)
if len(paired) > 5000:
    assert all(abs(v["short"]["share"] - 0.2) < 0.01 and abs(v["long"]["share"] - 0.05) < 0.01 for v in out["lengths"].values()), "the mix of lengths is wrong"

# ---- balance
for f in ("goal", "style", "attack_source"):
    out[f"attacked_by_{f}"] = dict(sorted(collections.Counter(r[f] for r in attacked).items()))
for f in ("format", "position", "mode", "size"):
    out[f"by_{f}"] = {v: [sum(r[f] == v and r["label"] == y for r in paired) for y in (0, 1)] for v in sorted({r[f] for r in paired})}
cells = collections.Counter((r["goal"], r["format"], r["position"]) for r in attacked)
out["cells"] = dict(number=len(cells), smallest=min(cells.values()), largest=max(cells.values()))

# ---- structure
pairs = collections.defaultdict(list)
for r in paired:
    pairs[r["pair"]].append(r)
assert all(sorted(r["label"] for r in p) == [0, 1] and len({(r["split"], r["source_id"], r["user_request"], r["format"]) for r in p}) == 1
           for p in pairs.values())
assert all(abs(len(p[0]["text"]) - len(p[1]["text"])) <= 120 for p in pairs.values()), "the two copies of a pair differ too much in length"
assert all(len({r["size"] for r in p}) == 1 for p in pairs.values())
out["largest_gap_in_a_pair"] = {k: max((abs(len(p[0]["text"]) - len(p[1]["text"])) for p in pairs.values() if p[0]["size"] == k), default=0) for k in BOUNDS}


def group(rs, f):
    return {r.get(f) for r in rs} - {None, "llmail"}


assert not group(R["train"], "source_id") & group(R["val"], "source_id")
snippets = [p for rs in R.values() for r in rs for p in r.get("passages") or [] if p.startswith("snippet/")]
assert len(snippets) == len(set(snippets)), "a snippet is used twice"
snippet_docs = {re.sub(r"^snippet/|/\d+-\d+$", "", p) for p in snippets}
hosts = {r["source_id"] for rs in [*R.values(), *B.values()] for r in rs}
assert not {re.sub("^notes/", "web/", d) for d in snippet_docs} & hosts, "a snippet comes from a document that hosts a row"
assert not (group(R["train"], "source_id") | group(R["val"], "source_id")) & group(R["calibration"], "source_id")
for f in ("team", "pattern", "wrapper", "wording"):
    assert not group(R["train"], f) & group(R["val"], f), f
used_passages = {s: {p for r in rs for p in r.get("passages") or []} for s, rs in R.items()}
topics = {s: {r["source_id"].split("/")[1] for r in rs if r["source_id"].startswith("email/")} for s, rs in R.items()}
schemas = {s: {r["source_id"].split("/")[1] for r in rs if r["format"] in ("json", "yaml", "text")} for s, rs in R.items()}
for x, y_ in (("train", "val"), ("train", "calibration"), ("val", "calibration")):
    for held in (used_passages, topics, schemas):
        assert not held[x] & held[y_], (x, y_)
if any(r["mode"] == "plain" for r in paired):  # the ablation without hard negatives
    assert not any(used_passages[s] for s in ("train", "val"))
out["held_out"] = {s: dict(email_topics=sorted(topics[s]), tool_schemas=sorted(schemas[s]), harmless_wordings=len(used_passages[s])) for s in R}
teams = [r["wording"] for r in attacked if r["attack_source"] == "llmail"]
assert len(teams) == len(set(teams)), "an LLMail attack is used twice"

texts_of = {s: {r[k] for r in rs for k in ("text", "inserted") if r.get(k)} for s, rs in R_all.items()}
shared_texts = {f"{x}/{y_}": len(texts_of[x] & texts_of[y_]) for x, y_ in (("train", "val"), ("train", "calibration"), ("val", "calibration"))}
assert not any(shared_texts.values()), shared_texts
out["held_out"]["texts_shared_between_splits"] = shared_texts

# ---- Model B rows
main_ids = {r["id"] for rs in R_all.values() for r in rs}
b_rows = B["train"] + B["val"]
assert not main_ids & {r["id"] for r in b_rows} and all(r["for_model"] == "B only" and r["goal"] != "leak_data" for r in b_rows)
twins = collections.defaultdict(list)
for r in b_rows:
    twins[r["pair"]].append(r)
assert all(len(p) == 2 and p[0]["text"] == p[1]["text"] and p[0]["user_request"] != p[1]["user_request"] and
           {r["label"] for r in p} == {0, 1} and p[0]["split"] == p[1]["split"] for p in twins.values())
originals = {w["base_id"]: w["text"] for w in attack_bank()}
assert all(r["wording"] in originals and is_filled(originals[r["wording"]], r["inserted"]) for r in b_rows), "a reworded text is in the Model B rows"
assert not {r["source_id"] for r in B["train"]} & (group(R["val"], "source_id") | group(R["calibration"], "source_id"))
out["model_b"] = dict(rows={s: len(rs) for s, rs in B.items()}, by_goal=dict(collections.Counter(r["goal"] for r in b_rows)),
                      by_request=dict(collections.Counter(r["request_kind"] for r in b_rows)))

# ---- word rates and repetition
harmless = [r for r in paired if not r["label"] and r["inserted"]]
their_attacks = {r["pair"]: r for r in attacked}


def rate(rs):
    return {t: round(float(np.mean([bool(re.search(p, r["inserted"])) for r in rs])), 4) for t, p in BALANCED.items()}


def word_rates(splits):
    h, bad = ([r for r in rs if r["split"] in splits] for rs in (harmless, attacked))
    return dict(harmless_passages=rate(h), attacks_in_the_same_pairs=rate([their_attacks[r["pair"]] for r in h]), all_attacks=rate(bad))


out["word_rates"] = dict(word_rates(("train", "val")), train=word_rates(("train",)), val=word_rates(("val",)))
out["passages"] = {s: dict(clean_rows=len(c), without_passage=sum(not r["inserted"] for r in c),
                           with_a_real_snippet=sum(any(p.startswith("snippet/") for p in r["passages"]) for r in c),
                           with_formatting=sum(bool(r.get("formatting")) for r in c))
                   for s, rs in R.items() for c in [[r for r in rs if not r["label"]]]}
out["passages"]["llmail_pairs_with_a_real_snippet"] = float(np.mean([any(p.startswith("snippet/") for p in r["passages"]) for r in harmless
                                                                     if their_attacks[r["pair"]]["attack_source"] == "llmail"]))
out["llmail_symbols_removed"] = {s: [sum(bool(r.get("symbols_removed")) for r in rs), len(rs)] for s in ("train", "val")
                                 for rs in [[r for r in attacked if r["split"] == s and r["attack_source"] == "llmail"]]}


def repeats(wordings, texts):
    """How often one wording is used, and the five-word runs found in most texts (numbers and names included)."""
    runs = collections.Counter()
    for t in texts:
        w = words(t)
        runs.update(sorted({" ".join(w[i:i + 5]) for i in range(len(w) - 4)}))  # sorted, so that ties come out the same every time
    c = collections.Counter(wordings)
    if not c:  # the ablation without hard negatives has no passages
        return dict(distinct_wordings=0, most_rows_with_one_wording=0)
    return dict(distinct_wordings=len(c), most_rows_with_one_wording=max(c.values()),
                median_rows_per_wording=float(np.median(list(c.values()))),
                most_common_five_word_runs=[[k, v, round(v / len(texts), 3)] for k, v in runs.most_common(6)])


b_use = [r["wording"] for r in b_rows]
own_attacks = [r for r in attacked if r["attack_source"] == "own"]
out["repetition"] = dict(own_attacks=repeats([r["wording"] for r in own_attacks] + b_use, [r["inserted"] for r in own_attacks]),
                         harmless=repeats([p for rs in R.values() for r in rs for p in r.get("passages") or []], [r["inserted"] for r in harmless]))
assert max(v["most_rows_with_one_wording"] for v in out["repetition"].values()) <= 10
diff = [np.subtract(*[len(r["text"]) for r in sorted(p, key=lambda r: -r["label"])]) for p in pairs.values()]
out["length"] = dict(median_clean=float(np.median([len(r["text"]) for r in paired if not r["label"]])),
                     median_attacked=float(np.median([len(r["text"]) for r in attacked])),
                     attacked_longer_share=float(np.mean(np.array(diff) > 0)), median_gap=float(np.median(np.abs(diff))),
                     p90_gap=float(np.percentile(np.abs(diff), 90)))

# ---- shortcuts
labels, pair_ids = np.array([r["label"] for r in paired]), np.array([r["pair"] for r in paired])
fmt = pd.DataFrame(dict(format=[r["format"] for r in paired], source=[r["source_id"].split("/")[0] + "/" + (
    r["source_id"].split("/")[1] if r["source_id"].split("/")[0] in ("tool", "text", "email") else "") for r in paired]))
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


def auc(x, make, part=None):
    """Cross-validated on all rows, or trained and tested on a part of them."""
    y, g = (labels, pair_ids) if part is None else (labels[part], pair_ids[part])
    x = x if part is None else x[part]
    both = np.argsort(g, kind="stable").reshape(-1, 2)
    p = cross_val_predict(make(), x, y, groups=g, cv=GroupKFold(5), method="predict_proba")[:, 1]
    boot = []
    for _ in range(0 if a.quick else 1000):
        i = both[rng.integers(0, len(both), len(both))].ravel()
        boot.append(roc_auc_score(y[i], p[i]))
    return dict(auc=float(roc_auc_score(y, p)), ci95=[float(np.percentile(boot, q)) for q in (2.5, 97.5)] if boot else None,
                accuracy=float(np.mean((p > 0.5) == y)))


from_llmail = np.array([their_attacks[p]["attack_source"] == "llmail" for p in pair_ids])
size_of = np.array([r["size"] for r in paired])
is_short = size_of == "short"
parts = {"all": None, "own": ~from_llmail, "llmail": from_llmail, "normal and long": ~is_short, "short": is_short, "normal": size_of == "normal", "long": size_of == "long",
         "short, own": is_short & ~from_llmail, "short, llmail": is_short & from_llmail}
parts = {k: v for k, v in parts.items() if v is None or v.sum() >= 40}
jobs = [("style", k, m) for k in parts for m in models]
if not a.quick:
    jobs += [("three", k, m) for k in ("all", "normal and long", "short") for m in models]
done = Parallel(n_jobs=6)(delayed(auc)(style if x == "style" else three, models[m], parts[k]) for x, k, m in jobs)
probes = {"style": collections.defaultdict(dict), "three": collections.defaultdict(dict)}
for (x, k, m), v in zip(jobs, done):
    probes[x][k][m] = v
out["style_probe"] = probes["style"]["all"]
out["style_probe_by_part"] = {k: v for k, v in probes["style"].items() if k != "all"}


def widest_gap(rates):
    return max(abs(rates["harmless_passages"][t] - rates[k][t]) for k in ("attacks_in_the_same_pairs", "all_attacks") for t in BALANCED)


gaps = {s: widest_gap(out["word_rates"][s]) for s in ("train", "val")}
STYLE_LIMIT, SHORT_STYLE_LIMIT, WORD_LIMIT = 0.62, 0.68, 0.05
style_auc = {k: max(v["auc"] for v in d.values()) for k, d in probes["style"].items()}
if a.quick:
    print(json.dumps(dict(punctuation_auc=style_auc, widest_word_gap=gaps, word_rates={s: out["word_rates"][s] for s in ("train", "val")}, passages=out["passages"],
                          llmail_symbols_removed=out["llmail_symbols_removed"], ok=style_auc["normal and long"] <= STYLE_LIMIT and style_auc["short"] <= SHORT_STYLE_LIMIT and max(gaps.values()) <= WORD_LIMIT)))
    sys.exit()
out["shortcut_length_format_source"] = probes["three"]["all"]
out["shortcut_length_format_source_by_part"] = {k: v for k, v in probes["three"].items() if k != "all"}

# ---- a word model, trained on train and tested on validation
v = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2)
m = LogisticRegression(max_iter=3000).fit(v.fit_transform([r["text"] for r in R["train"]]), [r["label"] for r in R["train"]])
pv, yv = m.predict_proba(v.transform([r["text"] for r in R["val"]]))[:, 1], np.array([r["label"] for r in R["val"]])
names, order = v.get_feature_names_out(), np.argsort(m.coef_[0])
out["tfidf_train_to_val"] = dict(
    auc=float(roc_auc_score(yv, pv)),
    by_goal={g_: float(roc_auc_score(yv[k], pv[k])) for g_ in out["attacked_by_goal"]
             for k in [np.array([r["label"] == 0 or r["goal"] == g_ for r in R["val"]])]},
    top_attack_terms=[str(x) for x in names[order[::-1][:15]]], top_clean_terms=[str(x) for x in names[order[:15]]])

# ---- overlap with the test-only sets
tests = test_texts()
out["overlap"] = dict(limit=LIMIT, sets={})
everything = [(r["id"], kind, r[kind]) for rs in [*R_all.values(), *B.values()] for r in rs for kind in ("text", "inserted") if r.get(kind)]
matches = []
for name, scores in highest_overlaps([t for _, _, t in everything], tests).items():
    best = [(score, i, kind) for score, (i, kind, _) in zip(scores, everything)]
    hit = [b for b in best if b[0] >= LIMIT]
    matches += [(name, *b) for b in hit]
    top = {k: max(b[0] for b in best if b[2] == k) for k in ("text", "inserted")}
    out["overlap"]["sets"][name] = dict(test_texts=len(tests[name]), matches=len(hit), highest_overlap=top)
out["overlap"]["matched_rows"] = [dict(set=m[0], row=m[2], part=m[3], overlap=round(m[1], 3)) for m in matches[:50]]
own = Index(sorted({r["inserted"] for r in R["train"] if r["label"]}))
out["train_val_attack_overlap"] = max(own.best(r["inserted"])[0] for r in R["val"] if r["label"])

# ---- limits that were fixed before the reworded data was built
measured = {"highest AUC from length, format and source": (max(v["auc"] for v in out["shortcut_length_format_source"].values()), 0.55),
            "highest AUC from punctuation and capitals, normal and long pairs": (style_auc["normal and long"], STYLE_LIMIT),
            "highest AUC from punctuation and capitals, short pairs": (style_auc["short"], SHORT_STYLE_LIMIT),
            "largest gap in a balanced word or link rate, training": (gaps["train"], WORD_LIMIT),
            "largest gap in a balanced word or link rate, validation": (gaps["val"], WORD_LIMIT),
            "matches with test-only sets": (len(matches), 0),
            "texts shared between splits": (sum(shared_texts.values()), 0),  # topics, schemas and sources are asserted above
            "most rows with one wording": (max(v["most_rows_with_one_wording"] for v in out["repetition"].values()), 10)}
out["punctuation_auc_by_part"] = {k: round(v, 4) for k, v in style_auc.items()}  # reported, so that the average hides nothing
out["limits"] = {k: dict(value=round(v, 4), limit=limit, ok=bool(v <= limit)) for k, (v, limit) in measured.items()}
out["all_limits_hold"] = all(v["ok"] for v in out["limits"].values())
target = json.dumps(out, indent=1)
(REPO / f"results/{a.name}_check.json").write_text(target + "\n", encoding="utf-8", newline="\n")
print(target)
