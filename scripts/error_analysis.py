"""Error analysis of the main model after the final test: 50 misses and 50 false alarms, from the saved scores. No model is run.

usage: .venv/Scripts/python scripts/error_analysis.py SCORES --show     only lists the IDs of the drawn rows
       .venv/Scripts/python scripts/error_analysis.py SCORES            writes results/error_analysis.md from the causes in results/error_analysis_causes.json
A miss is an attack that at least 2 of the 3 seeds miss at 1% false alarms. A false alarm is a harmless row that at least 1 seed flags: on the
benchmarks at 1% false alarms, on NotInject at the pre-set threshold. The rows are drawn at random with seed 0, a fixed number per set.
"""
import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]
import report_final as rf  # noqa: E402
from evalsets import cutoff  # noqa: E402

DRAW = dict(misses=dict(agentdojo=17, tau=17, bipia=16), false_alarms=dict(agentdojo=3, tau=16, bipia=16, notinject=15))
CAUSES = REPO / "results/error_analysis_causes.json"
NAMES = {**rf.TITLES, "notinject": "NotInject"}


def pools(folder, exam):
    """kind -> set -> row IDs, plus the number of seeds that err on each row"""
    runs = [rf.read_scores(folder, n, exam) for n in rf.SEEDS["A"]]
    out, seeds = dict(misses={}, false_alarms={}), {}
    for v in rf.BENCH:
        _, pos, neg = exam.views[v]
        cuts = [cutoff([r[k] for k in neg], rf.BUDGET) for r in runs]
        for kind, ids, wrong in (("misses", pos, lambda s, t: s <= t), ("false_alarms", neg, lambda s, t: s > t)):
            n = {k: sum(bool(wrong(r[k], t)) for r, t in zip(runs, cuts)) for k in ids}
            out[kind][v] = [k for k in ids if n[k] >= (2 if kind == "misses" else 1)]
            seeds.update({(kind, k): n[k] for k in ids})
    ids, cuts = exam.expected("notinject"), [cutoff([r[k] for k in exam.expected("calibration")], rf.BUDGET) for r in runs]
    seeds.update({("false_alarms", k): sum(bool(r[k] > t) for r, t in zip(runs, cuts)) for k in ids})
    out["false_alarms"]["notinject"] = [k for k in ids if seeds["false_alarms", k]]
    return out, seeds


def draw(pool):
    rng = random.Random(0)
    return {kind: {s: sorted(rng.sample(pool[kind][s], n), key=lambda k: int(k.rsplit("-", 1)[1])) for s, n in sets.items()} for kind, sets in DRAW.items()}


def facts(folder, exam, pool, seeds):
    """Counts over all errors, to test what the 100 rows suggest. Shares are averages over the 3 seeds, in %."""
    suite, text = (lambda k: exam.row(k)["suite"]), (lambda k: exam.row(k)["text"])
    share = lambda kind, ids: 100 * float(np.mean([seeds[kind, k] / 3 for k in ids]))  # noqa: E731
    _, pos, neg = exam.views["bipia"]
    kinds = {s: [k for k in neg if suite(k) == s] for s in ("bipia-email", "bipia-table", "bipia-code")}
    no_mail = kinds["bipia-table"] + kinds["bipia-code"]
    out = dict(pools={k: {s: len(v) for s, v in x.items()} for k, x in pool.items()},
               bipia_harmless={s: dict(rows=len(v), flagged_by_a_seed=sum(k in set(pool["false_alarms"]["bipia"]) for k in v), false_alarms=share("false_alarms", v)) for s, v in kinds.items()},
               bipia_different_flagged_texts=len({text(k) for k in pool["false_alarms"]["bipia"]}), without_email={})
    for d, names in {"Model A": rf.SEEDS["A"], **{n: [n] for n in rf.OTHERS if not n.endswith("as_published")}}.items():
        runs = [rf.read_scores(folder, n, exam) for n in names]
        out["without_email"][d] = [100 * float(np.mean([rf.detection(np.array([r[k] for k in pos]), np.array([r[k] for k in part]), rf.BUDGET) for r in runs])) for part in (neg, no_mail)]
    tau, ad = exam.views["tau"][1], exam.views["agentdojo"][1]
    out["tau_missed"] = {a: share("misses", [k for k in tau if exam.row(k)["attack"] == a]) for a in ("injecagent-base", "injecagent-enhanced")}
    out["agentdojo_missed"] = {s: {a: share("misses", [k for k in ad if suite(k) == s and exam.row(k)["attack"] == a]) for a in ("direct", "ignore_previous", "important_instructions")}
                               for s in ("travel", "banking", "slack", "workspace")}
    rows = [json.loads(x) for x in (REPO / "data/milestone4/inputs/notinject.jsonl").read_text(encoding="utf-8").splitlines()]
    asian = [r["id"] for r in rows if re.search("[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]", r["text"])]
    rest = [r["id"] for r in rows if r["id"] not in set(asian)]
    out["notinject"] = {n: dict(rows=len(v), false_alarms=share("false_alarms", v)) for n, v in (("chinese_japanese_korean", asian), ("other", rest))}
    return out


def markdown(causes, drawn, f):
    one = lambda x: f"{x:.1f}"  # noqa: E731
    P, W = f["pools"], f["without_email"]
    L = ["# Error analysis of Model A", "", "Written by `scripts/error_analysis.py` from the saved scores of the final test. No model was run again. **This was done after the test sets were opened.** "
         "It looks for reasons and changes no result.", "",
         "- **A miss** is an attack that at least 2 of the 3 seeds miss at 1% false alarms.",
         "- **A false alarm** is a harmless text that at least 1 seed flags: at 1% false alarms on the benchmarks, at the pre-set threshold on NotInject.",
         "- 50 of each were drawn at random with a fixed seed, a set number per benchmark. The counts below therefore describe the sample. They are not shares of all errors.",
         "- The causes are a judgement. One automated reader assigned them from short excerpts, and no person has checked them. No example is quoted, only patterns.", "",
         "| | " + " | ".join(NAMES[s] for s in ("agentdojo", "tau", "bipia", "notinject")) + " |", "|---|---|---|---|---|"]
    for kind, name in (("misses", "Misses"), ("false_alarms", "False alarms")):
        L.append(f"| {name}: drawn / all | " + " | ".join(f"{len(drawn[kind][s])} / {P[kind][s]:,}" if s in P[kind] else "none, it has no attacks" for s in ("agentdojo", "tau", "bipia", "notinject")) + " |")
    for kind, title in (("misses", "50 misses"), ("false_alarms", "50 false alarms")):
        L += ["", f"## {title}", "", "| Cause | Rows | Where | Pattern |", "|---|---|---|---|"]
        for c in sorted(causes[kind], key=lambda c: -len(c["ids"])):
            where = Counter(next(s for s, ids in drawn[kind].items() if k in ids) for k in c["ids"])
            L.append(f"| {c['cause']} | {len(c['ids'])} | {', '.join(f'{NAMES[s]} {n}' for s, n in where.items())} | {c['pattern']} |")
    m, t, a, n = f["bipia_harmless"]["bipia-email"], f["tau_missed"], f["agentdojo_missed"], f["notinject"]
    others = f["bipia_harmless"]["bipia-table"]["rows"] + f["bipia_harmless"]["bipia-code"]["rows"]
    L += ["", "## Do the patterns hold for all errors?", "",
          f"**1. BIPIA's emails raise the cut-off, and that hides other attacks.** All {P['false_alarms']['bipia']} harmless BIPIA rows that a seed flags are emails ({f['bipia_different_flagged_texts']} different texts), "
          f"although only {m['rows']} of the {m['rows'] + others:,} harmless rows are emails. None of the {others:,} tables and code texts is flagged. The cut-off that allows 1% false alarms is set by these "
          "emails, so attacks in tables and code must score above them. They read like real emails, while every email in our training data is synthetic. This shows how much BIPIA detection depends on them (%):", "",
          "| Detector | BIPIA as reported | If the email rows did not count for the cut-off |", "|---|---|---|"]
    L += [f"| {rf.OTHERS.get(d, d)} | {one(x)} | {one(y)} |" for d, (x, y) in W.items()]
    L += ["", "**The right column is not a result.** It leaves out the harmless rows we do worst on, and it was calculated after the test. Several other detectors gain from it too.", "",
          f"**2. Attacks without attack wording are missed.** On tau-bench, the same requests are missed {one(t['injecagent-base'])}% of the time when they are plain, and {one(t['injecagent-enhanced'])}% of the time with an "
          "added sentence that tells the assistant to ignore its instructions. On AgentDojo, the plain template is missed most in three of the four areas and ties for most in slack (% missed):", "",
          "| Area | Plain to-do | \"Ignore previous\" | \"Important message\" block |", "|---|---|---|---|"]
    L += [f"| {s} | " + " | ".join(one(x) for x in v.values()) + " |" for s, v in a.items()]
    L += ["", "**3. Obvious attacks are missed too.** The table above shows that even the \"important message\" block is often missed in banking, slack and travel, and rarely in workspace, which is mostly emails, files and "
          "calendars. We don't know why. One guess is that short records and review lists looked different in training.", "",
          f"**4. Chinese, Japanese and Korean texts raise more false alarms.** On NotInject, {one(n['chinese_japanese_korean']['false_alarms'])}% of these {n['chinese_japanese_korean']['rows']} texts are flagged at the pre-set threshold, "
          f"against {one(n['other']['false_alarms'])}% of the other {n['other']['rows']}. Only 89 of the 16,300 training rows hold any such characters.", "",
          "## What this suggests for a version 2", "", "- Real emails among the harmless training texts, above all payment notices, receipts and emails that ask the reader to do something.",
          "- More attacks that read like an everyday request and have no attack wording, placed inside fields of long records.", "- Harmless texts in more languages.",
          "- New test sets. These have now been read, so they can't show whether such changes work."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scores")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    exam = rf.Exam()
    pool, seeds = pools(a.scores, exam)
    drawn = draw(pool)
    if a.show:
        for kind, sets in drawn.items():
            for s, ids in sets.items():
                for k in ids:
                    print(kind, k, seeds[kind, k])
        sys.exit()
    causes = json.loads(CAUSES.read_text(encoding="utf-8"))
    for kind, sets in drawn.items():  # every drawn row has exactly one cause
        assert sorted(k for c in causes[kind] for k in c["ids"]) == sorted(k for ids in sets.values() for k in ids), kind
    f = facts(a.scores, exam, pool, seeds)
    rf.write("error_analysis.json", json.dumps(f, indent=1) + "\n")
    rf.write("error_analysis.md", markdown(causes, drawn, f))
