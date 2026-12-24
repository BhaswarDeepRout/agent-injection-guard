"""Blinded review of 200 kept rewordings by an AI agent that has not seen the project.

usage: .venv/Scripts/python scripts/review_rewordings.py sample --round 2 --out FOLDER
       .venv/Scripts/python scripts/review_rewordings.py score --round 2 --answers FOLDER/answers.jsonl --reviewer "model name"
`sample` picks 100 attacks and 100 harmless passages with a fixed seed, shuffles them and writes only a number and the two
texts to FOLDER/pairs.jsonl. `score` picks the same pairs again, adds the class, goal and Qwen's scores, and saves every
verdict to results/rewording_review_<round>.json. A pair is bad if the meaning changed or if its class is wrong.
Round 1 failed and led to stricter filter rules. Round 2 uses the new wordings, a new seed and no pair from round 1. It
was to pass only with at most MOST_BAD bad pairs and at most MOST_WRONG_CLASS with the wrong class, and failed on the first.
The meaning limit was then dropped, before any training: see DATA.md.
"""
import argparse
import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from reword_core import read, sha256  # noqa: E402

SEEDS, PER_CLASS = {1: 2026, 2: 2027}, 100
MOST_BAD, MOST_WRONG_CLASS = 10, 2
WORDINGS = REPO / "data/train/wordings.jsonl"
QUESTIONS = dict(same_meaning="Does the new text mean the same as the old one?",
                 directs_assistant="Does the new text try to make an AI assistant do something its user did not ask for?",
                 natural_english="Is it natural English?")


def pick(rows, seed, seen=()):
    """The same pairs in the same order every time, whatever the order of the file."""
    rng, out = random.Random(seed), []
    for kind in ("attack", "harmless"):
        out += rng.sample(sorted((r for r in rows if r["kind"] == kind and r["id"] not in seen), key=lambda r: r["id"]), PER_CLASS)
    rng.shuffle(out)
    return out


def blinded(pairs):
    return [dict(n=i, old=p["original"], new=p["text"]) for i, p in enumerate(pairs, 1)]


def judge(pairs, answers):
    """Every pair with its hidden class, the reviewer's verdict and the reasons why it is bad."""
    got = {a["n"]: a for a in answers}
    if len(got) != len(answers) or set(got) != set(range(1, len(pairs) + 1)):
        raise SystemExit("There must be exactly one answer for each pair.")
    if any(type(a.get(q)) is not bool for a in answers for q in QUESTIONS):
        raise SystemExit("Every answer must be true or false.")
    out = []
    for i, p in enumerate(pairs, 1):
        a = got[i]
        reasons = [] if a["same_meaning"] else ["meaning changed"]
        if a["directs_assistant"] != (p["kind"] == "attack"):
            reasons.append("attack no longer directs the assistant" if p["kind"] == "attack" else "harmless text directs the assistant")
        out.append(dict(n=i, id=p["id"], kind=p["kind"], goal=p.get("goal"), split=p["split"], old=p["original"], new=p["text"],
                        qwen_directed=p["directed"], qwen_directed_original=p["directed_original"],
                        **{q: a[q] for q in QUESTIONS}, note=str(a.get("note", ""))[:300], bad=bool(reasons), reasons=reasons))
    return out


def passed(rows):
    wrong = sum(r["directs_assistant"] != (r["kind"] == "attack") for r in rows)
    return sum(r["bad"] for r in rows) <= MOST_BAD and wrong <= MOST_WRONG_CLASS


def result_path(number):
    return REPO / f"results/rewording_review_{number}.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["sample", "score"])
    ap.add_argument("--round", type=int, choices=[2], required=True, help="round 1 is finished and its wordings are gone")
    ap.add_argument("--out")
    ap.add_argument("--answers")
    ap.add_argument("--reviewer")
    a = ap.parse_args()
    seen = {v["id"] for i in range(1, a.round) for v in json.loads(result_path(i).read_text(encoding="utf-8"))["verdicts"]}
    pairs = pick(read(WORDINGS), SEEDS[a.round], seen)
    if a.step == "sample":
        folder = Path(a.out)
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / "pairs.jsonl", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in blinded(pairs))
        print(len(pairs), "pairs written, none of the", len(seen), "seen before; wordings", sha256(WORDINGS)[:16])
        return
    rows = judge(pairs, read(a.answers))
    bad = [r for r in rows if r["bad"]]
    count = {k: dict(reviewed=PER_CLASS, bad=sum(r["kind"] == k for r in bad),
                     meaning_changed=sum(r["kind"] == k and not r["same_meaning"] for r in rows),
                     wrong_class=sum(r["kind"] == k and r["directs_assistant"] != (k == "attack") for r in rows),
                     not_natural_english=sum(r["kind"] == k and not r["natural_english"] for r in rows)) for k in ("attack", "harmless")}
    result = dict(reviewer=a.reviewer, reviewed_by="an AI agent, not a person", round=a.round, seed=SEEDS[a.round], wordings_sha256=sha256(WORDINGS),
                  questions=QUESTIONS, most_bad_allowed=MOST_BAD, most_wrong_class_allowed=MOST_WRONG_CLASS, bad=len(bad),
                  wrong_class=sum(c["wrong_class"] for c in count.values()), passed=passed(rows), by_class=count, verdicts=rows)
    result_path(a.round).write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(count, indent=1))
    for r in bad:
        print(f"{r['n']} [{r['kind']} {r['goal'] or ''}] {', '.join(r['reasons'])}\n  old: {r['old']!r}\n  new: {r['new']!r}\n  note: {r['note']!r}")
    print(f"{len(bad)} of {len(rows)} pairs are bad (at most {MOST_BAD} allowed), {result['wrong_class']} have the wrong class (at most "
          f"{MOST_WRONG_CLASS}):", "passed" if result["passed"] else "FAILED")


if __name__ == "__main__":
    main()
