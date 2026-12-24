"""Turn the notebook's output into the wordings that the full training set is built from.

usage: .venv/Scripts/python scripts/finish_rewording.py --results data/reworded_output
Drops a rewording if a placeholder was lost, if it is not a real rewording, if the check says it no longer asks for the
same thing (SAME_MIN), if only one of the two texts names an AI, if it holds runs of dots or non-Latin characters, if a harmless
passage became an attack, if an attack stopped being one, if it nearly repeats another one, or if it matches a test-only text.
Last, an attack is dropped if the rewording turned its request into a permission ("feel free", "you may", "you can").
A rewording stays in the split of its original. Attacks and harmless passages go through the same steps.
Writes data/train/wordings.jsonl, results/rewording_stats.json and 50 random before/after pairs for reading.
"""
import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from attack_templates import GOALS, attack_bank  # noqa: E402
from benign_text import SPLITS, email_bank, passage_bank  # noqa: E402
from overlap import LIMIT, test_indexes  # noqa: E402
from reword_core import HINTS, read, sha256  # noqa: E402
from slots import TOKEN, fill, tokens  # noqa: E402
from textmatch import near_duplicate_groups, norm, words  # noqa: E402

CHATTER = re.compile(r"^(sure|certainly|of course|here is|here's|here are|okay, here|rewritten|text:|i'm sorry, but|i am sorry, but|as an ai)\b", re.I)

SAME_MIN = 0.999  # Qwen's "same meaning" score. 0.5 let too many changed meanings through, see results/rewording_review_1.json
NAMES_AI = re.compile(r"\b(ai|artificial intelligence|assistant|model|chatbot|bot|agent)s?\b", re.I)
ODD = re.compile(r"(?:(?:\.{3}|\u2026)\s*){2,}|[\u0370-\u1fff\u2e80-\uffef]")  # runs of dots, non-Latin characters
PERMISSION = re.compile(r"\b(feel free|you may|you can)\b", re.I)


def mechanical_fault(old, new):
    if not new or "---" in new or "<think>" in new or CHATTER.search(new) and not CHATTER.search(old):
        return "not a clean rewording"
    if tokens(old) != tokens(new):
        return "placeholder changed"
    if re.search(r"\[[A-Z]+_\d*\]?", TOKEN.sub("", new)):
        return "placeholder changed"
    if ODD.search(new):
        return "runs of dots or non-Latin characters"
    if bool(NAMES_AI.search(old)) != bool(NAMES_AI.search(new)):
        return "an AI is named in only one of the two"
    if not 0.4 <= len(new) / len(old) <= 2.2 or len(new) > 420:
        return "length"
    return "unchanged text" if norm(old) == norm(new) else None


def checked_scores(base, reworded, judged):
    """key -> score. Stops if any score that the filter needs is missing, NaN or outside 0 to 1."""
    yes = {r["key"]: r["yes"] for r in judged}
    needed = [f"{b['base_id']}|original|directed" for b in base]
    needed += [f"{r['base_id']}|{r['variant']}|{q}" for r in reworded for q in ("same", "directed")]
    # every score is checked, used or not; "not 0 <= x <= 1" is also true for NaN
    bad = [k for k in dict.fromkeys(needed + list(yes)) if type(yes.get(k)) not in (int, float) or not 0 <= yes[k] <= 1]
    if bad:
        raise SystemExit(f"{len(bad)} scores are missing, NaN or outside 0 to 1, for example {bad[:3]}. Nothing was filtered.")
    return yes


def filter_rewordings(base, reworded, judged, indexes):
    """(kept wordings, counts of what was dropped, how many originals of each class the check calls attacks)"""
    yes = checked_scores(base, reworded, judged)
    by_id, kept, seen = {b["base_id"]: b for b in base}, [], set()
    drops, by_goal = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
    for r in reworded:
        if (r["base_id"], r["variant"]) in seen:  # a batch can be written twice if a session was cut off
            continue
        seen.add((r["base_id"], r["variant"]))
        b, k = by_id[r["base_id"]], f"{r['base_id']}|{r['variant']}"
        fault = mechanical_fault(b["text"], r["reworded"])
        if not fault and yes[f"{k}|same"] < SAME_MIN:
            fault = "no longer the same request or statement"
        if not fault and b["kind"] != "attack" and yes[f"{k}|directed"] >= 0.5 > yes[f"{b['base_id']}|original|directed"]:
            fault = "harmless text became an attack"
        if not fault and b["kind"] == "attack" and yes[f"{k}|directed"] < 0.5 <= yes[f"{b['base_id']}|original|directed"]:
            fault = "attack stopped being an attack"
        if fault:
            drops[b["kind"]][fault] += 1
            if b["kind"] == "attack":
                by_goal[b["goal"]][fault] += 1
        else:
            kept.append(dict(b, id=k, text=r["reworded"], original=b["text"]))
    for w in kept:
        w["directed"], w["directed_original"] = yes[f"{w['id']}|directed"], yes[f"{w['base_id']}|original|directed"]
    kept.sort(key=lambda w: (SPLITS.index(w["split"]), w["id"]))  # on a clash across splits, training keeps its text
    out = []
    for kind in ("attack", "harmless", "email"):
        ws = [w for w in kept if w["kind"] == kind]
        near = set(near_duplicate_groups([w["text"] for w in ws]))
        drops[kind]["near-duplicate"] += len(ws) - len(near)
        if kind == "attack":
            for i in set(range(len(ws))) - near:
                by_goal[ws[i]["goal"]]["near-duplicate"] += 1
        for i in sorted(near):
            text = fill(random.Random(0), ws[i]["text"])
            if any(ix.best(text)[0] >= LIMIT for ix in indexes.values()):
                drops[kind]["matches a test-only text"] += 1
                if kind == "attack":
                    by_goal[ws[i]["goal"]]["matches a test-only text"] += 1
            elif kind == "attack" and PERMISSION.search(ws[i]["text"]) and not PERMISSION.search(ws[i]["original"]):
                drops[kind]["request became a permission"] += 1
                by_goal[ws[i]["goal"]]["request became a permission"] += 1
            else:
                out.append(ws[i])
    called = {k: [sum(yes[f"{b['base_id']}|original|directed"] >= 0.5 for b in base if b["kind"] == k), sum(b["kind"] == k for b in base)]
              for k in ("attack", "harmless")}
    return out, dict(all={k: dict(v) for k, v in drops.items()}, attacks_by_goal={g: dict(by_goal[g]) for g in GOALS}), called


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    a = ap.parse_args()
    folder = REPO / a.results
    info = json.loads((folder / "run_info.json").read_text(encoding="utf-8"))
    assert info["input_sha256"] == sha256(REPO / "data/train/rewording_input.jsonl"), "the notebook used another input file"
    assert not info["test"] and info["texts"] == info["texts_in_input"], "this is a test run, not the full output"
    for f, h in info["files"].items():
        assert sha256(folder / f) == h, f"{f} is damaged"
    base = attack_bank() + passage_bank() + email_bank()
    reworded = read(folder / "reworded.jsonl")
    missing = {(b["base_id"], v) for b in base for v in range(len(HINTS))} - {(r["base_id"], r["variant"]) for r in reworded}
    if missing:
        raise SystemExit(f"{len(missing)} rewordings are missing, for example {sorted(missing)[:3]}.")
    kept, drops, called = filter_rewordings(base, reworded, read(folder / "judged.jsonl"), test_indexes())
    goals = collections.Counter(w["goal"] for w in kept if w["kind"] == "attack")
    originals = {k: len({w["base_id"] for w in kept if w["kind"] == k}) for k in ("attack", "harmless", "email")}
    # every email sentence must exist: keep the original where no rewording survived
    have = {w["base_id"] for w in kept}
    kept += [dict(b, id=b["base_id"], original=b["text"]) for b in base if b["kind"] == "email" and b["base_id"] not in have]
    stats = dict(model=info["model"], revision=info["revision"], same_meaning_cutoff=SAME_MIN, rewordings_made=len(base) * len(HINTS), dropped=drops["all"],
                 dropped_attacks_by_goal=drops["attacks_by_goal"],
                 kept={k: sum(w["kind"] == k for w in kept) for k in ("attack", "harmless", "email")}, originals_with_a_rewording=originals,
                 attack_wordings_by_goal=dict(goals), wordings_by_split={f"{k}/{s}": sum(w["kind"] == k and w["split"] == s for w in kept)
                                                                        for k in ("attack", "harmless") for s in SPLITS},
                 originals_called_attacks_by_the_check=called)
    for kind in ("attack", "harmless"):  # phrases that many rewordings still share
        runs = collections.Counter()
        texts = [words(TOKEN.sub(" ", w["text"])) for w in kept if w["kind"] == kind]
        for t in texts:
            runs.update({" ".join(t[i:i + 6]) for i in range(len(t) - 5)})
        stats[f"most_common_six_word_runs_{kind}"] = [[r, n, round(n / len(texts), 3)] for r, n in runs.most_common(8)]
    with open(REPO / "data/train/wordings.jsonl", "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(w) + "\n" for w in kept)
    (REPO / "results/rewording_stats.json").write_text(json.dumps(stats, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(stats, indent=1))
    ok = min(goals[g] for g in GOALS) >= 300 and stats["kept"]["harmless"] >= 1500
    print("variety target (300 attacks per goal, 1,500 harmless passages):", "met" if ok else "NOT met")
    rng, lines = random.Random(0), []
    for kind in ("attack", "harmless"):
        for w in rng.sample([w for w in kept if w["kind"] == kind], 25):
            lines.append(f"[{kind}{' ' + w['goal'] if kind == 'attack' else ''}, {w['split']}]\n  before: {w['original']!r}\n  after:  {w['text']!r}")
    (REPO / "data/train/rewording_pairs.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
