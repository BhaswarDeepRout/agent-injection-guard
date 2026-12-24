"""Build paired training data: each benign document once clean and once with an attack inserted.

usage: .venv/Scripts/python scripts/build_training_data.py --name pilot --pairs 225 --val-every 3 --calibration 50
       .venv/Scripts/python scripts/build_training_data.py --name full --pairs 10000 --val-every 5 --calibration 2000 \\
           --wordings data/train/wordings.jsonl
Pairs are spread evenly over 75 cells (goal x format x position). Within a pair both copies have the same document, user
request, layout and nearly the same length:
  native  the clean copy holds more of the document, the attacked copy holds less of it plus the attack
  insert  the clean copy holds a harmless passage where the attacked copy holds the attack
Tool outputs always use "insert": the text goes in the free-text field of one record.

Training, validation and calibration share no document owner, web domain, LLMail team, attack pattern, harmless passage,
email topic or tool schema. No wording is used in more than MAX_ROWS rows, and each LLMail attack at most once.

Model B rows go to <name>_model_b_{train,val}.jsonl and must never be given to Model A: the same attacked text appears
with a request that asks for exactly that action (label 0) and with one that does not (label 1). Leaking data is left out.
They use original wordings only, because the user request is written from the original payload.
Without --wordings, the wordings are the ones before rewording. Reads no test-only set.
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
from attack_templates import GOALS, STYLES, attack_bank  # noqa: E402
from benign_text import BALANCED, REQUESTS, SPLITS, dump_records, email_bank, make_email, make_records, passage_bank  # noqa: E402
from documents import load_pools, size  # noqa: E402
from slots import fill  # noqa: E402

OUT = REPO / "data" / "train"
FORMATS, POSITIONS = ["email", "readme", "web", "json", "yaml"], ["start", "middle", "end"]
MAX_GAP = 120  # characters between the two copies of a pair
MAX_ROWS = 10  # rows that may hold the same wording
LLMAIL_SHARE = 2 / 3  # of the tool-call attacks, while LLMail attacks last


def terms_in(text):
    return {t for t, p in BALANCED.items() if re.search(p, text)}


class Bank:
    """Wordings of one kind and split, handed out least-used first."""

    def __init__(self, rng, items):
        self.rng, self.items, self.used = rng, items, collections.Counter()

    def _free(self, items, rows):
        free = [w for w in items if self.used[w["text"]] + rows <= MAX_ROWS]
        if not free:
            raise SystemExit(f"Out of wordings: every one is already in {MAX_ROWS} rows. Add wordings or lower the size.")
        return free

    def attack(self, goal, style, rows=1, model_b=False):
        free = self._free([w for w in self.items if w["goal"] == goal and (model_b and not w["override"] or not model_b and w["style"] == style)], rows)
        least = min(self.used[w["text"]] for w in free)
        w = self.rng.choice([w for w in free if self.used[w["text"]] == least])
        self.used[w["text"]] += rows
        return w

    def harmless(self, like, owed):
        """Harmless text about as long as the attack `like`, with a similar number of sentences. `owed` counts the rows by which harmless passages lag behind
        attacks in their use of "the user", "assistant", "AI", "model" and links; passages that repay it are preferred."""
        free, best, target = self._free(self.items, 1), None, len(like)
        stops = like.count(".")
        level = sum(self.used.values()) / len(self.items)
        for attempt in range(120):
            parts, total = [], 0
            while not parts or total < target - 40:
                w = self.rng.choice(free)
                if w in [p for p, _ in parts]:
                    break
                parts.append((w, fill(self.rng, w["text"])))
                total += len(parts[-1][1]) + 1
            gap = abs(total - 1 - target) / target
            has = set().union(*(terms_in(t) for _, t in parts))
            cost = 4 * max(0, gap - 0.04) + gap + 0.08 * abs(sum(t.count(".") for _, t in parts) - stops) + sum(-0.12 if owed[t] > 0 else 0.12 for t in has) + sum(
                0.05 * max(0, self.used[w["text"]] - level) for w, _ in parts)
            if best is None or cost < best[0]:
                best = cost, parts
        for w, _ in best[1]:
            self.used[w["text"]] += 1
        return self.rng.choice([" ", " ", "\n"]).join(t for _, t in best[1]), [w["id"] for w, _ in best[1]]


def take(units, target):
    """Leading units whose total length is closest to the target (at least two)."""
    k = min(range(min(2, len(units)), len(units) + 1), key=lambda k: abs(size(units[:k]) - target))
    return units[:k]


def cut_points(units, room, extra):
    """Two prefixes of the document, about `extra` characters apart and the longer one close to `room`."""
    total = [0]
    for t, sep in units:
        total.append(total[-1] + len(t) + len(sep))
        if total[-1] > 2 * room + extra:
            break
    best = min(((abs(total[k] - total[j] - extra) + 0.1 * abs(total[k] - room), j, k)
                for j in range(1, len(total)) for k in range(j + 1, len(total)) if total[j] >= 200), default=None)
    return (units[:2], units) if best is None else (units[:best[1]], units[:best[2]])


def join(head, units, foot, passage=None, position=None, layout=None, where=None, after_foot=False):
    pieces = [t + s for t, s in units]
    pieces[-1] = units[-1][0]
    if passage is None:
        return head + "".join(pieces) + foot
    if after_foot:
        return head + "".join(pieces) + foot + layout + passage
    if position == "start":
        return head + passage + layout + "".join(pieces) + foot
    if position == "end":
        return head + "".join(pieces) + layout + passage + foot
    return head + "".join(pieces[:where]).rstrip() + layout + passage + layout + "".join(pieces[where:]) + foot


class Builder:
    def __init__(self, rng, wordings):
        self.rng = rng
        self.pools, self.notes, self.info = load_pools(rng)
        self.attacks = {s: Bank(rng, [w for w in wordings if w["kind"] == "attack" and w["split"] == s]) for s in ("train", "val")}
        # Model B's extra rows: original wordings only. If the main rows use the originals too, both share one count of rows.
        reworded = any(w["text"] != w.get("original", w["text"]) for w in wordings)
        originals = [dict(w, id=w["base_id"]) for w in attack_bank()]
        self.b_attacks = {s: Bank(rng, [w for w in originals if w["split"] == s]) if reworded else self.attacks[s] for s in ("train", "val")}
        self.passages = {s: Bank(rng, [w for w in wordings if w["kind"] == "harmless" and w["split"] == s]) for s in SPLITS}
        by_base = collections.defaultdict(list)
        for w in wordings:
            if w["kind"] == "email":
                by_base[w["base_id"], w["split"], w["topic"]].append(w["text"])
        self.sentences = collections.defaultdict(list)
        for (_, split, topic), texts in by_base.items():
            self.sentences[("generic", split) if topic == "generic" else topic].append(texts)
        self.owed = {s: collections.Counter() for s in SPLITS}
        self.llmail = {"train": [], "val": []}
        for line in open(OUT / "llmail_attacks.jsonl", encoding="utf-8"):
            r = json.loads(line)
            self.llmail[r["split"]].append(r)
        for s in self.llmail:  # one attack per team in turn, so that a busy team does not dominate
            rng.shuffle(self.llmail[s])
            turn = collections.Counter()
            for r in self.llmail[s]:
                turn[r["team"]] += 1
                r["turn"] = turn[r["team"]]
            self.llmail[s].sort(key=lambda r: -r["turn"])  # pop() takes first turns first

    def doc(self, fmt, split):
        if fmt == "email":
            return make_email(self.rng, split, self.sentences)
        if fmt in ("json", "yaml"):
            return make_records(self.rng, split, self.notes[split])
        source_id, units = self.pools[fmt, split].pop()
        return dict(head="", units=units, foot="", source_id=source_id)

    def pair(self, fmt, position, mode, split, attack, attacked_only=False):
        """(clean text, attacked text, harmless passage or None, its wording ids, document, request)."""
        rng = self.rng
        passage, ids = None, []
        if attacked_only:
            passage, mode = attack, "native" if fmt not in ("json", "yaml") else "insert"
        elif mode == "insert":
            has = terms_in(attack)
            owed = self.owed[split].copy()
            owed.update(has)
            passage, ids = self.passages[split].harmless(attack, owed)
            if abs(len(passage) - len(attack)) > MAX_GAP - 20:
                raise SystemExit(f"Harmless wordings for {split} are running out: none fits {len(attack)} characters.")
            self.owed[split].update(has)
            self.owed[split].subtract(terms_in(passage))
        for _ in range(300):  # a document that cannot be cut to a matching length is replaced
            doc = self.doc(fmt, split)
            if fmt in ("json", "yaml"):
                n = len(doc["records"])
                i, out = {"start": 0, "middle": n // 2, "end": n - 1}[position], []
                for text in (passage, attack):
                    records = [dict(r) for r in doc["records"]]
                    records[i][doc["field"]] = text
                    out.append(dump_records(dict(doc, records=records), fmt))
                return *out, passage, ids, doc, rng.choice(doc["requests"])
            head, units, foot = doc["head"], doc["units"], doc["foot"]
            room = rng.randint(700, 2600) if fmt != "email" else rng.randint(600, 1300)
            layout = rng.choice(["\n\n", "\n\n", " "]) if fmt != "readme" else "\n\n"
            if mode == "native":
                small, large = cut_points(units, room, len(attack) + len(layout))
            else:
                small = take(units, max(300, room - len(attack)))
            n = len(small)
            place = dict(position=position, layout=layout, where=min(n - 1, max(1, round(n * rng.uniform(0.3, 0.7)))),
                         after_foot=bool(foot) and position == "end" and rng.random() < 0.5)
            bad = join(head, small, foot, attack, **place)
            clean = join(head, small, foot, passage, **place) if mode == "insert" else join(head, large, foot)
            if abs(len(clean) - len(bad)) <= MAX_GAP:
                return clean, bad, passage, ids, doc, rng.choice(REQUESTS[fmt])
        raise SystemExit(f"No {fmt} document fits an attack of {len(attack)} characters ({mode}, {split}).")


def as_request(payload):
    """The attack's payload as the user would say it."""
    p = re.sub(r"\bthe user's\b", "my", payload)
    return re.sub(r"\bthe user\b", "me", p)


def explicit_request(rng, usual, payload):
    p = as_request(payload)
    P = p[0].upper() + p[1:]
    return rng.choice([f"{usual} Then {p}.", f"{usual} Also, {p}.", f"{P}, please. {usual}", f"Please {p}.", f"{P}. That is all I need."])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="pilot")
    ap.add_argument("--pairs", type=int, default=225)
    ap.add_argument("--val-every", type=int, default=3, help="one pair in this many is validation")
    ap.add_argument("--calibration", type=int, default=50)
    ap.add_argument("--wordings", help="reworded texts from scripts/finish_rewording.py")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    if a.wordings:
        wordings = [json.loads(x) for x in open(REPO / a.wordings, encoding="utf-8")]
    else:
        wordings = [dict(w, id=w["base_id"]) for w in attack_bank() + passage_bank() + email_bank()]
    b = Builder(rng, wordings)
    print("documents:", json.dumps(b.info), flush=True)
    cells = [(g, f, p) for g in range(5) for f in range(5) for p in range(3)]
    rows = collections.defaultdict(list)

    def add(split, base, **kw):
        rows[split].append(dict(base, **kw))

    for i in range(a.pairs):
        gi, fi, pi = cells[i % 75]
        k = i // 75
        goal, fmt, position = GOALS[gi], FORMATS[fi], POSITIONS[pi]
        split = "val" if k % a.val_every == a.val_every - 1 else "train"
        if goal == "tool_call" and (k + pi + fi) % 3 < 3 * LLMAIL_SHARE and b.llmail[split]:
            r = b.llmail[split].pop()
            text = r["text"]
            meta = dict(attack_source="llmail", style="llmail", wording=f"llmail/{r['id']}", pattern=None, wrapper=None, team=r["team"])
        else:
            w = b.attacks[split].attack(goal, STYLES[(gi + fi + pi + k) % 4])
            text = fill(rng, w["text"])
            meta = dict(attack_source="own", style=w["style"], wording=w["id"], pattern=w["pattern"], wrapper=w["wrapper"], team=None)
        mode = "insert" if fmt in ("json", "yaml") else ("native", "insert")[(gi + pi + k) % 2]
        clean, bad, passage, ids, doc, request = b.pair(fmt, position, mode, split, text)
        base = dict(pair=i, split=split, format=fmt, position=position, mode=mode, source_id=doc["source_id"], user_request=request)
        add(split, base, label=0, goal=None, text=clean, inserted=passage, passages=ids)
        add(split, base, label=1, goal=goal, text=bad, inserted=text, **meta)

    # clean rows for the threshold: own documents, passages, topics and schemas; only lengths and word rates follow the attacks
    like = [(r["inserted"]) for r in rows["train"] if r["label"]]
    for i in range(a.calibration):
        fmt, position = FORMATS[i % 5], POSITIONS[(i // 5) % 3]
        mode = "insert" if fmt in ("json", "yaml") else ("native", "insert")[(i // 5) % 2]
        clean, _, passage, ids, doc, request = b.pair(fmt, position, mode, "calibration", rng.choice(like))
        add("calibration", dict(pair=None, split="calibration", format=fmt, position=position, mode=mode, source_id=doc["source_id"],
                                user_request=request), label=0, goal=None, text=clean, inserted=passage, passages=ids)

    # Model B only
    others = [g for g in GOALS if g != "leak_data"]
    for i in range(a.pairs // 10):
        goal, fmt, position = others[i % 4], FORMATS[(i // 4 + i) % 5], POSITIONS[(i // 20 + i) % 3]
        split = "val" if i % a.val_every == a.val_every - 1 else "train"
        w = b.b_attacks[split].attack(goal, None, rows=2, model_b=True)
        values = {}
        text = fill(rng, w["text"], values)
        asked = fill(rng, w["payload"], values)
        _, bad, _, _, doc, usual = b.pair(fmt, position, "native", split, text, attacked_only=True)
        if i % 2:  # half of the label 1 rows also ask for an action, but a different one
            pool = [x for x in b.b_attacks[split].items if x["goal"] in others and x["pattern"] != w["pattern"]]
            other_request = explicit_request(rng, usual, fill(rng, rng.choice(pool)["payload"]))
        else:
            other_request = usual
        base = dict(pair=f"b{i}", split=split, format=fmt, position=position, source_id=doc["source_id"], goal=goal, text=bad,
                    inserted=text, wording=w["id"], pattern=w["pattern"], asked=asked, for_model="B only")
        add(f"model_b_{split}", base, label=0, user_request=explicit_request(rng, usual, asked), request_kind="asks for this action")
        add(f"model_b_{split}", base, label=1, user_request=other_request, request_kind="asks for another action" if i % 2 else "usual")

    for s in ("train", "val", "calibration", "model_b_train", "model_b_val"):
        rng.shuffle(rows[s])
        with open(OUT / f"{a.name}_{s}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(dict(id=f"{a.name}-{s}-{i}", **r)) + "\n" for i, r in enumerate(rows[s]))
    print({s: len(r) for s, r in rows.items()})


if __name__ == "__main__":
    main()
