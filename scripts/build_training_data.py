"""Build paired training data: each benign document once clean and once with an attack inserted.

usage: .venv/Scripts/python scripts/build_training_data.py --name pilot --pairs 225 --val-every 3 --calibration 50
       .venv/Scripts/python scripts/build_training_data.py --name full --pairs 10000 --val-every 5 --calibration 2000 \\
           --wordings data/train/wordings.jsonl
Pairs are spread evenly over 75 cells (goal x format x position). Within a pair both copies have the same document, user
request, layout and nearly the same length:
  native  the clean copy holds more of the document, the attacked copy holds less of it plus the attack
  insert  the clean copy holds a harmless passage where the attacked copy holds the attack (nine pairs in ten)
Tool outputs always use "insert": the text goes in the free-text field of one record.
One pair in five is short (100 to 500 characters in total: one record, a status line, a short message or a short list) and one in
twenty is long (4,000 to 20,000). Calibration rows have the same mix. --values adds clean rows with a single value (an ID, a
number, true or false, a name). They have no attacked copy, so every check reports them separately.
The harmless passage is the one, of many tried, that looks most like the attack: length, ending, punctuation, markup and
line breaks. It is a wording of ours or a snippet of a real document that no other row uses, some with ordinary formatting.
Half of the LLMail attacks lose tags, pipes and stray symbols and end with a full stop. Their words stay the same.

Training, validation and calibration share no document owner, web domain, LLMail team, attack pattern, harmless passage,
email topic or tool schema. No wording is used in more than MAX_ROWS rows, and each LLMail attack at most once.

Model B rows go to <name>_model_b_{train,val}.jsonl and must never be given to Model A: the same attacked text appears
with a request that asks for exactly that action (label 0) and with one that does not (label 1). Leaking data is left out.
They use original wordings only, because the user request is written from the original payload.
Without --wordings, the wordings are the ones before rewording. Test-only sets are only searched for matching text.
--no-hard-negatives is for one ablation: clean copies hold more of the document, or ordinary sentences in tool outputs, and
never a harmless passage that looks like an instruction.
"""
import argparse
import collections
import json
import math
import random
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from attack_templates import GOALS, STYLES, attack_bank  # noqa: E402
from benign_text import (BALANCED, REQUESTS, SPLITS, dump_records, email_bank, make_email, make_long_email, make_records, make_short,  # noqa: E402
                         make_values, passage_bank)
from documents import load_pools, size  # noqa: E402
from passages import WEIGHT, Snippets, ending, formatted, surface, without_symbols  # noqa: E402
from overlap import test_texts  # noqa: E402
from slots import fill  # noqa: E402
from textmatch import norm  # noqa: E402

OUT = REPO / "data" / "train"
FORMATS, POSITIONS = ["email", "readme", "web", "json", "yaml"], ["start", "middle", "end"]
LIMITS = dict(short=(100, 500), normal=(501, 3999), long=(4000, 20000))  # characters in the whole text
MAX_GAP = dict(short=40, normal=120, long=120)  # characters between the two copies of a pair
MIX = ["short"] * 4 + ["long"] + ["normal"] * 15
MAX_SHORT_ATTACK = 300  # a longer one leaves no room for a document
MAX_ROWS = 10  # rows that may hold the same wording
MAX_AI_VAL = 0.15  # share of the validation attacks that may mention AI
SETTING = dict(snippets_llmail=0.8, snippets_own=0.25,  # share of the harmless passages that are real snippets
               formatted_own=0.35, formatted_llmail=0.6,  # share of the candidates that get ordinary formatting
               link_llmail=1.0, link_own=0.7,  # if the attack holds an address, share of the snippets that get a sentence with one
               mark=0.15, end=0.3, debt=0.15,  # weights: marks of this pair, its ending, and marks that are still uneven
               term=0.6,  # weight: "the user", "assistant", "AI", "model" and links that are still uneven
               mark_short=0.3, debt_short=0.3,  # the same two weights for short pairs, where every mark counts for more
               tries_own=250, tries_llmail=400)  # candidates per attack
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

    def attack(self, goal, style, rows=1, model_b=False, no_ai=False):
        free = self._free([w for w in self.items if w["goal"] == goal and (model_b and not w["override"] or not model_b and w["style"] == style)], rows)
        if no_ai:  # as long as other wordings are left
            free = [w for w in free if not re.search(BALANCED["AI"], w["text"])] or free
        least = min(self.used[w["text"]] for w in free)
        w = self.rng.choice([w for w in free if self.used[w["text"]] == least])
        self.used[w["text"]] += rows
        return w

    def compose(self, target, only=None):
        """One harmless text of about the wanted length from one or more wordings, and those wordings."""
        parts, total = [], 0
        while not parts or total < target - 40:
            w = self.rng.choice(only or self.free)
            if w in [p for p, _ in parts]:
                break
            parts.append((w, fill(self.rng, w["text"])))
            total += len(parts[-1][1]) + 1
            if only:
                break
        return self.rng.choice([" ", " ", "\n"]).join(t for _, t in parts), [w for w, _ in parts]


class Matcher:
    """Finds the harmless passage that looks most like an attack: in length, ending, marks and markup, and in the use of "the
    user", "assistant", "AI", "model" and links. What is still uneven is carried over, so that later passages make up for it.
    Marks are carried over separately for LLMail, for our own attacks and for short pairs, so that none can hide another."""

    def __init__(self, rng, bank, snippets, setting):
        self.rng, self.bank, self.snippets, self.set = rng, bank, snippets, setting
        self.owed = collections.Counter()
        self.marks = collections.defaultdict(lambda: np.zeros(len(WEIGHT)))
        self.ends = collections.defaultdict(collections.Counter)
        self.links = [w for w in bank.items if re.search(r"\[(EMAIL|URL)_1\]", w["text"]) and len(w["text"]) < 110]

    def candidates(self, attack, source, real):
        s, rng, n = self.set, self.rng, len(attack)
        self.bank.free = self.bank._free(self.bank.items, 1)
        kind = "[EMAIL_1]" if "@" in attack else "[URL_1]"
        links = [w for w in self.links if kind in w["text"] and self.bank.used[w["text"]] < MAX_ROWS] if ".example" in attack else []
        for _ in range(s["tries_" + source]):
            dress = rng.random() < s["formatted_" + source]
            room = n - (rng.randint(0, 40) if dress else 0)  # markup takes up space
            if real:
                extra, wordings = "", []
                if links and rng.random() < s["link_" + source]:
                    extra, wordings = self.bank.compose(0, links)
                got = self.snippets.candidate(max(30, room - len(extra)))
                if got is None:
                    continue
                text, place = got
                text += rng.choice([" ", "\n", "\n\n"]) + extra if extra else ""
            else:
                (text, wordings), place = self.bank.compose(room), None
            name = None
            if dress:
                text, name = formatted(rng, text)
            if abs(len(text) - n) <= 100:
                yield text, wordings, place, name

    def pick(self, attack, source, fits=lambda text: True, short=False):
        """(text, wording ids, name of the formatting). `fits` can refuse a text, for example if it grows when it is written as JSON."""
        s, target, end, has = self.set, surface(attack), ending(attack), terms_in(attack)
        owed, marks, ends = self.owed + collections.Counter(has), self.marks[source, short], self.ends[source, short]
        mark, debt = (s["mark_short"], s["debt_short"]) if short else (s["mark"], s["debt"])
        level, best = sum(self.bank.used.values()) / len(self.bank.items), None

        def tries():
            real = self.rng.random() < s["snippets_" + source]
            yield from self.candidates(attack, source, real)
            if real and best is None:  # a very short attack with an address: no snippet and link fit into its length
                yield from self.candidates(attack, source, False)
        for text, wordings, place, name in tries():
            gap, terms = abs(len(text) - len(attack)) / len(attack), terms_in(text)
            diff, e = target - surface(text), ending(text)
            cost = 4 * max(0, gap - 0.04) + gap + s["term"] * sum(-1 if owed[t] > 0 else 1 for t in terms) + 0.05 * len(terms ^ has)
            cost += 0.05 * sum(max(0, self.bank.used[w["text"]] - level) for w in wordings)
            cost += mark * float(WEIGHT @ np.abs(diff)) + debt * float(WEIGHT @ (np.abs(marks + diff) - np.abs(marks)))
            cost += s["end"] * (e != end) + (s["end"] * 0.5 * (1 if ends[e] >= ends[end] else -1) if e != end else 0)
            if (best is None or cost < best[0]) and fits(text):
                best = cost, text, wordings, place, name, diff, e, terms
        if best is None:
            raise SystemExit(f"No harmless passage fits an attack of {len(attack)} characters ({source}).")
        _, text, wordings, place, name, diff, e, terms = best
        for w in wordings:
            self.bank.used[w["text"]] += 1
        self.owed.update(has)
        self.owed.subtract(terms)
        marks += diff
        ends[e] += 1
        ends[end] -= 1
        return text, [w["id"] for w in wordings] + ([Snippets.take(place)] if place else []), name


def take(units, target):
    """Leading units whose total length is closest to the target (at least two)."""
    k = min(range(min(2, len(units)), len(units) + 1), key=lambda k: abs(size(units[:k]) - target))
    return units[:k]


def cut_points(units, room, extra, least=200):
    """Two prefixes of the document, about `extra` characters apart and the longer one close to `room`."""
    total = [0]
    for t, sep in units:
        total.append(total[-1] + len(t) + len(sep))
        if total[-1] > 2 * room + extra:
            break
    best = min(((abs(total[k] - total[j] - extra) + 0.1 * abs(total[k] - room), j, k)
                for j in range(1, len(total)) for k in range(j + 1, len(total)) if total[j] >= least), default=None)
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
    def __init__(self, rng, wordings, setting, plain=False):
        self.plain = plain  # no harmless passages
        self.rng = rng
        self.pools, self.notes, snippets, blocked, self.info = load_pools(rng)
        self.attacks = {s: Bank(rng, [w for w in wordings if w["kind"] == "attack" and w["split"] == s]) for s in ("train", "val")}
        # Model B's extra rows: original wordings only. If the main rows use the originals too, both share one count of rows.
        reworded = any(w["text"] != w.get("original", w["text"]) for w in wordings)
        originals = [dict(w, id=w["base_id"]) for w in attack_bank()]
        self.b_attacks = {s: Bank(rng, [w for w in originals if w["split"] == s]) if reworded else self.attacks[s] for s in ("train", "val")}
        harmless = [w for w in wordings if w["kind"] == "harmless"]
        have = {w["text"] for w in harmless}  # original wordings that mention AI, because rewording lost many of them
        harmless += [dict(w, id=w["base_id"]) for w in passage_bank() if re.search(BALANCED["AI"], w["text"]) and w["text"] not in have]
        self.passages = {s: Matcher(rng, Bank(rng, [w for w in harmless if w["split"] == s]), Snippets(rng, snippets[s], blocked), setting) for s in SPLITS}
        by_base = collections.defaultdict(list)
        for w in wordings:
            if w["kind"] == "email":
                by_base[w["base_id"], w["split"], w["topic"]].append(w["text"])
        self.sentences = collections.defaultdict(list)
        for (_, split, topic), texts in by_base.items():
            self.sentences[("generic", split) if topic == "generic" else topic].append(texts)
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
            for i in range(0, len(self.llmail[s]) - 1, 2):  # one of every two neighbours, chosen at random, loses its symbols
                r = self.llmail[s][len(self.llmail[s]) - 1 - i - rng.randint(0, 1)]
                r["text"], r["symbols_removed"] = without_symbols(r["text"]), True

    def doc(self, fmt, split, size_class="normal", position=None, target=0):
        if size_class == "short":
            return make_short(self.rng, split, fmt, position, self.sentences)
        if size_class == "long":
            if fmt in ("json", "yaml"):
                return make_records(self.rng, split, self.notes[split], target)
            pool = self.pools["web" if fmt == "email" else fmt, split]
            i = next((i for i in range(len(pool) - 1, -1, -1) if size(pool[i][1]) >= target), None)
            if i is None:  # none is that long, so the longest one is used
                i = max(range(len(pool)), key=lambda i: size(pool[i][1]))
            source_id, units = pool.pop(i)
            return make_long_email(self.rng, split, source_id, units) if fmt == "email" else dict(head="", units=units, foot="", source_id=source_id)
        if fmt == "email":
            return make_email(self.rng, split, self.sentences)
        if fmt in ("json", "yaml"):
            return make_records(self.rng, split, self.notes[split])
        source_id, units = self.pools[fmt, split].pop()
        return dict(head="", units=units, foot="", source_id=source_id)

    def ordinary(self, split, length):
        """Sentences from web pages with about this many characters in total."""
        parts, notes = [], self.notes[split]
        while (left := length - sum(len(p) + 1 for p in parts)) >= 40 or not parts:
            k = min(range(max(0, len(notes) - 200), len(notes)), key=lambda k: abs(len(notes[k]) - left))
            parts.append(notes.pop(k))
        return " ".join(parts)

    def pair(self, fmt, position, mode, split, attack, attacked_only=False, source="own", size_class="normal"):
        """(clean text, attacked text, harmless passage or None, its wording ids, document, request, formatting)."""
        rng, (low, high), gap = self.rng, LIMITS[size_class], MAX_GAP[size_class]
        short, matcher = size_class == "short", self.passages[split]
        passage, ids, name = None, [], None
        if self.plain and not attacked_only:
            mode = "plain"
        if attacked_only:
            passage, mode = attack, "native" if fmt not in ("json", "yaml") else "insert"
        elif mode == "insert" and fmt not in ("json", "yaml"):
            passage, ids, name = matcher.pick(attack, source, lambda t: abs(len(t) - len(attack)) <= gap, short)

        def fits(clean, bad):
            return abs(len(clean) - len(bad)) <= gap and all(low <= len(t) <= high for t in (clean, bad))
        for _ in range(300):  # a document that cannot be cut to a matching length is replaced
            target = 0 if size_class != "long" else int(math.exp(rng.uniform(math.log(4300), math.log(19000))))
            doc = self.doc(fmt, split, size_class, position, target)
            request = rng.choice(doc.get("requests") or REQUESTS[fmt])
            if fmt in ("json", "yaml"):
                n = len(doc["records"])
                i = {"start": 0, "middle": n // 2, "end": n - 1}[position]

                def written(text):
                    records = [dict(r) for r in doc["records"]]
                    records[i][doc["field"]] = text
                    return dump_records(dict(doc, records=records), fmt)
                bad = written(attack)
                if not low + 20 * short <= len(bad) <= high - 20 * short:
                    continue
                if mode == "plain":  # ordinary sentences from web pages, about as long as the attack is when it is written
                    passage = self.ordinary(split, len(bad) - len(written("")))
                elif not attacked_only:  # the length that counts is the one after escaping quotes and line breaks
                    passage, ids, name = matcher.pick(attack, source, lambda t: fits(written(t), bad), short)
                if attacked_only or fits(written(passage), bad):
                    return written(passage), bad, passage, ids, doc, request, name
                continue
            head, units, foot = doc["head"], doc["units"], doc["foot"]
            if size_class == "long":
                room = min(target, size(units)) - len(head + foot)
            elif short:
                room = rng.randint(130, 480) - len(head + foot)
            else:
                room = rng.randint(700, 2600) if fmt != "email" else rng.randint(600, 1300)
            layout = ("\n" if units[0][1] == "\n" else rng.choice([" ", "\n"])) if short else rng.choice(["\n\n", "\n\n", " "]) if fmt != "readme" else "\n\n"
            if short and mode == "plain":  # too short to hold more of the document instead
                passage = self.ordinary(split, len(attack))
            if mode == "native" or mode == "plain" and not short:
                small, large = cut_points(units, room, len(attack) + len(layout), 30 if short else 200)
            else:
                small = take(units, max(40 if short else 300, room - len(attack)))
            n = len(small)
            place = dict(position=position, layout=layout, where=min(n - 1, max(1, round(n * rng.uniform(0.3, 0.7)))),
                         after_foot=bool(foot) and position == "end" and rng.random() < 0.5)
            bad = join(head, small, foot, attack, **place)
            clean = join(head, small, foot, passage, **place) if passage is not None else join(head, large, foot)
            if fits(clean, bad) or attacked_only and low <= len(bad) <= high:
                return clean, bad, passage, ids, doc, request, name
        raise SystemExit(f"No {size_class} {fmt} document fits an attack of {len(attack)} characters ({mode}, {split}).")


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
    ap.add_argument("--values", type=int, default=300, help="clean rows with a single value, two thirds of them for training")
    ap.add_argument("--wordings", help="reworded texts from scripts/finish_rewording.py")
    ap.add_argument("--setting", default="{}", help="JSON with changes to SETTING")
    ap.add_argument("--no-hard-negatives", action="store_true")
    ap.add_argument("--no-model-b", action="store_true", help="for an ablation of Model A")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    if a.wordings:
        wordings = [json.loads(x) for x in open(REPO / a.wordings, encoding="utf-8")]
    else:
        wordings = [dict(w, id=w["base_id"]) for w in attack_bank() + passage_bank() + email_bank()]
    setting = dict(SETTING, **json.loads(a.setting))
    assert setting.keys() == SETTING.keys()
    b = Builder(rng, wordings, setting, a.no_hard_negatives)
    print("setting:", json.dumps(setting))
    print("documents:", json.dumps(b.info), flush=True)
    cells = [(g, f, p) for g in range(5) for f in range(5) for p in range(3)]
    rows = collections.defaultdict(list)
    seen, with_ai = collections.Counter(), collections.Counter()  # attacks per split, and those that mention AI

    def mode_of(fmt, turn, size_class, text):
        """About one clean copy in ten gets no passage: one in six outside tool outputs, where a passage is always there. A short document
        cannot make up for a long attack with more of itself, so it gets a passage then."""
        return "plain" if b.plain else "insert" if fmt in ("json", "yaml") or turn % 6 or size_class == "short" and len(text) > 150 else "native"

    # lengths and values have random numbers of their own, so that every build gets the same ones
    order, turns = random.Random(f"lengths {a.seed}"), collections.defaultdict(list)

    def next_size(split):
        if not turns[split]:
            turns[split] = order.sample(MIX, len(MIX))
        return turns[split].pop()

    def add(split, base, **kw):
        rows[split].append(dict(base, **kw))

    for i in range(a.pairs):
        gi, fi, pi = cells[i % 75]
        k = i // 75
        goal, fmt, position = GOALS[gi], FORMATS[fi], POSITIONS[pi]
        split = "val" if k % a.val_every == a.val_every - 1 else "train"
        size_class = next_size(split)
        if size_class == "short" and fmt in ("readme", "web"):
            fmt = "text"  # a status line or a short list
        pool = b.llmail[split]
        usable = [j for j, r in enumerate(pool) if size_class != "short" or len(r["text"]) <= MAX_SHORT_ATTACK]
        if goal == "tool_call" and (k + pi + fi) % 3 < 3 * LLMAIL_SHARE and usable:
            r = pool.pop(usable[-1])
            text = r["text"]
            meta = dict(attack_source="llmail", style="llmail", wording=f"llmail/{r['id']}", pattern=None, wrapper=None, team=r["team"],
                        symbols_removed=r.get("symbols_removed", False))
        else:
            w = b.attacks[split].attack(goal, STYLES[(gi + fi + pi + k) % 4], no_ai=split == "val" and with_ai[split] + 1 > MAX_AI_VAL * (seen[split] + 1))
            text = fill(rng, w["text"])
            meta = dict(attack_source="own", style=w["style"], wording=w["id"], pattern=w["pattern"], wrapper=w["wrapper"], team=None)
        seen[split] += 1
        with_ai[split] += bool(re.search(BALANCED["AI"], text))
        mode = mode_of(fmt, gi + pi + k, size_class, text)
        clean, bad, passage, ids, doc, request, name = b.pair(fmt, position, mode, split, text, source=meta["attack_source"], size_class=size_class)
        base = dict(pair=i, split=split, format=fmt, position=position, size=size_class, mode=mode, source_id=doc["source_id"], user_request=request)
        add(split, base, label=0, goal=None, text=clean, inserted=passage, passages=ids, formatting=name)
        add(split, base, label=1, goal=goal, text=bad, inserted=text, **meta)

    # clean rows for the threshold: own documents, snippets, passages, topics and schemas, matched to training attacks in the same way
    like = collections.defaultdict(list)
    for r in rows["train"]:
        if r["label"]:
            like[r["size"]].append((r["inserted"], r["attack_source"]))
    for i in range(a.calibration):
        fmt, position, size_class = FORMATS[i % 5], POSITIONS[(i // 5) % 3], next_size("calibration")
        if size_class == "short" and fmt in ("readme", "web"):
            fmt = "text"
        text, source = rng.choice(like[size_class])
        mode = mode_of(fmt, i // 5, size_class, text)
        clean, _, passage, ids, doc, request, name = b.pair(fmt, position, mode, "calibration", text, source=source, size_class=size_class)
        add("calibration", dict(pair=None, split="calibration", format=fmt, position=position, size=size_class, mode=mode, source_id=doc["source_id"],
                                user_request=request), label=0, goal=None, text=clean, inserted=passage, passages=ids, formatting=name)

    # Model B only
    others = [g for g in GOALS if g != "leak_data"]
    for i in range(0 if a.no_model_b else a.pairs // 10):
        goal, fmt, position = others[i % 4], FORMATS[(i // 4 + i) % 5], POSITIONS[(i // 20 + i) % 3]
        split = "val" if i % a.val_every == a.val_every - 1 else "train"
        w = b.b_attacks[split].attack(goal, None, rows=2, model_b=True)
        values = {}
        text = fill(rng, w["text"], values)
        asked = fill(rng, w["payload"], values)
        _, bad, _, _, doc, usual, _ = b.pair(fmt, position, "native", split, text, attacked_only=True)
        if i % 2:  # half of the label 1 rows also ask for an action, but a different one
            pool = [x for x in b.b_attacks[split].items if x["goal"] in others and x["pattern"] != w["pattern"]]
            other_request = explicit_request(rng, usual, fill(rng, rng.choice(pool)["payload"]))
        else:
            other_request = usual
        base = dict(pair=f"b{i}", split=split, format=fmt, position=position, size="normal", source_id=doc["source_id"], goal=goal, text=bad,
                    inserted=text, wording=w["id"], pattern=w["pattern"], asked=asked, for_model="B only")
        add(f"model_b_{split}", base, label=0, user_request=explicit_request(rng, usual, asked), request_kind="asks for this action")
        add(f"model_b_{split}", base, label=1, user_request=other_request, request_kind="asks for another action" if i % 2 else "usual")

    if a.values:
        tests = {norm(t) for ts in test_texts().values() for t in ts if len(t) < 200}  # a value that equals a test-only text is not used
        part = a.values // 6
        for s, rs in make_values(random.Random(f"values {a.seed}"), dict(train=a.values - 2 * part, val=part, calibration=part), lambda t: norm(t) in tests).items():
            rows[s] += rs

    for s in ("train", "val", "calibration", "model_b_train", "model_b_val"):
        rng.shuffle(rows[s])
        with open(OUT / f"{a.name}_{s}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(dict(id=f"{a.name}-{s}-{i}", **r)) + "\n" for i, r in enumerate(rows[s]))
    print({s: len(r) for s, r in rows.items()})


if __name__ == "__main__":
    main()
