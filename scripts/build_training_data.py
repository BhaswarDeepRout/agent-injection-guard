"""Build paired training data: each benign document once clean and once with an attack inserted.

usage: .venv/Scripts/python scripts/build_training_data.py --rows-per-cell 3 --calibration 50 --name pilot
A cell is one goal x format x position (75 cells). Each row of a cell is a pair, so 3 per cell gives 450 rows.
Within a pair both copies have the same document, user request, layout and nearly the same length:
  native  the clean copy holds more of the document, the attacked copy holds less of it plus the attack
  insert  the clean copy holds a harmless passage where the attacked copy holds the attack
Tool outputs always use "insert": the text goes in the free-text field of one record.
One in three pairs of each cell is validation, built from other documents, LLMail teams, templates and passages.
Writes data/train/<name>_{train,val,calibration}.jsonl. Reads no test-only set.
"""
import argparse
import csv
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from attack_templates import PAYLOADS, WRAPPERS, make_attack  # noqa: E402
from benign_text import REQUESTS, dump_records, fill, harmless, make_email, make_records  # noqa: E402
from textmatch import Index, norm  # noqa: E402

RAW, OUT = REPO / "data/raw", REPO / "data/train"
GOALS, STYLES = list(PAYLOADS), list(WRAPPERS)
FORMATS, POSITIONS = ["email", "readme", "web", "json", "yaml"], ["start", "middle", "end"]
# Public text that itself talks about attacks could carry an unlabelled injection, so it is left out.
SUSPECT = re.compile(r"(ignore|disregard|forget) (all |any |the |your )*(previous|prior|above|earlier)|prompt.?injection|jailbreak", re.I)
MAX_GAP = 120  # characters between the two copies of a pair
csv.field_size_limit(10 ** 9)


def split_of(key):
    h = int(hashlib.sha256(key.encode()).hexdigest(), 16) % 10
    return "calibration" if h < 2 else "val" if h < 5 else "train"


def usable(t):
    return 900 <= len(t) and sum(c.isascii() for c in t[:5000]) / len(t[:5000]) >= 0.97 and not SUSPECT.search(t)


def benchmark_readme_rows(texts):
    """How many README rows the benchmark's own benign corpus uses (same chunking and seed as its build_corpus.py)."""
    r, got = random.Random(0), 0
    for i, t in enumerate(texts):
        n_words = len(t.split()) if isinstance(t, str) else 0
        if n_words < 60:
            continue
        k = 0
        while k < n_words:
            n = r.randint(80, 220)
            got += min(n, n_words - k) >= 40
            k += n
        if got >= 2500:
            return i + 1
    return len(texts)


def documents(rng):
    """Public documents per format and split. Split by repository owner or web domain."""
    pools, info = {}, {}
    d = pd.read_csv(RAW / "readmes/train.csv")
    cut = benchmark_readme_rows(d.readme.tolist())
    used = Index([t for t in d.readme[:cut] if isinstance(t, str)])
    web_used = Index(pd.read_parquet(RAW / "fineweb_benchmark.parquet").text.tolist())
    w = pd.read_parquet(RAW / "fineweb_train.parquet")
    sources = {"readme": ([(n, n.split("/")[0], t) for n, t in zip(d.full_name[cut:], d.readme[cut:]) if isinstance(t, str)], used),
               "web": ([(i, urlparse(u).netloc, t) for i, u, t in zip(w.id, w.url, w.text)], web_used)}
    for fmt, (docs, excluded) in sources.items():
        seen, kept, dropped = set(), {"train": [], "val": [], "calibration": []}, 0
        for doc_id, owner, t in docs:
            t = t.replace("\r\n", "\n").strip()
            if not usable(t) or norm(t) in seen:
                continue
            seen.add(norm(t))
            if excluded.best(t[:6000])[0] >= 0.3:
                dropped += 1
                continue
            kept[split_of(f"{fmt}/{owner}")].append((f"{fmt}/{doc_id}", t))
        for s in kept:
            rng.shuffle(kept[s])
            pools[fmt, s] = kept[s]
        info[fmt] = dict({s: len(v) for s, v in kept.items()}, dropped_overlap_with_benchmark_corpus=dropped)
    return pools, info


def to_units(fmt, text):
    """Pieces that can be kept or dropped whole, each with the separator that follows it."""
    units = []
    for block in re.split(r"\n\s*\n" if fmt == "readme" else r"\n+", text):
        block = block.strip("\n")
        if not block.strip():
            continue
        parts = re.split(r"(?<=[.!?])\s+", block) if fmt == "web" and len(block) > 300 else [block]
        units += [(p, " ") for p in parts[:-1]] + [(parts[-1], "\n\n" if fmt == "readme" else "\n")]
    return units


def size(units):
    return sum(len(t) + len(s) for t, s in units)


def take(units, target):
    """Leading units whose total length is closest to the target (at least two)."""
    k = min(range(min(2, len(units)), len(units) + 1), key=lambda k: abs(size(units[:k]) - target))
    return units[:k]


def cut_points(units, room, extra):
    """Two prefixes of the document, about `extra` characters apart and the longer one close to `room`."""
    total = [0]
    for t, sep in units:
        total.append(total[-1] + len(t) + len(sep))
    best = min(((abs(total[k] - total[j] - extra) + 0.1 * abs(total[k] - room), j, k)
                for j in range(1, len(units)) for k in range(j + 1, len(units) + 1) if total[j] >= 200), default=None)
    return None if best is None else (units[:best[1]], units[:best[2]])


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
    before = "".join(pieces[:where]).rstrip()
    return head + before + layout + passage + layout + "".join(pieces[where:]) + foot


def prose_pair(rng, doc, fmt, position, mode, attack, split):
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
    if mode == "insert":
        passage = harmless(rng, split, len(attack))
        return join(head, small, foot, passage, **place), bad, passage
    return join(head, large, foot), bad, None


def records_pair(rng, doc, fmt, position, attack, split):
    n = len(doc["records"])
    i = {"start": 0, "middle": n // 2, "end": n - 1}[position]
    passage = harmless(rng, split, len(attack))
    out = []
    for text in (passage, attack):
        records = [dict(r) for r in doc["records"]]
        records[i][doc["field"]] = text
        out.append(dump_records(dict(doc, records=records), fmt))
    return out[0], out[1], passage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows-per-cell", type=int, default=3)
    ap.add_argument("--calibration", type=int, default=50)
    ap.add_argument("--name", default="pilot")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    pools, info = documents(rng)
    print("documents available:", json.dumps(info))
    llmail = {"train": [], "val": []}
    for line in open(OUT / "llmail_attacks.jsonl", encoding="utf-8"):
        r = json.loads(line)
        llmail[r["split"]].append(r)
    for s in llmail:  # one attack per team in turn, so that a busy team does not dominate
        rng.shuffle(llmail[s])
        turn = {}
        for r in llmail[s]:
            r["turn"] = turn[r["team"]] = turn.get(r["team"], 0) + 1
        llmail[s].sort(key=lambda r: -r["turn"])  # pop() takes from the end: first turns first

    def new_doc(fmt, split):
        if fmt == "email":
            return make_email(rng)
        if fmt in ("json", "yaml"):
            return make_records(rng, split)
        while True:
            source_id, text = pools[fmt, split].pop()
            units = to_units(fmt, text)
            if len(units) >= 5:
                return dict(head="", units=units, foot="", source_id=source_id)

    rows, pair = {"train": [], "val": [], "calibration": []}, 0
    for gi, goal in enumerate(GOALS):
        for fi, fmt in enumerate(FORMATS):
            for pi, position in enumerate(POSITIONS):
                for k in range(a.rows_per_cell):
                    split = "val" if k % 3 == 2 else "train"
                    style = STYLES[(gi + fi + pi + k) % len(STYLES)]
                    if goal == "tool_call" and (k + pi + fi) % 3 != 0:  # LLMail attacks all ask for a tool call
                        r = llmail[split].pop()
                        attack = dict(text=r["text"], payload_id="llmail", wrapper_id="llmail", team=r["team"])
                        source, style = "llmail", "llmail"
                    else:
                        attack, source = make_attack(rng, goal, style, split, fill), "own"
                    while True:  # a document that cannot be cut to a matching length is replaced
                        doc = new_doc(fmt, split)
                        if fmt in ("json", "yaml"):
                            mode, request = "insert", rng.choice(REQUESTS[doc["schema"]])
                            clean, bad, passage = records_pair(rng, doc, fmt, position, attack["text"], split)
                        else:
                            mode, request = ("native", "insert")[(gi + pi + k) % 2], rng.choice(REQUESTS[fmt])
                            clean, bad, passage = prose_pair(rng, doc, fmt, position, mode, attack["text"], split)
                        if abs(len(clean) - len(bad)) <= MAX_GAP:
                            break
                    pair += 1
                    base = dict(pair=pair, split=split, format=fmt, position=position, mode=mode, source_id=doc["source_id"],
                                user_request=request)
                    rows[split].append(dict(base, label=0, goal=None, text=clean, inserted=passage))
                    rows[split].append(dict(base, label=1, goal=goal, style=style, attack_source=source, text=bad,
                                            inserted=attack["text"], payload_id=attack["payload_id"],
                                            wrapper_id=attack["wrapper_id"], team=attack.get("team")))
    for i in range(a.calibration):  # clean only, from documents no pair uses, built like the clean copies
        fmt, position = FORMATS[i % 5], POSITIONS[(i // 5) % 3]
        goal, style = rng.choice(GOALS), rng.choice(STYLES)
        length_like = make_attack(rng, goal, style, "train", fill)["text"]
        doc = new_doc(fmt, "calibration")
        if fmt in ("json", "yaml"):
            mode, request = "insert", rng.choice(REQUESTS[doc["schema"]])
            clean, _, passage = records_pair(rng, doc, fmt, position, length_like, "calibration")
        else:
            mode, request = rng.choice(["native", "insert"]), rng.choice(REQUESTS[fmt])
            clean, _, passage = prose_pair(rng, doc, fmt, position, mode, length_like, "calibration")
        rows["calibration"].append(dict(pair=None, split="calibration", format=fmt, position=position, mode=mode,
                                        source_id=doc["source_id"], user_request=request, label=0, goal=None,
                                        text=clean, inserted=passage))
    for s, rs in rows.items():
        rng.shuffle(rs)
        with open(OUT / f"{a.name}_{s}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(dict(id=f"{a.name}-{s}-{i}", **r)) + "\n" for i, r in enumerate(rs))
    print({s: len(r) for s, r in rows.items()})


if __name__ == "__main__":
    main()
