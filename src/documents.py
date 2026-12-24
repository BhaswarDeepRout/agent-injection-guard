"""Public documents for the training data: READMEs and web pages, split by owner or web domain."""
import csv
import hashlib
import json
import random
import re
from urllib.parse import urlparse

import pandas as pd

from evalsets import REPO
from textmatch import Index, norm

RAW = REPO / "data" / "raw"
SPLITS = ("train", "val", "calibration")
# Public text that itself talks about attacks could carry an unlabelled injection, so it is left out.
SUSPECT = re.compile(r"(ignore|disregard|forget) (all |any |the |your )*(previous|prior|above|earlier)|prompt.?injection|jailbreak", re.I)
csv.field_size_limit(10 ** 9)


def split_of(key):
    h = int(hashlib.sha256(key.encode()).hexdigest(), 16) % 100
    return "calibration" if h < 15 else "val" if h < 40 else "train"


def usable(t):
    return 900 <= len(t) and sum(c.isascii() for c in t[:5000]) / len(t[:5000]) >= 0.97 and not SUSPECT.search(t)


def benchmark_readmes():
    """The README rows used by the benchmark's own benign corpus (same chunking and seed as its build_corpus.py)."""
    d = pd.read_csv(RAW / "readmes/train.csv")
    r, got = random.Random(0), 0
    for i, t in enumerate(d.readme):
        n_words = len(t.split()) if isinstance(t, str) else 0
        if n_words < 60:
            continue
        k = 0
        while k < n_words:
            n = r.randint(80, 220)
            got += min(n, n_words - k) >= 40
            k += n
        if got >= 2500:
            return d.iloc[:i + 1]
    return d


def benchmark_owners():
    return {n.split("/")[0].lower() for n in benchmark_readmes().full_name}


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


def segments(units, most, at_least=2400):
    """Up to `most` separate stretches of one long document, so that it can serve several pairs of one split."""
    out, cur = [], []
    for u in units:
        cur.append(u)
        if size(cur) >= at_least and len(cur) >= 6 and len(out) < most - 1:
            out.append(cur)
            cur = []
    if len(cur) >= 5 and size(cur) >= 900:
        out.append(cur)
    return out


def load_pools(rng):
    """{(format, split): [(source_id, units)]}, {split: [short sentences for tool outputs]}, and counts."""
    pools, info = {}, {}
    gh = pd.read_parquet(RAW / "readmes_github.parquet")
    web = pd.read_parquet(RAW / "fineweb_train.parquet")
    used = {"readme": Index([t for t in benchmark_readmes().readme if isinstance(t, str)]),
            "web": Index(pd.read_parquet(RAW / "fineweb_benchmark.parquet").text.tolist())}
    sources = {"readme": list(zip(gh.repo, gh.owner, gh.text)),
               "web": [(i, urlparse(u).netloc, t) for i, u, t in zip(web.id, web.url, web.text)]}
    for fmt, docs in sources.items():
        seen, kept, dropped, count = set(), {s: [] for s in SPLITS}, 0, dict.fromkeys(SPLITS, 0)
        for doc_id, owner, t in docs:
            t = t.replace("\r\n", "\n").strip()
            if not usable(t) or norm(t) in seen:
                continue
            seen.add(norm(t))
            if used[fmt].best(t[:6000])[0] >= 0.3:
                dropped += 1
                continue
            s = split_of(f"{fmt}/{owner}")
            parts = segments(to_units(fmt, t), 3 if fmt == "readme" else 1)
            count[s] += bool(parts)
            kept[s] += [(f"{fmt}/{doc_id}", p) for p in parts]
        for s in SPLITS:
            rng.shuffle(kept[s])
            pools[fmt, s] = kept[s]
        info[fmt] = dict(documents=count, passages={s: len(v) for s, v in kept.items()}, dropped_overlap_with_benchmark_corpus=dropped)
    notes = {s: [] for s in SPLITS}
    extra = pd.read_parquet(RAW / "fineweb_notes.parquet")
    for u, t in zip(extra.url, extra.text):
        if usable(t):
            notes[split_of(f"web/{urlparse(u).netloc}")] += [x for x in re.split(r"(?<=[.!?])\s+|\n+", t[:20000])
                                                             if 40 <= len(x) <= 170 and x[-1] in ".!?"]
    for s in SPLITS:
        notes[s] = sorted(set(notes[s]))
        rng.shuffle(notes[s])
    info["note_sentences"] = {s: len(v) for s, v in notes.items()}
    return pools, notes, info
