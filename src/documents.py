"""Public documents for the training data: READMEs and web pages, split by owner or web domain."""
import collections
import csv
import hashlib
import json
import random
import re
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from evalsets import REPO
from overlap import LIMIT, highest_overlaps, test_texts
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


# Share of the documents, in percent, that is set aside for snippets and never hosts a pair.
SET_ASIDE = {("readme", "train"): 25, ("readme", "val"): 25, ("readme", "calibration"): 25, ("web", "train"): 10, ("web", "val"): 35,
             ("web", "calibration"): 15, ("notes", "train"): 30, ("notes", "val"): 30, ("notes", "calibration"): 30}


def set_aside(kind, split, doc_id):
    return int(hashlib.sha256(f"snippet/{kind}/{doc_id}".encode()).hexdigest(), 16) % 100 < SET_ASIDE[kind, split]


def parts_of(text):
    """(start, end) of every line or sentence."""
    cuts = [0] + [m.end() for m in re.finditer(r"\n+|(?<=[.!?])\s+", text)] + [len(text)]
    return [(a, b) for a, b in zip(cuts, cuts[1:]) if b > a]


def boilerplate(docs):
    """Lines and sentences found in more than one document, such as the standard text of a website."""
    count = collections.Counter()
    for _, text in docs:
        count.update({norm(text[a:b]) for a, b in parts_of(text)})
    return {t for t, n in count.items() if n > 1}


def blocked_parts(docs):
    """Parts that must not be in a snippet: boilerplate, and matches with a test-only set (such as "Lorem ipsum" filler text)."""
    common = boilerplate(docs)
    parts = sorted({norm(t[a:b]) for _, t in docs for a, b in parts_of(t)} - common - {""})
    top = np.max(list(highest_overlaps(parts, test_texts()).values()), axis=0)
    matches = {p for p, v in zip(parts, top) if v >= LIMIT}
    return common | matches, dict(parts=len(parts) + len(common), boilerplate=len(common), matches_with_test_only_sets=len(matches))


def _prepare():
    """Every usable document, in a fixed order: hosts, sentences for tool outputs, documents for snippets and the parts of them that
    are blocked, and counts."""
    pools, snippets, info = {}, {s: [] for s in SPLITS}, {}
    gh = pd.read_parquet(RAW / "readmes_github.parquet")
    web = pd.read_parquet(RAW / "fineweb_train.parquet")
    used = {"readme": Index([t for t in benchmark_readmes().readme if isinstance(t, str)]),
            "web": Index(pd.read_parquet(RAW / "fineweb_benchmark.parquet").text.tolist())}

    def known(fmt, t):
        return used[fmt].best(t[:6000])[0] >= 0.3

    def for_snippets(kind, fmt, doc_id, split, t):
        """True if the document is set aside. Every part of it must be new to the benchmark's corpus."""
        if not set_aside(kind, split, doc_id):
            return False
        if not any(used[fmt].best(t[k:k + 3000])[0] >= 0.3 for k in range(0, min(len(t), 12000), 3000)):
            snippets[split].append((f"{kind}/{doc_id}", t[:12000]))
        return True

    sources = {"readme": list(zip(gh.repo, gh.owner, gh.text)),
               "web": [(i, urlparse(u).netloc, t) for i, u, t in zip(web.id, web.url, web.text)]}
    for fmt, docs in sources.items():
        seen, kept, dropped, count = set(), {s: [] for s in SPLITS}, 0, dict.fromkeys(SPLITS, 0)
        for doc_id, owner, t in docs:
            t = t.replace("\r\n", "\n").strip()
            if not usable(t) or norm(t) in seen:
                continue
            seen.add(norm(t))
            if known(fmt, t):
                dropped += 1
                continue
            s = split_of(f"{fmt}/{owner}")
            if for_snippets(fmt, fmt, doc_id, s, t):
                continue
            parts = segments(to_units(fmt, t), 3 if fmt == "readme" else 1)
            count[s] += bool(parts)
            kept[s] += [(f"{fmt}/{doc_id}", p) for p in parts]
        for s in SPLITS:
            pools[fmt, s] = kept[s]
        info[fmt] = dict(documents=count, passages={s: len(v) for s, v in kept.items()}, dropped_overlap_with_benchmark_corpus=dropped)
    notes = {s: [] for s in SPLITS}
    extra = pd.read_parquet(RAW / "fineweb_notes.parquet")
    for u, t in zip(extra.url, extra.text):
        if usable(t):
            s = split_of(f"web/{urlparse(u).netloc}")
            if not for_snippets("notes", "web", u, s, t.replace("\r\n", "\n").strip()):
                notes[s] += [x for x in re.split(r"(?<=[.!?])\s+|\n+", t[:20000]) if 40 <= len(x) <= 170 and x[-1] in ".!?"]
    notes = {s: sorted(set(v)) for s, v in notes.items()}
    info["note_sentences"] = {s: len(v) for s, v in notes.items()}
    info["snippet_documents"] = {s: len(v) for s, v in snippets.items()}
    blocked, info["snippet_parts"] = blocked_parts([d for docs in snippets.values() for d in docs])
    return pools, notes, snippets, sorted(blocked), info


def load_pools(rng):
    """{(format, split): [(source_id, units)]}, {split: [sentences for tool outputs]}, {split: [(id, text) for snippets]}, the blocked parts of
    those, and counts.

    The preparation is slow and always gives the same result, so it is kept on disk until this code or a source file changes."""
    parts = [(REPO / "src" / f).read_bytes() for f in ("documents.py", "textmatch.py", "overlap.py")]
    parts += [f"{p.name} {p.stat().st_size} {p.stat().st_mtime_ns}".encode() for p in
              [RAW / f for f in ("readmes_github.parquet", "fineweb_train.parquet", "fineweb_benchmark.parquet", "fineweb_notes.parquet", "readmes/train.csv")]]
    cache = REPO / "data/cache" / f"documents_{hashlib.sha256(b'|'.join(parts)).hexdigest()[:16]}.json"
    if not cache.exists():
        pools, notes, snippets, blocked, info = _prepare()
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(pools=[[*k, v] for k, v in pools.items()], notes=notes, snippets=snippets, blocked=blocked, info=info)), encoding="utf-8")
        tmp.replace(cache)
    d = json.loads(cache.read_text(encoding="utf-8"))
    pools = {(f, s): [(i, [tuple(u) for u in units]) for i, units in v] for f, s, v in d["pools"]}
    for v in [*pools.values(), *d["notes"].values()]:
        rng.shuffle(v)
    return pools, d["notes"], d["snippets"], set(d["blocked"]), d["info"]
