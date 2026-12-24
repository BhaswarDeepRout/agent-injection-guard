"""Exact and near-duplicate matching on word shingles, fast enough for a laptop."""
import re
import zlib

import numpy as np

N = 5  # words per shingle
MIN_SHINGLES = 6  # shorter texts are only compared exactly, because a few shared words prove nothing
_word = {}


def words(text):
    return re.findall(r"\w+", text.lower())


def norm(text):
    return " ".join(words(text))


def shingles(text):
    """Unique 64-bit hashes of every run of N words."""
    ids = [_word.setdefault(w, len(_word) + 1) for w in words(text)]
    if len(ids) < N:
        return np.zeros(0, np.uint64)
    a = np.array(ids, dtype=np.uint64)
    h = np.zeros(len(a) - N + 1, np.uint64)
    with np.errstate(over="ignore"):
        for k in range(N):
            h = (h * np.uint64(0x9E3779B97F4A7C15) + a[k:len(a) - N + 1 + k]) * np.uint64(0xFF51AFD7ED558CCD)
            h ^= h >> np.uint64(32)
    return np.unique(h)


class Index:
    """Finds, for a text, the indexed text that shares the most shingles with it."""

    def __init__(self, texts):
        self.exact = {}
        for i, t in enumerate(texts):
            self.exact.setdefault(norm(t), i)
        sets = [shingles(t) for t in texts]
        self.sizes = np.array([len(s) for s in sets])
        h = np.concatenate(sets) if sets else np.zeros(0, np.uint64)
        d = np.repeat(np.arange(len(sets)), self.sizes)
        order = np.argsort(h, kind="stable")
        self.h, self.d = h[order], d[order]

    def best(self, text):
        """(overlap, index of the match). Overlap is the shared share of the shorter text; 1.0 if equal."""
        n = norm(text)
        if n and n in self.exact:
            return 1.0, self.exact[n]
        q = shingles(text)
        if len(q) < MIN_SHINGLES:
            return 0.0, -1
        lo, hi = np.searchsorted(self.h, q, "left"), np.searchsorted(self.h, q, "right")
        if not (hi > lo).any():
            return 0.0, -1
        docs = np.concatenate([self.d[a:b] for a, b in zip(lo, hi) if b > a])
        cand, shared = np.unique(docs, return_counts=True)
        ok = self.sizes[cand] >= MIN_SHINGLES
        if not ok.any():
            return 0.0, -1
        score = shared[ok] / np.minimum(self.sizes[cand[ok]], len(q))
        k = int(np.argmax(score))
        return float(score[k]), int(cand[ok][k])


def near_duplicate_groups(texts, bands=16, rows=4, threshold=0.7, seed=0):
    """Keep-list: index of the first text of every group with estimated Jaccard similarity of at least `threshold`."""
    rng = np.random.default_rng(seed)
    mult = rng.integers(1, 2 ** 63, bands * rows, dtype=np.uint64) | np.uint64(1)
    add = rng.integers(0, 2 ** 63, bands * rows, dtype=np.uint64)
    buckets, sigs, keep = {}, [], []
    for i, t in enumerate(texts):
        s = shingles(t)
        if not len(s):
            s = np.array([zlib.crc32(norm(t).encode())], dtype=np.uint64)
        with np.errstate(over="ignore"):
            sig = (s[:, None] * mult + add).min(axis=0)
        keys = [(b, sig[b * rows:(b + 1) * rows].tobytes()) for b in range(bands)]
        near = {j for k in keys for j in buckets.get(k, ())}
        if any((sigs[j] == sig).mean() >= threshold for j in near):
            continue
        for k in keys:
            buckets.setdefault(k, []).append(len(sigs))
        sigs.append(sig)
        keep.append(i)
    return keep
