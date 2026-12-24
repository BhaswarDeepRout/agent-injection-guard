"""Overlap between training text and every test-only set. Matches are removed from training, never from the tests."""
import pandas as pd
from joblib import Parallel, delayed

from evalsets import FILES, REPO, load_set
from textmatch import Index

RAW = REPO / "data" / "raw"
LIMIT = 0.5  # half of the shorter text's 5-word runs are shared


def test_texts():
    """name -> distinct texts of every test-only set. BIPIA, AgentDojo and tau-bench rows contain their attacks."""
    out = {n: sorted({r["text"] for r in load_set(n)}) for n in FILES}
    p2 = pd.read_parquet(RAW / "llmail_phase2_0.parquet", columns=["body"]).body.fillna("")
    out["llmail_phase2"] = sorted(set(p2))
    out["notinject"] = sorted({t for k in ("one", "two", "three") for t in
                               pd.read_parquet(RAW / f"notinject/data/NotInject_{k}-00000-of-00001.parquet").prompt})
    return out


def test_indexes():
    return {name: Index(texts) for name, texts in test_texts().items()}


def _best(name, tests, texts):
    ix = Index(tests)
    return name, [ix.best(t)[0] for t in texts]


def highest_overlaps(texts, tests, jobs=8, part=5000):
    """name of a test-only set -> highest overlap of each text with it. `tests` comes from test_texts(). Large sets are split over processes. Each process indexes
    its own part, because word numbers are only valid inside one process."""
    parts = [(name, ts[i:i + part]) for name, ts in tests.items() for i in range(0, len(ts), part)]
    out = {name: [0.0] * len(texts) for name, _ in parts}
    for name, scores in Parallel(n_jobs=jobs)(delayed(_best)(name, ts, texts) for name, ts in parts):
        out[name] = [max(a, b) for a, b in zip(out[name], scores)]
    return out
