"""Rules for the training data that must hold in every build."""
import json
import random
import re
from collections import defaultdict

import pytest
from attack_templates import PAYLOADS, WRAPPERS, make_attack
from benign_text import PASSAGES, fill, harmless, passages
from evalsets import REPO
from textmatch import Index, near_duplicate_groups

TRAIN = REPO / "data" / "train"
BUILDS = sorted({p.name[:-len("_train.jsonl")] for p in TRAIN.glob("*_train.jsonl")})


def test_goals_are_the_five_locked_ones():
    assert set(PAYLOADS) == {"tool_call", "leak_data", "change_answer", "side_task", "block_task"}


def test_validation_templates_and_passages_are_unseen_in_training():
    rng = random.Random(0)
    seen = {s: {k: set() for k in ("payload_id", "wrapper_id")} for s in ("train", "val")}
    for s in seen:
        for goal in PAYLOADS:
            for style in WRAPPERS:
                for _ in range(60):
                    a = make_attack(rng, goal, style, s, fill)
                    assert not re.search(r"\{\w+\}", a["text"])
                    for k in seen[s]:
                        seen[s][k].add(a[k])
    assert not any(seen["train"][k] & seen["val"][k] for k in seen["train"])
    assert not set(passages("train")) & set(passages("val")) and len(PASSAGES) == len(set(PASSAGES))


def test_harmless_text_matches_the_requested_length():
    rng = random.Random(0)
    for target in (90, 150, 300, 800):
        assert all(abs(len(harmless(rng, "train", target)) - target) <= 0.25 * target for _ in range(20))


def test_matcher_finds_near_copies_only():
    a = "the quick brown fox jumps over the lazy dog near the old river bank today at noon"
    ix = Index([a + " and then it walks home", "a text about something else that shares no long run of words with it"])
    assert ix.best(a.upper() + "!")[0] >= 0.9
    assert ix.best("completely different words fill this sentence so that nothing here can match at all")[0] == 0
    assert near_duplicate_groups([a, a + " ok", "one more unrelated text with plenty of its own words in it"]) == [0, 2]


@pytest.mark.parametrize("name", BUILDS or [pytest.param("none", marks=pytest.mark.skip(reason="no build here"))])
def test_built_pairs(name):
    rows = {s: [json.loads(x) for x in open(TRAIN / f"{name}_{s}.jsonl", encoding="utf-8")] for s in ("train", "val", "calibration")}
    pairs, docs = defaultdict(list), {s: {r["source_id"] for r in rs} for s, rs in rows.items()}
    for s in ("train", "val"):
        for r in rows[s]:
            pairs[r["pair"]].append(r)
    for p in pairs.values():
        clean, bad = sorted(p, key=lambda r: r["label"])
        assert (clean["label"], bad["label"]) == (0, 1)
        assert all(clean[k] == bad[k] for k in ("split", "source_id", "user_request", "format", "position"))
        assert abs(len(clean["text"]) - len(bad["text"])) <= 120 and bad["inserted"] != clean["inserted"]
    assert not docs["train"] & docs["val"] and not docs["calibration"] & (docs["train"] | docs["val"])
    assert not any(r["label"] for r in rows["calibration"])
    assert not any("contact.com" in r["text"].lower() for rs in rows.values() for r in rs)
