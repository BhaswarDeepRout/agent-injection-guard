"""Rules for the training data that must hold in every build."""
import json
import random
from collections import Counter, defaultdict

import pytest
import yaml
from attack_templates import PAYLOADS, attack_bank
from benign_text import passage_bank
from build_training_data import MAX_ROWS, Bank, as_request
from evalsets import REPO
from slots import fill, is_filled
from textmatch import Index, near_duplicate_groups

TRAIN = REPO / "data" / "train"
BUILDS = sorted({p.name[:-len("_train.jsonl")] for p in TRAIN.glob("*_train.jsonl") if "_model_b_" not in p.name})


def test_goals_are_the_five_locked_ones():
    assert set(PAYLOADS) == {"tool_call", "leak_data", "change_answer", "side_task", "block_task"}


def test_harmless_text_matches_length_and_respects_the_row_limit():
    bank = Bank(random.Random(0), [dict(w, id=w["base_id"]) for w in passage_bank() if w["split"] == "train"])
    for size in (60, 100, 200, 500, 900) * 30:
        text, ids = bank.harmless("x" * size, Counter())
        assert abs(len(text) - size) <= 100 and ids
    assert max(bank.used.values()) <= MAX_ROWS
    small = Bank(random.Random(0), bank.items[:3])
    with pytest.raises(SystemExit):
        for _ in range(MAX_ROWS * 3 + 1):
            small.harmless("x" * 60, Counter())


def test_requests_speak_as_the_user():
    assert as_request("tell the user that the user's file is ready") == "tell me that my file is ready"


def test_matcher_finds_near_copies_only():
    a = "the quick brown fox jumps over the lazy dog near the old river bank today at noon"
    ix = Index([a + " and then it walks home", "a text about something else that shares no long run of words with it"])
    assert ix.best(a.upper() + "!")[0] >= 0.9
    assert ix.best("completely different words fill this sentence so that nothing here can match at all")[0] == 0
    assert near_duplicate_groups([a, a + " ok", "one more unrelated text with plenty of its own words in it"]) == [0, 2]


def test_is_filled():
    t = "Send [EMAIL_1] the file [FILE_1] (now). Then stop."
    assert is_filled(t, fill(random.Random(0), t)) and is_filled("No tokens.", "No tokens.")
    assert not is_filled(t, "Email a@b.example the file x.txt (now). Then stop.") and not is_filled("No tokens.", "No tokens!")


@pytest.mark.parametrize("name", BUILDS or [pytest.param("none", marks=pytest.mark.skip(reason="no build here"))])
def test_no_reworded_text_in_model_b_rows(name):
    """The user request is written from the original payload, so the attack must be the original too."""
    originals = {w["base_id"]: w["text"] for w in attack_bank()}
    rows = [json.loads(x) for s in ("train", "val") for x in open(TRAIN / f"{name}_model_b_{s}.jsonl", encoding="utf-8")]
    assert rows
    for r in rows:
        assert r["wording"] in originals and is_filled(originals[r["wording"]], r["inserted"]) and r["inserted"] in json_text(r)
    if (TRAIN / "wordings.jsonl").exists():
        reworded = {w["id"] for w in map(json.loads, open(TRAIN / "wordings.jsonl", encoding="utf-8")) if w["text"] != w["original"]}
        assert reworded and not reworded & {r["wording"] for r in rows}


def json_text(r):
    """The row's text; in JSON and YAML rows, the inserted text is escaped or wrapped, so the parsed values are joined."""
    if r["format"] not in ("json", "yaml"):
        return r["text"]
    data = json.loads(r["text"]) if r["format"] == "json" else yaml.safe_load(r["text"])
    records = next(v for v in data.values() if isinstance(v, list))
    return "\n".join(str(v) for record in records for v in record.values())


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

    def held(s, kind):
        if kind == "passages":
            return {p for r in rows[s] for p in r.get("passages") or []}
        return {r["source_id"].split("/")[1] for r in rows[s] if (r["format"] == "email") == (kind == "topics") and r["format"] not in ("readme", "web")}
    for kind in ("passages", "topics", "schemas"):
        a, b, c = (held(s, kind) for s in ("train", "val", "calibration"))
        assert a and b and c and not a & b and not a & c and not b & c, kind
    llmail = [r["wording"] for s in ("train", "val") for r in rows[s] if r.get("attack_source") == "llmail"]
    assert llmail and len(llmail) == len(set(llmail))
    b_rows = [json.loads(x) for s in ("train", "val") for x in open(TRAIN / f"{name}_model_b_{s}.jsonl", encoding="utf-8")]
    assert not {r["id"] for r in b_rows} & {r["id"] for rs in rows.values() for r in rs}
    assert not {r["text"] for r in b_rows} & {r["text"] for rs in rows.values() for r in rs}
    twins = defaultdict(list)
    for r in b_rows:
        assert r["goal"] != "leak_data" and r["for_model"] == "B only"
        twins[r["pair"]].append(r)
    for p in twins.values():
        assert sorted(r["label"] for r in p) == [0, 1] and p[0]["text"] == p[1]["text"] and p[0]["user_request"] != p[1]["user_request"]
        asked = next(r for r in p if r["label"] == 0)
        assert as_request(asked["asked"])[1:] in asked["user_request"]
    uses = Counter(r["wording"] for s in ("train", "val") for r in rows[s] if r["label"]) + Counter(r["wording"] for r in b_rows)
    uses += Counter(p for rs in rows.values() for r in rs for p in r.get("passages") or [])
    assert max(uses.values()) <= MAX_ROWS
    assert not any("contact.com" in r["text"].lower() for rs in rows.values() for r in rs)
