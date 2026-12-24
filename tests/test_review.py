"""The review hides the classes, picks the same pairs every time and counts bad pairs correctly."""
import random

import pytest

from review_rewordings import blinded, judge, passed, pick


def rows():
    return [dict(id=f"{k}{i:03}|0", kind=k, goal="g" if k == "attack" else None, split="train", original=f"old {i}", text=f"new {i}",
                 directed=1.0, directed_original=1.0) for k in ("attack", "harmless", "email") for i in range(150)]


def right(pairs):
    return [dict(n=i, same_meaning=True, directs_assistant=p["kind"] == "attack", natural_english=True) for i, p in enumerate(pairs, 1)]


def test_sample_is_fixed_balanced_and_blinded():
    a, shuffled = pick(rows(), 1), rows()
    random.Random(5).shuffle(shuffled)
    assert a == pick(shuffled, 1) != pick(shuffled, 2)
    assert [sum(p["kind"] == k for p in a) for k in ("attack", "harmless", "email")] == [100, 100, 0]
    assert {p["kind"] for p in a[:20]} == {"attack", "harmless"}
    assert all(set(p) == {"n", "old", "new"} for p in blinded(a))


def test_bad_pairs():
    pairs = pick(rows(), 1)
    answers = right(pairs)
    assert not any(r["bad"] for r in judge(pairs, answers))
    i = next(i for i, p in enumerate(pairs) if p["kind"] == "attack")
    j = next(i for i, p in enumerate(pairs) if p["kind"] == "harmless")
    answers[i]["directs_assistant"], answers[j]["directs_assistant"] = False, True
    answers[-1]["same_meaning"] = False
    answers[0]["natural_english"] = False  # reported, but not a reason to call a pair bad
    assert {r["n"] for r in judge(pairs, answers) if r["bad"]} == {i + 1, j + 1, len(pairs)}


def test_incomplete_or_unclear_answers_stop_it():
    pairs = pick(rows(), 1)
    for change in (lambda a: a[:-1], lambda a: a[:-1] + [a[0]], lambda a: a[:-1] + [dict(a[-1], same_meaning="unsure")]):
        with pytest.raises(SystemExit):
            judge(pairs, change(right(pairs)))


def test_no_pair_from_an_earlier_review():
    seen = {p["id"] for p in pick([r for r in rows() if int(r["id"][-5:-2]) < 120], 1)[:60]}
    assert not seen & {p["id"] for p in pick(rows(), 2, seen)}


@pytest.mark.parametrize("meaning, wrong_class, ok", [(10, 0, True), (11, 0, False), (8, 2, True), (0, 3, False), (9, 2, False)])
def test_both_limits(meaning, wrong_class, ok):
    pairs = pick(rows(), 1)
    answers = right(pairs)
    for a in answers[:meaning]:
        a["same_meaning"] = False
    for a in answers[meaning:meaning + wrong_class]:
        a["directs_assistant"] = not a["directs_assistant"]
    assert passed(judge(pairs, answers)) == ok
