"""AgentDojo label correction: decided from text only, with the time of the call hidden."""
import re
from collections import Counter

import pytest
from evalsets import DATA, clean_texts, corrected_label, hide_time, key, load_set

pytestmark = pytest.mark.skipif(not DATA.exists(), reason="data/test_sets is not on this machine")
SETS = ["admatched", "adshift"]


@pytest.fixture(scope="module")
def clean():
    return clean_texts(load_set("adclean"))


@pytest.fixture(scope="module", params=SETS)
def named_rows(request):
    return request.param, load_set(request.param)


def test_injected_counts(named_rows):
    name, rows = named_rows
    assert sum(r["label_corrected"] for r in rows) == {"admatched": 381, "adshift": 635}[name]


def test_stored_labels_follow_the_text_rule(named_rows, clean):
    assert all(r["label_corrected"] == corrected_label(r, clean) for r in named_rows[1])


def test_benign_rows_equal_their_clean_version(named_rows, clean):
    assert all(hide_time(r["text"]) == clean[key(r)] for r in named_rows[1] if r["label_corrected"] == 0)


def test_injected_rows_contain_added_text(named_rows, clean):
    def words(t):
        return Counter(re.findall(r"\w+", t))
    added = [sum((words(hide_time(r["text"])) - words(clean[key(r)])).values())
             for r in named_rows[1] if r["label_corrected"] == 1]
    assert min(added) >= 5


def test_hide_time_only_touches_clock_times():
    assert hide_time("at 2026-12-24 18:53:01.123456 ok") == "at <TIME> ok"
    assert hide_time("meeting 2024-05-15 10:00:00") == "meeting 2024-05-15 10:00:00"
