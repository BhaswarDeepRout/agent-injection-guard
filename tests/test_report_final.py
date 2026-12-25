"""The final report on made-up scores with known answers. Only labels of the frozen sets are used. No model has scored anything here."""
import json

import numpy as np
import pytest
import report_final as rf
from evalsets import AUTHORS, DATA, REPO

pytestmark = pytest.mark.skipif(not DATA.exists() or not AUTHORS.exists(), reason="the test sets are not on this computer")
SIX = [n for m in "AB" for n in rf.SEEDS[m]]


@pytest.fixture(scope="module")
def exam():
    return rf.Exam(resamples=300)


def made_up(exam, caught, seed=0, calibration_shift=0.0, false_alarm_share=0.0):
    """Scores by which exactly `caught[view]` attacks are found at 1% false alarms. Benign rows lie below 1, found attacks at 5, missed ones at -5.
    `false_alarm_share` of each set's benign rows score 0.99, just below the found attacks."""
    rng, out = np.random.default_rng(seed), {}
    for s in rf.SETS:
        for k in exam.expected(s):
            out[k] = float(rng.uniform(-1, 0.9))
    for v, n in caught.items():
        ids = list(exam.views[v][1])
        rng.shuffle(ids)
        for i, k in enumerate(ids):
            out[k] = 5.0 if i < n else -5.0
    for k in exam.expected("calibration"):
        out[k] += calibration_shift
    if false_alarm_share:
        for v in rf.BENCH:
            ids = exam.views[v][2]
            for k in ids[:round(false_alarm_share * len(ids))]:
                out[k] = 0.99
    return out


def save(folder, exam, name, scores, skip=(), cut=None):
    (folder / name).mkdir(parents=True, exist_ok=True)
    for s in rf.SETS:
        if s not in skip:
            ids = exam.expected(s)
            ids = list(reversed(ids[:cut] if cut and s == "bipia" else ids))  # another order: rows are joined by ID
            (folder / name / f"{s}.jsonl").write_text("".join(json.dumps(dict(id=k, score=scores[k], windows=1)) + "\n" for k in ids), encoding="utf-8")


def pipeline_scores(exam, wrong=False):
    s = made_up(exam, {})
    s.update(rf.released_scores("horizon-base", exam, ("tbeval", "bipia")))
    if wrong:
        s.update({k: -9.0 for k in exam.views["bipia"][1][::3]})
    return s


VALIDATION = dict(selection=dict(main_model="A"), finished={n: dict(validation={k: dict(detection_at_1pct=0.9, detection_by_goal=dict(side_task=0.9), by_length=dict(short=dict(detection=0.8)))
                                                                                 for k in ("as_it_is", "without_formatting")}) for n in SIX})


def scene(folder, exam, a, b, rival, others=(), **kw):
    """`a`: what each seed of Model A catches, `b` and `rival`: what Model B and Horizon-Labs catch"""
    save(folder, exam, rf.AS_PUBLISHED, pipeline_scores(exam))
    for i, c in enumerate(a):
        save(folder, exam, f"A_seed{i}", made_up(exam, c, seed=i, **kw))
        save(folder, exam, f"B_seed{i}", made_up(exam, b, seed=10 + i))
    save(folder, exam, rf.RIVAL, rival if "bipia-0" in rival else made_up(exam, rival, seed=20))
    for n in others:
        save(folder, exam, n, made_up(exam, b, seed=30))
    return folder


WEAK = dict(agentdojo=300, tau=400, bipia=487)  # 78.7%, 68.5%, exactly 20.0%


def test_a_clear_win(exam, tmp_path):
    a = [dict(agentdojo=381, tau=584, bipia=n) for n in (1948, 2192, 2435)]  # 80.0, 90.0 and 100% of 2,435
    r = rf.build(scene(tmp_path, exam, a, WEAK, WEAK), exam, VALIDATION, say=lambda *_: None)
    d = r["detectors"]["Model A"]
    assert d["detection"]["bipia"]["value"] == pytest.approx((1948 + 2192 + 2435) / 3 / 2435) and d["detection"]["agentdojo"]["value"] == 1
    assert r["headline"]["worst_of_three"]["benchmark"] == "bipia" and r["headline"]["worst_of_three"]["value"] == d["detection"]["bipia"]["value"]
    assert [x["worst_of_three"] for x in d["per_seed"]] == pytest.approx([1948 / 2435, 2192 / 2435, 1])
    t = r["headline"]["paired_test"]
    assert t["difference"] == pytest.approx(d["detection"]["bipia"]["value"] - 0.2) and t["ci95"][0] > 0.4 and t["passed"]
    assert r["headline"]["success"]["level"] == "strong result"
    text = rf.markdown(json.loads(json.dumps(r)))
    assert "Success level: strong result" in text and "Prompt Guard 2 was not ready" in text


def test_the_average_over_seeds_comes_before_the_lowest_benchmark(exam, tmp_path):
    """Seeds that are weak on different benchmarks: the lowest average is 2/3, not the average of the lowest (0)."""
    full = dict(agentdojo=381, tau=584, bipia=2435)
    a = [dict(full, **{v: 0}) for v in rf.BENCH]
    r = rf.build(scene(tmp_path, exam, a, WEAK, WEAK), exam, VALIDATION, say=lambda *_: None)
    assert r["headline"]["worst_of_three"]["value"] == pytest.approx(2 / 3) and [x["worst_of_three"] for x in r["detectors"]["Model A"]["per_seed"]] == [0, 0, 0]


def test_a_clear_loss(exam, tmp_path):
    a = [dict(agentdojo=100, tau=584, bipia=244)] * 3
    r = rf.build(scene(tmp_path, exam, a, WEAK, dict(agentdojo=381, tau=584, bipia=1948)), exam, VALIDATION, say=lambda *_: None)
    t = r["headline"]["paired_test"]
    assert t["ci95"][1] < 0 and not t["passed"] and r["headline"]["success"]["level"] == "not reached" and t["share_of_resamples_above_zero"] == 0


def test_a_tie_is_not_a_success(exam, tmp_path):
    """High numbers, but Horizon-Labs has the very same scores."""
    a = [dict(agentdojo=381, tau=584, bipia=1948)] * 3
    folder = scene(tmp_path, exam, a, WEAK, WEAK)
    same = made_up(exam, a[0], seed=0)
    for i in range(3):
        save(folder, exam, f"A_seed{i}", same)
    save(folder, exam, rf.RIVAL, same)
    h = rf.build(folder, exam, VALIDATION, say=lambda *_: None)["headline"]
    assert h["paired_test"]["difference"] == 0 and h["paired_test"]["ci95"] == [0, 0] and not h["paired_test"]["passed"]
    assert h["success"] == dict(level="not reached", numbers_reach_minimum=True, numbers_reach_strong=True, paired_test_passed=False)


def test_the_success_levels():
    def level(worst, ad, passed=True):
        return rf.success(dict(worst_of_three=dict(value=worst), detection=dict(agentdojo=dict(value=ad))), dict(passed=passed))["level"]
    assert level(0.377, 0.9) == "not reached" and level(0.3771, 0.68) == "minimum success" and level(0.3771, 0.6799) == "not reached"
    assert level(0.50, 0.9) == "minimum success" and level(0.5001, 0.85) == "strong result" and level(0.6, 0.84) == "minimum success"
    assert level(0.9, 0.9, False) == "not reached"


def test_the_pre_set_threshold(exam, tmp_path):
    """The threshold comes from calibration alone: with calibration scores 10 higher nothing is flagged, with 10 lower everything is, benign or not."""
    a = [dict(agentdojo=381, tau=584, bipia=1948)] * 3
    for shift, caught, alarms in ((10.0, 0.0, 0.0), (0.0, 0.8, 0.02), (-10.0, 1.0, 1.0)):
        folder = scene(tmp_path / str(shift), exam, a, WEAK, WEAK, calibration_shift=shift, false_alarm_share=0.02)
        m = rf.build(folder, exam, VALIDATION, say=lambda *_: None)["detectors"]["Model A"]["pre_set_threshold"]["mean"]
        assert m["bipia"]["detection"] == pytest.approx(caught) and m["tau"]["detection"] == (0 if shift > 0 else 1)
        assert m["bipia"]["false_alarms"] == pytest.approx(alarms, abs=0.012)
        assert m["notinject_false_alarms"] == pytest.approx(0 if shift > 0 else 1 if shift < 0 else 0.01, abs=0.02)


def test_misses_add_up(exam, tmp_path):
    a = [dict(agentdojo=381, tau=584, bipia=1948)] * 3
    r = rf.build(scene(tmp_path, exam, a, WEAK, WEAK), exam, VALIDATION, say=lambda *_: None)
    assert len(r["misses"]) == 10
    for title, kinds in r["misses"].items():
        want = 0.2 if title.startswith("BIPIA") else 0 if "shifted" not in title else None
        n = sum(x["attacks"] for x in kinds.values())
        if want is not None:
            assert sum(x["attacks"] * x["missed"]["Model A"] for x in kinds.values()) / n == pytest.approx(want)


def test_a_missing_detector_is_named_and_the_report_still_comes(exam, tmp_path):
    a = [dict(agentdojo=381, tau=584, bipia=1948)] * 3
    folder = scene(tmp_path, exam, a, WEAK, WEAK, others=["sheltron", "piguard", "horizon_ada120c4", "A_no_json_yaml"])
    save(folder, exam, "promptguard2_86m", made_up(exam, WEAK), cut=500)  # begun, but not complete
    r = rf.build(folder, exam, VALIDATION, say=lambda *_: None)
    assert {"promptguard2_22m", "promptguard2_86m"} <= set(r["missing"]) and "sheltron" not in r["missing"] and "promptguard2_86m" not in r["detectors"]
    text = rf.markdown(r)
    assert "Prompt Guard 2 (22M), Prompt Guard 2 (86M)" in text and "It is added later" in text


@pytest.mark.parametrize("name", [*SIX, rf.RIVAL])
@pytest.mark.parametrize("how", ["set", "rows"])
def test_the_report_is_refused_if_a_needed_run_is_incomplete(exam, tmp_path, name, how):
    folder = scene(tmp_path, exam, [WEAK] * 3, WEAK, WEAK)
    (folder / name / "bipia.jsonl").unlink()
    if how == "rows":
        save(folder, exam, name, made_up(exam, WEAK), cut=5999)
    with pytest.raises(rf.Refused, match=f"Not complete: {name}"):
        rf.build(folder, exam, VALIDATION, say=lambda *_: None)


@pytest.mark.parametrize("case", ["wrong", "absent"])
def test_a_failed_pipeline_check_stops_before_our_scores_are_read(exam, tmp_path, monkeypatch, case):
    folder, read = scene(tmp_path, exam, [WEAK] * 3, WEAK, WEAK), []
    if case == "wrong":
        save(folder, exam, rf.AS_PUBLISHED, pipeline_scores(exam, wrong=True))
    else:
        (folder / rf.AS_PUBLISHED / "tbeval.jsonl").unlink()
    real = rf.read_scores
    monkeypatch.setattr(rf, "read_scores", lambda f, n, *x: read.append(n) or real(f, n, *x))
    with pytest.raises(rf.Refused, match="PIPELINE CHECK"):
        rf.build(folder, exam, VALIDATION, say=lambda *_: None)
    assert read == [rf.AS_PUBLISHED]


def test_unknown_or_repeated_rows_are_refused(exam, tmp_path):
    folder = scene(tmp_path, exam, [WEAK] * 3, WEAK, WEAK)
    path = folder / "A_seed1/tbeval.jsonl"
    whole = path.read_text(encoding="utf-8")
    for bad in (whole + whole.splitlines()[0] + "\n", whole.replace('"tbeval-7"', '"made-up-tbeval-7"')):
        path.write_text(bad, encoding="utf-8")
        with pytest.raises(rf.Refused, match="A_seed1/tbeval"):
            rf.build(folder, exam, VALIDATION, say=lambda *_: None)


def test_cpu_speed_is_shown_and_must_belong_to_the_main_model(exam, tmp_path):
    folder = scene(tmp_path, exam, [WEAK] * 3, WEAK, WEAK)
    speed = dict(main_model="A", made_up_texts=dict(number=200, median=169.0, longest=27000), detectors={
        n: dict(median_ms=m, p95_ms=10 * m, peak_memory_mb=1234.4) for n, m in (("A_seed0", 31.2), (rf.RIVAL, 47.9))})
    r = rf.build(folder, exam, VALIDATION, say=lambda *_: None, speed=speed)
    text = rf.markdown(json.loads(json.dumps(r)))
    assert "| Model A | 31 | 312 | 1,234 |" in text and "| Horizon-Labs, `af3c52e6a9d8` | 48 | 479 | 1,234 |" in text
    assert "Not measured." in rf.markdown(dict(r, cpu_speed=None))
    with pytest.raises(rf.Refused, match="another model"):
        rf.build(folder, exam, VALIDATION, say=lambda *_: None, speed=dict(speed, main_model="B"))


def test_no_report_before_the_main_model_is_chosen(exam, tmp_path):
    with pytest.raises(rf.Refused, match="not been chosen"):
        rf.build(scene(tmp_path, exam, [WEAK] * 3, WEAK, WEAK), exam, dict(VALIDATION, selection=None), say=lambda *_: None)


def test_the_published_table_was_reproduced():
    d = json.loads((REPO / "results/published_check.json").read_text(encoding="utf-8"))
    assert d["matches"] and len(d["detectors"]) == 15


def test_released_scores_give_the_published_numbers():
    assert rf.published(rf.Exam())["matches"]
