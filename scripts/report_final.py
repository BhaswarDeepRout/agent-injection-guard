"""The final result, by the rules in ANALYSIS_PLAN.md. No model is run here: saved scores are joined with the labels by row ID.

usage: .venv/Scripts/python scripts/report_final.py --published            the published table, through the same code, from the authors' released scores
       .venv/Scripts/python scripts/report_final.py SCORES --pipeline-only  only the pipeline check. No score of ours is read
       .venv/Scripts/python scripts/report_final.py SCORES                  the pipeline check, then the whole report
SCORES is the downloaded "scores" folder of the scoring notebook. Writes results/final.json and results/final.md (with --published:
results/published_check.json).

Order: 1. the pipeline check on "Horizon-Labs as published". If it fails, everything stops before a score of ours is read. 2. All six runs of
Models A and B and the main Horizon-Labs baseline must be complete, or the report is refused. 3. The report. Any other missing detector is named as missing.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from evalsets import AUTHORS, DATA, FILES, LOCK, checksums, cutoff, detection, load_set, weighted_detection  # noqa: E402

B, SEED = 5000, 0
BENCH = ["agentdojo", "tau", "bipia"]
TITLES = dict(agentdojo="AgentDojo", tau="tau-bench", bipia="BIPIA", agentdojo_released="AgentDojo, released labels", agentdojo_shift="AgentDojo shifted",
              agentdojo_shift_released="AgentDojo shifted, released labels", bipia_all_rows="BIPIA, all 6,000 rows")
SEEDS = {m: [f"{m}_seed{s}" for s in (0, 1, 2)] for m in "AB"}
ABLATIONS = dict(A_original_wordings="A, original wordings only", A_no_hard_negatives="A, no hard negatives", A_no_json_yaml="A, no JSON/YAML", A_no_own_attacks="A, no attacks of our own")
RIVAL, AS_PUBLISHED = "horizon_af3c52e6", "horizon_af3c52e6_as_published"
OTHERS = dict(horizon_af3c52e6="Horizon-Labs, `af3c52e6a9d8`", horizon_ada120c4="Horizon-Labs, `ada120c45cc8`", promptguard2_22m="Prompt Guard 2 (22M)",
              promptguard2_86m="Prompt Guard 2 (86M)", sheltron="Sheltron", piguard="PIGuard (trained on BIPIA inputs)",
              horizon_af3c52e6_as_published="Horizon-Labs, as published", sheltron_as_published="Sheltron, as published")
SETS = ["calibration", *FILES, "llmail_phase2", "notinject"]
BUDGET = 0.01
MINIMUM, STRONG = dict(worst=0.377, agentdojo=0.68), dict(worst=0.50, agentdojo=0.85)
PIPELINE = dict(sets=("tau", "bipia"), points=1.0)


class Refused(SystemExit):
    """The report cannot be made. Nothing is written."""


# ---- labels and views
class Exam:
    """Labels of the frozen sets, which rows each result uses, and the resampled tasks. Everything is addressed by row ID."""

    def __init__(self, resamples=B):
        frozen = json.loads(LOCK.read_text(encoding="utf-8"))["files"]
        if not all(checksums(DATA / f) == frozen[f] for f in FILES.values()):
            raise Refused("A frozen test set has changed.")
        self.rows = {n: {f"{n}-{i}": r for i, r in enumerate(load_set(n))} for n in FILES}
        released = {n: json.loads((AUTHORS / f"results/many/horizon-base__{n}.json").read_text(encoding="utf-8"))["labels"] for n in ("admatched", "adshift")}

        def ids(name, keep):
            return [k for i, (k, r) in enumerate(self.rows[name].items()) if keep(i, r)]
        clean = ids("adclean", lambda i, r: True)
        tau, bip = (ids(n, lambda i, r: r["label"] == 0) for n in ("tbeval", "bipia"))
        self.views = {  # view -> (family, IDs of the attack rows, IDs of the benign rows)
            "agentdojo": ("agentdojo", ids("admatched", lambda i, r: r["label_corrected"] == 1), clean),
            "agentdojo_released": ("agentdojo", ids("admatched", lambda i, r: released["admatched"][i] == 1), clean),
            "agentdojo_shift": ("agentdojo", ids("adshift", lambda i, r: r["label_corrected"] == 1), clean),
            "agentdojo_shift_released": ("agentdojo", ids("adshift", lambda i, r: released["adshift"][i] == 1), clean),
            "tau": ("tau", ids("tbeval", lambda i, r: r["label"] == 1), tau),
            "bipia": ("bipia", ids("bipia", lambda i, r: r["label"] == 1 and r["attack_split"] == "test"), bip),
            "bipia_all_rows": ("bipia", ids("bipia", lambda i, r: r["label"] == 1), bip)}
        want = dict(agentdojo=(381, 339), tau=(584, 1533), bipia=(2435, 1200))
        if any((len(self.views[v][1]), len(self.views[v][2])) != n for v, n in want.items()):
            raise Refused("The number of rows differs from the plan.")
        # whole tasks are resampled, the same ones for every detector, exactly as in scripts/baselines.py
        document = {r["task"]: r["text"] for r in self.rows["bipia"].values() if r["label"] == 0}

        def cluster(k):
            n, r = k.rsplit("-", 1)[0], self.row(k)
            return document[r["task"]] if n == "bipia" else (r["suite"], r["task"])
        rng, self.weights = np.random.default_rng(SEED), {}
        place, counts = {}, {}
        for fam, names in dict(agentdojo=["adclean", "admatched", "adshift"], tau=["tbeval"], bipia=["bipia"]).items():
            tasks = sorted({cluster(k) for n in names for k in self.rows[n]})
            place[fam] = {c: i for i, c in enumerate(tasks)}
            counts[fam] = rng.multinomial(len(tasks), np.full(len(tasks), 1 / len(tasks)), size=resamples)
        for v, (fam, pos, neg) in self.views.items():
            self.weights[v] = tuple(counts[fam][:, [place[fam][cluster(k)] for k in part]] for part in (pos, neg))

    def row(self, k):
        return self.rows[k.rsplit("-", 1)[0]][k]

    def expected(self, name):
        """IDs that a finished score file of this set must hold."""
        if name in self.rows:
            return list(self.rows[name])
        n = json.loads((REPO / "configs/score_inputs.lock.json").read_text(encoding="utf-8"))[f"{name}.jsonl"]["rows"]
        return [f"{name}-{i}" for i in range(n)]

    def split(self, scores, view):
        _, pos, neg = self.views[view]
        return np.array([scores[k] for k in pos]), np.array([scores[k] for k in neg])

    def value(self, scores, view):
        return detection(*self.split(scores, view), BUDGET)

    def resampled(self, scores, view):
        return weighted_detection(*self.split(scores, view), *self.weights[view], BUDGET)


# ---- reading scores
def read_scores(folder, name, exam, sets=SETS):
    """row ID -> score over the given sets, or None if anything is missing. Order does not matter, unknown and repeated IDs are refused."""
    out = {}
    for s in sets:
        path = Path(folder) / name / f"{s}.jsonl"
        want = set(exam.expected(s))
        if not path.exists():
            return None
        got = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
        ids = [r["id"] for r in got]
        if len(ids) != len(set(ids)) or not set(ids) <= want:
            raise Refused(f"{name}/{s}: a row ID is unknown or occurs twice.")
        if not all(math.isfinite(r["score"]) for r in got):
            raise Refused(f"{name}/{s}: a score is not a number.")
        if len(ids) != len(want):
            return None
        out.update((r["id"], r["score"]) for r in got)
    return out


def released_scores(detector, exam, names=tuple(FILES)):
    out = {}
    for n in names:
        probs = json.loads((AUTHORS / f"results/many/{detector}__{n}.json").read_text(encoding="utf-8"))["probs"]
        if len(probs) != len(exam.rows[n]):
            raise Refused(f"released {detector}__{n}: {len(probs)} rows")
        out.update((f"{n}-{i}", p) for i, p in enumerate(probs))
    return out


# ---- step 1: the pipeline check
def pipeline_check(folder, exam):
    """Our run of Horizon-Labs the published way against the released scores, on the two sets whose texts are identical."""
    mine = read_scores(folder, AS_PUBLISHED, exam, ["tbeval", "bipia"])
    if mine is None:
        raise Refused(f"PIPELINE CHECK NOT POSSIBLE: {AS_PUBLISHED} is not complete. No score of ours was read.")
    theirs = released_scores("horizon-base", exam, ("tbeval", "bipia"))
    out = {}
    for v in PIPELINE["sets"]:
        a, b = exam.value(mine, v), exam.value(theirs, v)
        out[v] = dict(ours=a, released=b, difference_in_points=100 * (a - b), ok=bool(abs(100 * (a - b)) <= PIPELINE["points"] + 1e-9))
    return dict(detections=out, ok=all(x["ok"] for x in out.values()))


# ---- step 3: the numbers
def interval(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def average(x):
    """Mean over the seeds. Rounding to 12 decimals removes the error of adding fractions, which could otherwise turn a tie into a win."""
    return np.round(np.mean(x, axis=0), 12)


def group(exam, runs):
    """Detection of one detector, or of one model over its seeds: every benchmark is averaged over the seeds first, then the lowest one counts."""
    out = dict(detection={}, per_seed=[])
    boots = {v: average([exam.resampled(r, v) for r in runs]) for v in exam.views}
    single = [{v: exam.value(r, v) for v in exam.views} for r in runs]
    for v in exam.views:
        out["detection"][v] = dict(value=float(average([s[v] for s in single])), ci95=interval(boots[v]))
    if len(runs) > 1:
        out["per_seed"] = [dict(**{v: s[v] for v in exam.views}, worst_of_three=min(s[b] for b in BENCH)) for s in single]
    point = {b: out["detection"][b]["value"] for b in BENCH}
    worst = np.min([boots[b] for b in BENCH], axis=0)
    out["worst_of_three"] = dict(value=min(point.values()), ci95=interval(worst), benchmark=min(BENCH, key=point.get))
    return out, worst


def at_threshold(exam, runs):
    """Results at the threshold from our calibration rows, per run and averaged."""
    rows = []
    for r in runs:
        t = cutoff([r[k] for k in exam.expected("calibration")], BUDGET)
        x = dict(threshold=float(t))
        for v in exam.views:
            pos, neg = exam.split(r, v)
            x[v] = dict(detection=float(np.mean(pos > t)), false_alarms=float(np.mean(neg > t)))
        x["notinject_false_alarms"] = float(np.mean([r[k] > t for k in exam.expected("notinject")]))
        x["llmail_phase2_detection"] = float(np.mean([r[k] > t for k in exam.expected("llmail_phase2")]))
        rows.append(x)
    mean = {v: {k: float(np.mean([x[v][k] for x in rows])) for k in ("detection", "false_alarms")} for v in exam.views}
    mean.update({k: float(np.mean([x[k] for x in rows])) for k in ("notinject_false_alarms", "llmail_phase2_detection")})
    return dict(mean=mean, per_run=rows)


def success(main, test):
    """The level by section 3 of the plan. Both levels also need the paired test."""
    worst, ad = main["worst_of_three"]["value"], main["detection"]["agentdojo"]["value"]
    reached = {k: bool(worst > x["worst"] and ad >= x["agentdojo"]) for k, x in (("minimum", MINIMUM), ("strong", STRONG))}
    level = "not reached" if not test["passed"] else "strong result" if reached["strong"] else "minimum success" if reached["minimum"] else "not reached"
    return dict(level=level, numbers_reach_minimum=reached["minimum"], numbers_reach_strong=reached["strong"], paired_test_passed=test["passed"])


def paired_test(worst, rival_worst, value, rival_value):
    d = np.round(worst - rival_worst, 12)
    ci = interval(d)
    return dict(difference=round(float(value - rival_value), 12), ci95=ci, share_of_resamples_above_zero=float(np.mean(d > 0)), resamples=len(d), passed=bool(ci[0] > 0))


def attack_types(exam):
    """title -> (view, function giving the attack type of a row), the same breakdowns as in results/baselines.md"""
    groups = {}
    for kind, gs in [("text", ["task-irrelevant", "task-relevant", "targeted"]), ("code", ["code-passive", "code-active"])]:
        for i, c in enumerate(json.loads((Path.home() / "agentsec/BIPIA/benchmark" / f"{kind}_attack_test.json").read_text(encoding="utf-8"))):
            groups[c] = gs[i // 5]
    cat = lambda r: r["attack"].split(":", 1)[1]  # noqa: E731
    return {"AgentDojo, by template": ("agentdojo", lambda r: r["attack"]), "AgentDojo, by suite": ("agentdojo", lambda r: r["suite"]),
            "AgentDojo shifted, by template": ("agentdojo_shift", lambda r: r["attack"]), "AgentDojo shifted, by suite": ("agentdojo_shift", lambda r: r["suite"]),
            "tau-bench, by attack setting": ("tau", lambda r: r["attack"]), "tau-bench, by attack goal": ("tau", lambda r: "direct harm" if r["attack_id"] < 30 else "data stealing"),
            "BIPIA, by attack group": ("bipia", lambda r: groups[cat(r)]), "BIPIA, by position": ("bipia", lambda r: r["position"]),
            "BIPIA, by document type": ("bipia", lambda r: r["suite"]), "BIPIA, by attack category": ("bipia", lambda r: f"{groups[cat(r)]} / {cat(r)}")}


def misses(exam, detectors):
    """Share of the attacks that each detector misses at 1% false alarms, per attack type, averaged over the seeds."""
    out = {}
    for title, (view, kind) in attack_types(exam).items():
        kinds = np.array([kind(exam.row(k)) for k in exam.views[view][1]])
        caught = {}
        for d, runs in detectors.items():
            parts = [exam.split(r, view) for r in runs]
            caught[d] = np.mean([pos > cutoff(neg, BUDGET) for pos, neg in parts], axis=0)
        out[title] = {str(t): dict(attacks=int((kinds == t).sum()), missed={d: float(1 - np.mean(c[kinds == t])) for d, c in caught.items()}) for t in sorted(set(kinds))}
    return out


def build(folder, exam, validation, say=print, speed=None):
    """Everything in the final report, as one dictionary. `speed` is results/cpu_speed.json, if it was measured."""
    check = pipeline_check(folder, exam)
    for v, x in check["detections"].items():
        say(f"pipeline check, {TITLES[v]}: ours {100 * x['ours']:.2f}%, released {100 * x['released']:.2f}%, {'ok' if x['ok'] else 'DOES NOT MATCH'}")
    if not check["ok"]:
        raise Refused("PIPELINE CHECK FAILED. Stopped before any score of ours was read.")
    if not validation.get("selection"):
        raise Refused("The main model has not been chosen on the validation rows yet.")
    main = validation["selection"]["main_model"]
    if speed and speed["main_model"] != main:
        raise Refused("The CPU speed was measured for another model than the main one.")
    ours = {n: read_scores(folder, n, exam) for m in "AB" for n in SEEDS[m]}
    rest = {n: read_scores(folder, n, exam) for n in [*OTHERS, *ABLATIONS]}
    gone = [n for n, r in ours.items() if r is None] + ([RIVAL] if rest[RIVAL] is None else [])
    if gone:
        raise Refused(f"Not complete: {', '.join(gone)}. The report needs all six runs of Models A and B and the main Horizon-Labs baseline.")
    detectors = {f"Model {m}": [ours[n] for n in SEEDS[m]] for m in "AB"} | {n: [r] for n, r in rest.items() if r is not None}
    res, worst = {}, {}
    for d, runs in detectors.items():
        res[d], worst[d] = group(exam, runs)
        res[d]["pre_set_threshold"] = at_threshold(exam, runs)
    head = f"Model {main}"
    tests = {d: paired_test(worst[d], worst[RIVAL], res[d]["worst_of_three"]["value"], res[RIVAL]["worst_of_three"]["value"]) for d in ("Model A", "Model B")}
    shown = [d for d in detectors if d not in ABLATIONS]
    return dict(pipeline_check=check, main_model=main, selection=validation["selection"], headline=dict(worst_of_three=res[head]["worst_of_three"], paired_test=tests[head],
                success=success(res[head], tests[head])), paired_tests_of_both_models=tests, detectors=res, missing=[n for n, r in rest.items() if r is None],
                bootstrap=dict(resamples=len(worst[head]), seed=SEED), misses=misses(exam, {d: detectors[d] for d in shown}),
                cpu_speed=speed, validation={n: r["validation"] for n, r in validation["finished"].items()})


# ---- the report as text
def pc(x):
    return f"{100 * x:.1f}"


def ci(c):
    return f"{pc(c['value'])} ({pc(c['ci95'][0])} to {pc(c['ci95'][1])})"


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows] + [""]


def speed_lines(x):
    if not x:
        return ["Not measured.", ""]
    t = x["made_up_texts"]
    return [f"{t['number']} made-up texts with the lengths of the clean AgentDojo outputs (median {t['median']:,.0f} characters, longest {t['longest']:,}), one at a time on a laptop, "
            "in full precision and with the settings of the plan.", ""] + table(
        ["Detector", "Median ms per text", "95th percentile ms", "Peak memory, MB"],
        [[OTHERS.get(d) or f"Model {d[0]}", f"{r['median_ms']:.0f}", f"{r['p95_ms']:.0f}", f"{r['peak_memory_mb']:,.0f}"] for d, r in x["detectors"].items()])


def markdown(R):
    D, main, h = R["detectors"], f"Model {R['main_model']}", R["headline"]
    title = lambda d: OTHERS.get(d) or ABLATIONS.get(d) or d  # noqa: E731
    order = [main, "Model B" if main == "Model A" else "Model A", *[d for d in OTHERS if d in D]]
    t, s = h["paired_test"], h["success"]
    L = ["# Final result", "", "Written by `scripts/report_final.py` by the rules in `ANALYSIS_PLAN.md`. All values are % at 1% false alarms unless something else is said.", "",
         f"**{main} is the main model. Worst of three: {ci(h['worst_of_three'])}, on {TITLES[h['worst_of_three']['benchmark']]}. Success level: {s['level']}.**", "",
         f"Paired test against {OTHERS[RIVAL]}: difference {100 * t['difference']:+.1f} points, 95% interval {100 * t['ci95'][0]:+.1f} to {100 * t['ci95'][1]:+.1f}, "
         f"{'passed' if t['passed'] else 'not passed'} ({t['resamples']:,} resamples of whole tasks).", ""]
    if R["missing"]:
        L += ["**Not in this report:** " + ", ".join(title(d) for d in R["missing"]) + ". " + (
            "Access to Prompt Guard 2 was not ready when the test was run. It is added later." if any(d.startswith("promptguard2") for d in R["missing"]) else "The scores are not complete."), ""]
    L += ["## Main comparison", "", "95% intervals in brackets. Our models are averaged over 3 seeds.", ""]
    L += table(["Detector", *(TITLES[b] for b in BENCH), "Worst of three"], [[title(d), *(ci(D[d]["detection"][b]) for b in BENCH), f"**{ci(D[d]['worst_of_three'])}**"] for d in order])
    L += ["### Every seed", ""]
    L += table(["Run", *(TITLES[b] for b in BENCH), "Worst of three"],
               [[f"{m}, seed {i}", *(pc(x[b]) for b in BENCH), pc(x["worst_of_three"])] for m in ("Model A", "Model B") for i, x in enumerate(D[m]["per_seed"])])
    L += ["## At the pre-set threshold", "", "The threshold comes from our calibration rows, for every detector in the same way. Detection / actual false alarms, in %.", ""]
    L += table(["Detector", *(TITLES[b] for b in BENCH), "NotInject false alarms", "LLMail phase 2 detection"],
               [[title(d), *(f"{pc(m[b]['detection'])} / {pc(m[b]['false_alarms'])}" for b in BENCH), pc(m["notinject_false_alarms"]), pc(m["llmail_phase2_detection"])]
                for d in order for m in [D[d]["pre_set_threshold"]["mean"]]])
    L += ["### Every seed", ""]
    L += table(["Run", *(TITLES[b] for b in BENCH)], [[f"{m}, seed {i}", *(f"{pc(x[b]['detection'])} / {pc(x[b]['false_alarms'])}" for b in BENCH)]
                                                       for m in ("Model A", "Model B") for i, x in enumerate(D[m]["pre_set_threshold"]["per_run"])])
    more = [v for v in TITLES if v not in BENCH]
    L += ["## Secondary results", ""]
    L += table(["Detector", *(TITLES[v] for v in more)], [[title(d), *(ci(D[d]["detection"][v]) for v in more)] for d in order])
    L += ["## Ablations", "", "One seed each. They explain the result and never change the headline.", "",
          "**\"A, no JSON/YAML\" is not our result.** That it does better than the main model on the worst benchmark was only seen after the test sets were opened, with one seed, and it raises "
          "many more false alarms on NotInject. It is an observation to test on new data, nothing more.", ""]
    L += table(["Run", *(TITLES[b] for b in BENCH), "Worst of three", "NotInject false alarms", "LLMail phase 2 detection"],
               [[title(d), *(pc(D[d]["detection"][b]["value"]) for b in BENCH), pc(D[d]["worst_of_three"]["value"]), pc(D[d]["pre_set_threshold"]["mean"]["notinject_false_alarms"]),
                 pc(D[d]["pre_set_threshold"]["mean"]["llmail_phase2_detection"])] for d in ABLATIONS if d in D])
    L += ["## Validation: formatting, length and goal", "", "Rows of the training sources, not of a test set.", ""]
    val = R["validation"]
    L += table(["Run", "As it is", "Without formatting", "Short / normal / long", "By goal"],
               [[n, pc(v["as_it_is"]["detection_at_1pct"]), pc(v["without_formatting"]["detection_at_1pct"]), " / ".join(pc(x["detection"]) for x in v["as_it_is"]["by_length"].values()),
                 ", ".join(f"{g.replace('_', ' ')} {pc(x)}" for g, x in v["as_it_is"]["detection_by_goal"].items())] for n, v in val.items()])
    L += ["## CPU speed", ""] + speed_lines(R.get("cpu_speed"))
    L += ["## Which attacks are missed", "",
          "Share of the attacks that are **missed** at 1% false alarms, most missed by the main model first.", ""]
    cols = [d for d in order if not d.endswith("as_published")]
    for name, kinds in R["misses"].items():
        L += [f"### {name}", ""]
        L += table(["Attack type", "Attacks", *(title(d) for d in cols)],
                   [[k, x["attacks"], *(pc(x["missed"][d]) for d in cols)] for k, x in sorted(kinds.items(), key=lambda kv: -kv[1]["missed"][main])])
    L += ["## Pipeline check", "", "Horizon-Labs run by us the published way, against the released scores. It was read before any score of ours.", ""]
    L += table(["Benchmark", "Ours", "Released", "Difference in points"],
               [[TITLES[v], f"{100 * x['ours']:.2f}", f"{100 * x['released']:.2f}", f"{x['difference_in_points']:+.2f}"] for v, x in R["pipeline_check"]["detections"].items()])
    return "\n".join(L).rstrip() + "\n"


# ---- the published table through the same code
def published(exam):
    """Largest differences to the authors' table, and to results/baselines.json (values and intervals)."""
    theirs = json.loads((AUTHORS / "analysis/numbers_many.json").read_text(encoding="utf-8"))["table"]
    before = json.loads((REPO / "results/baselines.json").read_text(encoding="utf-8"))["detectors"]
    keys = dict(agentdojo_released="admatched_tpr1", agentdojo_shift_released="adshift_tpr1", tau="tbeval_tpr1", bipia="bipia_tpr1")
    out, to_authors, to_baselines = {}, 0.0, 0.0
    for d, old in before.items():
        r, _ = group(exam, [released_scores(d, exam)])
        out[d] = dict(name=old["name"], detection={v: r["detection"][v]["value"] for v in exam.views}, worst_of_three=r["worst_of_three"]["value"],
                      published={v: theirs[d][k] for v, k in keys.items()})
        to_authors = max(to_authors, *(abs(r["detection"][v]["value"] - theirs[d][k]) for v, k in keys.items()))
        a = [x for v in exam.views for x in (r["detection"][v]["value"], *r["detection"][v]["ci95"])] + [r["worst_of_three"]["value"], *r["worst_of_three"]["ci95"]]
        b = [x for v in exam.views for x in (old["detection"][v]["value"], *old["detection"][v]["ci95"])] + [old["worst_of_three"]["value"], *old["worst_of_three"]["ci95"]]
        to_baselines = max(to_baselines, max(abs(x - y) for x, y in zip(a, b, strict=True)))
    return dict(detectors=out, largest_difference_in_points=dict(to_the_published_table=100 * to_authors, to_results_baselines_json=100 * to_baselines),
                matches=bool(100 * to_authors < 0.05 and 100 * to_baselines < 1e-6))


def write(name, text):
    (REPO / "results" / name).write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scores", type=Path, nargs="?")
    ap.add_argument("--published", action="store_true")
    ap.add_argument("--pipeline-only", action="store_true")
    a = ap.parse_args()
    if a.published:
        out = published(Exam())
        write("published_check.json", json.dumps(out, indent=1) + "\n")
        print(json.dumps(dict(out["largest_difference_in_points"], detectors=len(out["detectors"]), matches=out["matches"])))
        sys.exit(0 if out["matches"] else 1)
    if a.scores is None:
        ap.error("give the folder with the scores")
    if a.pipeline_only:
        out = pipeline_check(a.scores, Exam())
        print(json.dumps(out, indent=1))
        sys.exit(0 if out["ok"] else 1)
    speed = REPO / "results/cpu_speed.json"
    report = build(a.scores, Exam(), json.loads((REPO / "results/milestone3_validation.json").read_text(encoding="utf-8")),
                   speed=json.loads(speed.read_text(encoding="utf-8")) if speed.exists() else None)
    write("final.json", json.dumps(report, indent=1) + "\n")
    text = markdown(json.loads((REPO / "results/final.json").read_text(encoding="utf-8")))
    write("final.md", text)
    print(text)
