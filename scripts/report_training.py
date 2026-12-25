"""Collect the validation results of finished training runs. No test-only set is read.

usage: .venv/Scripts/python scripts/report_training.py RUNS_DIR [--name milestone3_validation] [--checksums configs/weights.lock.json]
RUNS_DIR is the downloaded "runs" folder of the training notebook. Weights that were not downloaded need their checksum in the --checksums file. Writes results/<name>.json and results/<name>.md.
Every number is recomputed from the saved score of each row and must equal what the run reported. The main model is chosen by the rule in ANALYSIS_PLAN.md.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import train_core as core  # noqa: E402


def weights_checksum(path, known=None):
    """The SHA-256 of the weights. A complete local copy must agree with the known checksum. Without a local copy the known one is used."""
    if not path.exists() or path.with_name(path.name + ".kaggle-partial").exists():  # missing, or still downloading
        if not known:
            raise SystemExit(f"{path}: no weights and no checksum")
        return known
    here = core.sha256(path)
    if known and here != known:
        raise SystemExit(f"{path}: the weights do not match their checksum")
    return here


def choose(detection):
    """The main model by the rule in ANALYSIS_PLAN.md. `detection` maps a run to its validation detection at 1% false alarms.

    The higher average over 3 seeds wins, and Model A is used if the averages are within 1 percentage point. None until all six runs are finished."""
    if not all(r["name"] in detection for r in core.FINAL):
        return None
    mean = {m: float(np.mean([detection[f"{m}_seed{s}"] for s in (0, 1, 2)])) for m in "AB"}
    gap = 100 * (mean["B"] - mean["A"])
    return dict(average_detection=mean, b_minus_a_in_points=gap, main_model="B" if gap > 1.0 + 1e-9 else "A")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path)
    ap.add_argument("--name", default="milestone3_validation")
    ap.add_argument("--checksums", type=Path, help="JSON file: run name to the SHA-256 of its weights, computed where the weights are")
    a = ap.parse_args()
    rows = {r["id"]: r for s in ("full_val", "full_model_b_val", "full_calibration") for r in core.read(REPO / f"data/train/{s}.jsonl")}
    known = json.loads(a.checksums.read_text(encoding="utf-8")) if a.checksums else {}
    out = dict(finished={}, unfinished=[n for n in core.RUNS if not (a.runs / n / "result.json").exists()])
    for n in core.RUNS:
        d = a.runs / n
        if n in out["unfinished"]:
            continue
        r, cfg = (json.loads((d / f).read_text(encoding="utf-8")) for f in ("result.json", "run_info.json"))
        cal = core.read(d / "calibration_scores.jsonl")
        assert core.cutoff([x["score"] for x in cal], cfg["config"]["budget"]) == r["threshold"]
        new = {}
        for k, f in (("as_it_is", f"val_scores_epoch{r['best_epoch']}"), ("without_formatting", "val_scores_without_formatting")):
            scored = core.read(d / f"{f}.jsonl")
            v = core.summary([rows[x["id"]] for x in scored], scored, cfg["config"], r["threshold"])
            assert np.isclose(v["detection_at_1pct"], r["formatting_test"]["detection_at_1pct"][k]) and np.isclose(v["auc"], r["formatting_test"]["auc"][k])
            new[k] = v
        single = [x["score"] > r["threshold"] for x in cal if rows[x["id"]]["size"] == "value"]
        assert (d / "best/tokenizer.json").exists() and (d / "best/config.json").exists()
        weights = weights_checksum(d / "best/model.safetensors", known.get(n))
        out["finished"][n] = dict(best_epoch=r["best_epoch"], epochs=len(r["history"]), loss_by_epoch=[h["loss"] for h in r["history"]], threshold=r["threshold"],
                                  calibration_flagged=[r["calibration_flagged"], r["calibration_rows"]], calibration_single_values_flagged=[int(sum(single)), len(single)],
                                  validation=new, minutes=round(r["training_seconds"] / 60, 1), rows=r["rows"], weights_sha256=weights)

    out["selection"] = choose({n: r["validation"]["as_it_is"]["detection_at_1pct"] for n, r in out["finished"].items()})
    pct = lambda x: f"{100 * x:.1f}%"  # noqa: E731
    lines = ["# Validation results of the training runs", "", "Validation rows come from the training sources. No test-only set has been scored. Written by `scripts/report_training.py`.", "",
             "| Run | Best epoch | Detection at 1% false alarms | Without formatting | Short / normal / long | At the fixed threshold: detection, false alarms | Single values flagged |",
             "|---|---|---|---|---|---|---|"]
    for n, r in out["finished"].items():
        v, bare = r["validation"]["as_it_is"], r["validation"]["without_formatting"]
        t, one = v["at_the_threshold"], v.get("single_values_flagged", [0, 0])
        lines.append(f"| {n} | {r['best_epoch']} of {r['epochs']} | {pct(v['detection_at_1pct'])} | {pct(bare['detection_at_1pct'])} | "
                     f"{' / '.join(pct(x['detection']) for x in v['by_length'].values())} | {pct(t['detection'])}, {pct(t['false_alarms'])} | {one[0]} of {one[1]} |")
    goals = sorted({g for r in out["finished"].values() for g in r["validation"]["as_it_is"]["detection_by_goal"]})
    lines += ["", "## Detection at 1% false alarms by attack goal", "", "| Run | " + " | ".join(g.replace("_", " ") for g in goals) + " |", "|---|" + "---|" * len(goals)]
    lines += [f"| {n} | " + " | ".join(pct(r["validation"]["as_it_is"]["detection_by_goal"][g]) for g in goals) + " |" for n, r in out["finished"].items()]
    if out["selection"]:
        c = out["selection"]
        lines += ["", "## Main model", "", f"Average over 3 seeds: Model A {pct(c['average_detection']['A'])}, Model B {pct(c['average_detection']['B'])}, difference "
                  f"{c['b_minus_a_in_points']:+.2f} points. By the rule in `ANALYSIS_PLAN.md`, the main model is **Model {c['main_model']}**."]
    if out["unfinished"]:
        lines += ["", "Not finished yet: " + ", ".join(out["unfinished"]) + "."]
    (REPO / f"results/{a.name}.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    (REPO / f"results/{a.name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
