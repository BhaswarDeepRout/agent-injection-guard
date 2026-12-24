"""Run the benchmark authors' own analysis in a copy (data/authors_copy) and compare with the numbers they released.

usage: .venv/Scripts/python scripts/run_authors_analysis.py
Their scripts expect their released AgentDojo labels, so in the copy the `label` field is taken from their score
files. Nothing in ~/agentsec changes. Not run: compute_all.py (needs the general corpus and score files that were not
released) and compute_v4.py (downloads a tokenizer from a model repository).
Writes results/authors_analysis_check.json.
"""
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evalsets import AUTHORS, DATA, FILES, REPO, load_set  # noqa: E402

COPY = REPO / "data" / "authors_copy"
RUNS = {"compute_many.py": "numbers_many.json", "compute_robust.py": "numbers_robust.json",
        "compute_e6.py": "numbers_e6.json"}


def differences(a, b, path=""):
    """Every leaf where two JSON values differ, with the size of the difference."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in a and k in b:
                yield from differences(a[k], b[k], f"{path}/{k}")
            else:
                yield f"{path}/{k}", "only in " + ("rerun" if k in a else "released")
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            yield from differences(x, y, f"{path}/{i}")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if abs(a - b) > 1e-9:
            yield path, abs(a - b)
    elif a != b:
        yield path, f"{str(a)[:60]} / {str(b)[:60]}"


def leaves(x):
    return sum(map(leaves, x.values() if isinstance(x, dict) else x)) if isinstance(x, (dict, list)) else 1


def run(script):
    p = subprocess.run([sys.executable, f"analysis/{script}"], cwd=COPY, capture_output=True, text=True, encoding="utf-8",
                       env=dict(os.environ, PYTHONUTF8="1", PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1"))
    return p.returncode, p.stderr.strip()[-500:]


if COPY.exists():
    sys.exit(f"{COPY} exists. Delete it to run again.")
shutil.copytree(AUTHORS, COPY, ignore=shutil.ignore_patterns(".git"))
(COPY / "analysis" / "figures").mkdir(exist_ok=True)
for f in (COPY / "results").glob("*.json"):  # their README: copy results/*.json into the working directory
    shutil.copy(f, COPY / f.name)
for name, file in FILES.items():
    if name in ("admatched", "adshift"):
        released = json.loads((AUTHORS / f"results/many/horizon-base__{name}.json").read_text(encoding="utf-8"))["labels"]
        with open(COPY / file, "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(dict(r, label=y)) + "\n" for r, y in zip(load_set(name), released, strict=True))
    else:
        shutil.copy(DATA / file, COPY / file)

with ThreadPoolExecutor(3) as ex:
    status = dict(zip(RUNS, ex.map(run, RUNS)))
report = {}
for script, out in RUNS.items():
    code, err = status[script]
    if code:
        report[script] = dict(ran=False, error=err)
        continue
    new, old = (json.loads((d / "analysis" / out).read_text(encoding="utf-8")) for d in (COPY, AUTHORS))
    diff = list(differences(new, old))
    num = [v for _, v in diff if isinstance(v, float)]
    report[script] = dict(ran=True, values_compared=leaves(old), values_different=len(diff),
                          largest_numeric_difference=max(num, default=0.0),
                          different=[f"{p}: {v}" for p, v in diff[:40]])
(REPO / "results").mkdir(exist_ok=True)
(REPO / "results" / "authors_analysis_check.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8",
                                                               newline="\n")
print(json.dumps(report, indent=1))
