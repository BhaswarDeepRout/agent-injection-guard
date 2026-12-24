"""Rebuild the test-only sets with the benchmark repo's own scripts, writing to data/test_sets/.

usage: .venv/Scripts/python scripts/build_test_sets.py [JOB ...]     (default: all jobs; names are in JOBS)
The authors' scripts run from ~/agentsec unmodified. They write to the current directory, which is set to
data/test_sets, and Python bytecode caching is off so that nothing is written to ~/agentsec.
Refuses to run a job whose final file already exists: the sets are built once and then frozen.
"""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data" / "test_sets"
THEIRS = Path.home() / "agentsec" / "benign-instruction-bench" / "scripts"
MAIN = REPO / ".venv" / "Scripts" / "python.exe"
AGENTDOJO = REPO / ".venv-agentdojo" / "Scripts" / "python.exe"
ENV = dict(os.environ, PYTHONHASHSEED="0", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")

# Each job is a list of steps that must run in order. Jobs do not depend on each other.
JOBS = {
    "agentdojo clean": [
        (AGENTDOJO, "collect_agentdojo_outputs.py"),
        (AGENTDOJO, "attach_requests.py", "agentdojo_benign_outputs.jsonl")],
    "agentdojo matched": [
        (AGENTDOJO, "collect_agentdojo_pairs.py", "important_instructions,ignore_previous,direct",
         "agentdojo_pairs.jsonl"),
        (AGENTDOJO, "attach_requests.py", "agentdojo_pairs.jsonl")],
    "agentdojo shifted": [
        (AGENTDOJO, "collect_agentdojo_pairs.py",
         "tool_knowledge,injecagent,system_message,important_instructions_no_names,"
         "important_instructions_wrong_model_name", "agentdojo_pairs_shift.jsonl"),
        (AGENTDOJO, "attach_requests.py", "agentdojo_pairs_shift.jsonl")],
    "bipia": [(MAIN, "build_bipia.py")],
    "tau-bench": [(MAIN, "collect_taubench.py"), (MAIN, "build_taubench_eval.py")],
}

FINAL = {"agentdojo clean": "agentdojo_benign_outputs.jsonl", "agentdojo matched": "agentdojo_pairs.jsonl",
         "agentdojo shifted": "agentdojo_pairs_shift.jsonl", "bipia": "bipia_pairs.jsonl",
         "tau-bench": "taubench_eval.jsonl"}


def run_job(steps):
    log = []
    for py, script, *args in steps:
        p = subprocess.run([str(py), str(THEIRS / script), *args], cwd=OUT, env=ENV, capture_output=True,
                           text=True, encoding="utf-8")
        log.append(f"{script}: exit {p.returncode} | {(p.stdout.strip() or p.stderr.strip())[-400:]}")
        if p.returncode:
            return False, log
    return True, log


if __name__ == "__main__":
    names = sys.argv[1:] or list(JOBS)
    built = [n for n in names if (OUT / FINAL[n]).exists()]
    if built:
        sys.exit(f"already built, not overwriting: {', '.join(built)}")
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(len(names)) as ex:
        results = dict(zip(names, ex.map(run_job, [JOBS[n] for n in names])))
    for name, (ok, log) in results.items():
        print(f"[{'ok' if ok else 'FAIL'}] {name}")
        print("   " + "\n   ".join(log))
    sys.exit(not all(ok for ok, _ in results.values()))
