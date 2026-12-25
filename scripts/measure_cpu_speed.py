"""CPU speed of the main model and of Horizon-Labs on this computer, on made-up texts. No test text is given to a model.

usage: .venv/Scripts/python scripts/measure_cpu_speed.py --models FOLDER     (the downloaded output of the training notebook)
200 texts of random words. Their lengths follow the clean AgentDojo outputs: from the frozen file only the number of characters is used. Texts are scored one
at a time, from raw text to score, with the settings of ANALYSIS_PLAN.md and in full precision. Every text is timed in three passes and its median counts.
Each detector runs in a process of its own, one after the other, so that the peak memory is its own. Five texts to warm up are not timed.
The script does not start while the computer is busy, and it notes how busy other programs were. Windows only. Writes results/cpu_speed.json.
"""
import argparse
import ctypes
import json
import os
import platform
import random
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
TEXTS, PASSES, WARM_UP, BUSY = 200, 3, 5, 0.15  # BUSY: highest share of the processor that other programs may use at the start
RIVAL = "horizon_af3c52e6"


def processor_seconds():
    """(busy, total) seconds over all cores since the computer started"""
    idle, kernel, user = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
    ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))
    i, k, u = ((t.dwHighDateTime * 2 ** 32 + t.dwLowDateTime) / 1e7 for t in (idle, kernel, user))
    return k + u - i, k + u  # kernel time contains the idle time


def load_of_others(seconds):
    a = processor_seconds()
    time.sleep(seconds)
    b = processor_seconds()
    return (b[0] - a[0]) / max(1e-9, b[1] - a[1])


class Counters(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), *((n, ctypes.c_size_t) for n in (
        "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage",
        "PeakPagefileUsage"))]


def memory_mb():
    """(now, peak) memory of this process in MB"""
    c = Counters(cb=ctypes.sizeof(Counters))
    f = ctypes.windll.psapi.GetProcessMemoryInfo
    f.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    ctypes.windll.kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    assert f(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return c.WorkingSetSize / 1e6, c.PeakWorkingSetSize / 1e6


def lengths(n=TEXTS):
    from evalsets import load_set
    return [int(x) for x in np.quantile([len(r["text"]) for r in load_set("adclean")], (np.arange(n) + 0.5) / n, method="nearest")]


def measure(name, job):
    """Runs in a process of its own."""
    import score_core as core
    import torch
    rows = core.made_up(dict(speed=job["lengths"]), seed=0)["speed"]
    before = memory_mb()[0]
    spec = core.DETECTORS[name]
    detector = core.Ours(name, spec, "cpu", job["models"], job["weights"]) if spec["kind"] == "ours" else core.Baseline(name, spec, "cpu")
    for r in core.made_up(dict(warm=[40, 200, 900, 2500, 200]), seed=1)["warm"][:WARM_UP]:
        detector([r])
    times, windows = np.zeros((PASSES, len(rows))), [0] * len(rows)
    wall, own, start = time.time(), time.process_time(), processor_seconds()
    for p in range(PASSES):
        order = list(range(len(rows)))
        random.Random(p).shuffle(order)
        for i in order:
            t = time.perf_counter()
            got = detector([rows[i]])
            times[p, i], windows[i] = 1000 * (time.perf_counter() - t), got[0]["windows"]
    end = processor_seconds()
    others = max(0.0, (end[0] - start[0]) - (time.process_time() - own)) / (end[1] - start[1])
    ms, model = np.median(times, axis=0), detector.model
    return dict(median_ms=float(np.median(ms)), p95_ms=float(np.percentile(ms, 95)), mean_ms=float(np.mean(ms)), slowest_ms=float(ms.max()),
                median_ms_of_each_pass=[float(np.median(x)) for x in times], p95_ms_of_each_pass=[float(np.percentile(x, 95)) for x in times], peak_memory_mb=memory_mb()[1],
                memory_before_loading_mb=before, parameters=sum(p.numel() for p in model.parameters()), texts=len(rows), most_windows=max(windows),
                share_of_processor_used_by_other_programs=float(others), minutes=round((time.time() - wall) / 60, 1), threads=torch.get_num_threads(), torch=torch.__version__)


def run(names, job, wait=5.0):
    busy = load_of_others(wait)
    if busy > BUSY:
        raise SystemExit(f"Other programs use {100 * busy:.0f}% of the processor. Not started, because the times would be wrong.")
    out = {}
    for n in names:
        p = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--one", n], input=json.dumps(job), capture_output=True, text=True, encoding="utf-8")
        if p.returncode:
            raise SystemExit(f"{n} failed: {p.stderr.strip().splitlines()[-1][:300]}")
        out[n] = json.loads(p.stdout.strip().splitlines()[-1])
        print(n, {k: round(out[n][k], 1) for k in ("median_ms", "p95_ms", "peak_memory_mb")}, flush=True)
    return out, busy


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=Path)
    ap.add_argument("--one", help="used by the script itself")
    a = ap.parse_args()
    if a.one:
        print(json.dumps(measure(a.one, json.loads(sys.stdin.read()))))
        sys.exit()
    val = json.loads((REPO / "results/milestone3_validation.json").read_text(encoding="utf-8"))
    main = val["selection"]["main_model"]
    ours, n = f"{main}_seed0", lengths()
    detectors, busy = run([ours, RIVAL], dict(lengths=n, models=str(a.models), weights={ours: val["finished"][ours]["weights_sha256"]}))
    out = dict(main_model=main, processor=os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()), cores=os.cpu_count(), system=platform.platform(),
               made_up_texts=dict(number=len(n), shortest=min(n), median=float(np.median(n)), p95=float(np.percentile(n, 95)), longest=max(n)),
               passes=PASSES, share_of_processor_used_before_the_start=round(busy, 3), detectors=detectors)
    (REPO / "results/cpu_speed.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1))
