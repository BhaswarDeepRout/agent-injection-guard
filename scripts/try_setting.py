"""One full-size trial build with a changed setting, and the two checks that failed before. Every attempt is logged.

usage: .venv/Scripts/python scripts/try_setting.py --setting '{"mark": 0.3}' --why "one line"
Builds data/train/trial_*.jsonl and appends to results/build_attempts.json. No more than MOST attempts are allowed.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from build_training_data import SETTING  # noqa: E402

MOST = 5
SIZE = ["--pairs", "10000", "--val-every", "5", "--calibration", "2000", "--wordings", "data/train/wordings.jsonl"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="{}")
    ap.add_argument("--why", required=True)
    a = ap.parse_args()
    path = REPO / "results/build_attempts.json"
    log = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    if len(log) >= MOST:
        raise SystemExit(f"All {MOST} attempts are used.")
    if any(x["ok"] for x in log):
        raise SystemExit("An attempt has already passed.")
    entry = dict(attempt=len(log) + 1, setting=dict(SETTING, **json.loads(a.setting)), why=a.why, ok=False)
    log.append(entry)

    def save():
        path.write_text(json.dumps(log, indent=1) + "\n", encoding="utf-8", newline="\n")
    save()  # an attempt counts from the moment it starts
    t = time.time()
    for name, cmd in (("build", ["build_training_data.py", "--name", "trial", *SIZE, "--setting", json.dumps(entry["setting"])]),
                      ("check", ["check_training_data.py", "--name", "trial", "--quick"])):
        r = subprocess.run([sys.executable, str(REPO / "scripts" / cmd[0]), *cmd[1:]], capture_output=True, text=True, encoding="utf-8", cwd=REPO)
        entry[name + "_seconds"] = round(time.time() - t)
        if r.returncode:
            entry["error"] = f"{name}: {r.stderr.strip().splitlines()[-1][:300]}"
            break
    else:
        entry.update(json.loads(r.stdout.strip().splitlines()[-1]))
    save()
    print(json.dumps({k: v for k, v in entry.items() if k != "setting"}, indent=1))
