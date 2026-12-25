"""Freeze the training data: write checksums to configs/training_sets.lock.json and save a zip backup.

usage: .venv/Scripts/python scripts/freeze_training_sets.py BACKUP_DIR NAME [--replace]     (a folder outside the repo)
Only runs if every limit in results/full_check.json holds. Never overwrites a backup. --replace writes new checksums over the old ones,
which stay in git and in the older backup.
"""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TRAIN, LOCK = REPO / "data/train", REPO / "configs/training_sets.lock.json"
PARTS = ("train", "val", "calibration", "model_b_train", "model_b_val")
FILES = [f"{n}_{p}.jsonl" for n in ("full", "pilot") for p in PARTS] + ["original_train.jsonl", "nohard_train.jsonl"]
INPUTS = ["wordings.jsonl", "llmail_attacks.jsonl"]  # needed to build the same rows again


def checksum(path):
    raw = path.read_bytes()
    return dict(rows=raw.count(b"\n"), sha256=hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    backup = Path(sys.argv[1]).expanduser().resolve()
    if backup.is_relative_to(REPO):
        sys.exit("The backup must be outside the repo.")
    if not json.loads((REPO / "results/full_check.json").read_text(encoding="utf-8"))["all_limits_hold"]:
        sys.exit("The full set does not pass every limit.")
    target = backup / f"{sys.argv[2]}.zip"
    if target.exists() or LOCK.exists() and "--replace" not in sys.argv:
        sys.exit(f"{target} or {LOCK} exists. Not overwriting.")
    lock = {f: checksum(TRAIN / f) for f in FILES + INPUTS}
    backup.mkdir(parents=True, exist_ok=True)
    LOCK.write_text(json.dumps(lock, indent=1) + "\n", encoding="utf-8", newline="\n")
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(LOCK, LOCK.name)
        for f in lock:
            z.write(TRAIN / f, f)
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None and all(hashlib.sha256(z.read(f)).hexdigest() == v["sha256"] for f, v in lock.items())
    print(json.dumps(lock, indent=1))
    print("backup, read back and compared:", target, round(target.stat().st_size / 1e6, 1), "MB")
