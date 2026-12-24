"""Freeze the rebuilt test sets: write checksums to configs/test_sets.lock.json and save a zip backup.

usage: .venv/Scripts/python scripts/freeze_test_sets.py BACKUP_DIR      (a folder outside the repo)
Runs once. tests/test_frozen_sets.py fails if a file changes afterwards.
"""
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evalsets import DATA, FILES, LOCK, REPO, checksums  # noqa: E402

backup = Path(sys.argv[1]).expanduser().resolve()
if LOCK.exists():
    sys.exit(f"{LOCK} exists: the sets are already frozen.")
if backup.is_relative_to(REPO):
    sys.exit("The backup must be outside the repo.")
lock = {"note": "sha256_file is the exact file. sha256_text_time_hidden covers only the text fields with clock times "
                "hidden, because AgentDojo outputs contain the time of the build.",
        "files": {f: checksums(DATA / f) for f in FILES.values()}}
backup.mkdir(parents=True, exist_ok=True)
target = backup / "test_sets_frozen.zip"
if target.exists():
    sys.exit(f"{target} exists. Not overwriting.")
LOCK.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8", newline="\n")
with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(LOCK, LOCK.name)
    for f in FILES.values():
        z.write(DATA / f, f)
with zipfile.ZipFile(target) as z:
    assert z.testzip() is None
    for f in FILES.values():
        assert z.read(f) == (DATA / f).read_bytes()
print(json.dumps(lock["files"], indent=1))
print("backup, read back and compared:", target)
