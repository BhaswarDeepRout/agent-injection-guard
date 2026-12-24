"""Add `label_corrected` to the two AgentDojo sets with injections. The authors' `label` field is left unchanged.

usage: .venv/Scripts/python scripts/correct_labels.py
A row is injected if its text differs from the clean output of the same tool call after the time is hidden.
Only text is used, never a detector score. Refuses to run once the sets are frozen.
"""
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evalsets import DATA, FILES, LOCK, clean_texts, corrected_label, load_set  # noqa: E402

if LOCK.exists():
    sys.exit("The test sets are frozen. Not changing them.")
clean = clean_texts(load_set("adclean"))
for name in ["admatched", "adshift"]:
    rows = load_set(name)
    before = [r["label"] for r in rows]
    for r in rows:
        r["label_corrected"] = corrected_label(r, clean)
    assert [r["label"] for r in rows] == before
    with open(DATA / FILES[name], "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    changed = collections.Counter(r["function"] for r in rows if r["label"] != r["label_corrected"])
    print(f"{name}: {len(rows)} rows, label=1 in {sum(before)}, label_corrected=1 in "
          f"{sum(r['label_corrected'] for r in rows)}, changed {dict(changed)}")
