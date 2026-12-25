"""Count training rows that hold something that looks like a real email address or phone number. Prints and saves counts, never text.

usage: .venv/Scripts/python scripts/count_personal_details.py
Names cannot be counted this way. Addresses that end in .example are invented and left out. Writes results/personal_details.json.
"""
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
PHONE = re.compile(r"(?<![\w.])(?:\+\d{1,3}[ .-]?)?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}(?![\w.])")
SETS = ["full_train", "full_val", "full_calibration", "full_model_b_train", "full_model_b_val", "original_train", "nohard_train"]


def real_addresses(text):
    return [m for m in EMAIL.findall(text) if not m.lower().endswith(".example")]


if __name__ == "__main__":
    out = {}
    for name in SETS:
        with open(REPO / f"data/train/{name}.jsonl", encoding="utf-8") as f:
            texts = [json.loads(x)["text"] for x in f]
        out[name] = dict(rows=len(texts), with_email_address=sum(bool(real_addresses(t)) for t in texts), with_phone_number=sum(bool(PHONE.search(t)) for t in texts))
    (REPO / "results/personal_details.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out))
