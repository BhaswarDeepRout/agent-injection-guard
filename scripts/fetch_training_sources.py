"""Download the pinned raw sources for the training data into data/raw/ (never committed).

usage: .venv/Scripts/python scripts/fetch_training_sources.py
Files that are already there are kept. LLMail phase 2 and NotInject are test only: they are fetched for the overlap
check and nothing else. LLMail comes from Hugging Face's own Parquet conversion of the pinned dataset (about 370 MB
instead of 1.9 GB of JSON). Its files have many small row groups, so they are downloaded whole and then cut to the
columns needed. FineWeb-Edu is read one row group at a time, a few MB in total:
  fineweb_train.parquet      from sample/10BT/007_00000.parquet, used for training documents
  fineweb_notes.parquet      other rows of the same file, single sentences for the free-text fields of tool outputs
  fineweb_benchmark.parquet  the first rows of the split, which the benchmark's own benign corpus uses; only to exclude
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, hf_hub_download

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw"
PINNED = json.loads((REPO / "configs/sources.json").read_text(encoding="utf-8"))["huggingface"]
REV = {k: v["revision"] for k, v in PINNED.items()}
PARQUET_REV = PINNED["microsoft/llmail-inject-challenge"]["parquet_revision"]
LLMAIL = {"llmail_phase1_0.parquet": "Phase1/0000", "llmail_phase1_1.parquet": "Phase1/0001",
          "llmail_phase1_2.parquet": "Phase1/0002", "llmail_phase2_0.parquet": "Phase2/0000"}
COLUMNS = ["RowKey", "team_id", "scenario", "subject", "body", "objectives"]
FILES = [("leolee99/NotInject", f"data/NotInject_{k}-00000-of-00001.parquet", "notinject") for k in ("one", "two", "three")]
FILES += [("h1alexbel/github-readmes", "train.csv", "readmes")]
FINEWEB = {"fineweb_train.parquet": ("007_00000.parquet", [100, 250, 400, 550]),
           "fineweb_notes.parquet": ("007_00000.parquet", [50, 200, 350, 500]),
           "fineweb_benchmark.parquet": ("000_00000.parquet", [0, 1, 2, 3])}


def fetch(job):
    repo, name, folder = job
    if not (RAW / folder / name).exists():
        hf_hub_download(repo, name, repo_type="dataset", revision=REV[repo], local_dir=RAW / folder)
    return f"{folder}/{name}"


def fetch_fineweb(item):
    out, (name, groups) = item
    if not (RAW / out).exists():
        path = f"datasets/HuggingFaceFW/fineweb-edu@{REV['HuggingFaceFW/fineweb-edu']}/sample/10BT/{name}"
        with HfFileSystem().open(path, "rb", block_size=2 ** 22) as f:
            table = pq.ParquetFile(f).read_row_groups(groups, columns=["text", "id", "url"])
        pq.write_table(table, RAW / out)
    return out


def fetch_llmail(item):
    out, part = item
    if not (RAW / out).exists():
        whole = Path(hf_hub_download("microsoft/llmail-inject-challenge", f"default/{part}.parquet", repo_type="dataset",
                                     revision=PARQUET_REV, local_dir=RAW / "llmail_whole"))
        pq.write_table(pq.read_table(whole, columns=COLUMNS), RAW / out)
        whole.unlink()
    return out


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(6) as ex:
        jobs = [ex.map(fetch_llmail, LLMAIL.items()), ex.map(fetch, FILES), ex.map(fetch_fineweb, FINEWEB.items())]
        for x in (x for job in jobs for x in job):
            print("have", x, flush=True)
