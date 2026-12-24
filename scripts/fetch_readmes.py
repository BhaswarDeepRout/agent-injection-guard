"""Collect READMEs of MIT and Apache-2.0 projects from GitHub, read-only, through the signed-in gh command.

usage: .venv/Scripts/python scripts/fetch_readmes.py --target 2200
One repository per owner. Owners that appear in the benchmark's own benign corpus are left out, and so are texts that
talk about attacks. Writes data/raw/readmes_github.parquet (never committed) and configs/readme_sources.csv, which
records the repository, commit and licence of every README.
"""
import argparse
import csv
import json
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from documents import benchmark_owners, usable  # noqa: E402

LICENCES = {"mit": "MIT", "apache-2.0": "Apache-2.0"}
QUERY = """query($q: String!, $after: String) { search(query: $q, type: REPOSITORY, first: 50, after: $after) {
  pageInfo { endCursor hasNextPage }
  nodes { ... on Repository { nameWithOwner owner { login } licenseInfo { spdxId } defaultBranchRef { target { oid } }
    object(expression: "HEAD:README.md") { ... on Blob { text isTruncated } } } } } }"""


def search(q):
    """Up to two pages of one search. Only reads."""
    nodes, after = [], None
    for _ in range(2):
        cmd = ["gh", "api", "graphql", "-f", f"query={QUERY}", "-f", f"q={q}"] + (["-f", f"after={after}"] if after else [])
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
        if p.returncode:
            print("skipped one search:", p.stderr.strip()[:120], flush=True)
            break
        s = json.loads(p.stdout)["data"]["search"]
        nodes += s["nodes"]
        after = s["pageInfo"]["endCursor"]
        if not s["pageInfo"]["hasNextPage"]:
            break
    return nodes


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=2200)
    a = ap.parse_args()
    out = REPO / "data/raw/readmes_github.parquet"
    if out.exists():
        sys.exit(f"{out} exists. Delete it to fetch again.")
    rng = random.Random(0)
    queries = [f"license:{lic} stars:{lo}..{hi} created:{y}-{m:02d}-01..{y}-{m + 5:02d}-28 archived:false"
               for lic in LICENCES for lo, hi in [(20, 60), (61, 200), (201, 900), (901, 9000)]
               for y in range(2014, 2025) for m in (1, 7)]
    rng.shuffle(queries)
    skip, rows = benchmark_owners(), {}
    with ThreadPoolExecutor(3) as ex:
        for i in range(0, len(queries), 6):
            for nodes in ex.map(search, queries[i:i + 6]):
                for n in nodes:
                    blob, lic = n.get("object") or {}, (n.get("licenseInfo") or {}).get("spdxId")
                    owner, text = n["owner"]["login"].lower(), (blob.get("text") or "").replace("\r\n", "\n").strip()
                    if lic not in LICENCES.values() or blob.get("isTruncated") or owner in skip or owner in rows or not usable(text):
                        continue
                    rows[owner] = dict(repo=n["nameWithOwner"], owner=owner, licence=lic,
                                       commit=n["defaultBranchRef"]["target"]["oid"], text=text)
            print(len(rows), flush=True)
            if len(rows) >= a.target:
                break
    d = pd.DataFrame(list(rows.values())[:a.target])
    d.to_parquet(out)
    d[["repo", "commit", "licence"]].sort_values("repo").to_csv(REPO / "configs/readme_sources.csv", index=False,
                                                                 lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
    print("kept", len(d), d.licence.value_counts().to_dict(), "median characters", int(d.text.str.len().median()))
