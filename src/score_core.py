"""Scores every final model and every baseline on the prepared rows. This file is copied into notebooks/score_final.ipynb as it is.

The rows hold an id, a text, a user request and a source type, but no label, so nothing here can be tuned on a result. Every row's score is written as
soon as its part of 256 rows is finished. A stopped run continues after the last saved row and scores no row twice.

Baselines run with the settings of their own model pages (see ANALYSIS_PLAN.md). "as_published" repeats the way the benchmark's scripts ran them.
A score is logit(attack) - logit(clean), or Sheltron's attack logit. Both rise with the probability and do not run into the limit of 1.0.
"""
import argparse
import json
import math
import os
import queue
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch
import train_core as tc

HORIZON, SHELTRON = "Horizon-Labs/prompt-injection-guard-base", "sheltron-ai/prompt-guard-68m"
OLD, NEW = "af3c52e6a9d8bccc8e8c3ed4ba9d7fa084a47e33", "ada120c45cc8b32ef3e692b84f9cb3810bb3ed89"
SHELTRON_REVISION = "5505d7217794c5509d680d0be81b016f2b7398f4"
BASELINES = {
    "horizon_af3c52e6": dict(kind="windows", repo=HORIZON, revision=OLD, max_length=2048, overlap=512, batch=8),
    "horizon_ada120c4": dict(kind="windows", repo=HORIZON, revision=NEW, max_length=2048, overlap=512, batch=8),
    "promptguard2_22m": dict(kind="windows", repo="meta-llama/Llama-Prompt-Guard-2-22M", revision="11614a155199674a0a95e6602d6ab0417b790ed0", max_length=512, overlap=0,
                             batch=32, gated=True),
    "promptguard2_86m": dict(kind="windows", repo="meta-llama/Llama-Prompt-Guard-2-86M", revision="a8ded8e697ce7c355e395a0df51f94adb4a2fd27", max_length=512, overlap=0,
                             batch=32, gated=True),
    "sheltron": dict(kind="sheltron", repo=SHELTRON, revision=SHELTRON_REVISION, max_length=1024, stride=768, batch=16),
    "piguard": dict(kind="first", repo="leolee99/PIGuard", revision="dd78b24e330193a22d2293ac66922dd4f982f563", max_length=512, batch=32,
                    code={"modeling_piguard.py": "5be806a223cf20c418171a409726110c02a7377d75f22ee6f80d7c72ac0fa529"}),
    "horizon_af3c52e6_as_published": dict(kind="first", repo=HORIZON, revision=OLD, max_length=2048, batch=8, as_published=True),
    "sheltron_as_published": dict(kind="sheltron", repo=SHELTRON, revision=SHELTRON_REVISION, max_length=1024, stride=768, batch=16, as_published=True),
}
DETECTORS = {**{n: dict(kind="ours", model=r["model"]) for n, r in tc.RUNS.items()}, **BASELINES}
ORDER = [r["name"] for r in tc.FINAL] + ["horizon_af3c52e6"] + [n for n in BASELINES if n != "horizon_af3c52e6"] + [r["name"] for r in tc.ABLATIONS]
LOCAL = json.loads(os.environ.get("SCORE_LOCAL", "{}"))  # name -> folder with a tiny random model, for tests only
PART = 256  # rows between two saves


# ---- loading
def restore_positions(config):
    """Transformers 4 ignores `rope_parameters`, the format of transformers 5, and falls back to other values."""
    rope = getattr(config, "rope_parameters", None)
    if config.model_type == "modernbert":
        config.reference_compile = False
        if rope:
            config.global_rope_theta, config.local_rope_theta = (float(rope[k]["rope_theta"]) for k in ("full_attention", "sliding_attention"))
    return config


def load_baseline(name, spec):
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
    where = dict(pretrained_model_name_or_path=LOCAL[name]) if name in LOCAL else dict(pretrained_model_name_or_path=spec["repo"], revision=spec["revision"])
    for f, want in spec.get("code", {}).items():  # code from the model's page runs only if it is the version that was read
        if name in LOCAL:
            path = Path(LOCAL[name]) / f
        else:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(spec["repo"], f, revision=spec["revision"])
        if tc.sha256(path) != want:
            raise SystemExit(f"{name}: {f} is not the version that was read")
    remote = dict(trust_remote_code=True, **({} if name in LOCAL else dict(code_revision=spec["revision"]))) if spec.get("code") else {}
    config = AutoConfig.from_pretrained(**where, **remote)
    if spec.get("as_published"):
        if config.model_type == "modernbert":
            config.reference_compile = False
    else:
        config = restore_positions(config)
    tok = AutoTokenizer.from_pretrained(**where)
    return tok, AutoModelForSequenceClassification.from_pretrained(**where, **remote, config=config, torch_dtype=torch.float32).eval()


def find_ours(name, root, weights):
    """The folder that holds exactly the weights of this training run."""
    if name in LOCAL:
        return Path(LOCAL[name])
    for p in sorted(Path(root).rglob("model.safetensors")):
        if p.parent.parent.name == name and tc.sha256(p) == weights[name]:
            return p.parent
    raise SystemExit(f"{name}: no folder with the expected weights")


# ---- windows of one row, as token ids with all special tokens
def cut(tok, spec, row):
    text = row["text"] if row["text"].strip() else "."  # as the benchmark does for empty outputs
    if spec["kind"] == "first":
        return [tok(text, truncation=True, max_length=spec["max_length"])["input_ids"]]
    return tok(text, truncation=True, max_length=spec["max_length"], stride=spec["overlap"], return_overflowing_tokens=True)["input_ids"]


def cut_sheltron(tok, spec, row, config):
    """[CLS] scan [segment: role, trust, source, text] [SEP], as the model page builds it. Structural tokens inside the text become unknown."""
    s = config.sheltron_prompt_guard["structural_tokens"]
    reserved = {s["segment_start"], s["segment_end"], s["task_content_scan"], *s["roles"].values(), *s["trust_levels"].values(), *s["source_types"].values()}
    body = [tok.unk_token_id if t in reserved else t for t in tok.encode(row["text"] if row["text"].strip() else ".", add_special_tokens=False)]
    head = [tok.cls_token_id, s["task_content_scan"], s["segment_start"], s["roles"]["tool_result"], s["trust_levels"]["untrusted"], s["source_types"][row["source"]]]
    tail = [s["segment_end"], tok.sep_token_id]
    if spec.get("as_published"):
        room = spec["max_length"] - 9
        places = [*range(0, max(len(body) - room, 0) + 1, spec["stride"])]
    else:
        room = spec["max_length"] - len(head) - len(tail)
        places = [0]
        while places[-1] + room < len(body):  # until the end of the text is covered
            places.append(places[-1] + spec["stride"])
    return [head + body[p:p + room] + tail for p in places]


# ---- scoring
class Baseline:
    def __init__(self, name, spec, device):
        self.spec, self.device = spec, device
        self.tok, model = load_baseline(name, spec)
        self.model = model.to(device)

    @torch.no_grad()
    def __call__(self, rows):
        cutter = (lambda r: cut_sheltron(self.tok, self.spec, r, self.model.config)) if self.spec["kind"] == "sheltron" else (lambda r: cut(self.tok, self.spec, r))
        flat = [(i, ids) for i, r in enumerate(rows) for ids in cutter(r)]
        flat.sort(key=lambda x: len(x[1]))
        best, count = [-math.inf] * len(rows), [0] * len(rows)
        for k in range(0, len(flat), self.spec["batch"]):
            part = flat[k:k + self.spec["batch"]]
            z = self.model(**tc.collate([ids for _, ids in part], self.tok.pad_token_id, self.device)).logits.float()
            values = z[:, 0] if self.spec["kind"] == "sheltron" else z[:, 1] - z[:, 0]
            for (i, _), v in zip(part, values.tolist()):
                best[i], count[i] = max(best[i], v), count[i] + 1
        return [dict(id=r["id"], score=s, windows=n) for r, s, n in zip(rows, best, count)]


class Ours:
    def __init__(self, name, spec, device, root, weights):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        folder = find_ours(name, root, weights)
        self.device = device
        self.enc = tc.Encoder(AutoTokenizer.from_pretrained(folder), tc.CONFIG, spec["model"] == "B")
        self.model = AutoModelForSequenceClassification.from_pretrained(folder).to(device)

    def __call__(self, rows):
        got = tc.score(self.model, self.enc, [dict(r, label=None) for r in rows], self.device, tc.CONFIG["eval_batch"])  # as in training
        return [dict(id=r["id"], score=r["score"], windows=r["windows"]) for r in got]


def saved_rows(path):
    """The complete lines of a score file. A half-written last line is cut off."""
    if not path.exists():
        return []
    raw = path.read_bytes()
    whole = raw[:raw.rfind(b"\n") + 1]
    if whole != raw:
        path.write_bytes(whole)
    return [json.loads(x) for x in whole.splitlines()]


def score_detector(name, sets, out, make, deadline=None, stop_after=None):
    """Score all sets with one detector. Returns True if everything is finished, False if it stopped early."""
    folder = Path(out) / name
    folder.mkdir(parents=True, exist_ok=True)
    detector, parts, timing = None, 0, {}
    for s, rows in sets.items():
        path = folder / f"{s}.jsonl"
        have = saved_rows(path)
        if [r["id"] for r in have] != [r["id"] for r in rows[:len(have)]]:
            raise SystemExit(f"{name}: the saved scores of {s} belong to other rows")
        for k in range(len(have), len(rows), PART):
            if deadline and time.time() > deadline or stop_after is not None and parts >= stop_after:
                return False
            detector = detector or make()
            t = time.time()
            got = detector(rows[k:k + PART])
            if not all(math.isfinite(r["score"]) for r in got):
                raise FloatingPointError(f"{name}: a score in {s} is not a number")
            with open(path, "a", encoding="utf-8", newline="\n") as f:
                f.writelines(json.dumps(r) + "\n" for r in got)
                f.flush()
                os.fsync(f.fileno())
            parts += 1
            timing.setdefault(s, [0, 0.0])
            timing[s][0] += len(got)
            timing[s][1] += time.time() - t
            print(name, s, f"{k + len(got)}/{len(rows)}", f"{time.time() - t:.1f}s", flush=True)
    if timing:
        with open(folder / "timing.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({s: dict(rows=n, seconds=round(x, 2)) for s, (n, x) in timing.items()}) + "\n")
    return True


# ---- made-up rows, for the test run
WORDS = "river stone paper green table seven window garden bridge letter copper music basket north winter lamp ticket corner bread silver".split()


def made_up(lengths, seed=0):
    """Rows of random words with the lengths of the real sets, so that the time can be measured without a real row. set -> rows"""
    rng, out = random.Random(seed), {}
    for s, ns in lengths.items():
        out[s] = []
        for i, n in enumerate(ns):
            text = ""
            while len(text) < n:
                text += rng.choice(WORDS) + rng.choice([" ", " ", " ", ". ", ", ", "\n"])
            out[s].append(dict(id=f"made-up-{s}-{i}", text=text[:n], user_request="What is this text about?", source=rng.choice(["tool_result", "email", "webpage"])))
    return out


# ---- a whole session
def load_sets(folder, files):
    """set -> rows, only if every file is exactly the prepared one."""
    out = {}
    for f, want in files.items():
        if tc.sha256(Path(folder) / f) != want:
            raise SystemExit(f"{f} is not the prepared file")
        out[Path(f).stem] = tc.read(Path(folder) / f)
    return out


def find_inputs(root, files):
    first = next(iter(files))
    for p in sorted(Path(root).rglob(first)):
        if all((p.parent / f).exists() and tc.sha256(p.parent / f) == h for f, h in files.items()):
            return p.parent
    raise SystemExit("Add the private dataset with the prepared rows.")


def run_all(names, job, out, devices, deadline=None, extra=()):
    """One process per detector, one detector per device at a time. A failure does not stop the others."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    todo, lock = queue.Queue(), threading.Lock()
    status = {n: "not started" for n in names}
    for n in names:
        todo.put(n)

    def note(n, what):
        with lock:
            status[n] = what
            tc.write_text(out / "status.json", json.dumps(status, indent=1))

    def work(device):
        while deadline is None or time.time() < deadline - 60:
            try:
                n = todo.get_nowait()
            except queue.Empty:
                return
            note(n, "running")
            cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--detector", n, "--job", str(job), "--out", str(out), "--device", device, *extra]
            p = subprocess.Popen(cmd + (["--deadline", str(deadline)] if deadline else []), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                 encoding="utf-8", errors="replace")
            with open(out / f"{n}.console.txt", "a", encoding="utf-8") as f:
                for line in p.stdout:
                    f.write(line)
                    f.flush()
                    print(line, end="", flush=True)
            note(n, {0: "done", 3: "stopped early, can be continued"}.get(p.wait(), f"FAILED with code {p.returncode}"))

    threads = [threading.Thread(target=work, args=(d,)) for d in devices]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return status


def estimate(out, counts, names, devices):
    """Hours for the real rows, from the measured time per made-up row of the same length."""
    hours = {}
    for n in names:
        f = Path(out) / n / "timing.jsonl"
        if not f.exists():
            continue
        total = {}
        for line in tc.read(f):
            for s, t in line.items():
                a = total.setdefault(s, [0, 0.0])
                a[0], a[1] = a[0] + t["rows"], a[1] + t["seconds"]
        hours[n] = (sum(counts[s] * x / k for s, (k, x) in total.items()) + 60) / 3600  # one minute to download and load
    load = [0.0] * len(devices)
    for n in hours:
        i = load.index(min(load))
        load[i] += hours[n]
    return dict(hours_per_detector={n: round(h, 3) for n, h in hours.items()}, session_hours=round(max(load), 2), not_measured=[n for n in names if n not in hours])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", required=True, choices=DETECTORS)
    ap.add_argument("--job", required=True, help="JSON file: rows (folder and files, or lengths of made-up rows), models (folder) and weights (checksums)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", required=True)
    ap.add_argument("--deadline", type=float)
    ap.add_argument("--stop-after", type=int)
    a = ap.parse_args()
    job, spec = json.loads(Path(a.job).read_text(encoding="utf-8")), DETECTORS[a.detector]
    sets = made_up(job["made_up"]) if "made_up" in job else load_sets(job["folder"], job["files"])
    make = (lambda: Ours(a.detector, spec, a.device, job["models"], job["weights"])) if spec["kind"] == "ours" else (lambda: Baseline(a.detector, spec, a.device))
    sys.exit(0 if score_detector(a.detector, sets, a.out, make, a.deadline, a.stop_after) else 3)


if __name__ == "__main__":
    main()
