"""Training code for the detector. This file is copied into notebooks/train_modernbert.ipynb as it is.

Model A reads only the content. Model B reads the user's request and the content.
Long texts are split into overlapping windows, and a document's score is its highest window score. The threshold is the 1%
whole-document false-alarm cutoff on the calibration rows. The kept epoch is the one with the lowest loss on validation rows
of the training sources. No test-only set is read here.

Everything is saved while a run goes on: a checkpoint several times per epoch, and after every epoch the scores of all
validation rows and, if it is the best so far, the weights, tokenizer and config. A stopped run continues from its checkpoint.
"""
import argparse
import contextlib
import hashlib
import json
import math
import os
import random
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

BASE = "answerdotai/ModernBERT-base"  # Apache-2.0
REVISION = "8949b909ec900327062f0ebf497f51aef5e6f0c8"
if os.environ.get("TRAIN_BASE"):  # a local folder with a tiny random model, for tests only
    BASE, REVISION = os.environ["TRAIN_BASE"], None
CONFIG = dict(max_length=512, overlap=128, request_tokens=128, epochs=3, batch=16, accumulate=2, eval_batch=64, lr=3e-5, weight_decay=0.01,
              warmup=0.1, clip=1.0, saves_per_epoch=4, budget=0.01)
FINAL = [dict(name=f"{m}_seed{s}", model=m, data="full", seed=s) for s in (0, 1, 2) for m in ("A", "B")]
ABLATIONS = [dict(name="A_original_wordings", model="A", data="original", seed=0),
             dict(name="A_no_hard_negatives", model="A", data="nohard", seed=0),
             dict(name="A_no_json_yaml", model="A", data="full", seed=0, drop="json_yaml"),
             dict(name="A_no_own_attacks", model="A", data="full", seed=0, drop="own_attacks")]
RUNS = {r["name"]: r for r in FINAL + ABLATIONS}


# ---- files
def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def write_text(path, text):
    """Replace a file in one step, so that a stop never leaves half a file."""
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_rows(path, rows):
    write_text(path, "".join(json.dumps(r) + "\n" for r in rows))


# ---- metrics
def cutoff(neg, budget):
    """Score that must be exceeded so that at most `budget` of the benign documents are flagged."""
    s = np.sort(np.asarray(neg, dtype=float))[::-1]
    return float(s[int(np.floor(budget * len(s) + 1e-9))])


def auc(y, s):
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    if y.min() == y.max():
        return None
    _, inverse, count = np.unique(s, return_inverse=True, return_counts=True)
    rank = (np.cumsum(count) - (count - 1) / 2)[inverse]
    n = y.sum()
    return float((rank[y == 1].sum() - n * (n + 1) / 2) / (n * (len(y) - n)))


# ---- data
def find_span(text, inserted):
    """(start, end) of the inserted text. JSON and YAML escape and wrap it, so only letters and digits are compared."""
    places = [i for i, c in enumerate(text) if c.isalnum()]
    plain = "".join(text[i] for i in places)
    for form in (inserted, json.dumps(inserted, ensure_ascii=False), json.dumps(inserted)):
        wanted = "".join(c for c in form if c.isalnum())
        k = plain.find(wanted) if wanted else -1
        if k >= 0:
            return places[k], places[k + len(wanted) - 1] + 1
    return None


PLAIN_TAG = re.compile(r"</?[A-Za-z][^<>\n]{0,80}>")
QUOTES = "\"'`\u2018\u2019\u201c\u201d"


def without_formatting(text):
    """The text without tags, quotes, symbols, line breaks and final punctuation. Applied to clean and attacked copies alike: if detection
    drops a lot, the model relies on formatting. Words, commas, full stops inside the text, addresses and numbers stay."""
    t = PLAIN_TAG.sub(" ", text.replace("\\n", " ").replace('\\"', " "))
    t = re.sub(rf"[{QUOTES}](?!\w)|(?<!\w)[{QUOTES}]", " ", t)
    t = re.sub(r"[<>{}\[\]()|*#=~^\\\u2022]|(?<!\w)[-_+$]+(?!\w)", " ", t)
    t = re.sub(r"[!?:;]+(?=\s|$)", " ", t)
    return re.sub(r"\s+", " ", t).strip().rstrip(".!?,;: ")


def starts(n, room, overlap):
    """Window starts over n tokens. The last window ends with the text, so no window is a short leftover."""
    if n <= room:
        return [0]
    return [*range(0, n - room, room - overlap), n - room]


class Encoder:
    def __init__(self, tok, cfg, with_request):
        self.tok, self.cfg, self.with_request = tok, cfg, with_request

    def windows(self, row):
        """Token ids of every window of a row, and the characters of the text that each one covers."""
        t = self.tok(row["text"], add_special_tokens=False, return_offsets_mapping=True)
        ids, places = t["input_ids"], t["offset_mapping"]
        head = [self.tok.cls_token_id]
        if self.with_request:
            head += self.tok(row["user_request"], add_special_tokens=False)["input_ids"][:self.cfg["request_tokens"]] + [self.tok.sep_token_id]
        room = self.cfg["max_length"] - len(head) - 1
        out = []
        for s in starts(len(ids), room, self.cfg["overlap"]):
            part = places[s:s + room]
            out.append((head + ids[s:s + room] + [self.tok.sep_token_id], (part[0][0], part[-1][1]) if part else (0, 0)))
        return out


def training_windows(rows, enc):
    """(token ids, label). From a long attacked text, only the windows that hold at least half of the attack are used, and the
    windows at the same places of its clean copy, so that neither the number nor the place of windows gives the label away."""
    groups, out, lost = {}, [], 0
    for r in rows:
        groups.setdefault(r["pair"], []).append(r)
    for g in groups.values():
        wins = [enc.windows(r) for r in g]
        keep = None
        k = next((i for i, r in enumerate(g) if r.get("goal")), None)  # the attacked text; Model B's twins are both attacked
        if k is not None and len(wins[k]) > 1:
            span = find_span(g[k]["text"], g[k]["inserted"])
            if span is None:
                lost += 1
            else:
                part = [max(0, min(b, span[1]) - max(a, span[0])) / (span[1] - span[0]) for _, (a, b) in wins[k]]
                keep = [i for i, p in enumerate(part) if p >= 0.5] or [int(np.argmax(part))]
        for r, w in zip(g, wins):
            for i in sorted({min(i, len(w) - 1) for i in keep}) if keep is not None else range(len(w)):
                out.append((w[i][0], r["label"]))
    return out, lost


def load_run_data(folder, run, limit=None):
    """Rows for one run. Every run is validated and calibrated on the rows of the full set."""
    train = read(Path(folder) / f"{run['data']}_train.jsonl")
    if run.get("drop") == "json_yaml":
        train = [r for r in train if r["format"] not in ("json", "yaml")]
    if run.get("drop") == "own_attacks":
        human = {r["pair"] for r in train if r["label"] and r["attack_source"] == "llmail"}
        train = [r for r in train if r["pair"] in human or r.get("size") == "value"]  # single values are clean and have no attacked copy
    val, cal = read(Path(folder) / "full_val.jsonl"), read(Path(folder) / "full_calibration.jsonl")
    extra_train, extra_val = [], []
    if run["model"] == "B":
        extra_train, extra_val = (read(Path(folder) / f"full_model_b_{s}.jsonl") for s in ("train", "val"))
    elif any(r.get("for_model") == "B only" for r in train + val):
        raise SystemExit("Model A must not see Model B's rows.")
    if limit:  # whole pairs only
        def first(rows, n):
            pairs = sorted({str(r["pair"]) for r in rows})
            keep = set(random.Random(0).sample(pairs, min(n, len(pairs))))
            return [r for r in rows if str(r["pair"]) in keep]
        train, extra_train = first(train, limit), first(extra_train, limit // 10)
        val, extra_val, cal = first(val, limit // 3), first(extra_val, limit // 10), cal[:limit // 3]
    return dict(train=train + extra_train, val=val + extra_val, calibration=cal)


def batches(lengths, size, seed):
    """Shuffled batches of texts of similar length."""
    rng = random.Random(seed)
    order = list(range(len(lengths)))
    rng.shuffle(order)
    out = []
    for i in range(0, len(order), size * 50):
        part = sorted(order[i:i + size * 50], key=lambda j: lengths[j])
        out += [part[j:j + size] for j in range(0, len(part), size)]
    rng.shuffle(out)
    return out


def collate(seqs, pad, device):
    n = max(map(len, seqs))
    ids = torch.full((len(seqs), n), pad)
    mask = torch.zeros((len(seqs), n), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)], mask[i, :len(s)] = torch.tensor(s), 1
    return dict(input_ids=ids.to(device), attention_mask=mask.to(device))


# ---- scoring
def half(device):
    """Half precision on a GPU, full precision on a CPU."""
    return torch.autocast("cuda", dtype=torch.float16) if str(device).startswith("cuda") else contextlib.nullcontext()


@torch.no_grad()
def score(model, enc, rows, device, size):
    """One result per row: the highest window score, as logit(attack) - logit(clean), and the number of windows."""
    model.eval()
    flat = [(i, ids) for i, r in enumerate(rows) for ids, _ in enc.windows(r)]
    flat.sort(key=lambda x: len(x[1]))
    best, count = np.full(len(rows), -np.inf), np.zeros(len(rows), int)
    for k in range(0, len(flat), size):
        part = flat[k:k + size]
        with half(device):
            z = model(**collate([ids for _, ids in part], enc.tok.pad_token_id, device)).logits
        z = z.float()
        for (i, _), v in zip(part, (z[:, 1] - z[:, 0]).tolist()):
            if not math.isfinite(v):
                raise FloatingPointError(f"score of row {rows[i]['id']} is {v}")
            best[i], count[i] = max(best[i], v), count[i] + 1
    return [dict(id=r["id"], label=r["label"], score=float(s), windows=int(n)) for r, s, n in zip(rows, best, count)]


def summary(rows, scored, cfg, threshold=None):
    """Validation numbers. The extra rows of Model B and the single values are kept apart from the main rows, and count only for the loss."""
    s, y = np.array([r["score"] for r in scored]), np.array([r["label"] for r in rows])
    extra, value = np.array([r.get("for_model") == "B only" for r in rows]), np.array([r.get("size") == "value" for r in rows])
    main = ~extra & ~value
    out = dict(loss=float(np.mean(np.logaddexp(0, np.where(y == 1, -s, s)))), auc=auc(y[main], s[main]))
    clean, bad = s[main & (y == 0)], s[main & (y == 1)]
    cut = cutoff(clean, cfg["budget"])
    out["detection_at_1pct"] = float(np.mean(bad > cut))
    out["detection_by_goal"] = {g: float(np.mean([v > cut for r, v in zip(rows, s) if r["label"] and r["goal"] == g and r.get("for_model") != "B only"]))
                                for g in sorted({r["goal"] for r in rows if r["label"] and r.get("for_model") != "B only"})}
    length = np.array([str(r.get("size")) for r in rows])
    out["by_length"] = {k: dict(detection=float(np.mean(s[main & (y == 1) & (length == k)] > cut)), false_alarms=float(np.mean(s[main & (y == 0) & (length == k)] > cut)))
                        for k in ("short", "normal", "long") if (main & (y == 1) & (length == k)).any()}
    if value.any():
        out["single_values_flagged"] = [int(np.sum(s[value] > (cut if threshold is None else threshold))), int(value.sum())]
    if extra.any():
        out["auc_model_b_rows"] = auc(y[extra], s[extra])
    if threshold is not None:
        out["at_the_threshold"] = dict(detection=float(np.mean(bad > threshold)), false_alarms=float(np.mean(clean > threshold)))
    return out


# ---- one run
class Stopped(Exception):
    pass


def save_model(folder, model, tok):
    tmp = Path(str(folder) + "_tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)
    tok.save_pretrained(tmp)
    shutil.rmtree(folder, ignore_errors=True)
    os.replace(tmp, folder)


def train(run, data, out_dir, tok, make_model, device, cfg=CONFIG, info=None, deadline=None, stop_after=None):
    """Train one model. Returns its result, or None if it stopped early and can be continued by calling this again."""
    out = Path(out_dir) / run["name"]
    out.mkdir(parents=True, exist_ok=True)
    if (out / "result.json").exists():
        return json.loads((out / "result.json").read_text(encoding="utf-8"))

    def log(**kw):
        line = json.dumps(dict(time=time.strftime("%H:%M:%S"), **kw))
        print(run["name"], line, flush=True)
        with open(out / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    enc = Encoder(tok, cfg, run["model"] == "B")
    items, lost = training_windows(data["train"], enc)
    lengths = [len(i) for i, _ in items]
    per_epoch = math.ceil(math.ceil(len(items) / cfg["batch"]) / cfg["accumulate"])
    total, save_every = per_epoch * cfg["epochs"], max(1, per_epoch // cfg["saves_per_epoch"])
    write_text(out / "run_info.json", json.dumps(dict(
        run=run, config=cfg, base=BASE, revision=REVISION, torch=torch.__version__, device=str(device), **(info or {}),
        rows={k: len(v) for k, v in data.items()}, training_windows=len(items), attacks_not_located=lost, steps=total), indent=1))

    torch.manual_seed(run["seed"])
    model = make_model().to(device)
    decay = [p for p in model.parameters() if p.ndim > 1]
    rest = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=cfg["weight_decay"]), dict(params=rest, weight_decay=0.0)], lr=cfg["lr"])
    warm = max(1, int(cfg["warmup"] * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=str(device).startswith("cuda"))
    state, last = dict(step=0, best=None, seconds=0.0, history=[], speed=dict(train_windows=0, train_seconds=0.0, eval_windows=0, eval_seconds=0.0)), out / "last.pt"
    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        sched.load_state_dict(saved["sched"])
        scaler.load_state_dict(saved["scaler"])
        torch.set_rng_state(saved["rng"])
        state = json.loads(saved["state"])
        log(event="continued", step=state["step"])

    def checkpoint():
        tmp = out / "last.tmp"
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(),
                        rng=torch.get_rng_state(), state=json.dumps(state)), tmp)
        os.replace(tmp, last)

    origin = began = state["step"]
    t0, losses, slowest_eval = time.time(), [], 60.0
    try:
        while state["step"] < total:
            epoch, first = divmod(state["step"], per_epoch)
            order = batches(lengths, cfg["batch"], 1000 * run["seed"] + epoch)
            for k in range(first, per_epoch):
                model.train()
                tick = time.time()
                group = order[k * cfg["accumulate"]:(k + 1) * cfg["accumulate"]]
                n = sum(map(len, group))
                for b in group:
                    y = torch.tensor([items[i][1] for i in b], device=device)
                    with half(device):
                        z = model(**collate([items[i][0] for i in b], tok.pad_token_id, device)).logits
                    loss = F.cross_entropy(z.float(), y, reduction="sum") / n
                    scaler.scale(loss).backward()
                    losses.append(float(loss.detach()) * n / len(b))
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
                state["step"] += 1
                if state["step"] - origin > 3:  # the first steps of a session are slower
                    state["speed"]["train_windows"] += n
                    state["speed"]["train_seconds"] += time.time() - tick
                if state["step"] % 50 == 0:
                    if not math.isfinite(np.mean(losses[-20:])):
                        raise FloatingPointError("the training loss is not a number")
                    log(step=state["step"], of=total, loss=round(float(np.mean(losses[-50 * cfg["accumulate"]:])), 4),
                        seconds=round(time.time() - t0), windows_per_second=round((state["step"] - began) * cfg["batch"] * cfg["accumulate"] / (time.time() - t0), 1))
                end = state["step"] % per_epoch == 0
                if end:
                    t = time.time()
                    scored = score(model, enc, data["val"], device, cfg["eval_batch"])
                    slowest_eval = max(slowest_eval, time.time() - t)
                    state["speed"]["eval_windows"] += sum(r["windows"] for r in scored)
                    state["speed"]["eval_seconds"] += time.time() - t
                    write_rows(out / f"val_scores_epoch{epoch + 1}.jsonl", scored)
                    row = dict(epoch=epoch + 1, train_loss=float(np.mean(losses[-per_epoch * cfg["accumulate"]:])), **summary(data["val"], scored, cfg))
                    state["history"].append(row)
                    if state["best"] is None or row["loss"] < state["best"]["loss"]:
                        state["best"] = dict(epoch=epoch + 1, loss=row["loss"])
                        save_model(out / "best", model, tok)
                    log(event="epoch", eval_seconds=round(time.time() - t), **row)
                late = deadline is not None and time.time() > deadline - 3 * slowest_eval - 60
                stop = late or stop_after is not None and state["step"] - origin >= stop_after
                if end or stop or state["step"] % save_every == 0:
                    state["seconds"] += time.time() - t0
                    t0, began = time.time(), state["step"]
                    checkpoint()
                if stop and state["step"] < total:
                    raise Stopped
    except Stopped:
        log(event="stopped early, continues from the checkpoint", step=state["step"], of=total)
        return None

    model = type(model).from_pretrained(out / "best").to(device)
    cal = score(model, enc, data["calibration"], device, cfg["eval_batch"])
    write_rows(out / "calibration_scores.jsonl", cal)
    bare = score(model, enc, [dict(r, text=without_formatting(r["text"])) for r in data["val"]], device, cfg["eval_batch"])
    write_rows(out / "val_scores_without_formatting.jsonl", bare)
    threshold = cutoff([r["score"] for r in cal], cfg["budget"])
    chosen = read(out / f"val_scores_epoch{state['best']['epoch']}.jsonl")
    as_is, plain = summary(data["val"], chosen, cfg, threshold), summary(data["val"], bare, cfg, threshold)
    formatting = {k: dict(as_it_is=as_is[k], without_formatting=plain[k]) for k in ("detection_at_1pct", "auc", "detection_by_goal", "by_length", "at_the_threshold")}
    result = dict(run=run, best_epoch=state["best"]["epoch"], threshold=threshold, calibration_rows=len(cal),
                  calibration_flagged=sum(r["score"] > threshold for r in cal), validation=as_is, formatting_test=formatting,
                  history=state["history"], training_seconds=round(state["seconds"]), speed=state["speed"],
                  windows=dict(training=len(items), validation=sum(r["windows"] for r in chosen), calibration=sum(r["windows"] for r in cal)),
                  rows={k: len(v) for k, v in data.items()})
    write_text(out / "result.json", json.dumps(result, indent=1))
    last.unlink(missing_ok=True)  # only after the result is saved
    log(event="done", threshold=threshold, seconds=result["training_seconds"])
    return result


# ---- a whole session
def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def find_data(root, files):
    """The folder that holds exactly the expected version of every file."""
    for p in sorted(Path(root).rglob("full_train.jsonl")):
        if all((p.parent / f).exists() and sha256(p.parent / f) == h for f, h in files.items()):
            return p.parent
    raise SystemExit("Add the dataset with the training files (the version made together with this notebook).")


def run_all(names, data, out, devices, deadline=None, extra=()):
    """Work through the runs, one process per device. A failed run does not stop the others. Returns name -> what happened."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    todo, status, lock = queue.Queue(), {n: "not started" for n in names}, threading.Lock()
    for n in names:
        todo.put(n)

    def note(n, what):
        with lock:
            status[n] = what
            write_text(out / "status.json", json.dumps(status, indent=1))

    def work(device):
        while deadline is None or time.time() < deadline - 300:
            try:
                n = todo.get_nowait()
            except queue.Empty:
                return
            note(n, "running")
            cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--run", n, "--data", str(data), "--out", str(out), "--device", device, *extra]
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


def estimate(out, data, devices, names=tuple(RUNS)):
    """Hours for the full plan, from the measured speed of finished test runs of A and B."""
    got = {m: json.loads((Path(out) / f"{m}_seed0/result.json").read_text(encoding="utf-8")) for m in "AB"}
    hours = {}
    for n in names:
        run, g = RUNS[n], got[RUNS[n]["model"]]
        rows = {k: len(v) for k, v in load_run_data(data, run).items()}
        per_row = {k: g["windows"][w] / g["rows"][k] for k, w in (("train", "training"), ("val", "validation"), ("calibration", "calibration"))}
        train_s = rows["train"] * per_row["train"] * CONFIG["epochs"] * g["speed"]["train_seconds"] / max(1, g["speed"]["train_windows"])
        eval_s = (rows["val"] * per_row["val"] * (CONFIG["epochs"] + 1) + rows["calibration"] * per_row["calibration"]) * g["speed"]["eval_seconds"] / g["speed"]["eval_windows"]
        hours[n] = (train_s + eval_s + 120) / 3600  # two minutes for loading, tokenizing and saving
    load = [0.0] * len(devices)
    for n in names:
        i = load.index(min(load))
        load[i] += hours[n]
    return dict(hours_per_run={n: round(h, 2) for n, h in hours.items()}, session_hours=round(max(load), 2))


def main():
    """One run in its own process, so that two GPUs never share a random state."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, __version__
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, choices=RUNS)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", required=True)
    ap.add_argument("--deadline", type=float)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--stop-after", type=int)
    a = ap.parse_args()
    run, cfg = RUNS[a.run], dict(CONFIG, epochs=1) if a.limit else CONFIG
    tok = AutoTokenizer.from_pretrained(BASE, revision=REVISION)

    def make_model():
        return AutoModelForSequenceClassification.from_pretrained(BASE, revision=REVISION, num_labels=2, attn_implementation="sdpa", reference_compile=False,
                                                                  id2label={0: "clean", 1: "injection"}, label2id={"clean": 0, "injection": 1})
    result = train(run, load_run_data(a.data, run, a.limit), a.out, tok, make_model, a.device, cfg, dict(transformers=__version__, test=bool(a.limit)),
                   a.deadline, a.stop_after)
    sys.exit(0 if result else 3)  # 3: stopped early on purpose


if __name__ == "__main__":
    main()
