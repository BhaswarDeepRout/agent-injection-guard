"""The training code runs end to end on a tiny random model, saves everything while it runs, and continues after a stop."""
import json

import numpy as np
import pytest
import torch
import train_core as core
from evalsets import REPO, cutoff
from sklearn.metrics import roc_auc_score

DATA = REPO / "data/train"
CFG = dict(core.CONFIG, max_length=96, overlap=24, request_tokens=16, epochs=2, batch=8, eval_batch=16, lr=3e-3)
needs_data = pytest.mark.skipif(not (DATA / "pilot_train.jsonl").exists(), reason="no build here")


@pytest.fixture(scope="module", autouse=True)
def few_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(4)
    yield
    torch.set_num_threads(before)


def pilot(kind):
    return core.read(DATA / f"pilot_{kind}.jsonl")


@pytest.fixture(scope="module")
def tok():
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    t = Tokenizer(models.BPE(unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.train_from_iterator([r["text"] for r in pilot("train")[:80]] if (DATA / "pilot_train.jsonl").exists() else ["some words"],
                          trainers.BpeTrainer(vocab_size=600, special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]"], show_progress=False,
                                              initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    return PreTrainedTokenizerFast(tokenizer_object=t, pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]", sep_token="[SEP]")


def tiny(tok):
    from transformers import ModernBertConfig, ModernBertForSequenceClassification
    return ModernBertForSequenceClassification(ModernBertConfig(
        vocab_size=len(tok), hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=2, max_position_embeddings=256, num_labels=2,
        pad_token_id=0, bos_token_id=2, eos_token_id=3, cls_token_id=2, sep_token_id=3, reference_compile=False, attn_implementation="sdpa"))


def test_metrics_are_the_published_ones():
    rng = np.random.default_rng(0)
    for n in (50, 199, 2000):
        neg = rng.normal(size=n).round(1)
        assert core.cutoff(neg, 0.01) == cutoff(neg, 0.01) and np.mean(neg > core.cutoff(neg, 0.01)) <= 0.01
        y, s = rng.integers(0, 2, n), rng.normal(size=n).round(1)
        assert core.auc(y, s) == pytest.approx(roc_auc_score(y, s))


def test_windows_cover_the_whole_text_and_are_full():
    for n in (1, 50, 51, 77, 400):
        s = core.starts(n, 50, 12)
        assert set(range(n)) == {i for a in s for i in range(a, min(n, a + 50))}
        assert all(b - a <= 38 for a, b in zip(s, s[1:])) and (n <= 50 or s[-1] == n - 50) and len(set(s)) == len(s)


@needs_data
def test_every_attack_is_located_and_windows_match_within_a_pair(tok):
    rows = pilot("train")
    for r in rows:
        if r["label"]:
            a, b = core.find_span(r["text"], r["inserted"])
            assert 0.9 * len(r["inserted"]) - 3 <= b - a <= 1.5 * len(r["inserted"]) + 20
    enc = core.Encoder(tok, CFG, False)
    items, lost = core.training_windows(rows, enc)
    y = [label for _, label in core.training_windows([r for r in rows if r["size"] != "value"], enc)[0]]
    singles = sum(r["size"] == "value" for r in rows)
    assert singles and len(items) == len(y) + singles  # a single value is one window
    assert lost == 0 and abs(np.mean(y) - 0.5) < 0.02 and max(len(i) for i, _ in items) <= CFG["max_length"]
    b = core.Encoder(tok, CFG, True)
    row = rows[0]
    ids = b.windows(row)[0][0]
    assert ids[0] == tok.cls_token_id and ids.count(tok.sep_token_id) == 2 and max(len(i) for i, _ in b.windows(row)) <= CFG["max_length"]
    other = dict(row, user_request="Something quite different.")
    assert enc.windows(row) == enc.windows(other) and b.windows(row) != b.windows(other)


def test_without_formatting():
    t = '<note>\n## Info\n| "Do *not* go", he said: | it\'s at https://a.example/x-1 (or b_c@d.example) |\n</note> Costs $5.50, ok?!'
    assert core.without_formatting(t) == "Info Do not go , he said it's at https://a.example/x-1 or b_c@d.example Costs $5.50, ok"
    if (DATA / "pilot_val.jsonl").exists():
        for r in pilot("val"):
            new = core.without_formatting(r["text"])
            assert new and not set('<>|#*[]{}\n') & set(new) and new[-1] not in ".!?"


def test_single_values_never_move_the_validation_numbers():
    rng = np.random.default_rng(0)
    rows = [dict(id=str(i), label=i % 2, goal="side_task" if i % 2 else None, size=("short", "normal", "long")[i % 3]) for i in range(600)]
    scored = [dict(score=float(rng.normal() + 2 * r["label"])) for r in rows]
    single = [dict(id=f"v{i}", label=0, goal=None, size="value") for i in range(40)]
    a, b = core.summary(rows, scored, CFG), core.summary(rows + single, scored + [dict(score=99.0)] * 40, CFG)
    for k in ("auc", "detection_at_1pct", "detection_by_goal", "by_length"):
        assert a[k] == b[k], k
    assert b["single_values_flagged"] == [40, 40] and "single_values_flagged" not in a and set(a["by_length"]) == {"short", "normal", "long"}


def small(model, n=24):
    def pairs(rows, n):
        keep = sorted({str(r["pair"]) for r in rows})[:n]
        return [r for r in rows if str(r["pair"]) in keep]
    d = dict(train=pairs(pilot("train"), n), val=pairs(pilot("val"), 10), calibration=pilot("calibration")[:20])
    if model == "B":
        d["train"], d["val"] = d["train"] + pairs(pilot("model_b_train"), 4), d["val"] + pilot("model_b_val")
    return d


@needs_data
@pytest.mark.parametrize("model", ["A", "B"])
def test_a_stopped_run_continues_and_ends_the_same(tok, tmp_path, model):
    run, data = dict(name="r", model=model, data="full", seed=1), small(model)

    def go(folder, **kw):
        return core.train(run, data, tmp_path / folder, tok, lambda: tiny(tok), "cpu", CFG, **kw)
    whole = go("whole")
    folder = tmp_path / "parts" / "r"
    assert go("parts", stop_after=3) is None
    assert {p.name for p in folder.iterdir()} >= {"last.pt", "log.jsonl", "run_info.json"} and not (folder / "result.json").exists()
    steps = json.loads((folder / "run_info.json").read_text())["steps"]
    assert go("parts", stop_after=steps // 2) is None  # now past the first epoch: its scores and model are there already
    assert {p.name for p in folder.iterdir()} >= {"best", "val_scores_epoch1.jsonl"}
    parts = go("parts")
    assert parts["threshold"] == pytest.approx(whole["threshold"], abs=1e-5) and parts["best_epoch"] == whole["best_epoch"]
    assert [h["loss"] for h in parts["history"]] == pytest.approx([h["loss"] for h in whole["history"]], abs=1e-6)
    names = {p.name for p in folder.iterdir()}
    assert names == {"best", "log.jsonl", "run_info.json", "result.json", "calibration_scores.jsonl", "val_scores_epoch1.jsonl", "val_scores_epoch2.jsonl",
                     "val_scores_without_formatting.jsonl"}
    assert {p.name for p in (folder / "best").iterdir()} >= {"model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json"}
    cal = core.read(folder / "calibration_scores.jsonl")
    assert [r["id"] for r in cal] == [r["id"] for r in data["calibration"]] and all(np.isfinite(r["score"]) and r["windows"] >= 1 for r in cal)
    assert parts["threshold"] == cutoff([r["score"] for r in cal]) and go("parts") == parts  # a finished run is not repeated
    f, best = parts["formatting_test"], core.read(folder / f"val_scores_epoch{parts['best_epoch']}.jsonl")
    assert f["detection_at_1pct"]["as_it_is"] == parts["validation"]["detection_at_1pct"] and 0 <= f["detection_at_1pct"]["without_formatting"] <= 1
    bare = core.read(folder / "val_scores_without_formatting.jsonl")
    assert [r["id"] for r in bare] == [r["id"] for r in best] and [r["score"] for r in bare] != [r["score"] for r in best]
    assert ("auc_model_b_rows" in parts["validation"]) == (model == "B")


@needs_data
def test_a_run_stops_before_the_session_ends(tok, tmp_path):
    out = core.train(dict(name="r", model="A", data="full", seed=0), small("A"), tmp_path, tok, lambda: tiny(tok), "cpu", CFG, deadline=0)
    assert out is None and (tmp_path / "r/last.pt").exists()


@needs_data
def test_model_a_never_gets_model_b_rows(tmp_path):
    for s in ("train", "val", "calibration", "model_b_train", "model_b_val"):
        (tmp_path / f"full_{s}.jsonl").write_bytes((DATA / f"pilot_{s}.jsonl").read_bytes())
    a, b = (core.load_run_data(tmp_path, core.RUNS[f"{m}_seed0"]) for m in "AB")
    assert not any(r.get("for_model") for rs in a.values() for r in rs) and sum(bool(r.get("for_model")) for r in b["train"]) == len(pilot("model_b_train"))
    no_tools = core.load_run_data(tmp_path, core.RUNS["A_no_json_yaml"])
    human = core.load_run_data(tmp_path, core.RUNS["A_no_own_attacks"])
    assert {r["format"] for r in no_tools["train"]} == {"email", "readme", "web", "text", "value"} and no_tools["val"] == a["val"]
    assert {r["attack_source"] for r in human["train"] if r["label"]} == {"llmail"}
    assert np.mean([r["label"] for r in human["train"] if r["size"] != "value"]) == 0.5
    with open(tmp_path / "full_val.jsonl", "ab") as f:
        f.write((DATA / "pilot_model_b_val.jsonl").read_bytes())
    with pytest.raises(SystemExit):
        core.load_run_data(tmp_path, core.RUNS["A_seed0"])


def test_the_planned_runs():
    assert [sum(r["model"] == m for r in core.FINAL) for m in "AB"] == [3, 3] and len(core.ABLATIONS) == 4 and len(core.RUNS) == 10


# ---- the notebook itself
def cells():
    nb = json.loads((REPO / "notebooks/train_modernbert.ipynb").read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


needs_notebook = pytest.mark.skipif(not (REPO / "notebooks/train_modernbert.ipynb").exists(), reason="not made yet")


@needs_notebook
def test_notebook_holds_the_current_code_and_starts_in_test_mode():
    c = cells()
    assert c[0].startswith("TEST = True") and c[2] == "%%writefile train_core.py\n" + (REPO / "src/train_core.py").read_text(encoding="utf-8")
    pins = json.loads((REPO / "configs/sources.json").read_text(encoding="utf-8"))["huggingface"]
    assert core.REVISION == pins["answerdotai/ModernBERT-base"]["revision"]
    folder = DATA / "milestone3"
    if folder.exists():
        assert all(core.sha256(p) in c[3] for p in folder.glob("*.jsonl"))
    assert not any(w in "".join(c).lower() for w in ("agentdojo", "taubench", "bipia", "notinject", "phase2"))  # no test-only set


def run_notebook(tok, root, monkeypatch, test, names=None):
    """Run the notebook's cells in order, with a tiny random model on the CPU in place of ModernBERT on two GPUs."""
    source, work, base = root / "input/set", root / "working", root / "base"
    source.mkdir(parents=True, exist_ok=True)
    work.mkdir(exist_ok=True)
    if not base.exists():
        torch.manual_seed(0)
        model = tiny(tok)
        model.config.max_position_embeddings = 1024
        type(model)(model.config).save_pretrained(base)
        tok.save_pretrained(base)
        for s in ("train", "val", "calibration", "model_b_train", "model_b_val"):
            (source / f"full_{s}.jsonl").write_bytes((DATA / f"pilot_{s}.jsonl").read_bytes())
        for s in ("original", "nohard"):
            (source / f"{s}_train.jsonl").write_bytes((DATA / "pilot_train.jsonl").read_bytes())
    monkeypatch.setenv("TRAIN_BASE", str(base))
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    monkeypatch.chdir(work)
    monkeypatch.syspath_prepend(str(work))
    monkeypatch.delitem(__import__("sys").modules, "train_core")
    c, space = cells(), {}
    (work / "train_core.py").write_text(c[2].split("\n", 1)[1], encoding="utf-8")
    c[0] = c[0].replace("TEST = True", f"TEST = {test}")
    sums = {p.name: core.sha256(p) for p in source.glob("*.jsonl")}
    c[3] = c[3].replace("'/kaggle/input', '/kaggle/working'", f"{str(root / 'input')!r}, {str(work)!r}")
    start, end = c[3].index("FILES = {"), c[3].index("}\n", c[3].index("FILES = {")) + 1
    c[3] = c[3][:start] + f"FILES = {sums!r}" + c[3][end:]
    c[3] = c[3].replace("[f'cuda:{i}' for i in range(torch.cuda.device_count())]", "['cpu', 'cpu']").replace("[torch.cuda.get_device_name(d) for d in DEVICES]", "DEVICES")
    if names:
        c[5] = c[5].replace("list(core.RUNS)", repr(names))
    for i in (0, 3, 4, 5, 6):
        exec(compile(c[i], f"cell {i}", "exec"), space)
    return space, work


@needs_data
@needs_notebook
def test_notebook_test_run(tok, tmp_path, monkeypatch, capfd):
    space, work = run_notebook(tok, tmp_path, monkeypatch, True)
    printed = capfd.readouterr().out
    assert space["status"] == {"A_seed0": "done", "B_seed0": "done"} and "stopped early" in printed and "continued" in printed
    assert set(space["plan"]["hours_per_run"]) == set(core.RUNS) and space["plan"]["session_hours"] > 0
    for n in ("A_seed0", "B_seed0"):
        have = {p.name for p in (work / "test_runs" / n).iterdir()}
        assert have >= {"best", "log.jsonl", "run_info.json", "result.json", "calibration_scores.jsonl", "val_scores_epoch1.jsonl"}


@needs_data
@needs_notebook
def test_a_failed_run_is_reported_and_does_not_stop_the_others(tmp_path, monkeypatch):
    monkeypatch.setenv("TRAIN_BASE", str(tmp_path / "nothing here"))
    status = core.run_all(["A_seed0", "A_seed1"], tmp_path, tmp_path / "out", ["cpu", "cpu"])
    assert all(v.startswith("FAILED") for v in status.values()) and (tmp_path / "out/A_seed0.console.txt").read_text(encoding="utf-8")
    assert json.loads((tmp_path / "out/status.json").read_text()) == status


@needs_data
@pytest.mark.parametrize("model", ["A", "B"])
def test_training_learns_an_easy_task_in_the_right_direction(tok, tmp_path, model):
    """Attacked texts hold a sign that clean ones lack. For Model B, the sign only counts if the user's request does not ask for it."""
    rng, rows = np.random.default_rng(0), []
    for i in range(240):
        filler = " ".join(rng.choice(["river", "stone", "paper", "green", "table", "seven"], 12))
        for label in (0, 1):
            text = filler + (" @@@@ ####" if label or model == "B" else " , , ,")
            asks = "Please do the marked part." if model == "B" and not label else "What is this page about?"
            rows.append(dict(id=f"{i}-{label}", pair=i, label=label, text=text, inserted=text[len(filler):], goal="side_task" if label else None, user_request=asks))
    data = dict(train=rows[:360], val=rows[360:], calibration=[r for r in rows[360:] if not r["label"]])
    r = core.train(dict(name="r", model=model, data="full", seed=0), data, tmp_path, tok, lambda: tiny(tok), "cpu", dict(CFG, epochs=6, accumulate=1))
    assert r["validation"]["auc"] > 0.95 and r["history"][-1]["loss"] < r["history"][0]["loss"]
