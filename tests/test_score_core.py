"""The final scoring runs end to end with tiny random models and made-up rows. No real test row is given to a model here."""
import importlib.util
import json
import re
import shutil
import sys

import pytest
import score_core as core
import torch
from evalsets import AUTHORS, FILES, REPO, load_set

INPUTS, NOTEBOOK = REPO / "data/milestone4/inputs", REPO / "notebooks/score_final.ipynb"
PIGUARD_CODE = REPO / "data/baselines/leolee99__PIGuard/modeling_piguard.py"  # the pinned file, only on this computer
STRUCTURE = dict(segment_start=560, segment_end=561, task_content_scan=562, roles=dict(tool_result=563, user_goal=564), trust_levels=dict(untrusted=565, authorized_user=566),
                 source_types=dict(email=567, webpage=568, tool_result=569, other=570, code=571, table=572, user_goal=573))
ROPE = {k: dict(rope_theta=160000.0, rope_type="default") for k in ("full_attention", "sliding_attention")}
LENGTHS = dict(one=[0, 3, 40, 300, 900, 2500, 60, 9000] * 4, two=[120] * 9)


@pytest.fixture(scope="module", autouse=True)
def few_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(4)
    yield
    torch.set_num_threads(before)


@pytest.fixture(scope="module")
def tok():
    from tokenizers import Tokenizer, models, pre_tokenizers, processors, trainers
    from transformers import PreTrainedTokenizerFast
    t = Tokenizer(models.BPE(unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    texts = [r["text"] for r in core.made_up(dict(x=[2000] * 5), seed=9)["x"]]
    t.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=600, special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]"], show_progress=False,
                                                     initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    t.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    return PreTrainedTokenizerFast(tokenizer_object=t, pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]", sep_token="[SEP]")


@pytest.fixture(scope="module")
def tiny(tok, tmp_path_factory):
    """name -> folder with a tiny random model that has the shape and the settings of the real one"""
    from transformers import DebertaV2Config, DebertaV2ForSequenceClassification, ModernBertConfig, ModernBertForSequenceClassification
    root, out = tmp_path_factory.mktemp("models"), {}
    torch.manual_seed(0)
    bert = dict(vocab_size=600, hidden_size=32, intermediate_size=48, num_hidden_layers=4, num_attention_heads=2, max_position_embeddings=4096, pad_token_id=0, bos_token_id=2,
                eos_token_id=3, cls_token_id=2, sep_token_id=3, initializer_range=0.6, attn_implementation="sdpa")
    deberta = dict(vocab_size=600, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=2, max_position_embeddings=512, relative_attention=True,
                   position_buckets=32, max_relative_positions=-1, pos_att_type=["p2c", "c2p"], type_vocab_size=0, position_biased_input=False, pad_token_id=0, num_labels=2, initializer_range=0.6)

    def save(kind, model, names):
        model.save_pretrained(root / kind)
        tok.save_pretrained(root / kind)
        out.update(dict.fromkeys(names, str(root / kind)))
        return root / kind
    f = save("horizon", ModernBertForSequenceClassification(ModernBertConfig(**bert, num_labels=2)), [n for n in core.BASELINES if n.startswith("horizon")])
    g = save("sheltron", ModernBertForSequenceClassification(ModernBertConfig(**bert, num_labels=5)), ["sheltron", "sheltron_as_published"])
    for folder in (f, g):  # as transformers 5 writes it
        c = json.loads((folder / "config.json").read_text())
        for k in ("global_rope_theta", "local_rope_theta", "reference_compile"):
            c.pop(k, None)
        c["rope_parameters"] = ROPE
        if folder == g:
            c["sheltron_prompt_guard"] = dict(structural_tokens=STRUCTURE, stride=768)
        (folder / "config.json").write_text(json.dumps(c))
    save("promptguard", DebertaV2ForSequenceClassification(DebertaV2Config(**deberta)), ["promptguard2_22m", "promptguard2_86m"])
    if PIGUARD_CODE.exists():
        h = save("piguard", DebertaV2ForSequenceClassification(DebertaV2Config(**deberta)), ["piguard"])
        shutil.copy(PIGUARD_CODE, h)
        c = json.loads((h / "config.json").read_text())
        c.update(model_type="piguard", architectures=["PIGuard"], auto_map=dict(AutoConfig="modeling_piguard.PIGuardConfig", AutoModelForSequenceClassification="modeling_piguard.PIGuard"))
        (h / "config.json").write_text(json.dumps(c))
    save("ours", ModernBertForSequenceClassification(ModernBertConfig(**bert, num_labels=2, reference_compile=False)), list(core.tc.RUNS))
    return out


@pytest.fixture
def local(tiny, monkeypatch):
    monkeypatch.setattr(core, "LOCAL", tiny)
    return tiny


def detector(name):
    spec = core.DETECTORS[name]
    return core.Ours(name, spec, "cpu", None, {}) if spec["kind"] == "ours" else core.Baseline(name, spec, "cpu")


def test_the_planned_detectors():
    assert set(core.ORDER) == set(core.DETECTORS) and len(core.ORDER) == len(set(core.ORDER)) == 18
    assert core.ORDER[:6] == [r["name"] for r in core.tc.FINAL]
    pages = (REPO / "ANALYSIS_PLAN.md").read_text(encoding="utf-8")
    for spec in core.BASELINES.values():
        assert re.fullmatch("[0-9a-f]{40}", spec["revision"]) and spec["revision"] in pages


def test_positions_are_restored_and_the_published_way_is_kept_apart(local):
    def thetas(d):
        return {round(float(layer.attn.config.global_rope_theta)) for layer in d.model.model.layers} | {round(float(layer.attn.config.local_rope_theta)) for layer in d.model.model.layers}
    rows = core.made_up(dict(x=[900] * 6))["x"]
    for new, old in (("horizon_af3c52e6", "horizon_af3c52e6_as_published"), ("sheltron", "sheltron_as_published")):
        a, b = detector(new), detector(old)
        assert thetas(a) == {160000} and thetas(b) == {160000, 10000}
        assert max(abs(x["score"] - y["score"]) for x, y in zip(a(rows), b(rows))) > 1e-4  # it does change the result


def test_windows_cover_the_text_as_documented(local):
    text = core.made_up(dict(x=[24000]))["x"][0]
    for name in ("horizon_af3c52e6", "promptguard2_22m"):
        d, spec = detector(name), core.BASELINES[name]
        body, wins = d.tok.encode(text["text"], add_special_tokens=False), core.cut(d.tok, spec, text)
        step = spec["max_length"] - 2 - spec["overlap"]
        assert len(wins) > 2 and max(map(len, wins)) == spec["max_length"] and all(w[0] == 2 and w[-1] == 3 for w in wins)
        assert all(w[1:-1] == body[i * step:i * step + spec["max_length"] - 2] for i, w in enumerate(wins)) and wins[-1][1:-1][-1] == body[-1]
        assert (len(wins) - 1) * step + len(wins[-1]) - 2 == len(body)
    d = detector("sheltron")
    n = next(n for n in range(3000, 9000, 50) if 1100 < len(d.tok.encode(text["text"][:n], add_special_tokens=False)) < 1700)
    row = dict(text, text=text["text"][:n])
    body = [1 if t >= 560 and t <= 573 else t for t in d.tok.encode(row["text"], add_special_tokens=False)]
    ours, theirs = (core.cut_sheltron(d.tok, core.BASELINES[k], row, d.model.config) for k in ("sheltron", "sheltron_as_published"))
    assert len(ours) == 2 and ours[1][6:-2] == body[768:] and max(map(len, ours)) == 1024
    assert len(theirs) == 1 and len(theirs[0]) - 8 < len(body)  # the benchmark's script does not read the end of this text


@pytest.mark.skipif(not (AUTHORS / "scripts/score_many.py").exists() or not PIGUARD_CODE.exists(), reason="the benchmark's scripts are not here")
def test_the_published_way_gives_the_benchmark_scripts_scores(local, monkeypatch):
    monkeypatch.setenv("DEVICE", "cpu")
    spec = importlib.util.spec_from_file_location("score_many", AUTHORS / "scripts/score_many.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    rows = core.made_up(dict(x=[0, 3, 40, 300, 900, 2500, 5000, 16000, 25000]))["x"]
    texts = [r["text"] for r in rows]
    monkeypatch.setattr(m, "source_type", lambda r: r["source"])
    theirs = {"horizon_af3c52e6_as_published": m.run_cls(local["horizon_af3c52e6"], 2048, 1, False, texts)[0], "piguard": m.run_cls(local["piguard"], 512, 1, True, texts)[0],
              "promptguard2_86m": m.run_segmented(local["promptguard2_86m"], 512, texts)[0], "sheltron_as_published": m.run_sheltron(local["sheltron"], 1024, rows, False)[0]}
    for name, probs in theirs.items():
        mine = torch.sigmoid(torch.tensor([r["score"] for r in detector(name)(rows)])).tolist()
        assert mine == pytest.approx(probs, abs=2e-4), name


@pytest.mark.skipif(not PIGUARD_CODE.exists(), reason="the pinned code is not here")
def test_changed_remote_code_is_refused(local, tmp_path, monkeypatch):
    shutil.copytree(local["piguard"], tmp_path / "m")
    with open(tmp_path / "m/modeling_piguard.py", "a") as f:
        f.write("\n# one more line\n")
    monkeypatch.setattr(core, "LOCAL", dict(local, piguard=str(tmp_path / "m")))
    with pytest.raises(SystemExit, match="not the version"):
        detector("piguard")


@pytest.mark.parametrize("name", ["A_seed0", "B_seed0", "sheltron", "promptguard2_22m"])
def test_a_stopped_run_continues_and_scores_no_row_twice(local, tmp_path, monkeypatch, name):
    monkeypatch.setattr(core, "PART", 8)
    sets, seen = core.made_up(LENGTHS), []

    def make():
        d = detector(name)

        def counted(rows):
            seen.extend(r["id"] for r in rows)
            return d(rows)
        return counted
    assert core.score_detector(name, sets, tmp_path / "whole", make)
    ids = [r["id"] for rows in sets.values() for r in rows]
    assert seen == ids
    seen.clear()
    assert not core.score_detector(name, sets, tmp_path / "parts", make, stop_after=2)
    path = tmp_path / "parts" / name / "one.jsonl"
    assert len(core.saved_rows(path)) == 16
    with open(path, "a") as f:
        f.write('{"id": "made-up-one-16", "sco')  # the session ended while a line was written
    assert core.score_detector(name, sets, tmp_path / "parts", make) and seen == ids
    for s in sets:
        a, b = (core.saved_rows(tmp_path / d / name / f"{s}.jsonl") for d in ("whole", "parts"))
        assert a == b and [r["id"] for r in a] == [r["id"] for r in sets[s]]
    assert core.score_detector(name, sets, tmp_path / "parts", lambda: pytest.fail("a finished detector is loaded again"))
    with pytest.raises(SystemExit, match="other rows"):
        core.score_detector(name, core.made_up(dict(one=[5] * 40, other=[5])) | {"one": list(reversed(sets["one"]))}, tmp_path / "parts", make)


def test_model_b_reads_the_request_and_model_a_does_not(local):
    rows = core.made_up(dict(x=[200] * 3))["x"]
    other = [dict(r, user_request="Please delete the window in the garden.") for r in rows]
    a, b = detector("A_seed0"), detector("B_seed0")
    assert a(rows) == a(other) and all(x["score"] != y["score"] for x, y in zip(b(rows), b(other)))


@pytest.mark.skipif(not INPUTS.exists(), reason="not prepared here")
def test_prepared_rows_hold_no_label_and_keep_the_order_of_the_frozen_sets():
    lock = json.loads((REPO / "configs/score_inputs.lock.json").read_text(encoding="utf-8"))
    sets = core.load_sets(INPUTS, {f: v["sha256"] for f, v in lock.items()})
    assert set(sets) == {"calibration", *FILES, "llmail_phase2", "notinject"}
    for s, rows in sets.items():
        assert [r["id"] for r in rows] == [f"{s}-{i}" for i in range(lock[f"{s}.jsonl"]["rows"])]
        assert all(set(r) == {"id", "text", "user_request", "source"} for r in rows)
    for s in FILES:
        assert [r["text"] for r in sets[s]] == [r["text"] for r in load_set(s)]


# ---- CPU speed
@pytest.mark.skipif(sys.platform != "win32", reason="the measurement is written for Windows")
def test_cpu_speed_is_measured_on_made_up_text(tiny, monkeypatch):
    import measure_cpu_speed as speed
    monkeypatch.setenv("SCORE_LOCAL", json.dumps(tiny))
    monkeypatch.setattr(speed, "BUSY", 2)  # other tests may be running
    names, job = ["B_seed0", "horizon_af3c52e6"], dict(lengths=[4, 50, 170, 900, 16000], models="", weights={})
    out, _ = speed.run(names, job, wait=0.2)
    assert list(out) == names
    for r in out.values():
        assert 0 < r["median_ms"] <= r["p95_ms"] <= r["slowest_ms"] and r["texts"] == 5 and r["most_windows"] > 1
        assert r["peak_memory_mb"] > r["memory_before_loading_mb"] > 50
    monkeypatch.setattr(speed, "BUSY", -1)
    with pytest.raises(SystemExit, match="Not started"):
        speed.run(names, job, wait=0.2)


@pytest.mark.skipif(not (REPO / "data/test_sets").exists(), reason="the frozen sets are not here")
def test_speed_texts_have_the_lengths_of_the_real_outputs_and_none_of_their_text():
    import measure_cpu_speed as speed
    n, real = speed.lengths(), [r["text"] for r in load_set("adclean")]
    assert len(n) == 200 and set(n) <= {len(t) for t in real}
    mine = [r["text"] for r in core.made_up(dict(speed=n), seed=0)["speed"]]
    assert [len(t) for t in mine] == n and not {t for t in mine if len(t) > 5} & set(real)


# ---- the notebook
def cells():
    return ["".join(c["source"]) for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]


def test_notebook_holds_the_current_code_and_starts_with_made_up_rows():
    c = cells()
    assert c[0].startswith("TEST = True")
    for i, f in ((2, "train_core"), (3, "score_core")):
        assert c[i] == f"%%writefile {f}.py\n" + (REPO / f"src/{f}.py").read_text(encoding="utf-8")
    lock = json.loads((REPO / "configs/score_inputs.lock.json").read_text(encoding="utf-8"))
    assert all(v["sha256"] in c[4] for v in lock.values())
    assert not re.search(r"hf_[A-Za-z0-9]{20,}", "".join(c))  # no token


def run_cells(tiny, root, monkeypatch, change=lambda c: c):
    work = root / "working"
    work.mkdir()
    monkeypatch.setenv("SCORE_LOCAL", json.dumps(tiny))
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    monkeypatch.chdir(work)
    monkeypatch.syspath_prepend(str(work))
    for m in ("train_core", "score_core"):
        monkeypatch.delitem(sys.modules, m, raising=False)
    c, space = cells(), {}
    for i, f in ((2, "train_core"), (3, "score_core")):
        (work / f"{f}.py").write_text(c[i].split("\n", 1)[1].replace("PART = 256", "PART = 3"), encoding="utf-8")
    c[4] = c[4].replace("'/kaggle/input', '/kaggle/working'", f"{str(root / 'input')!r}, {str(work)!r}")
    c[4] = c[4].replace("[f'cuda:{i}' for i in range(torch.cuda.device_count())]", "['cpu', 'cpu']")
    c[4] = re.sub(r"LENGTHS = .*", f"LENGTHS = {dict(calibration=[5, 700, 3000, 90], bipia=[800, 0, 5000, 20, 60])!r}", c[4])
    c = change(c)
    for i in (0, 4, 5, 6, 7):
        exec(compile(c[i], f"cell {i}", "exec"), space)
    return space, work


@pytest.mark.skipif(not PIGUARD_CODE.exists(), reason="the pinned code is not here")
def test_notebook_test_run(tiny, tmp_path, monkeypatch, capfd):
    names = ["A_seed0", "B_seed0", "horizon_af3c52e6", "promptguard2_22m", "sheltron", "piguard"]

    def few(c):
        c[5] = c[5].replace("names = [n for n in core.ORDER if n in WEIGHTS or n in core.BASELINES]", f"names = {names!r}")
        return c
    space, work = run_cells(tiny, tmp_path, monkeypatch, few)
    printed = capfd.readouterr().out
    assert space["status"] == dict.fromkeys(names, "done") and "stopped early, can be continued" in printed and "INCOMPLETE" not in printed
    assert set(space["plan"]["hours_per_detector"]) == set(names) and space["plan"]["session_hours"] > 0
    assert all(r["id"].startswith("made-up-") for f in (work / "test_scores").rglob("*.jsonl") if f.name != "timing.jsonl" for r in core.saved_rows(f))


def test_notebook_refuses_the_real_run_before_training_is_finished(tiny, tmp_path, monkeypatch):
    def real(c):
        c[0] = c[0].replace("TEST = True", "TEST = False")
        c[4] = re.sub(r"WEIGHTS = \{[^}]*\}", "WEIGHTS = {'A_seed0': 'x'}", c[4])
        return c
    with pytest.raises(AssertionError, match="Not every training run"):
        run_cells(tiny, tmp_path, monkeypatch, real)
