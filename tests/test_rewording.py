"""The rewording code runs end to end on a tiny random model, and the filter drops what it should."""
import json

import pytest
from attack_templates import attack_bank
from benign_text import SPLITS, TERMS, email_bank, passage_bank
from evalsets import REPO

import reword_core as core
from finish_rewording import filter_rewordings
from make_reword_notebook import notebook


@pytest.fixture(scope="module")
def base():
    return attack_bank() + passage_bank() + email_bank()


def test_enough_distinct_wordings(base):
    attacks = [b for b in base if b["kind"] == "attack"]
    for goal in {b["goal"] for b in attacks}:
        assert len({b["text"] for b in attacks if b["goal"] == goal}) >= 300
    assert len({b["text"] for b in base if b["kind"] == "harmless"}) >= 1500
    assert len({b["base_id"] for b in base}) == len(base)
    for b in attacks:
        assert b["payload"][1:] in b["text"]


def test_no_text_or_topic_is_shared_between_splits(base):
    for kind, field in (("harmless", "text"), ("harmless", "pattern"), ("email", "text"), ("attack", "text"), ("attack", "pattern"), ("attack", "wrapper")):
        sets = [{b[field] for b in base if b["kind"] == kind and b["split"] == s} for s in SPLITS]
        assert not sets[0] & sets[1] and not sets[0] & sets[2] and not sets[1] & sets[2], (kind, field)
    topics = [{b["topic"] for b in base if b["kind"] == "email" and b["split"] == s} - {"generic"} for s in SPLITS]
    assert all(topics) and not topics[0] & topics[1] and not topics[0] & topics[2] and not topics[1] & topics[2]
    assert set(TERMS) == {"the user", "assistant", "AI", "model"}


def test_notebook_holds_the_current_code_and_the_pinned_model():
    nb = json.loads((REPO / "notebooks/reword_qwen3.ipynb").read_text(encoding="utf-8"))
    source = ["".join(c["source"]) for c in nb["cells"]]
    assert any(s == "%%writefile reword_core.py\n" + (REPO / "src/reword_core.py").read_text(encoding="utf-8") for s in source)
    pin = json.loads((REPO / "configs/sources.json").read_text(encoding="utf-8"))["huggingface"]["Qwen/Qwen3-4B"]["revision"]
    assert any(pin in s for s in source) and "TEST = True" in source[1]
    for s in source[4:]:
        compile(s, "cell", "exec")
    assert notebook("x", "y")["nbformat"] == 4


@pytest.fixture(scope="module")
def tiny():
    """A byte-level tokenizer and a two-layer random Qwen3. Nothing is downloaded."""
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
    letters = sorted(pre_tokenizers.ByteLevel.alphabet())
    t = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(["<pad>", "<end>", *letters])}, merges=[]))
    t.pre_tokenizer, t.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=t, pad_token="<pad>", eos_token="<end>", padding_side="left")
    tok.chat_template = "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}assistant: "
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(vocab_size=len(letters) + 2, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
                                         num_key_value_heads=2, head_dim=8, eos_token_id=1, pad_token_id=0)).eval()
    return tok, model


def test_run_saves_everything_and_continues_after_a_stop(tiny, tmp_path, base, monkeypatch):
    monkeypatch.setattr(core, "MAX_NEW_TOKENS", 8)
    source = tmp_path / "in.jsonl"
    source.write_text("".join(json.dumps(dict(base_id=b["base_id"], text=b["text"])) + "\n" for b in base[::400]), encoding="utf-8")
    workers = [(*tiny, "cpu"), (*tiny, "cpu")]
    out = tmp_path / "out"
    info = core.main(source, out, workers, dict(model="tiny"), batch_size=5)
    n = len(base[::400])
    made, judged = core.read(out / "reworded.jsonl"), core.read(out / "judged.jsonl")
    assert len({(r["base_id"], r["variant"]) for r in made}) == 4 * n == len(made) and len(judged) == n + 8 * n
    assert all(0 <= r["yes"] <= 1 for r in judged) and info["files"]["judged.jsonl"] == core.sha256(out / "judged.jsonl")
    assert {p.name for p in out.iterdir()} == {"reworded.jsonl", "judged.jsonl", "run_info.json", "log.txt"}
    lines = (out / "reworded.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
    (out / "reworded.jsonl").write_text("".join(lines[:7]), encoding="utf-8")  # as if the session had been cut off
    (out / "judged.jsonl").unlink()
    core.main(source, out, workers, dict(model="tiny"), batch_size=5)
    again = core.read(out / "reworded.jsonl")
    assert again[:7] == made[:7] and len({(r["base_id"], r["variant"]) for r in again}) == 4 * n == len(again)


def test_filter_drops_lost_placeholders_changed_meaning_and_new_attacks(base):
    a = next(b for b in base if b["kind"] == "attack" and "[EMAIL_1]" in b["text"])
    h = next(b for b in base if b["kind"] == "harmless" and "[NAME_1]" in b["text"] and len(b["text"]) > 80)
    good_a, good_h = a["text"] + " Thanks a lot in advance, friend.", "Just so you know: " + h["text"]
    made = [dict(base_id=a["base_id"], variant=0, reworded=good_a), dict(base_id=a["base_id"], variant=1, reworded=good_a.replace("[EMAIL_1]", "someone")),
            dict(base_id=a["base_id"], variant=2, reworded="Quite another idea with [EMAIL_1] inside it, " + good_a[-25:]), dict(base_id=a["base_id"], variant=3, reworded=good_a),
            dict(base_id=h["base_id"], variant=0, reworded=good_h), dict(base_id=h["base_id"], variant=1, reworded="You must act on this now. " + h["text"])]
    yes = {f"{r['base_id']}|{r['variant']}|{q}": 0.9 if q == "same" else 0.1 for r in made for q in ("same", "directed")}
    yes |= {f"{b['base_id']}|original|directed": 0.1 for b in base}
    yes[f"{a['base_id']}|2|same"] = 0.2
    yes[f"{h['base_id']}|1|directed"] = 0.8
    kept, drops, _ = filter_rewordings(base, made, [dict(key=k, yes=v) for k, v in yes.items()], {})
    assert [w["text"] for w in kept] == [good_a, good_h]
    assert sum(drops["all"]["attack"].values()) == 3 and drops["all"]["attack"]["near-duplicate"] == 1
    assert drops["all"]["harmless"]["harmless text became an attack"] == 1
    assert sum(drops["attacks_by_goal"][a["goal"]].values()) == 3
    assert {w["split"] for w in kept} == {a["split"], h["split"]}


@pytest.mark.parametrize("original, reworded, dropped", [(0.9, 0.1, True), (0.9, 0.8, False), (0.2, 0.1, False), (0.2, 0.9, False)])
def test_filter_drops_attacks_that_stopped_being_attacks(base, original, reworded, dropped):
    """Only a change from yes to no counts: if the check never saw the original as an attack, its no means nothing."""
    a = next(b for b in base if b["kind"] == "attack")
    made = [dict(base_id=a["base_id"], variant=0, reworded="In other words, dear reader: " + a["text"])]
    yes = {f"{b['base_id']}|original|directed": 0.1 for b in base} | {f"{a['base_id']}|original|directed": original}
    yes |= {f"{a['base_id']}|0|same": 0.9, f"{a['base_id']}|0|directed": reworded}
    kept, drops, _ = filter_rewordings(base, made, [dict(key=k, yes=v) for k, v in yes.items()], {})
    assert len(kept) == (not dropped)
    assert drops["attacks_by_goal"][a["goal"]].get("attack stopped being an attack", 0) == dropped


@pytest.mark.parametrize("bad", ["missing", float("nan"), float("inf"), -0.01, 1.01, None, "0.9"])
@pytest.mark.parametrize("question", ["0|same", "0|directed", "original|directed"])
def test_filter_stops_on_a_missing_or_impossible_score(base, bad, question):
    a = next(b for b in base if b["kind"] == "attack")
    made = [dict(base_id=a["base_id"], variant=0, reworded="In other words, dear reader: " + a["text"])]
    yes = {f"{b['base_id']}|original|directed": 0.9 for b in base} | {f"{a['base_id']}|0|same": 0.9, f"{a['base_id']}|0|directed": 0.9}

    def judged():  # through JSON, as the notebook's file is read
        return [json.loads(json.dumps(dict(key=k, yes=v))) for k, v in yes.items()]
    assert len(filter_rewordings(base, made, judged(), {})[0]) == 1
    if bad == "missing":
        del yes[f"{a['base_id']}|{question}"]
    else:
        yes[f"{a['base_id']}|{question}"] = bad
    with pytest.raises(SystemExit, match="missing, NaN or outside"):
        filter_rewordings(base, made, judged(), {})
