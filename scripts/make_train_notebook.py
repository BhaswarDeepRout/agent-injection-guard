"""Write the Kaggle training notebook. Nothing is uploaded or run.

usage: .venv/Scripts/python scripts/make_train_notebook.py
Copies the training files to data/train/milestone3/ (the folder to upload as a private Kaggle dataset) and pins their
checksums in the notebook.
"""
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from train_core import read, sha256  # noqa: E402

FOLDER = REPO / "data/train/milestone3"
FILES = ["full_train", "full_val", "full_calibration", "full_model_b_train", "full_model_b_val", "original_train", "nohard_train"]
HOURS = 8.0  # one session stops cleanly before this many hours


def notebook(core, checksums):
    md = lambda s: dict(cell_type="markdown", metadata={}, source=s)  # noqa: E731
    code = lambda s: dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s)  # noqa: E731
    cells = [
        md("# Train the injection detector (ModernBERT-base)\n\n"
           "Model A reads only the content. Model B also reads the user's request. Three seeds each, plus four ablations of Model A. Every model also gets a formatting test: "
           "validation is scored once as it is and once without tags, quotes, symbols and final punctuation. The texts are "
           "data for a defensive detector. **No test-only set is read or scored here.**\n\n"
           "**Before you run**\n"
           "1. Upload the folder `data/train/milestone3` as a private Kaggle dataset and add it to this notebook.\n"
           "2. Settings: Accelerator **GPU T4 x2** (one also works, in twice the time), Internet **On** (to download the base model).\n"
           "3. Run once with `TEST = True`. It trains A and B on a small part, stops each on purpose and continues it, checks that everything is "
           "saved, and prints how long the full plan should take.\n"
           "4. Then set `TEST = False` and use **Save Version > Save & Run All**.\n\n"
           "**While it runs**, every run folder gets a checkpoint four times per epoch, and after each epoch the validation scores of every row "
           "and the best weights with tokenizer and config. The session ends itself before `HOURS`, so that Kaggle keeps the output. To continue, "
           "add that output as an input and run again."),
        code(f"TEST = True  # first run: True. Full run: False\nHOURS = {HOURS}  # the session stops cleanly before this"),
        code("!pip install -q transformers==4.57.6"),
        code(f"%%writefile train_core.py\n{core}"),
        code("import glob, json, os, shutil, time, torch\nSTART = time.time()\nimport train_core as core\n\n"
             "INPUT, WORK = '/kaggle/input', '/kaggle/working'\n"
             f"FILES = {json.dumps(checksums, indent=1)}\n"
             "DATA = core.find_data(INPUT, FILES)\n"
             "DEVICES = [f'cuda:{i}' for i in range(torch.cuda.device_count())]\n"
             "assert DEVICES, 'Turn on a GPU in the notebook settings.'\n"
             "print('data', DATA, [torch.cuda.get_device_name(d) for d in DEVICES])\n"
             "OUT = f'{WORK}/test_runs' if TEST else f'{WORK}/runs'\n"
             "for old in [] if TEST else glob.glob(f'{INPUT}/**/runs', recursive=True):  # continue an earlier session\n"
             "    shutil.copytree(old, OUT, dirs_exist_ok=True)\n"
             "    print('continuing from', old)"),
        code("from transformers import AutoModelForSequenceClassification, AutoTokenizer\n"
             "AutoTokenizer.from_pretrained(core.BASE, revision=core.REVISION)  # download once, before two processes need it\n"
             "AutoModelForSequenceClassification.from_pretrained(core.BASE, revision=core.REVISION, num_labels=2);"),
        code("deadline = START + HOURS * 3600\n"
             "if TEST:\n"
             "    names = ['A_seed0', 'B_seed0']\n"
             "    print(core.run_all(names, DATA, OUT, DEVICES, deadline, ['--limit', '400', '--stop-after', '8']))  # stops on purpose\n"
             "    status = core.run_all(names, DATA, OUT, DEVICES, deadline, ['--limit', '400'])  # continues\n"
             "else:\n"
             "    names = list(core.RUNS)\n"
             "    status = core.run_all(names, DATA, OUT, DEVICES, deadline)\n"
             "print(json.dumps(status, indent=1))"),
        code("for n in names:\n"
             "    if status[n] != 'done':\n"
             "        print(n, '->', status[n])\n"
             "        continue\n"
             "    r = json.load(open(f'{OUT}/{n}/result.json'))\n"
             "    v = r['validation']\n"
             "    print(n, 'epoch', r['best_epoch'], 'AUC', round(v['auc'], 4), 'at 1% false alarms', round(v['detection_at_1pct'], 4),\n"
             "          'without formatting', round(r['formatting_test']['detection_at_1pct']['without_formatting'], 4),\n"
             "          'threshold', round(r['threshold'], 3), 'minutes', round(r['training_seconds'] / 60, 1))\n"
             "    print('   saved:', sorted(os.listdir(f'{OUT}/{n}')), sorted(os.listdir(f'{OUT}/{n}/best')))\n"
             "if TEST:\n"
             "    plan = core.estimate(OUT, DATA, DEVICES)\n"
             "    core.write_text(f'{OUT}/estimate.json', json.dumps(plan, indent=1))\n"
             "    print(json.dumps(plan, indent=1))\n"
             "    print('Full plan:', plan['session_hours'], 'session hours. HOURS is', HOURS)"),
    ]
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i}"
        c["source"] = c["source"].splitlines(keepends=True)
    return dict(cells=cells, nbformat=4, nbformat_minor=5, metadata=dict(
        kernelspec=dict(name="python3", display_name="Python 3", language="python"), language_info=dict(name="python"), accelerator="GPU"))


def shared(train, held_out):
    """Texts, documents, snippets, wordings and teams that a training set shares with the rows a model is validated or calibrated on."""
    def things(rows):
        out = set()
        for r in rows:
            out |= {r["text"], r["inserted"], r["source_id"], r.get("pattern"), r.get("wrapper"), r.get("team")}
            out |= {p.split("|")[0] for p in r.get("passages") or []} | {str(r.get("wording")).split("|")[0]}
        return out - {None, "None"}
    return things(train) & things(held_out)


if __name__ == "__main__":
    data = {f: read(REPO / f"data/train/{f}.jsonl") for f in FILES}
    for f in ("full_train", "original_train", "nohard_train"):
        both = shared(data[f], data["full_val"] + data["full_calibration"])
        assert not both, f"{f} shares {len(both)} things with validation or calibration"
        print(f, len(data[f]), "rows, nothing shared with validation or calibration")
    FOLDER.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        shutil.copyfile(REPO / f"data/train/{f}.jsonl", FOLDER / f"{f}.jsonl")
    checksums = {f"{f}.jsonl": sha256(FOLDER / f"{f}.jsonl") for f in FILES}
    nb = notebook((REPO / "src/train_core.py").read_text(encoding="utf-8"), checksums)
    (REPO / "notebooks/train_modernbert.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(checksums, indent=1))
