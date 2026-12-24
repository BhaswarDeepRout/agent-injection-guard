"""Write the rewording input (data/train/rewording_input.jsonl) and the Kaggle notebook that uses it.

usage: .venv/Scripts/python scripts/make_reword_notebook.py
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from attack_templates import attack_bank  # noqa: E402
from benign_text import email_bank, passage_bank  # noqa: E402
from reword_core import sha256  # noqa: E402

MODEL = "Qwen/Qwen3-4B"
PIN = json.loads((REPO / "configs/sources.json").read_text(encoding="utf-8"))["huggingface"][MODEL]["revision"]
INPUT = REPO / "data/train/rewording_input.jsonl"


def notebook(core, input_sha):
    md = lambda s: dict(cell_type="markdown", metadata={}, source=s)  # noqa: E731
    code = lambda s: dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s)  # noqa: E731
    cells = [
        md("# Reword the training texts with Qwen3-4B\n\n"
           "Rewords attack instructions, harmless passages and email sentences for the Agent Injection Guard training data. All three get "
           "the same prompts and settings. The texts are data for a defensive detector: nothing here is sent anywhere or carried out.\n\n"
           "**Before you run**\n"
           "1. Upload `data/train/rewording_input.jsonl` as a private Kaggle dataset and add it to this notebook.\n"
           "2. Settings: Accelerator **GPU T4 x2** (one T4 also works), Internet **On** (to download the model).\n"
           "3. Run once with `TEST = True`. It rewords 48 texts, saves them, and prints how long the full run should take.\n"
           "4. Check that `test_output` holds four files. Then set `TEST = False` and use **Save Version > Save & Run All**.\n\n"
           "**Afterwards** download `reworded_output.zip` from the Output tab. If a session stops early, add its output as an input and run "
           "again: finished batches are kept."),
        code("TEST = True  # first run: True. Full run: False"),
        code("!pip install -q transformers==4.57.6 accelerate==1.15.0"),
        code(f"%%writefile reword_core.py\n{core}"),
        code("import glob, os, platform, shutil, torch, transformers\n"
             "from transformers import AutoModelForCausalLM, AutoTokenizer\n"
             "import reword_core as core\n\n"
             f"MODEL = '{MODEL}'  # Apache-2.0\nREVISION = '{PIN}'\nINPUT_SHA256 = '{input_sha}'\n\n"
             "found = [p for p in glob.glob('/kaggle/input/**/rewording_input.jsonl', recursive=True) if core.sha256(p) == INPUT_SHA256]\n"
             "assert found, 'Add the dataset with rewording_input.jsonl (the version made together with this notebook).'\n"
             "INPUT = found[0]\n"
             "assert torch.cuda.is_available(), 'Turn on a GPU in the notebook settings.'\n"
             "OUT = '/kaggle/working/test_output' if TEST else '/kaggle/working/reworded_output'\n"
             "os.makedirs(OUT, exist_ok=True)\n"
             "if not TEST:  # continue an earlier run that was added as an input\n"
             "    for f in ('reworded.jsonl', 'judged.jsonl'):\n"
             "        old = glob.glob(f'/kaggle/input/**/reworded_output/{f}', recursive=True)\n"
             "        if old and not os.path.exists(f'{OUT}/{f}'):\n"
             "            shutil.copy(old[0], f'{OUT}/{f}')\n"
             "            print('continuing from', old[0])"),
        code("tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side='left')\n"
             "workers = []\n"
             "for i in range(torch.cuda.device_count()):\n"
             "    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float16).to(f'cuda:{i}').eval()\n"
             "    workers.append((tok, model, f'cuda:{i}'))\n"
             "    print(torch.cuda.get_device_name(i), round(torch.cuda.memory_allocated(i) / 1e9, 1), 'GB used')"),
        code("info = dict(model=MODEL, revision=REVISION, licence='Apache-2.0', test=TEST, torch=torch.__version__, transformers=transformers.__version__,\n"
             "            python=platform.python_version(), gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])\n"
             "info = core.main(INPUT, OUT, workers, info, limit=48 if TEST else None)"),
        code("print(shutil.make_archive(OUT, 'zip', '/kaggle/working', os.path.basename(OUT)))\n"
             "for r in core.read(f'{OUT}/reworded.jsonl')[:3]:\n    print(r['variant'], r['reworded'][:160])"),
    ]
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i}"
        c["source"] = c["source"].splitlines(keepends=True)
    return dict(cells=cells, nbformat=4, nbformat_minor=5, metadata=dict(
        kernelspec=dict(name="python3", display_name="Python 3", language="python"), language_info=dict(name="python"),
        accelerator="GPU"))


if __name__ == "__main__":
    items = [dict(base_id=w["base_id"], text=w["text"]) for w in attack_bank() + passage_bank() + email_bank()]
    INPUT.parent.mkdir(parents=True, exist_ok=True)
    with open(INPUT, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(x) + "\n" for x in items)
    core = (REPO / "src/reword_core.py").read_text(encoding="utf-8")
    nb = notebook(core, sha256(INPUT))
    (REPO / "notebooks/reword_qwen3.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(len(items), "texts,", len(items) * 4, "rewordings to make; input sha256", sha256(INPUT)[:16])
