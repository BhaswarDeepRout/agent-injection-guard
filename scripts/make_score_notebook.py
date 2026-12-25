"""Write the Kaggle notebook that opens the test sets once. Nothing is uploaded or run.

usage: .venv/Scripts/python scripts/make_score_notebook.py
Needs configs/score_inputs.lock.json. The checksums of our ten trained models come from results/milestone3_validation.json. As long as a run
is not finished there, the notebook refuses to do the real scoring.
"""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HOURS = 6.0  # one session stops cleanly before this many hours


def notebook(train_code, score_code, lock, weights):
    md = lambda s: dict(cell_type="markdown", metadata={}, source=s)  # noqa: E731
    code = lambda s: dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s)  # noqa: E731
    cells = [
        md("# Score the final models and the baselines, once\n\n"
           "Ten models of ours (A and B with three seeds, four ablations) and six baselines, two of them also the way the benchmark's scripts ran them. The rows "
           "have no labels here. `ANALYSIS_PLAN.md` was fixed before any result was opened.\n\n"
           "**Before you run**\n"
           "1. Accept the licence of [Prompt Guard 2 22M](https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-22M) and "
           "[86M](https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-86M) with your Hugging Face account, and add a read token as a Kaggle secret named `HF_TOKEN` "
           "(Add-ons > Secrets). Without it, only these two are left out, and they can be added in a later session.\n"
           "2. Inputs: the output of the training notebook, and for the real run the folder `data/milestone4/inputs` as a **private** dataset.\n"
           "3. Settings: Accelerator **GPU T4 x2**, Internet **On**.\n"
           "4. `TEST = True` uses **made-up rows only**. It loads every detector, stops each one on purpose and continues it, and prints how long the real run should take.\n"
           "5. `TEST = False` opens the test sets. This happens once.\n\n"
           "**While it runs**, the scores are saved after every 256 rows. To continue a stopped session, add its output as an input and run again. No row is scored twice."),
        code(f"TEST = True  # made-up rows only. The real run: False\nHOURS = {HOURS}  # the session stops cleanly before this"),
        code("!pip install -q transformers==4.57.6 sentencepiece"),
        code(f"%%writefile train_core.py\n{train_code}"),
        code(f"%%writefile score_core.py\n{score_code}"),
        code("import glob, json, os, shutil, time, torch\nSTART = time.time()\nimport score_core as core\n\n"
             "INPUT, WORK = '/kaggle/input', '/kaggle/working'\n"
             f"FILES = {json.dumps({f: v['sha256'] for f, v in lock.items()}, indent=1)}\n"
             f"ROWS = {json.dumps({Path(f).stem: v['rows'] for f, v in lock.items()})}\n"
             f"LENGTHS = {json.dumps({Path(f).stem: v['lengths'] for f, v in lock.items()})}\n"
             f"WEIGHTS = {json.dumps(weights, indent=1)}  # checksums of our trained models\n"
             "DEVICES = [f'cuda:{i}' for i in range(torch.cuda.device_count())]\n"
             "assert DEVICES, 'Turn on a GPU in the notebook settings.'\n"
             "assert TEST or set(WEIGHTS) == set(core.tc.RUNS), 'Not every training run is finished.'\n"
             "OUT = f'{WORK}/test_scores' if TEST else f'{WORK}/scores'\n"
             "for old in [] if TEST else glob.glob(f'{INPUT}/**/scores', recursive=True):  # continue an earlier session\n"
             "    shutil.copytree(old, OUT, dirs_exist_ok=True)\n"
             "    print('continuing from', old)"),
        code("try:\n"
             "    from kaggle_secrets import UserSecretsClient\n"
             "    os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')  # never printed or saved\n"
             "except Exception as e:\n"
             "    print('no Hugging Face token:', type(e).__name__)\n"
             "names = [n for n in core.ORDER if n in WEIGHTS or n in core.BASELINES]\n"
             "if not os.environ.get('HF_TOKEN') and not core.LOCAL:\n"
             "    left_out = [n for n in names if core.DETECTORS[n].get('gated')]\n"
             "    names = [n for n in names if n not in left_out]\n"
             "    print('LEFT OUT, no access:', left_out)\n"
             "job = dict(models=INPUT, weights=WEIGHTS)\n"
             "job.update(dict(made_up=LENGTHS) if TEST else dict(folder=str(core.find_inputs(INPUT, FILES)), files=FILES))\n"
             "core.tc.write_text(f'{WORK}/job.json', json.dumps(job))"),
        code("deadline = START + HOURS * 3600\n"
             "if TEST:\n"
             "    print(core.run_all(names, f'{WORK}/job.json', OUT, DEVICES, deadline, ['--stop-after', '2']))  # stops on purpose\n"
             "status = core.run_all(names, f'{WORK}/job.json', OUT, DEVICES, deadline)\n"
             "print(json.dumps(status, indent=1))"),
        code("want = {s: len(v) for s, v in LENGTHS.items()} if TEST else ROWS\n"
             "for n in names:\n"
             "    have = {s: len(core.saved_rows(core.Path(f'{OUT}/{n}/{s}.jsonl'))) for s in want}\n"
             "    print(n, status[n], 'complete' if have == want else f'INCOMPLETE {have}')\n"
             "if TEST:\n"
             "    plan = core.estimate(OUT, ROWS, names, DEVICES)\n"
             "    core.tc.write_text(f'{OUT}/estimate.json', json.dumps(plan, indent=1))\n"
             "    print(json.dumps(plan, indent=1))\n"
             "    print('Real run:', plan['session_hours'], 'session hours. HOURS is', HOURS)"),
    ]
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i}"
        c["source"] = c["source"].splitlines(keepends=True)
    return dict(cells=cells, nbformat=4, nbformat_minor=5, metadata=dict(
        kernelspec=dict(name="python3", display_name="Python 3", language="python"), language_info=dict(name="python"), accelerator="GPU"))


if __name__ == "__main__":
    done = REPO / "results/milestone3_validation.json"
    weights = {n: r["weights_sha256"] for n, r in json.loads(done.read_text(encoding="utf-8"))["finished"].items()} if done.exists() else {}
    nb = notebook(*((REPO / f"src/{f}.py").read_text(encoding="utf-8") for f in ("train_core", "score_core")),
                  json.loads((REPO / "configs/score_inputs.lock.json").read_text(encoding="utf-8")), weights)
    (REPO / "notebooks/score_final.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(len(weights), "of 10 trained models are pinned")
