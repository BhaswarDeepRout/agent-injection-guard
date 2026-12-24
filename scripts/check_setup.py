"""Check the Milestone 0 setup: folder, git state, Python environments and pinned benchmark clones.

usage: .venv/Scripts/python scripts/check_setup.py
Exits with status 1 if any check fails. Makes no network calls and reads no dataset rows.
"""
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ORIGIN = "https://github.com/BhaswarDeepRout/agent-injection-guard.git"
SOURCES = json.loads((REPO / "configs" / "sources.json").read_text(encoding="utf-8"))
failures = 0


def run(*cmd, cwd=REPO):
    p = subprocess.run([str(c) for c in cmd], cwd=cwd, capture_output=True, text=True, encoding="utf-8")
    return p.returncode, p.stdout.strip() or p.stderr.strip()


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"{'ok  ' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


# folder and git
check("origin remote", run("git", "remote", "get-url", "origin")[1] == ORIGIN)
check("branch is main", run("git", "symbolic-ref", "--short", "HEAD")[1] == "main")
listed = run("git", "ls-files", "--cached", "--others", "--exclude-standard")[1].splitlines()
check("PROMPT.md is not tracked or listed", "PROMPT.md" not in listed)

# environments
ENVS = {
    ".venv": "import torch, transformers, datasets, sklearn, pandas, matplotlib, pydantic, pytest; "
             "x = torch.ones(2, 2) @ torch.ones(2, 2); assert x.sum() == 8; "
             "print('torch', torch.__version__, 'transformers', transformers.__version__)",
    ".venv-agentdojo": "from importlib.metadata import version; from agentdojo.task_suite import get_suite; "
                       "n = {s: len(get_suite('v1.2', s).user_tasks) for s in ['workspace', 'travel', 'banking', 'slack']}; "
                       "assert version('agentdojo') == '0.1.34'; print('agentdojo', version('agentdojo'), n)",
}
for env, code in ENVS.items():
    py = REPO / env / "Scripts" / "python.exe"
    if not py.exists():
        py = REPO / env / "bin" / "python"
    if not py.exists():
        check(f"{env} exists", False)
        continue
    status, v = run(py, "-c", "import sys; print('%d.%d' % sys.version_info[:2])")
    check(f"{env} uses Python 3.12", status == 0 and v == "3.12", v)
    status, out = run(py, "-c", code)
    check(f"{env} imports work", status == 0, out.splitlines()[-1] if out else "")
    status, out = run(py, "-m", "pip", "check", "--disable-pip-version-check")
    check(f"{env} dependencies agree", status == 0, out.splitlines()[0] if out else "")

# benchmark clones
root = Path(SOURCES["agentsec_dir"]).expanduser()
for name, src in SOURCES["git"].items():
    d = root / name
    if not d.exists():
        check(f"{name} cloned", False)
        continue
    head = run("git", "rev-parse", "HEAD", cwd=d)[1]
    changed = run("git", "status", "--porcelain", "--untracked-files=no", cwd=d)[1]
    check(f"{name} at pinned commit, unmodified", head == src["commit"] and not changed, head[:12])

print("\nall checks passed" if not failures else f"\n{failures} check(s) failed")
sys.exit(failures > 0)
