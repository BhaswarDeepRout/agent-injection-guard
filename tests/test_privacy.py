"""Nothing personal from the training data may end up in the repo."""
import subprocess

from count_personal_details import real_addresses
from evalsets import REPO

KNOWN = {"me@home.org"}  # invented, used in tests/test_training_data.py


def repo_files():
    """Every file that is in the repo or would be added to it by `git add`."""
    out = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=REPO, capture_output=True, check=True).stdout
    return [REPO / f for f in out.decode("utf-8").split("\0") if f and (REPO / f).is_file()]


def test_no_email_addresses_in_the_repo():
    files = repo_files()
    assert len(files) > 50
    # only the file and the number are shown, never the address itself
    found = {str(f.relative_to(REPO)): n for f in files if (n := len(set(real_addresses(f.read_text(encoding="utf-8", errors="replace"))) - KNOWN))}
    assert not found, f"files with unknown addresses: {found}"


def test_data_and_plan_are_never_in_the_repo():
    names = [f.relative_to(REPO).as_posix() for f in repo_files()]
    assert not [n for n in names if n.startswith(("data/", "drafts/")) or n == "PROMPT.md" or n.endswith((".jsonl", ".parquet", ".safetensors", ".pt", ".bin", ".zip", "kaggle.json"))]


def test_the_address_finder_works():
    at = "@"
    assert real_addresses(f"Mail a.b{at}mail.site.org or x{at}firm.example, not {at}pytest.fixture") == [f"a.b{at}mail.site.org"]
