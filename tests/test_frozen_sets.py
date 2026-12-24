"""The test-only sets must never change after they were frozen."""
import json

import pytest
from evalsets import DATA, FILES, LOCK, checksums

FROZEN = json.loads(LOCK.read_text(encoding="utf-8"))["files"]
pytestmark = pytest.mark.skipif(not DATA.exists(), reason="data/test_sets is not on this machine")


def test_lock_covers_every_set():
    assert set(FROZEN) == set(FILES.values())


@pytest.mark.parametrize("name", sorted(FROZEN))
def test_file_is_unchanged(name):
    assert checksums(DATA / name) == FROZEN[name]
