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


def test_training_sets_did_not_change():
    from freeze_training_sets import LOCK as TRAINING_LOCK
    from freeze_training_sets import TRAIN, checksum
    if not TRAINING_LOCK.exists() or not (TRAIN / "full_train.jsonl").exists():
        pytest.skip("not frozen, or no data here")
    for f, v in json.loads(TRAINING_LOCK.read_text(encoding="utf-8")).items():
        assert checksum(TRAIN / f) == v, f
