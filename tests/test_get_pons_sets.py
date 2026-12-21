import hashlib
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("get_pons_sets", ROOT / "scripts" / "get_pons_sets.py")
get_pons_sets = importlib.util.module_from_spec(spec)
spec.loader.exec_module(get_pons_sets)


def test_every_set_has_a_pinned_checksum():
    assert set(get_pons_sets.SHA256) == set(get_pons_sets.SETS)
    assert all(len(h) == 64 for h in get_pons_sets.SHA256.values())


def test_a_changed_set_is_refused():
    changed = "4453 1\n"
    assert hashlib.sha256(changed.encode()).hexdigest() != get_pons_sets.SHA256["L3_R1"]
    with pytest.raises(SystemExit, match="L3_R1"):
        get_pons_sets.check("L3_R1", changed)


def test_the_sets_on_disk_pass_the_check():
    found = [n for n in get_pons_sets.SETS if (get_pons_sets.OUT / f"Test_{n}").exists()]
    if not found:
        pytest.skip("no Pons sets downloaded")
    for name in found:
        get_pons_sets.check(name, (get_pons_sets.OUT / f"Test_{name}").read_text())
