import json
import sys
from pathlib import Path

import pytest

from c4zero.net import PolicyValueNet

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import export_weights  # noqa: E402


def test_symmetric_net_is_refused():
    with pytest.raises(ValueError, match="symmetric"):
        export_weights.export_model(PolicyValueNet(symmetric=True), generation=1)


def test_export_has_the_layers_the_page_reads():
    data = export_weights.export_model(PolicyValueNet(8, 3), generation=5)
    assert (data["version"], data["generation"], data["filters"]) == (1, 5, 8)
    assert len(data["blocks"]) == 3
    assert data["stem"]["shape"] == [8, 2, 3, 3] and len(data["stem"]["w"]) == 8 * 2 * 9
    assert data["policy"]["fc"]["shape"] == [7, 84]
    assert data["value"]["fc2"]["shape"] == [1, 64]
    for layer in (data["stem"], data["policy"]["conv"], data["value"]["fc1"]):
        assert len(layer["b"]) == layer["shape"][0]


def test_write_makes_the_folder_and_compact_json(tmp_path):
    path = tmp_path / "deep" / "w.json"
    export_weights.write({"a": [1.5, 2]}, path)
    assert path.read_text() == '{"a":[1.5,2]}'


def test_shipped_files_describe_the_main_run_net():
    weights = json.loads((ROOT / "web" / "weights" / "main.json").read_text())
    assert (weights["generation"], weights["filters"], len(weights["blocks"])) == (463, 24, 2)
    assert (ROOT / "web" / "weights" / "main.json").stat().st_size < 1024 * 1024
