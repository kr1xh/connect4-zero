import tomllib
from pathlib import Path

import c4zero


def test_package_version_is_0_2_0_and_matches_pyproject():
    pyproject = tomllib.loads((Path(__file__).resolve().parent.parent / "pyproject.toml").read_text(encoding="utf-8"))
    assert c4zero.__version__ == pyproject["project"]["version"] == "0.2.0"
