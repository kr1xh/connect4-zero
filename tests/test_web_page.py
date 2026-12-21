"""The page's logic, run under node's own test runner: the engine the worker calls and the game session."""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed, so the browser code cannot run")


@pytest.mark.parametrize("name", ["engine", "session", "net", "worker"])
def test_node_suite_passes(name):
    done = subprocess.run([NODE, "--test", str(ROOT / "web" / "tests" / f"{name}.test.mjs")],
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-1000:]
