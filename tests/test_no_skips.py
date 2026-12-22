import os
import subprocess
import sys
from pathlib import Path

CONFTEST = Path(__file__).resolve().parent / "conftest.py"


def pytest_in(folder: Path, **env) -> subprocess.CompletedProcess:
    shell_env = {k: v for k, v in os.environ.items() if k != "C4_NO_SKIPS"}
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=folder,
                          env={**shell_env, **env}, capture_output=True, text=True, timeout=120)


def make_folder(tmp_path: Path, reason: str, module_level: bool = False) -> Path:
    (tmp_path / "conftest.py").write_text(CONFTEST.read_text(encoding="utf-8"), encoding="utf-8")
    skip = f"pytest.skip({reason!r}, allow_module_level=True)" if module_level else f"def test_a():\n    pytest.skip({reason!r})"
    (tmp_path / "test_skips.py").write_text(f"import pytest\n\n{skip}\n\n\ndef test_b():\n    pass\n", encoding="utf-8")
    return tmp_path


def test_a_skip_is_only_a_skip_on_a_machine_that_does_not_ask_for_every_check(tmp_path):
    result = pytest_in(make_folder(tmp_path, "node is not installed"))
    assert result.returncode == 0 and "1 skipped" in result.stdout


def test_a_skip_fails_the_run_where_every_check_is_required(tmp_path):
    result = pytest_in(make_folder(tmp_path, "node is not installed"), C4_NO_SKIPS="1")
    assert result.returncode == 1 and "skipped where every check is required" in result.stdout


def test_the_browser_tests_may_skip_in_the_job_that_has_no_browser(tmp_path):
    result = pytest_in(make_folder(tmp_path, "playwright is not installed"), C4_NO_SKIPS="1")
    assert result.returncode == 0 and "1 skipped" in result.stdout


def test_a_module_that_skips_as_a_whole_fails_the_run_too(tmp_path):
    result = pytest_in(make_folder(tmp_path, "node is not installed", module_level=True), C4_NO_SKIPS="1")
    assert result.returncode != 0 and "skipped where every check is required" in result.stdout


def test_the_browser_module_may_skip_as_a_whole_in_the_job_that_has_no_browser(tmp_path):
    result = pytest_in(make_folder(tmp_path, "playwright is not installed", module_level=True), C4_NO_SKIPS="1")
    assert result.returncode == 5 and "1 skipped" in result.stdout  # 5: pytest's code for a run that collected no test
