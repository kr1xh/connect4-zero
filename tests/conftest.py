import os

import pytest

# CI sets C4_NO_SKIPS: a test that skips there is a check that did not run. The browser tests are the one
# exception, because the Pages build is the job that has a browser and it requires them (C4_REQUIRE_BROWSER).
MAY_SKIP = ("playwright is not installed",)


def forbid_skip(report) -> None:
    if os.environ.get("C4_NO_SKIPS") and report.skipped and not hasattr(report, "wasxfail"):
        reason = report.longrepr[2] if isinstance(report.longrepr, tuple) else str(report.longrepr)
        if not any(allowed in reason for allowed in MAY_SKIP):
            report.outcome = "failed"
            report.longrepr = f"skipped where every check is required: {reason}"


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    forbid_skip((yield).get_result())


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    forbid_skip((yield).get_result())  # a module that skips as a whole is reported here, not when a test runs
