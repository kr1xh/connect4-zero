"""The page's own script in a real browser: the failure paths that app.js and worker.js must recover from.

Needs `pip install -e ".[browser]"` and `python -m playwright install chromium`; without them the file is
skipped. The Pages workflow sets C4_REQUIRE_BROWSER=1, which turns a missing browser into a failure.
C4_BROWSER picks chromium (default), firefox or webkit; C4_WEB_DIR serves another copy of web/.
"""
import functools
import http.server
import os
import threading
import time
from pathlib import Path

import pytest

REQUIRED = os.environ.get("C4_REQUIRE_BROWSER") == "1"
try:
    from playwright.sync_api import sync_playwright
except ImportError:
    if REQUIRED:
        raise
    pytest.skip("playwright is not installed", allow_module_level=True)

WEB = Path(os.environ.get("C4_WEB_DIR") or Path(__file__).resolve().parent.parent / "web")


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                      ".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json"}

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def base():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=str(WEB)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/"
    server.shutdown()
    server.server_close()


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as p:
        try:
            launched = getattr(p, os.environ.get("C4_BROWSER", "chromium")).launch()
        except Exception as error:
            if REQUIRED:
                raise
            pytest.skip(f"the browser is not installed: {error}")
        yield launched
        launched.close()


@pytest.fixture
def page(browser):
    context = browser.new_context()
    page = context.new_page()
    page.errors = []
    page.on("pageerror", lambda error: page.errors.append(str(error)))
    yield page
    context.close()


def status(page):
    return page.inner_text("#status")


def discs(page):
    return page.locator(".disc").count()


def wait_for(page, text, seconds):
    end = time.time() + seconds
    while time.time() < end:
        if text in status(page):
            return True
        page.wait_for_timeout(50)
    return False


def column(page, c):
    try:
        page.locator(f'.col[data-col="{c}"]').click(timeout=2000)
        return True
    except Exception:
        return False  # the column stayed disabled


def open_page(page, base):
    page.goto(base)
    page.wait_for_selector(".col")


def test_a_move_gets_an_answer(page, base):
    open_page(page, base)
    assert column(page, 3)
    assert wait_for(page, "The net played column", 15), status(page)
    assert discs(page) == 2
    assert not page.errors


def test_the_page_recovers_after_the_weights_fail_twice(page, base):
    seen = []

    def weights(route):
        seen.append(1)
        route.fulfill(status=500, body="no") if len(seen) <= 2 else route.continue_()

    page.route("**/weights/main.json", weights)
    open_page(page, base)
    assert wait_for(page, "Something went wrong", 8), status(page)
    column(page, 3)
    assert wait_for(page, "Something went wrong", 8), status(page)
    page.wait_for_timeout(600)
    assert discs(page) == 0, "the failed move should have been taken back"
    assert page.locator(".col:not([disabled])").count() == 7
    assert column(page, 3)
    assert wait_for(page, "The net played column", 12), status(page)
    assert len(seen) == 3


def test_no_gauge_answer_for_an_older_position_lands_while_the_net_thinks(page, base):
    held = []
    page.route("**/weights/main.json", lambda route: held.append(route))
    open_page(page, base)
    initial = page.inner_text("#gauge-text")
    page.wait_for_timeout(300)
    column(page, 3)
    page.wait_for_timeout(300)
    for route in held:
        route.continue_()
    texts = set()
    end = time.time() + 8
    while time.time() < end and "The net played column" not in status(page):
        texts.add(page.inner_text("#gauge-text"))
        page.wait_for_timeout(15)
    assert not {t for t in texts if t != initial}


def test_a_missing_worker_is_reported_and_not_waited_for(page, base):
    page.route("**/js/worker.js", lambda route: route.fulfill(status=404, body="no"))
    open_page(page, base)
    page.wait_for_timeout(1500)
    column(page, 3)
    assert wait_for(page, "Something went wrong", 6), status(page)


def test_a_held_key_plays_one_move(page, base):
    open_page(page, base)
    page.wait_for_timeout(500)
    page.keyboard.down("4")
    assert wait_for(page, "The net played column", 15), status(page)
    for _ in range(4):
        page.keyboard.down("4")  # the browser repeats a held key with repeat=true
        page.wait_for_timeout(100)
    page.keyboard.up("4")
    page.wait_for_timeout(1500)
    assert discs(page) == 2
