# Contributing

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install -e ".[dev]"
git config core.hooksPath .githooks   # runs the data guard before every commit
python -m pytest -q
```

The browser test (`tests/test_page_browser.py`) needs `uv pip install -e ".[browser]"` and `python -m playwright install chromium`. Without them it is skipped. `C4_BROWSER=firefox` or `webkit` runs it in another engine.

CI sets `C4_NO_SKIPS=1`, which turns every skipped test but the browser one into a failure, so a check that did not run cannot pass. Set it locally to see the same.

## Rules

- **Test first.** Every rule of the game, every solver score and every search behaviour gets a test that fails before the code is written.
- **One issue, one PR.** The PR fills in the template, including the Ponytail rung: the simplest thing that worked. It says `Closes #n` only when it finishes the issue.
- **No data in git.** Downloaded test sets, checkpoints and run outputs live in `data/`, `models/` and `results/` (ignored). The guard allows only the solver-labelled benchmark in `bench/*.tsv` (up to 1 MB per file) and the browser demo's weights in `web/weights/` (up to 8 MB per file). Compiled solver libraries are built locally, never committed.
- **Experiments must reproduce.** Every number in `REPORT.md` comes from `python -m experiments.<name>` and fits a laptop CPU. Report seeds and what was held equal.
