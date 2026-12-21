"""The browser code must agree with the Python it was ported from: rules, network and search.

Each test writes a fixture of Python's answers, runs `node web/tests/parity.mjs` on it and reads back
where the JavaScript differed.
"""
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from c4zero import mcts
from c4zero.game import HEIGHT, WIDTH, Position
from c4zero.net import PolicyValueNet

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import export_weights  # noqa: E402

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed, so the browser code cannot run")

NET_TOLERANCE = 1e-4


def run_node(fixture: dict, tmp_path: Path) -> dict:
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps(fixture))
    done = subprocess.run([NODE, str(ROOT / "web" / "tests" / "parity.mjs"), str(path)],
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def digits(moves: list[int]) -> str:
    return "".join(str(c + 1) for c in moves)


def playouts(n: int, seed: int, stop: int | None = None) -> list[list[int]]:
    """n random games as column lists, each played to the end or to `stop` moves."""
    rng, games = random.Random(seed), []
    while len(games) < n:
        pos, moves = Position(), []
        while not pos.is_terminal() and (stop is None or len(moves) < stop):
            col = rng.choice(pos.legal_moves())
            pos, moves = pos.play(col), moves + [col]
        games.append(moves)
    return games


def drawn_games(n: int) -> list[list[int]]:
    """n games that fill the board without a win: each side avoids winning moves while it can."""
    games, seed = [], 0
    while len(games) < n:
        rng, pos, moves = random.Random(seed), Position(), []
        seed += 1
        while not pos.is_terminal():
            legal = pos.legal_moves()
            col = rng.choice([c for c in legal if not pos.is_winning_move(c)] or legal)
            pos, moves = pos.play(col), moves + [col]
        if pos.is_draw():
            games.append(moves)
    return games


def last_stone_wins(n: int) -> list[list[int]]:
    """n games where the 42nd stone completes a four, so a full board is not always a draw."""
    games, seed = [], 0
    while len(games) < n:
        rng, pos, moves = random.Random(seed), Position(), []
        seed += 1
        while not pos.is_terminal():
            legal = pos.legal_moves()
            safe = [c for c in legal if not pos.is_winning_move(c)] if pos.moves < 41 else legal
            col = rng.choice(safe or legal)
            pos, moves = pos.play(col), moves + [col]
        if pos.moves == 42 and pos.last_player_won():
            games.append(moves)
    return games


def open_positions(n: int, seed: int) -> list[str]:
    """Move strings of positions that are not finished, from 0 to 30 moves in."""
    rng, out = random.Random(seed), []
    while len(out) < n:
        pos, moves = Position(), []
        for _ in range(rng.randint(0, 30)):
            if pos.is_terminal():
                break
            col = rng.choice(pos.legal_moves())
            pos, moves = pos.play(col), moves + [col]
        if not pos.is_terminal():
            out.append(digits(moves))
    return out


def stub(positions: list[Position]):
    """Priors and values from the position key by integer arithmetic only, the same in JavaScript."""
    priors = np.array([[(p.key() % 1009 + 13 * c + 5 * c * c) % 11 + 1 for c in range(WIDTH)] for p in positions],
                      dtype=float)
    values = np.array([((p.key() % 2003) - 1001) / 1001 for p in positions])
    return priors / priors.sum(axis=1, keepdims=True), values


def random_net(seed: int) -> PolicyValueNet:
    """A net whose batch-norm layers have non-trivial statistics, so folding them is really tested."""
    torch.manual_seed(seed)
    model = PolicyValueNet()
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.copy_(torch.randn_like(m.running_mean) * 0.3)
            m.running_var.copy_(torch.rand_like(m.running_var) + 0.5)
            m.weight.data.copy_(torch.rand_like(m.weight) + 0.5)
            m.bias.data.copy_(torch.randn_like(m.bias) * 0.2)
    return model.eval()


def torch_outputs(model: PolicyValueNet, move_strings: list[str]) -> list[dict]:
    positions = [Position.from_moves(s) for s in move_strings]
    x = torch.from_numpy(np.stack([p.to_planes() for p in positions]))
    with torch.no_grad():
        logits, value = model(x)
    return [{"moves": s, "logits": logits[i].tolist(), "value": float(value[i])} for i, s in enumerate(move_strings)]


def test_exported_net_matches_torch(tmp_path):
    model = random_net(0)
    weights = tmp_path / "weights.json"
    export_weights.write(export_weights.export_model(model, generation=7), weights)
    fixture = {"weights": str(weights), "net": torch_outputs(model, open_positions(100, 1))}
    out = run_node(fixture, tmp_path)
    assert out["netCases"] == 100
    assert out["netMaxError"] < NET_TOLERANCE


def test_shipped_weights_match_torch_golden(tmp_path):
    golden = json.loads((ROOT / "web" / "weights" / "golden.json").read_text())
    assert len(golden) >= 20
    out = run_node({"weights": str(ROOT / "web" / "weights" / "main.json"), "net": golden}, tmp_path)
    assert out["netCases"] == len(golden)
    assert out["netMaxError"] < NET_TOLERANCE


@pytest.mark.parametrize("sims", [25, 100])
def test_search_visits_match_python_exactly(sims, tmp_path):
    cases = []
    for s in open_positions(20, 2):
        visits = mcts.run_mcts([Position.from_moves(s)], stub, sims)[0]
        cases.append({"moves": s, "sims": sims, "visits": visits.tolist(),
                      "move": mcts.select_move(visits, 0, np.random.default_rng(0))})
    out = run_node({"search": cases}, tmp_path)
    assert out["searchCases"] == len(cases)
    assert out["searchBad"] == []


def test_rules_and_planes_match_python(tmp_path):
    cases = []
    for game in playouts(60, 3) + drawn_games(5) + last_stone_wins(2):
        for k in range(len(game) + 1):
            pos = Position.from_moves(digits(game[:k]))
            cases.append({"moves": digits(game[:k]), "legal": pos.legal_moves(), "terminal": pos.is_terminal(),
                          "won": pos.last_player_won(), "draw": pos.is_draw(), "count": pos.moves,
                          "planes": pos.to_planes().flatten().tolist()})
    assert any(c["draw"] for c in cases), "the playouts must include a drawn game"
    assert any(c["won"] for c in cases)
    assert any(c["won"] and c["count"] == 42 for c in cases), "need a win on the last stone"
    assert any(len(c["legal"]) < WIDTH and not c["terminal"] for c in cases), "need a position with a full column"
    out = run_node({"rules": cases}, tmp_path)
    assert out["rulesCases"] == len(cases)
    assert out["rulesBad"] == []


def test_move_choice_breaks_ties_like_python(tmp_path):
    rng = random.Random(5)
    vectors = [[rng.randint(0, 2) for _ in range(WIDTH)] for _ in range(300)]  # few values, so ties are common
    cases = [{"visits": v, "move": mcts.select_move(np.array(v), 0, np.random.default_rng(0))} for v in vectors]
    assert len({c["move"] for c in cases}) == WIDTH, "the vectors must make every column win a tie sometimes"
    out = run_node({"moves": cases}, tmp_path)
    assert out["moveCases"] == len(cases)
    assert out["moveBad"] == 0


def test_search_refuses_a_finished_game_like_python(tmp_path):
    won = next(digits(g) for g in playouts(20, 4) if Position.from_moves(digits(g)).last_player_won())
    out = run_node({"finished": [won]}, tmp_path)
    assert out["finishedRefused"] == 1
    assert HEIGHT == 6  # the JavaScript hard-codes the same board
