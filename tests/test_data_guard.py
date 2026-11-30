import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import check_data_guard as guard  # noqa: E402

MB = 1024 * 1024


def sizes(**by_path):
    return lambda p: by_path.get(p, 0)


def test_code_docs_and_figures_pass():
    paths = ["README.md", "src/c4zero/game.py", "src/c4zero/solver/solver.cpp", "docs/figures/baselines.png"]
    assert guard.check(paths, size_of=sizes()) == []


def test_datasets_checkpoints_and_run_outputs_are_blocked():
    for path in ["data/pons/Test_L3_R1", "models/gen_010/meta.json", "results/baselines/random.json",
                 "x.npy", "x.npz", "w.pt", "w.pth", "w.ckpt", "w.safetensors", "w.bin"]:
        assert guard.check([path], size_of=sizes()), path


def test_compiled_solver_libraries_are_blocked():
    for path in ["src/c4zero/solver/_lib/libc4solver.dll", "libc4solver.so", "libc4solver.dylib"]:
        assert guard.check([path], size_of=sizes()), path


def test_small_bench_labels_are_allowed():
    assert guard.check(["bench/positions.tsv"], size_of=sizes(**{"bench/positions.tsv": 900_000})) == []


def test_bench_labels_over_1mb_are_blocked():
    problems = guard.check(["bench/positions.tsv"], size_of=sizes(**{"bench/positions.tsv": MB + 1}))
    assert problems and "1 MB" in problems[0]


def test_small_demo_weights_are_allowed():
    assert guard.check(["web/weights/net.bin"], size_of=sizes(**{"web/weights/net.bin": 8 * MB})) == []


def test_oversized_demo_weights_are_blocked():
    problems = guard.check(["web/weights/net.bin"], size_of=sizes(**{"web/weights/net.bin": 8 * MB + 1}))
    assert problems and "8 MB" in problems[0]


def test_weights_outside_the_demo_folder_are_blocked_even_when_small():
    assert guard.check(["web/net.bin"], size_of=sizes(**{"web/net.bin": 1}))


def test_windows_separators_are_normalised():
    assert guard.check(["data\\pons\\Test_L3_R1"], size_of=sizes())
