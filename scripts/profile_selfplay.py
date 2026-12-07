"""Where self-play spends its time, and one process against worker processes.

    python scripts/profile_selfplay.py [--games 64] [--sims 50]

Decision rule: use 3 spawn workers only if they play at least 1.5 times as many games per second
as one process with 4 torch threads, and the summed peak memory stays under 1.2 GB.
"""
import argparse
import cProfile
import ctypes
import multiprocessing
import pstats
import time
from ctypes import wintypes

import numpy as np
import torch

from c4zero import selfplay
from c4zero.mcts import run_mcts
from c4zero.net import NetEvaluator, PolicyValueNet

WORKERS = 3


class _Counters(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
        (name, ctypes.c_size_t) for name in (
            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
            "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]


def peak_mb() -> float:
    """This process's peak working set (Windows)."""
    kernel32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_Counters), wintypes.DWORD]
    counters = _Counters(cb=ctypes.sizeof(_Counters))
    psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
    return counters.PeakWorkingSetSize / 2**20


def play(model, games: int, sims: int, seed: int) -> selfplay.SelfPlayData:
    return selfplay.play_games(NetEvaluator(model), games, sims, np.random.default_rng(seed))


def worker_play(job) -> tuple[int, int, float]:
    state, games, sims, seed = job
    model = PolicyValueNet()
    model.load_state_dict(state)
    data = play(model, games, sims, seed)
    return len(data.moves), len(data.value), peak_mb()


def profile(model, games: int, sims: int) -> None:
    steps = []

    def timed(roots, *args, **kwargs):
        start = time.perf_counter()
        visits = run_mcts(roots, *args, **kwargs)
        steps.append((len(roots), time.perf_counter() - start))
        return visits

    selfplay.run_mcts = timed
    profiler = cProfile.Profile()
    profiler.enable()
    play(model, games, sims, seed=0)
    profiler.disable()
    selfplay.run_mcts = run_mcts
    stats = pstats.Stats(profiler).stats
    cumulative = {(file.replace("\\", "/").split("/")[-1], name): s[3] for (file, _, name), s in stats.items()}
    total = cumulative[("selfplay.py", "play_games")]
    net = cumulative[("net.py", "__call__")]
    search = cumulative[("mcts.py", "run_mcts")] - net
    print(f"profile, {games} games x {sims} sims: total {total:.1f} s; network {net / total:.0%}, "
          f"tree search in Python {search / total:.0%}, rest {(total - net - search) / total:.0%}")
    print("seconds per move step by unfinished games:")
    for low, high in ((games, games), (games // 2, games - 1), (games // 8, games // 2 - 1), (1, games // 8 - 1)):
        chosen = [t for n, t in steps if low <= n <= high]
        if chosen:
            print(f"  {low:>3}-{high:<3} games: {np.mean(chosen):.3f} s over {len(chosen)} steps")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--games", type=int, default=64)
    parser.add_argument("--sims", type=int, default=50)
    args = parser.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(4)
    model = PolicyValueNet().eval()
    play(model, 4, 10, seed=1)  # warm up
    profile(model, args.games, args.sims)

    print(f"\n{'setup':<34} {'games/s':>8} {'examples/s':>11} {'peak MB':>8}")
    for games in (args.games // 2, args.games, args.games * 4):
        start = time.perf_counter()
        data = play(model, games, args.sims, seed=2)
        seconds = time.perf_counter() - start
        print(f"{f'1 process, 4 threads, {games} games':<34} {games / seconds:>8.2f} "
              f"{len(data.value) / seconds:>11.0f} {peak_mb():>8.0f}")

    state = model.state_dict()
    per_worker = args.games * 4 // WORKERS
    with multiprocessing.get_context("spawn").Pool(WORKERS, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        pool.map(worker_play, [(state, 2, 5, i) for i in range(WORKERS)])  # start-up is paid once per run
        start = time.perf_counter()
        results = pool.map(worker_play, [(state, per_worker, args.sims, 10 + i) for i in range(WORKERS)], chunksize=1)
        seconds = time.perf_counter() - start
    total_peak = peak_mb() + sum(r[2] for r in results)
    print(f"{f'{WORKERS} workers, 1 thread, {per_worker} games each':<34} {sum(r[0] for r in results) / seconds:>8.2f} "
          f"{sum(r[1] for r in results) / seconds:>11.0f} {total_peak:>8.0f}")


if __name__ == "__main__":
    main()
