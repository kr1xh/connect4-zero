"""Compile the C++ solver into the shared library c4zero.solver loads: python -m c4zero.build_solver"""
import os
import subprocess
import sys
from pathlib import Path

from c4zero.solver import LIB_PATH

SOURCE = Path(__file__).resolve().parent / "solver" / "solver.cpp"


def command(cxx: str, platform: str = sys.platform) -> list[str]:
    cmd = [cxx, "-O2", "-std=c++17", "-shared"]
    if platform == "win32":
        cmd += ["-static", "-static-libgcc", "-static-libstdc++"]  # no MinGW runtime DLLs needed
    else:
        cmd += ["-fPIC"]
    return cmd + ["-o", str(LIB_PATH), str(SOURCE)]


def main() -> int:
    LIB_PATH.parent.mkdir(exist_ok=True)
    cmd = command(os.environ.get("CXX", "g++"))
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"built {LIB_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
