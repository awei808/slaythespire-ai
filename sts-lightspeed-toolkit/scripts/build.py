"""Fetch and build the simulator (the sts_lightspeed fork in sim/) for the Python that runs this script.

    python scripts/build.py

Needs git, CMake 3.19+ and a C++17 compiler (on Windows, Visual Studio 2022 with the C++ workload). It also adds this repo
to the Python environment (a sts_lightspeed_toolkit.pth file in site-packages), so `import sts_rl` works from anywhere. Use a virtual
environment if you do not want that in your main Python. Safe to run again.
"""
import os
import platform
import subprocess
import sys
import sysconfig
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SIM = REPO / "sim"
FORK_URL = os.environ.get("STS_FORK_URL", "https://github.com/bpblakely/sts_lightspeed.git")
FORK_COMMIT = "f45634933959aa2c8159cf4a7366190fbed3f8d2"   # runs replay exactly only on the simulator version that made them


def run(*cmd, cwd=REPO):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=cwd, check=True)


def main():
    if not (SIM / ".git").exists():
        run("git", "clone", FORK_URL, SIM)
        run("git", "checkout", "-q", FORK_COMMIT, cwd=SIM)
        run("git", "submodule", "update", "-q", "--init", "--depth", "1", cwd=SIM)
    gen = ["-G", "Visual Studio 17 2022", "-A", "x64"] if platform.system() == "Windows" else ["-DCMAKE_BUILD_TYPE=Release"]
    build = REPO / "build" / "core"
    run("cmake", "-S", SIM, "-B", build, *gen, "-DSTS_PYTHON=ON", f"-DPYTHON_EXECUTABLE={sys.executable}")
    run("cmake", "--build", build, "--config", "Release", "--parallel")
    pth = Path(sysconfig.get_paths()["purelib"]) / "sts_lightspeed_toolkit.pth"
    pth.write_text(f"{REPO / 'bindings'}\n{REPO}\n", encoding="utf-8")
    print(f"\nbuilt. Wrote {pth}\nNext: python -m sts_rl.check_env")


if __name__ == "__main__":
    main()
