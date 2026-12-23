"""Rebuild the manuscript evidence from compact actors. No network or GPU."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="Reuse the bundled tables instead of regenerating traces",
    )
    options = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    start = time.perf_counter()
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONUTF8="1",
    )

    def run(*args):
        print("Running", *args, flush=True)
        subprocess.run([sys.executable, *args], check=True, cwd=root, env=env)

    if not options.figures_only:
        run("-m", "unittest", "discover", "-s", "tests")
        flags = [] if any((root / "results/study/raw").glob("w*.npz")) else ["--traces"]
        if flags:
            print("Analysing logged orders without model weights", flush=True)
        else:
            run("-m", "src.evaluate")
        run("-m", "src.feedback", *flags)
        if (root / "results/study/stable/eval-w0.25-11.npz").is_file():
            run("-m", "src.replay", *flags)
        run("scripts/study.py")
        run("-m", "src.prices", *flags)
        run("-m", "src.sensitivity")
    run("scripts/journal.py")
    run("scripts/economics.py")
    run("scripts/overview.py")
    print(f"Rebuilt figures/journal in {time.perf_counter() - start:.1f} seconds.")


if __name__ == "__main__":
    main()
