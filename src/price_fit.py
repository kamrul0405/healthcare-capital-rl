"""Train paired PPO policies under common regional price medians."""

import json
from pathlib import Path
from statistics import harmonic_mean

from . import fit

BASE = json.loads(Path("configs/study.json").read_text())
EXT = json.loads(Path("configs/prices.json").read_text())
COMMON = harmonic_mean(BASE["unit_price"])
FLAT = dict(BASE, unit_price=[COMMON] * 4, weights=EXT["weights"], test_seeds=EXT["paths"])
ROOT = Path("results/prices")
RAW = ROOT / "raw"


def train(job):
    fit.CFG, fit.RAW = FLAT, RAW
    RAW.mkdir(parents=True, exist_ok=True)
    return fit.fit(job)


if __name__ == "__main__":
    import argparse
    from concurrent.futures import ProcessPoolExecutor

    import psutil

    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    args = cli.parse_args()
    free = psutil.virtual_memory().available / 2**20
    workers = min(args.workers, max(1, int((free - 1200) // 750)))
    print(f"{free:.0f} MiB available, {workers} worker(s)", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(train, [(s, w) for s in BASE["seeds"] for w in EXT["weights"]]):
            print(result, flush=True)
