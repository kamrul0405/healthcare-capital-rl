"""Matched training-budget sensitivity; original results remain untouched."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import psutil
from . import fit

BASE = json.loads(Path("configs/study.json").read_text())
SPEC = json.loads(Path("configs/extension.json").read_text())["budget"]
CFG = dict(BASE, steps=SPEC["steps"], weights=SPEC["weights"], seeds=SPEC["seeds"])
OUT = Path("results/budget/raw")


def train(job):
    fit.CFG, fit.RAW = CFG, OUT
    OUT.mkdir(parents=True, exist_ok=True)
    return fit.fit(job)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=[1, 2, 3], default=2)
    args = parser.parse_args()
    free = psutil.virtual_memory().available / 2**20
    workers = min(args.workers, max(1, int((free - 1200) // 750)))
    jobs = [(s, w) for s in SPEC["seeds"] for w in SPEC["weights"]]
    print(f"{free:.0f} MiB available; {workers} workers; {len(jobs)} jobs", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(train, jobs):
            print(result, flush=True)
