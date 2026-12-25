"""Matched domain-randomised PPO; preserve original training and results."""
import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
import argparse
import contextlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import runpy
import sys
import time
import numpy as np
import psutil
import gymnasium as gym
from .investment import Investment, save_policy

ROOT = Path(__file__).resolve().parents[1]
BASE = json.loads((ROOT/"configs/study.json").read_text())
SPEC = json.loads((ROOT/"configs/randomisation.json").read_text())
CFG = dict(BASE, steps=SPEC["steps"], weights=SPEC["weights"], seeds=SPEC["seeds"])
OUT = ROOT/"results/randomisation/raw"

class RandomisedInvestment(Investment):
    def __init__(self, cfg, weight, training):
        self.original = dict(cfg)
        self.training = training
        self.parameter_rng = None
        super().__init__(cfg=dict(cfg), weight=weight)

    def reset(self, *, seed=None, options=None):
        if seed is not None or self.parameter_rng is None:
            self.parameter_rng = np.random.default_rng(np.random.SeedSequence([int(seed or 0), 19387]))
        rng = self.parameter_rng
        cfg = dict(self.original)
        for field in ("growth", "demand_sd"):
            cfg[field] = float(rng.uniform(*self.training[field]))
        cfg["capacity"] = (np.array(self.original["capacity"])*rng.uniform(
            *self.training["capacity_scale"], size=len(self.base))).tolist()
        self.c = cfg
        return super().reset(seed=seed, options=options)

def train(job):
    seed, weight = job
    stem = f"w{weight}-{seed}"
    OUT.mkdir(parents=True, exist_ok=True)
    report = OUT/f"{stem}.json"
    if report.exists():
        old = json.loads(report.read_text())
        if old["config"] != CFG or old["training"] != SPEC["training"]:
            raise ValueError("Configuration mismatch")
        return stem+" already complete"
    env_id = "RandomisedInvest"+stem.replace(".","p").replace("-","s")+"-v0"
    gym.register(env_id, entry_point=RandomisedInvestment,
                 kwargs=dict(cfg=CFG, weight=weight, training=SPEC["training"]))
    sys.argv = ["ppo_continuous_action.py","--no-cuda","--seed",str(seed),
                "--env-id", env_id, "--total-timesteps",str(CFG["steps"])]
    start = time.perf_counter()
    with (OUT/f"{stem}.log").open("w") as f, contextlib.redirect_stdout(f):
        state = runpy.run_path(str(ROOT/"vendor/ppo_continuous_action.py"),run_name="__main__")
    assert state["global_step"] == CFG["steps"]
    save_policy(state, OUT/f"{stem}.npz")
    mem = psutil.Process().memory_info()
    record = dict(config=CFG, training=SPEC["training"], args=vars(state["args"]),
                  elapsed_s=time.perf_counter()-start, peak_or_end_mib=getattr(mem,"peak_wset",mem.rss)/2**20,
                  steps=state["global_step"])
    report.write_text(json.dumps(record, indent=2))
    return f"{stem} {record['elapsed_s']:.1f}s {record['peak_or_end_mib']:.0f} MiB"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,choices=[1,2],default=2)
    args = parser.parse_args()
    free = psutil.virtual_memory().available/2**20
    workers = min(args.workers, max(1,int((free-1200)//750)))
    jobs = [(s,w) for s in SPEC["seeds"] for w in SPEC["weights"]]
    print(f"{free:.0f} MiB available; {workers} workers; {len(jobs)} jobs",flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(train,jobs):
            print(result,flush=True)
