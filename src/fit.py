"""Run one full block or resume interrupted jobs. Use python -m src.fit benchmark."""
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
import psutil

CFG = json.loads(Path("configs/study.json").read_text())
RAW = Path("results/study/raw")
RAW.mkdir(parents=True, exist_ok=True)


def fit(job):
    seed, weight = job
    tag = "pendulum" if weight is None else f"w{weight}"
    stem = f"{tag}-{seed}"
    report = RAW / f"{stem}.json"
    if report.exists():
        if json.loads(report.read_text())["config"] != CFG:
            raise ValueError("Use a new output directory for changed settings")
        return stem + " already complete"
    started = time.perf_counter()
    env_id = CFG["env"]
    steps = CFG["benchmark_steps"]
    if weight is not None:
        import gymnasium as gym
        from .investment import Investment
        env_id = "Invest" + stem.replace(".", "p").replace("-", "s") + "-v0"
        steps = CFG["steps"]
        gym.register(env_id, entry_point=Investment, kwargs=dict(cfg=CFG, weight=weight))
    sys.argv = ["ppo_continuous_action.py", "--no-cuda", "--seed", str(seed),
                "--env-id", env_id, "--total-timesteps", str(steps)]
    with (RAW / f"{stem}.log").open("w") as f, contextlib.redirect_stdout(f):
        state = runpy.run_path("vendor/ppo_continuous_action.py", run_name="__main__")
    elapsed = time.perf_counter()-started
    memory = psutil.Process().memory_info()
    record = dict(config=CFG, args=vars(state["args"]), elapsed_s=elapsed,
                  peak_or_end_mib=getattr(memory, "peak_wset", memory.rss)/2**20,
                  available_mib=psutil.virtual_memory().available/2**20, steps=state["global_step"])
    assert record["steps"] == steps
    if weight is not None:
        from .investment import save_policy
        save_policy(state, RAW / f"{stem}.npz")
    report.write_text(json.dumps(record, indent=2))
    return f"{stem} {elapsed:.1f}s {record['peak_or_end_mib']:.0f} MiB"


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("block", choices=["benchmark","health"])
    cli.add_argument("--workers", type=int, choices=[1,2,3], default=1)
    args = cli.parse_args()
    weights = [None] if args.block == "benchmark" else CFG["weights"]
    jobs = [(s,w) for s in CFG["seeds"] for w in weights]
    free = psutil.virtual_memory().available/2**20
    workers = min(args.workers, max(1, int((free-1100)//720)))
    print(f"{free:.0f} MiB available at start, {workers} worker(s)", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(fit, jobs):
            print(result, flush=True)
