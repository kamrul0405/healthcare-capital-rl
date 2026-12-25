"""Alternative objective: reward minimum regional access without penalising maximum."""
import os
for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[var]="1"
import argparse
import contextlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import runpy
import sys
import time
import gymnasium as gym
import psutil
from .investment import Investment, save_policy

ROOT=Path(__file__).resolve().parents[1]
BASE=json.loads((ROOT/"configs/study.json").read_text())
SPEC=json.loads((ROOT/"configs/forward.json").read_text())
CFG=dict(BASE,steps=SPEC["steps"],weights=[0,.25],seeds=SPEC["seeds"])
OUT=ROOT/"results/minimum/raw"

class MinimumInvestment(Investment):
    def step(self,action):
        obs,_,term,trunc,info=super().step(action)
        return obs,float(info["coverage"]+self.weight*info["access"].min()),term,trunc,info

def train(seed):
    stem=f"minimum-{seed}";OUT.mkdir(parents=True,exist_ok=True)
    report=OUT/f"{stem}.json"
    if report.exists():
        old=json.loads(report.read_text())
        if old["config"]!=CFG or old["min_weight"]!=SPEC["min_weight"]:raise ValueError("Config mismatch")
        return stem+" already complete"
    env_id=f"MinimumInvest{seed}-v0"
    gym.register(env_id,entry_point=MinimumInvestment,kwargs=dict(cfg=CFG,weight=SPEC["min_weight"]))
    sys.argv=["ppo_continuous_action.py","--no-cuda","--seed",str(seed),"--env-id",env_id,"--total-timesteps",str(CFG["steps"])]
    start=time.perf_counter()
    with (OUT/f"{stem}.log").open("w") as f,contextlib.redirect_stdout(f):
        state=runpy.run_path(str(ROOT/"vendor/ppo_continuous_action.py"),run_name="__main__")
    assert state["global_step"]==CFG["steps"]
    save_policy(state,OUT/f"{stem}.npz")
    mem=psutil.Process().memory_info()
    record=dict(config=CFG,min_weight=SPEC["min_weight"],args=vars(state["args"]),steps=state["global_step"],elapsed_s=time.perf_counter()-start,peak_or_end_mib=getattr(mem,"peak_wset",mem.rss)/2**20)
    report.write_text(json.dumps(record,indent=2));return f"{stem} {record['elapsed_s']:.1f}s"

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--workers",type=int,choices=[1,2],default=2);a=p.parse_args()
    free=psutil.virtual_memory().available/2**20; workers=min(a.workers,max(1,int((free-1200)//750)))
    print(f"{free:.0f} MiB available; {workers} workers",flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(train,SPEC["seeds"]):print(result,flush=True)
