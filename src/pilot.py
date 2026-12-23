"""Run from project root with python -m src.pilot."""
import json, sys, time, runpy, contextlib, os
from pathlib import Path
os.environ["OMP_NUM_THREADS"]="1"
import gymnasium as gym
import torch
import numpy as np
from .regions import Regions

cfg=json.loads(Path("configs/pilot.json").read_text())
raw=Path("results/raw")
raw.mkdir(parents=True,exist_ok=True)


def evaluate(policy, name, seed):
    with (raw/f"{name}-{seed}.jsonl").open("w") as f:
        for mult in cfg["price_multipliers"]:
            env=Regions(cfg,price=mult)
            for scenario in range(*cfg["test_seeds"]):
                obs,_=env.reset(seed=scenario)
                for t in range(cfg["horizon"]):
                    obs,_,_,_,info=env.step(policy(obs))
                    f.write(json.dumps(dict(method=name,seed=seed,scenario=scenario,
                                            quarter=t+1,price=mult,**info))+"\n")


def train(weight, seed):
    name=f"ppo{weight}"
    key=f"{name}-{seed}"
    env_id=f"Regions{weight}Seed{seed}-v0"
    gym.register(env_id, entry_point=Regions, kwargs=dict(cfg=cfg,weight=weight))
    sys.argv=["ppo_continuous_action.py","--env-id",env_id,"--no-cuda","--seed",str(seed),
              "--total-timesteps",str(cfg["steps"])]
    start=time.perf_counter()
    with (raw/f"{key}.log").open("w") as f, contextlib.redirect_stdout(f):
        state=runpy.run_path("vendor/ppo_continuous_action.py",run_name="__main__")
    elapsed=time.perf_counter()-start
    wrapper=state["envs"].envs[0]
    while not isinstance(wrapper,gym.wrappers.NormalizeObservation):
        wrapper=wrapper.env
    rms=wrapper.obs_rms
    actor=state["agent"].actor_mean.eval()

    @torch.no_grad()
    def policy(obs):
        x=((obs-rms.mean)/np.sqrt(rms.var+wrapper.epsilon)).clip(-10,10)
        return actor(torch.tensor(x,dtype=torch.float32)).numpy()

    evaluate(policy,name,seed)
    meta=dict(seconds=elapsed,args=vars(state["args"]),mean=rms.mean.tolist(),var=rms.var.tolist())
    (raw/f"{key}.json").write_text(json.dumps(meta,indent=2))
    print(key,round(elapsed,2),flush=True)


if __name__=="__main__":
    n=len(cfg["demand"])
    evaluate(lambda obs: np.zeros(n),"equal",0)
    evaluate(lambda obs: np.log(obs[n:2*n]/obs[n:2*n].mean())/2,"demand",0)
    for seed in cfg["seeds"]:
        for weight in cfg["weights"]:
            train(weight,seed)
