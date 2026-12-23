import json, subprocess, sys, os
from pathlib import Path
cfg=json.loads(Path("configs/pilot.json").read_text())
raw=Path("results/raw")
raw.mkdir(exist_ok=True,parents=True)
for seed in cfg["seeds"]:
    with (raw/f"pendulum-{seed}.log").open("w") as log:
        subprocess.run([sys.executable,"-u","vendor/ppo_continuous_action.py",
                        "--env-id","InvertedPendulum-v4","--no-cuda","--seed",str(seed),
                        "--total-timesteps",str(cfg["benchmark_steps"])],
                        stdout=log,check=True,env=dict(os.environ,OMP_NUM_THREADS="1"))
