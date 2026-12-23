"""Cross-build replay of a single policy. Run in the stable environment."""
import json
from pathlib import Path
import csv
import numpy as np
from src.evaluate import CFG
from src.investment import load_policy, Investment


def main():
    out = Path("results/study")
    rows=[]
    with np.load(out/"raw/shocks.npz") as data:
        demand=data["demand"][0]
    for folder in ["raw","stable"]:
        policy=load_policy(out/f"{folder}/w0.25-11.npz")
        with np.load(out/f"{folder}/eval-w0.25-11.npz") as data:
            cap=data["capacity"][0]
        env=Investment(CFG)
        for i,path in enumerate(range(*CFG["test_seeds"])):
            obs,_=env.reset(seed=path)
            for t in range(CFG["horizon"]):
                obs,_,_,_,info=env.step(policy(obs))
                np.testing.assert_allclose(info["capacity"],cap[i,t],atol=1e-6)
        y=np.minimum(cap,demand)
        rec=json.loads((out/f"{folder}/w0.25-11.json").read_text())
        rows.append([folder,100*(y.sum(-1)/demand.sum(-1)).mean(),
                     100*np.ptp(y/demand,axis=-1).mean(),rec["elapsed_s"],rec["peak_or_end_mib"]])
    with (out/"replay.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["build","coverage_pct","gap_pp","time_s","peak_mib"])
        w.writerows(rows)


if __name__=="__main__":
    main()
