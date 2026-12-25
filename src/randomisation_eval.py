"""Replay equal-budget nominal and randomised policies on a fresh test bank."""
import argparse
import json
from pathlib import Path
import tempfile
import numpy as np
from .investment import load_policy, rule
from .stress import BASE, METRICS, SEEDS, shock_bank, simulate, scalar_reference, interval, write_csv

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT/"configs/randomisation.json").read_text())
OUT = ROOT/"results/randomisation"
PATHS = np.arange(*SPEC["paths"])
SCENARIOS = SPEC["scenarios"]
WEIGHTS = SPEC["weights"]
FOLDERS = [ROOT/"results/budget/raw", OUT/"raw"]
METHODS = ["nominal", "randomised"]
CFG = dict(BASE, steps=SPEC["steps"], weights=WEIGHTS, seeds=SPEC["seeds"])

def labels():
    return dict(paths=PATHS, scenarios=np.array([s["id"] for s in SCENARIOS]),
                training_seeds=np.array(SEEDS), weights=np.array(WEIGHTS),
                methods=np.array(METHODS), metrics=np.array(METRICS))

def records():
    rows = []
    for method, folder in zip(METHODS, FOLDERS):
        for weight in WEIGHTS:
            for seed in SEEDS:
                stem = f"w{weight}-{seed}"
                record = json.loads((folder/f"{stem}.json").read_text())
                if record["config"] != CFG or record["steps"] != SPEC["steps"]:
                    raise ValueError(f"Training configuration mismatch: {method} {stem}")
                if method=="randomised" and record["training"] != SPEC["training"]:
                    raise ValueError("Randomisation range mismatch")
                if (folder/f"{stem}.log").read_text().count("SPS:") != SPEC["steps"]//2048:
                    raise ValueError("Incomplete rollout log")
                rows.append([method,weight,seed,record["elapsed_s"],record["peak_or_end_mib"]])
    return rows

def compute():
    bank = shock_bank(PATHS,BASE)
    cube = np.empty((len(SCENARIOS),2,len(WEIGHTS),len(SEEDS),len(PATHS),len(METRICS)))
    baseline = np.empty((len(SCENARIOS),len(PATHS),len(METRICS)))
    for i, scenario in enumerate(SCENARIOS):
        cfg = dict(BASE, **scenario["overrides"])
        def priority(obs):
            return np.stack([rule("worst",x) for x in obs])
        baseline[i] = simulate(cfg,bank,priority)
        for j, folder in enumerate(FOLDERS):
            for k, weight in enumerate(WEIGHTS):
                for l, seed in enumerate(SEEDS):
                    act = load_policy(folder/f"w{weight}-{seed}.npz")
                    arr = simulate(cfg,bank,act)
                    for n in (0,len(PATHS)-1):
                        np.testing.assert_allclose(arr[n],scalar_reference(cfg,PATHS[n],act),rtol=2e-6,atol=2e-5)
                    cube[i,j,k,l] = arr
        print(f"{scenario['id']}: 20 actors and priority rule on {len(PATHS)} matched paths",flush=True)
    return cube, baseline

def validate(cube, baseline):
    if cube.shape != (len(SCENARIOS),2,len(WEIGHTS),len(SEEDS),len(PATHS),len(METRICS)):
        raise ValueError("Invalid policy cube shape")
    if baseline.shape != (len(SCENARIOS),len(PATHS),len(METRICS)):
        raise ValueError("Invalid rule cube shape")
    for a in (cube,baseline):
        if not np.isfinite(a).all() or (a[...,3]<=0).any() or (a[...,2]>a[...,0]+1e-8).any():
            raise ValueError("Invalid recorded outcomes")
        pp = a[...,[0,1,2,4]]
        if (pp < -1e-8).any() or (pp > 100+1e-8).any():
            raise ValueError("Percentage out of range")

def metrics(arr,w):
    return np.concatenate([arr,(arr[...,0]-w*arr[...,1])[...,None]],axis=-1)

def tables(cube, baseline, dest):
    validate(cube,baseline)
    dest.mkdir(parents=True,exist_ok=True)
    all_metrics = METRICS+["reward_pp"]
    mean=cube.mean(axis=-2)
    rules=baseline.mean(axis=-2)
    levels=[]; contrasts=[]; priority=[]; primary=[]
    for i, sc in enumerate(SCENARIOS):
        for k,w in enumerate(WEIGHTS):
            m = metrics(mean[i,:,k],w)
            r = metrics(rules[i],w)
            for j,method in enumerate(METHODS):
                for t,key in enumerate(all_metrics):
                    levels.append([sc["id"],method,w,key,*interval(m[j,:,t])])
                    d=m[j,:,t]-r[t]
                    priority.append([sc["id"],method,w,key,r[t],*interval(d),*d])
            for t,key in enumerate(all_metrics):
                d=m[1,:,t]-m[0,:,t]
                contrasts.append([sc["id"],w,key,*interval(d),*d])
    for k,w in enumerate(WEIGHTS):
        m=metrics(mean[1:,:,k],w).mean(axis=0)
        for t,key in enumerate(all_metrics):
            d=m[1,:,t]-m[0,:,t]
            primary.append([w,key,*interval(d),*d])
    cols=["mean","lo","hi",*(f"s{s}" for s in SEEDS)]
    write_csv(dest/"summary.csv",["scenario","method","weight","metric","mean","lo","hi"],levels)
    write_csv(dest/"contrasts.csv",["scenario","weight","metric",*cols],contrasts)
    write_csv(dest/"priority.csv",["scenario","method","weight","metric","priority",*cols],priority)
    write_csv(dest/"non_nominal.csv",["weight","metric",*cols],primary)
    write_csv(dest/"compute.csv",["method","weight","seed","seconds","peak_mib"],records())

def read():
    with np.load(OUT/"outcomes.npz",allow_pickle=False) as z:
        for key,val in labels().items(): np.testing.assert_array_equal(z[key],val)
        cube,baseline=z["outcomes"],z["priority"]
    validate(cube,baseline)
    return cube,baseline

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--traces",action="store_true")
    p.add_argument("--verify",action="store_true")
    args=p.parse_args()
    cube,baseline=read() if args.traces else compute()
    if args.verify:
        from scripts.verify import check_table
        a,b=read()
        np.testing.assert_allclose(cube,a,rtol=2e-6,atol=2e-5)
        np.testing.assert_allclose(baseline,b,rtol=2e-6,atol=2e-5)
        with tempfile.TemporaryDirectory() as d:
            tables(cube,baseline,Path(d))
            for name in ("summary.csv","contrasts.csv","priority.csv","non_nominal.csv","compute.csv"):
                check_table(Path(d)/name,OUT/name)
        print("Domain-randomisation cube and five tables verified.")
    else:
        OUT.mkdir(parents=True,exist_ok=True)
        if not args.traces:
            np.savez_compressed(OUT/"outcomes.npz",outcomes=cube,priority=baseline,**labels())
        tables(cube,baseline,OUT)

if __name__=="__main__":
    main()
