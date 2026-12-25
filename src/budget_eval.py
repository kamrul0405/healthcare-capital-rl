"""Evaluate original and extended PPO budgets on a fresh matched bank."""
import argparse
import csv
import json
from pathlib import Path
import tempfile

import numpy as np

from .investment import load_policy
from .stress import BASE, METRICS, SEEDS, shock_bank, simulate, interval

ROOT=Path(__file__).resolve().parents[1]
SPEC=json.loads((ROOT/"configs/extension.json").read_text())["budget"]
LONG=dict(BASE,steps=SPEC["steps"],weights=SPEC["weights"],seeds=SPEC["seeds"])
OUT=ROOT/"results/budget"
PATHS=np.arange(*SPEC["paths"])
WEIGHTS=SPEC["weights"]
BUDGETS=(BASE["steps"],SPEC["steps"])


def records():
    rows=[]
    for steps in BUDGETS:
        folder=ROOT/"results/study/raw" if steps==BUDGETS[0] else OUT/"raw"
        cfg=BASE if steps==BUDGETS[0] else LONG
        for w in WEIGHTS:
            for s in SEEDS:
                stem=f"w{w}-{s}"
                rec=json.loads((folder/f"{stem}.json").read_text())
                if rec["config"]!=cfg or rec["steps"]!=steps:
                    raise ValueError(f"Metadata mismatch: {stem} {steps}")
                if (folder/f"{stem}.log").read_text().count("SPS:")!=steps//2048:
                    raise ValueError(f"Incomplete training log: {stem} {steps}")
                rows.append([steps,w,s,rec["elapsed_s"],rec["peak_or_end_mib"]])
    return rows


def compute():
    bank=shock_bank(PATHS,BASE)
    cube=np.empty((2,len(WEIGHTS),len(SEEDS),len(PATHS),len(METRICS)))
    for i, steps in enumerate(BUDGETS):
        folder=ROOT/"results/study/raw" if i==0 else OUT/"raw"
        for j,w in enumerate(WEIGHTS):
            for k,s in enumerate(SEEDS):
                cube[i,j,k]=simulate(BASE,bank,load_policy(folder/f"w{w}-{s}.npz"))
            print(f"{steps} steps, w={w}: {len(SEEDS)} actors on {len(PATHS)} paths",flush=True)
    return cube


def write(path, header, rows):
    with path.open("w",encoding="utf8",newline="") as f:
        wr=csv.writer(f,lineterminator="\n")
        wr.writerow(header)
        wr.writerows(rows)


def tables(cube,dest):
    expected=(2,len(WEIGHTS),len(SEEDS),len(PATHS),len(METRICS))
    if cube.shape!=expected or not np.isfinite(cube).all():
        raise ValueError("Invalid budget outcome cube")
    dest.mkdir(parents=True,exist_ok=True)
    m=cube.mean(3)
    levels=[]; contrasts=[]
    for i,steps in enumerate(BUDGETS):
        for j,w in enumerate(WEIGHTS):
            for k,metric in enumerate(METRICS):
                levels.append([steps,w,metric,*interval(m[i,j,:,k])])
        for k,metric in enumerate(METRICS):
            d=m[i,1,:,k]-m[i,0,:,k]
            contrasts.append([f"equity_minus_standard_{steps}",metric,*interval(d),*d])
    for j,w in enumerate(WEIGHTS):
        for k,metric in enumerate(METRICS):
            d=m[1,j,:,k]-m[0,j,:,k]
            contrasts.append([f"longer_minus_original_w{w}",metric,*interval(d),*d])
    write(dest/"summary.csv",["steps","weight","metric","mean","lo","hi"],levels)
    write(dest/"contrasts.csv",["contrast","metric","mean","lo","hi",*(f"s{s}" for s in SEEDS)],contrasts)
    write(dest/"compute.csv",["steps","weight","seed","seconds","peak_mib"],records())


def main():
    from scripts.verify import check_table
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces",action="store_true")
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    original=OUT/"outcomes.npz"
    if args.traces:
        with np.load(original,allow_pickle=False) as z:
            np.testing.assert_array_equal(z["paths"],PATHS)
            cube=z["outcomes"]
    else:
        cube=compute()
    if args.verify:
        with np.load(original,allow_pickle=False) as z:
            np.testing.assert_array_equal(z["paths"],PATHS)
            np.testing.assert_allclose(z["outcomes"],cube,rtol=2e-6,atol=2e-5)
        with tempfile.TemporaryDirectory() as d:
            tables(cube,Path(d))
            for name in ("summary.csv","contrasts.csv","compute.csv"):
                check_table(Path(d)/name,OUT/name)
        print("Matched-budget outcomes and tables verified.")
    else:
        OUT.mkdir(exist_ok=True,parents=True)
        if not args.traces:
            np.savez_compressed(original,outcomes=cube,paths=PATHS)
        tables(cube,OUT)


if __name__=="__main__":
    main()
