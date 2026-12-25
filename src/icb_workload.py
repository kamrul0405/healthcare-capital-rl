"""Regional public activity perturbation; no patient-level data or demand calibration."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import zipfile
from collections import Counter, defaultdict
import numpy as np
from .stress import BASE, METRICS, SEEDS, shock_bank, simulate, interval, write_csv
from .investment import load_policy, rule

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/icb"
DATA=ROOT/"data/icb_echo.csv"
PATHS=np.arange(74000,74128)
WEIGHTS=[0,.25]
METHODS=["nominal","randomised"]
FOLDERS=[ROOT/"results/budget/raw",ROOT/"results/randomisation/raw"]

def extract(directory, dest):
    urls=(ROOT/"data/dm01_sources.txt").read_text().splitlines()[::-1]
    with (ROOT/"data/echo.csv").open() as f:
        national=list(csv.DictReader(f))
    groups=defaultdict(dict)
    for i,(url,ref) in enumerate(zip(urls,national,strict=True)):
        path=directory/url.split("/")[-1]
        assert hashlib.sha256(path.read_bytes()).hexdigest()==ref["archive_sha256"]
        counts=Counter(); names={}; excluded=0
        with zipfile.ZipFile(path) as z:
            name,=z.namelist()
            with io.TextIOWrapper(z.open(name),encoding="latin1") as f:
                for r in csv.DictReader(f):
                    if r["Diagnostic Tests"].strip().upper()!="ECHOCARDIOGRAPHY":continue
                    assert r["Period"]==ref["period"]
                    val=int(r["Total Activity"])
                    assert val==sum(int(r[k]) for k in ("Waiting List Activity","Planned Activity","Unscheduled Activity"))
                    code=r["Commissioner Parent Org Code"].strip()
                    label=r["Commissioner Parent Name"].strip()
                    if code and label.upper().endswith("INTEGRATED CARE BOARD"):
                        counts[code]+=val
                        names[code]=label
                    else:excluded+=val
        assert sum(counts.values())+excluded==int(ref["activity"])
        for code,val in counts.items():
            groups[code][i]=(names[code],val)
        print(ref["period"],len(counts),sum(counts.values()),"excluded",excluded,flush=True)
    complete={k:v for k,v in groups.items() if len(v)==12 and all(c>0 for _,c in v.values())}
    excluded_codes=sorted(set(groups)-set(complete))
    print(f"{len(complete)} complete ICBs, excluded incomplete codes: {excluded_codes}")
    if len(complete)<4:raise ValueError("Insufficient complete ICB series")
    rows=[]
    for code,monthly in sorted(complete.items()):
        for i in range(12):
            name,val=monthly[i]
            rows.append([code,name,national[i]["period"],i//3+1,val,national[i]["archive_sha256"]])
    write_csv(dest,["icb_code","icb_name","period","quarter","activity","archive_sha256"],rows)

def profiles():
    with DATA.open(encoding="utf8") as f:
        data=list(csv.DictReader(f))
    codes=sorted(set(x["icb_code"] for x in data))
    values=np.zeros((len(codes),4))
    for i,code in enumerate(codes):
        rows=[r for r in data if r["icb_code"]==code]
        if len(rows)!=12 or len({r["period"] for r in rows})!=12:
            raise ValueError("Incomplete or duplicate month")
        for row in rows: values[i,int(row["quarter"])-1]+=int(row["activity"])
    assert (values>0).all()
    factors=values/values.mean(1,keepdims=True)
    panels=(np.arange(len(codes))[:,None]+np.arange(4)[None,:])%len(codes)
    return np.array(codes),values,factors,panels

def shifted_bank(bank,factors):
    shifted=bank.copy()
    q=(np.arange(BASE["horizon"]+1)-1)%4
    shifted[:,:,0,:]+=np.log(factors[:,q].T)[None,:,:]/BASE["demand_sd"]
    return shifted

def labels():
    codes,values,factors,panels=profiles()
    return dict(codes=codes,quarterly=values,factors=factors,panels=panels,
                paths=PATHS,methods=np.array(METHODS),weights=np.array(WEIGHTS),
                training_seeds=np.array(SEEDS),metrics=np.array(METRICS))

def compute():
    _,_,factors,panels=profiles()
    bank=shock_bank(PATHS,BASE)
    all_banks=[bank]+[shifted_bank(bank,factors[ix]) for ix in panels]
    cube=np.empty((len(all_banks),2,2,len(SEEDS),len(PATHS),len(METRICS)))
    rules=np.empty((len(all_banks),len(PATHS),len(METRICS)))
    actors=[[[load_policy(folder/f"w{w}-{s}.npz") for s in SEEDS] for w in WEIGHTS] for folder in FOLDERS]
    for i,shocks in enumerate(all_banks):
        for j in range(2):
            for k in range(2):
                for l,actor in enumerate(actors[j][k]):
                    cube[i,j,k,l]=simulate(BASE,shocks,actor)
        rules[i]=simulate(BASE,shocks,lambda obs:np.stack([rule("worst",x) for x in obs]))
        if i%10==0 or i==len(all_banks)-1:print(f"Workload panel {i}/{len(panels)}",flush=True)
    return cube,rules

def tables(cube,rules,dest):
    _,_,_,panels=profiles()
    assert cube.shape==(len(panels)+1,2,2,len(SEEDS),len(PATHS),len(METRICS))
    assert rules.shape==(len(panels)+1,len(PATHS),len(METRICS))
    assert np.isfinite(cube).all() and np.isfinite(rules).all()
    dest.mkdir(exist_ok=True,parents=True)
    c=cube.mean(-2);r=rules.mean(-2)
    summary=[];contrast=[]
    for label,m,b in [("baseline",c[0],r[0]),("icb_profiles",c[1:].mean(0),r[1:].mean(0))]:
        for k,w in enumerate(WEIGHTS):
            for j,method in enumerate(METHODS):
                for t,key in enumerate(METRICS):
                    summary.append([label,method,w,key,*interval(m[j,k,:,t]),b[t]])
                reward=m[j,k,:,0]-w*m[j,k,:,1]
                summary.append([label,method,w,"reward_pp",*interval(reward),b[0]-w*b[1]])
            for t,key in enumerate(METRICS):
                d=m[1,k,:,t]-m[0,k,:,t]
                contrast.append([label,w,key,*interval(d),*d])
            d=(m[1,k,:,0]-w*m[1,k,:,1])-(m[0,k,:,0]-w*m[0,k,:,1])
            contrast.append([label,w,"reward_pp",*interval(d),*d])
    write_csv(dest/"summary.csv",["case","method","weight","metric","mean","lo","hi","priority"],summary)
    write_csv(dest/"contrasts.csv",["case","weight","metric","mean","lo","hi",*(f"s{s}" for s in SEEDS)],contrast)

def load():
    with np.load(OUT/"outcomes.npz",allow_pickle=False) as z:
        for k,v in labels().items():np.testing.assert_array_equal(z[k],v)
        return z["outcomes"],z["priority"]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extract",type=Path)
    p.add_argument("--traces",action="store_true")
    p.add_argument("--verify",action="store_true")
    a=p.parse_args()
    if a.extract:
        if a.verify:
            with tempfile.TemporaryDirectory() as d:
                dest=Path(d)/"icb.csv";extract(a.extract,dest)
                from scripts.verify import check_table
                check_table(dest,DATA)
        else:extract(a.extract,DATA)
        return
    cube,rules=load() if a.traces else compute()
    if a.verify:
        from scripts.verify import check_table
        c,r=load();np.testing.assert_allclose(c,cube,rtol=2e-6,atol=2e-5);np.testing.assert_allclose(r,rules,rtol=2e-6,atol=2e-5)
        with tempfile.TemporaryDirectory() as d:
            tables(cube,rules,Path(d))
            for name in ("summary.csv","contrasts.csv"):check_table(Path(d)/name,OUT/name)
        print("ICB workload panels and tables verified.")
    else:
        OUT.mkdir(exist_ok=True,parents=True)
        if not a.traces:np.savez_compressed(OUT/"outcomes.npz",outcomes=cube,priority=rules,**labels())
        tables(cube,rules,OUT)

if __name__=="__main__":main()
