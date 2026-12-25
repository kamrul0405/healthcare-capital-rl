"""Frozen synthetic tests and chronological multi-modality ICB workload replay."""
import argparse
import csv
import json
from pathlib import Path
import tempfile
import numpy as np
from .stress import BASE,METRICS,SEEDS,shock_bank,simulate,interval,write_csv
from .investment import load_policy,rule

ROOT=Path(__file__).resolve().parents[1]
SPEC=json.loads((ROOT/"configs/forward.json").read_text())
OUT=ROOT/"results/forward"
PATHS=np.arange(*SPEC["paths"])
SYN_PATHS=np.arange(*SPEC["synthetic_paths"])
METHODS=["standard","range","randomised_range","minimum"]
ALL_METRICS=METRICS+["range_reward_pp","minimum_reward_pp"]
REGIMES=["original","pressure_ranked"]
WINDOWS=["2024-25","2025-26"]
SYN_CASES=[dict(BASE),dict(BASE,growth=.009,demand_sd=.11,capacity=[78,62,52.9,101.7])]
SYN_NAMES=["base","capacity_shift"]
CFG=dict(BASE,steps=SPEC["steps"],weights=[0,.25],seeds=SEEDS)

def records():
    rows=[]
    for s in SEEDS:
        stem=f"minimum-{s}";path=ROOT/"results/minimum/raw"
        r=json.loads((path/f"{stem}.json").read_text())
        assert r["steps"]==SPEC["steps"] and r["config"]==CFG and r["min_weight"]==SPEC["min_weight"]
        assert (path/f"{stem}.log").read_text().count("SPS:")==SPEC["steps"]//2048
        rows.append([s,r["elapsed_s"],r["peak_or_end_mib"],r["steps"]])
    return rows

def profiles():
    with (ROOT/"data/forward_icb.csv").open(encoding="utf8") as f:data=list(csv.DictReader(f))
    with (ROOT/"data/forward_sources.csv").open(encoding="utf8") as f: periods=[r["period"] for r in csv.DictReader(f)]
    assert len(periods)==36 and len(set(periods))==36
    index={(r["modality"],r["icb_code"],r["period"]):r for r in data}
    assert len(index)==len(data)
    allcodes=sorted({r["icb_code"] for r in data})
    codes=[c for c in allcodes if all((m,c,p) in index and int(index[m,c,p]["activity"])>0 for m in SPEC["tests"] for p in periods)]
    if len(codes)<4:raise ValueError("Too few complete common ICBs")
    omitted=sorted(set(allcodes)-set(codes))
    print(f"Complete ICBs: {len(codes)}; omitted: {omitted}",flush=True)
    activity=np.array([[[int(index[m,c,p]["activity"]) for p in periods] for c in codes] for m in SPEC["tests"]])
    waits=np.array([[[int(index[m,c,p]["waitlist"]) for p in periods] for c in codes] for m in SPEC["tests"]])
    quarter=activity.reshape(len(SPEC["tests"]),len(codes),12,3).sum(-1)
    norm=quarter[:,:,:4].mean(-1,keepdims=True)
    factors=quarter/norm
    pressure=waits[:,:,11]/quarter[:,:,3]
    panels=(np.arange(len(codes))[:,None]+np.arange(4)[None,:])%len(codes)
    return np.array(codes),activity,waits,quarter,factors,pressure,panels

def initial_capacity(pressure):
    ratios=np.array(BASE["capacity"])/np.array(BASE["demand"])
    out=np.empty(4)
    out[np.argsort(pressure,kind="stable")]=np.sort(ratios)[::-1]
    return out*np.array(BASE["demand"])

def with_scores(v):
    return np.concatenate([v,(v[...,0]-.25*v[...,1])[...,None],(v[...,0]+.25*v[...,2])[...,None]],axis=-1)

def chronological(shocks,factors,capacity,actor):
    # Factors: four regions x nine quarters (q0: Jan-Mar 2024).
    # The actor observes current demand; next quarter is withheld until after purchase.
    growth=np.asarray(factors).T
    demand=np.array(BASE["demand"])[None,None,:]*growth[None,:,:]*np.exp(BASE["demand_sd"]*shocks[:,:9,0,:])
    cost=np.array(BASE["unit_price"])[None,None,:]*np.exp(BASE["price_sd"]*shocks[:,:9,1,:])
    n=len(shocks);cap=np.broadcast_to(np.array(capacity),(n,4)).copy()
    vals=[]
    for q in range(8):
        obs=np.column_stack((cap,demand[:,q],cost[:,q],np.full(n,q/BASE["horizon"]))).astype("f")
        a=np.asarray(actor(obs),dtype=float)
        assert a.shape==(n,4) and np.isfinite(a).all()
        f=np.exp(2*np.clip(a,-1,1))
        spend=BASE["budget"]*f/f.sum(1,keepdims=True)
        np.testing.assert_allclose(spend.sum(1),BASE["budget"])
        cap=cap*(1-BASE["depreciation"])+spend/cost[:,q]
        served=np.minimum(cap,demand[:,q+1]);access=served/demand[:,q+1]
        vals.append(np.column_stack((100*served.sum(1)/demand[:,q+1].sum(1),100*np.ptp(access,axis=1),
            100*access.min(1),served.sum(1),100*(access.min(1)<.5))))
    v=np.stack(vals,axis=1)
    v=v.reshape(n,2,4,len(METRICS)).mean(2);v[...,3]*=4
    return with_scores(v)

def actors():
    return [[load_policy(ROOT/"results/budget/raw"/f"w0-{s}.npz") for s in SEEDS],
            [load_policy(ROOT/"results/budget/raw"/f"w0.25-{s}.npz") for s in SEEDS],
            [load_policy(ROOT/"results/randomisation/raw"/f"w0.25-{s}.npz") for s in SEEDS],
            [load_policy(ROOT/"results/minimum/raw"/f"minimum-{s}.npz") for s in SEEDS]]

def priority(obs):return np.stack([rule("worst",x) for x in obs])

def compute():
    codes,_,_,_,factors,pressure,panels=profiles()
    models=actors();bank=shock_bank(PATHS,BASE);syn=shock_bank(SYN_PATHS,BASE)
    cube=np.empty((len(SPEC["tests"]),2,len(panels),len(METHODS),len(SEEDS),len(PATHS),2,len(ALL_METRICS)))
    rule_cube=np.empty((len(SPEC["tests"]),2,len(panels),len(PATHS),2,len(ALL_METRICS)))
    for m,modality in enumerate(SPEC["tests"]):
        for i,ix in enumerate(panels):
            f=factors[m,ix,3:] # Jan-Mar 2024 through Jan-Mar 2026
            for r,cap in enumerate([BASE["capacity"],initial_capacity(pressure[m,ix])]):
                rule_cube[m,r,i]=chronological(bank,f,cap,priority)
                for k,group in enumerate(models):
                    for l,a in enumerate(group):cube[m,r,i,k,l]=chronological(bank,f,cap,a)
            if i%10==0 or i==len(panels)-1:print(modality,f"panel {i+1}/{len(panels)}",flush=True)
    scube=np.empty((2,len(METHODS),len(SEEDS),len(SYN_PATHS),len(ALL_METRICS)))
    srule=np.empty((2,len(SYN_PATHS),len(ALL_METRICS)))
    for i,cfg in enumerate(SYN_CASES):
        srule[i]=with_scores(simulate(cfg,syn,priority))
        for k,group in enumerate(models):
            for l,a in enumerate(group):scube[i,k,l]=with_scores(simulate(cfg,syn,a))
    return cube,rule_cube,scube,srule

def labels():
    codes,activity,waits,quarter,factors,pressure,panels=profiles()
    return dict(codes=codes,activity=activity,waits=waits,quarter=quarter,factors=factors,pressure=pressure,panels=panels,paths=PATHS,synthetic_paths=SYN_PATHS,
                modalities=np.array(SPEC["tests"]),regimes=np.array(REGIMES),windows=np.array(WINDOWS),methods=np.array(METHODS),training_seeds=np.array(SEEDS),metrics=np.array(ALL_METRICS),synthetic_cases=np.array(SYN_NAMES))

def validate(c,r,s,t):
    n=len(profiles()[-1])
    assert c.shape==(len(SPEC["tests"]),2,n,len(METHODS),len(SEEDS),len(PATHS),2,len(ALL_METRICS))
    assert r.shape==(len(SPEC["tests"]),2,n,len(PATHS),2,len(ALL_METRICS))
    assert s.shape==(2,len(METHODS),len(SEEDS),len(SYN_PATHS),len(ALL_METRICS))
    assert t.shape==(2,len(SYN_PATHS),len(ALL_METRICS))
    for x in (c,r,s,t):
        assert np.isfinite(x).all() and (x[...,2]<=x[...,0]+1e-7).all()
        np.testing.assert_allclose(x[...,5],x[...,0]-.25*x[...,1],atol=1e-9)
        np.testing.assert_allclose(x[...,6],x[...,0]+.25*x[...,2],atol=1e-9)

def tables(c,r,s,t,dest):
    validate(c,r,s,t);dest.mkdir(parents=True,exist_ok=True)
    # Mean paths then panels, leaving paired training seed effects.
    m=c.mean(5).mean(2);rb=r.mean(3).mean(2)
    summary=[];delta=[];syn=[]
    for i,mod in enumerate(SPEC["tests"]):
        for j,reg in enumerate(REGIMES):
            for w,win in enumerate(WINDOWS):
                for k,method in enumerate(METHODS):
                    for l,key in enumerate(ALL_METRICS):
                        v=m[i,j,k,:,w,l];q=rb[i,j,w,l]
                        summary.append([mod,reg,win,method,key,*interval(v),q])
                        d=v-m[i,j,1,:,w,l]
                        delta.append([mod,reg,win,method,key,*interval(d),*d])
    for i,name in enumerate(SYN_NAMES):
        for k,method in enumerate(METHODS):
            for l,key in enumerate(ALL_METRICS):
                v=s[i,k,:,:,l].mean(1);q=t[i,:,l].mean()
                d=v-s[i,1,:,:,l].mean(1)
                syn.append([name,method,key,*interval(v),q,*interval(d),*d])
    cols=["mean","lo","hi"];seedcols=[f"s{x}" for x in SEEDS]
    write_csv(dest/"summary.csv",["modality","regime","window","method","metric",*cols,"priority"],summary)
    write_csv(dest/"contrasts.csv",["modality","regime","window","method","metric",*cols,*seedcols],delta)
    write_csv(dest/"synthetic.csv",["case","method","metric",*cols,"priority","delta","delta_lo","delta_hi",*seedcols],syn)
    write_csv(dest/"compute.csv",["seed","seconds","peak_mib","steps"],records())

def load():
    with np.load(OUT/"outcomes.npz",allow_pickle=False) as z:
        for k,v in labels().items():np.testing.assert_array_equal(z[k],v)
        return tuple(z[k] for k in ("outcomes","priority","synthetic","synthetic_priority"))

def main():
    p=argparse.ArgumentParser();p.add_argument("--traces",action="store_true");p.add_argument("--verify",action="store_true");a=p.parse_args()
    vals=load() if a.traces else compute()
    if a.verify:
        from scripts.verify import check_table
        for x,y in zip(vals,load()):np.testing.assert_allclose(x,y,rtol=2e-6,atol=2e-5)
        with tempfile.TemporaryDirectory() as d:
            tables(*vals,Path(d))
            for name in ("summary.csv","contrasts.csv","synthetic.csv","compute.csv"):check_table(Path(d)/name,OUT/name)
        print("Forward ICB and minimum-objective evidence verified.")
    else:
        OUT.mkdir(exist_ok=True,parents=True)
        if not a.traces:np.savez_compressed(OUT/"outcomes.npz",**dict(zip(("outcomes","priority","synthetic","synthetic_priority"),vals)),**labels())
        tables(*vals,OUT)

if __name__=="__main__":main()
