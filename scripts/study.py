"""Tables and figures for the second, held-out study. No training required."""
import argparse
import csv
import json
import re
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

cfg = json.loads(Path("configs/study.json").read_text())
dest = Path("results/study")
raw = dest / "raw"
figs = Path("figures/study")
figs.mkdir(exist_ok=True, parents=True)
seeds, prices = cfg["seeds"], cfg["price_multipliers"]
navy,muted,teal,purple,orange,grey = "#1B3244","#546C7C","#00776F","#564F9C","#BC5823","#DCE5EA"
mpl.rcParams.update({"font.size":8,"font.family":"DejaVu Sans","axes.spines.top":False,
    "axes.spines.right":False,"axes.spines.left":False,"axes.spines.bottom":False,
    "xtick.major.size":0,"ytick.major.size":0,"xtick.color":muted,"ytick.color":navy,
    "text.color":navy,"axes.labelcolor":navy,"axes.titlecolor":navy,"axes.titleweight":"bold",
    "axes.titlesize":9,"axes.axisbelow":True,"pdf.fonttype":42,"svg.fonttype":"none"})

def write(file, names, rows):
    with (dest/file).open("w",newline="") as f:
        out = csv.writer(f,lineterminator="\n")
        out.writerow(names.split())
        out.writerows(rows)


def export(fig,name):
    for ext in ("pdf","svg","png"):
        fig.savefig(figs/f"{name}.{ext}",dpi=200,bbox_inches="tight",pad_inches=.04)
    plt.close(fig)


def ci(arr):
    assert len(arr)==5
    mean = np.mean(arr,axis=0)
    half = np.std(arr,axis=0,ddof=1)*2.776445105/np.sqrt(5)
    return mean,mean-half,mean+half


def verify_run(stem,seed,env,steps):
    rec = json.loads((raw/f"{stem}.json").read_text())
    a = rec["args"]
    assert rec["config"]==cfg and rec["steps"]==steps
    assert a["seed"]==seed and a["env_id"]==env and not a["cuda"]
    assert (a["num_steps"],a["minibatch_size"],a["update_epochs"])==(2048,64,10)
    assert (a["learning_rate"],a["gamma"],a["gae_lambda"],a["clip_coef"])==(.0003,.99,.95,.2)
    log = (raw/f"{stem}.log").read_text()
    assert log.count("SPS:")==steps//2048
    return log,rec["elapsed_s"],rec["peak_or_end_mib"]


def benchmark():
    rows, curves = [],[]
    n = cfg["benchmark_steps"]
    window = cfg["end_window"]
    ends = np.arange(4096,n+1,4096)
    for seed in seeds:
        log,elapsed,peak = verify_run(f"pendulum-{seed}",seed,cfg["env"],n)
        x,y = np.array(re.findall(r"global_step=(\d+), episodic_return=\[\s*([\d.]+)\]",log),float).T
        assert len(y)>=window*2 and n-1000<=x[-1]<=n
        np.testing.assert_array_equal(x,y.cumsum())
        curves.append([y[(x>i-4096)&(x<=i)].mean() for i in ends])
        rows.append([seed,len(y),y[:window].mean(),y[-window:].mean(),elapsed,peak])
    write("replication.csv","seed episodes first100 last100 elapsed_s peak_mib",rows)
    print("Endpoint by seed",np.array(rows)[:,3],"mean and CI",ci(np.array(rows)[:,3]))
    ref = np.loadtxt(dest/"figure3_reference.csv",delimiter=",",skiprows=1)
    t,z = ref[ref[:,0]<=n].T
    curves = np.array(curves)
    comparison = []
    for step,point in zip(t,z):
        comparison.append([int(step),int(point),*ci(curves[:,ends==step].ravel())])
    write("landmarks.csv","step paper_approx local_mean low95 high95",comparison)
    print(comparison)
    fig,ax = plt.subplots(1,2,figsize=(6.9,2.15),gridspec_kw={"width_ratios":[2.2,1]})
    fig.subplots_adjust(wspace=.32)
    a,b = ax
    a.set_title("a   Clipped PPO",loc="left",pad=9)
    a.grid(axis="y",color=grey,lw=.6)
    a.plot(ends/1000,curves.T,color=purple,alpha=.35,lw=.7)
    a.plot(ends/1000,curves.mean(0),color=teal,lw=1.7,label="Local mean")
    a.scatter(t/1000,z,marker="D",s=20,color=orange,label="Paper, Fig. 3",zorder=5)
    a.set(xlim=(0,136),ylim=(0,1070),xlabel="Training steps (thousands)",ylabel="Episode return",
          xticks=[0,32,64,96,128],yticks=[0,250,500,750,1000])
    a.legend(loc="lower right",frameon=False,fontsize=7)
    b.set_title("b   Final 100 episodes",loc="left",pad=9)
    b.grid(axis="x",color=grey,lw=.6)
    b.axvline(cfg["threshold"],color=muted,ls=":",lw=.9)
    for i,row in enumerate(rows):
        v=row[3]
        b.plot([0,v],[i,i],color=grey,lw=3)
        b.scatter(v,i,color=teal,s=18,zorder=3)
        b.text(v-48 if v>440 else v+48,i,f"{v:.1f}",va="center",
               ha="right" if v>440 else "left",fontsize=7.5,
               bbox=dict(facecolor="white",edgecolor="none",pad=.2))
    b.set(xlim=(0,1070),ylim=(4.5,-.5),yticks=range(5),yticklabels=[f"Seed {s}" for s in seeds],
          xlabel="Mean return",xticks=[0,500,1000])
    export(fig,"replication")


if __name__ == "__main__":
    benchmark()
