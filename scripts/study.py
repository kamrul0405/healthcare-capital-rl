"""Tables and figures for the second, held-out study. No training required."""
import argparse
import csv
import json
import re
from pathlib import Path
import numpy as np
from typography import FAMILY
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
mpl.rcParams.update({"font.size":8,"font.family":FAMILY,"axes.spines.top":False,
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
    mpl.rcParams["svg.hashsalt"] = "BIOE70077"
    for ext in ("pdf","svg","png"):
        md={"CreationDate":None} if ext=="pdf" else {"Date":None} if ext=="svg" else {}
        fig.savefig(figs/f"{name}.{ext}",dpi=200,bbox_inches="tight",pad_inches=.04,metadata=md)
        if ext=="svg":
            svg=figs/f"{name}.svg"
            lines=svg.read_text(encoding="utf8").splitlines()
            svg.write_text("".join(line.rstrip() + "\n" for line in lines),encoding="utf8")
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
        b.text(v-150 if v>440 else v+48,i,f"{v:.2f}",va="center",
               ha="right" if v>440 else "left",fontsize=7,
               bbox=dict(facecolor="white",edgecolor="none",pad=.2))
    b.set(xlim=(0,1070),ylim=(4.5,-.5),yticks=range(5),yticklabels=[f"Seed {s}" for s in seeds],
          xlabel="Mean return",xticks=[0,500,1000])
    export(fig,"replication")



methods = ["equal","demand","shortfall","worst","w0","w0.25","w2"]
labels = ["Equal","Demand","Shortfall","Lowest first","PPO  0","PPO  0.25","PPO  2"]
names = ["coverage","gap","worst","best","output_per_capital"]
scenarios = ["base","higher","activity"]


def health():
    costs, rows, detail, effects, regional = [],[],[],[],[]
    measures = {}
    for method in methods:
        train = method in {"w0","w0.25","w2"}
        for seed in (seeds if train else [0]):
            stem = f"{method}-{seed}"
            if train:
                env = "Invest"+stem.replace(".","p").replace("-","s")+"-v0"
                _,seconds,mib = verify_run(stem,seed,env,cfg["steps"])
                costs.append([method,seed,seconds,mib])
            for scenario in scenarios:
                folder = raw/"activity" if scenario=="activity" else raw
                idx = int(scenario=="higher")
                with np.load(folder/"shocks.npz") as shocks:
                    np.testing.assert_array_equal(shocks["seeds"],np.arange(*cfg["test_seeds"]))
                    price = shocks["price"][idx]
                    demand = shocks["demand"][idx]
                    np.testing.assert_array_equal(demand[:,:-1],shocks["known_demand"][idx,:,1:])
                with np.load(folder/f"eval-{stem}.npz") as data:
                    cap,spend,before = [data[k][idx] for k in ("capacity","spend","before")]
                assert cap.shape==demand.shape==(128,20,4)
                np.testing.assert_array_equal(before[:,1:],cap[:,:-1])
                np.testing.assert_allclose(before[:,0]-np.array(cfg["capacity"]),0)
                np.testing.assert_allclose(spend.sum(-1),cfg["budget"])
                np.testing.assert_allclose(cap,before*(1-cfg["depreciation"])+spend/price)
                assert (spend>0).all() and (spend.max(-1)/spend.min(-1)<=np.exp(4)+1e-7).all()
                served = np.minimum(cap,demand)
                rate = 100*served/demand
                share = 100*spend/cfg["budget"]
                metrics = np.stack([100*served.sum(-1)/demand.sum(-1),np.ptp(rate,axis=-1),
                                    rate.min(-1),rate.max(-1),served.sum(-1)/cfg["budget"]],axis=-1)
                vec = metrics.mean(axis=(0,1))
                rows.append([scenario,method,seed,*vec])
                measures.setdefault((scenario,method),[]).append(vec)
                if scenario=="base":
                    regional.append([method,seed,*rate.mean((0,1)),*share.mean((0,1))])
                    for t,(access,allocation) in enumerate(zip(rate.mean(0),share.mean(0)),1):
                        detail.append([method,seed,t,*access,*allocation])
    with np.load(raw/"shocks.npz") as b, np.load(raw/"activity"/"shocks.npz") as a:
        np.testing.assert_array_equal(b["demand"][0],b["demand"][1])
        np.testing.assert_allclose(b["price"][1],1.25*b["price"][0])
        np.testing.assert_array_equal(a["price"][0],b["price"][0])
        q=np.loadtxt("data/echo.csv",delimiter=",",skiprows=1,usecols=2).reshape(4,3).sum(1)
        np.testing.assert_allclose(a["demand"][0],b["demand"][0]*np.tile(q/q.mean(),5)[None,:,None])
    contrasts=[]
    for scenario in scenarios:
        delta=np.array(measures[scenario,"w0.25"])-np.array(measures[scenario,"worst"])
        for j,key in enumerate(names):
            contrasts.append([scenario,key,*ci(delta[:,j])])
    write("priority.csv","scenario metric moderate_minus_priority low95 high95",contrasts)
    write("compute.csv","method seed seconds peak_mib",costs)
    write("outcomes.csv","scenario method seed "+" ".join(names),rows)
    write("regions.csv","method seed access_A access_B access_C access_D share_A share_B share_C share_D",regional)
    write("quarterly.csv","method seed quarter access_A access_B access_C access_D share_A share_B share_C share_D",detail)
    summary=[]
    for (scenario,method),items in measures.items():
        x=np.array(items)
        for j,key in enumerate(names):
            summary.append([scenario,method,key,*(ci(x[:,j]) if len(x)>1 else (x[0,j],"",""))])
        if method!="w0":
            # Positive values mean a benefit on every labelled outcome.
            delta=(x-np.array(measures[scenario,"w0"]))*[1,-1,1,1,1]
            for j,key in enumerate(names):
                effects.append([scenario,method,key,*ci(delta[:,j])])
    write("summary.csv","scenario method metric mean lower upper",summary)
    write("effects.csv","scenario method metric benefit low95 high95",effects)
    print("Health training seconds, peak MiB",np.array([c[2:] for c in costs]).min(0),
          np.array([c[2:] for c in costs]).max(0))
    for row in effects:
        if row[1]=="w0.25" and row[2] in names[:3]:
            print(row)
    plot_effects(measures)
    plot_allocation(regional)


def plot_effects(values):
    fig,axes=plt.subplots(1,3,figsize=(6.94,2.65))
    fig.subplots_adjust(wspace=.22)
    for i,(ax,title) in enumerate(zip(axes,["a   Gap reduction","b   Coverage cost","c   Lowest access gain"])):
        j=[1,0,2][i]
        ax.set_title(title,pad=11,loc="left")
        ax.axvline(0,color=grey,lw=1)
        if i<2:
            ax.axvline([5,1][i],ls=":",color=muted,lw=1)
        for k,sc in enumerate(scenarios):
            for n,(m,color,sym) in enumerate(zip(["w0.25","w2"],[teal,purple],["o","s"])):
                effect=(np.array(values[sc,m])-values[sc,"w0"])[:,j]*[-1,-1,1][i]
                mu,lo,hi=ci(effect)
                y=3*k+n
                ax.errorbar(mu,y,xerr=hi-mu,fmt=sym,color=color,capsize=2,lw=1.3,ms=4.5)
            if k<2:
                ax.axhline(k*3+2,lw=.6,color=grey)
        ax.set_yticks([.5,3.5,6.5],["Base","Price +25%","Activity"] if not i else [""]*3)
        ax.set_ylim(7.65,-.65)
        ax.set_xticks([[0,5,10,15],[0,0.5,1],[0,5,10]][i])
        ax.set_xlabel("Percentage points")
        ax.margins(x=.12)
    handles=[Line2D([],[],color=c,marker=m,ls="none",ms=5) for c,m in [(teal,"o"),(purple,"s")]]
    handles.append(Line2D([],[],color=muted,ls=":"))
    fig.legend(handles,["Weight 0.25","Weight 2","Decision threshold"],ncol=3,
               loc="lower center",bbox_to_anchor=(.5,-.17),frameon=False)
    export(fig,"effects")


def plot_allocation(rows):
    fig,axes=plt.subplots(1,2,figsize=(6.85,2.75))
    fig.subplots_adjust(wspace=.18)
    for k,(ax,title) in enumerate(zip(axes,["a   Capital share (%)","b   Demand served (%)"])):
        table=np.array([np.mean([x[2:] for x in rows if x[0]==m],axis=0) for m in methods])
        a=table[:,4:] if k==0 else table[:,:4]
        widths=np.array([np.std([x[2:] for x in rows if x[0]==m],axis=0,ddof=1)*2.776445105/np.sqrt(5)
                         if m in ("w0","w0.25","w2") else np.zeros(8) for m in methods])
        h=widths[:,4:] if k==0 else widths[:,:4]
        from matplotlib.colors import LinearSegmentedColormap
        palette=LinearSegmentedColormap.from_list("range",["#F3F7F9","#B5DDD6","#36988F","#004643"])
        lower,upper=[(0,85),(55,100)][k]
        ax.imshow(a,cmap=palette,vmin=lower,vmax=upper,aspect="auto",interpolation="nearest")
        for (y,x),value in np.ndenumerate(a):
            label=f"{value:.1f}" if y<4 else f"{value:.1f} ± {h[y,x]:.1f}"
            ax.text(x,y,label,ha="center",va="center",fontsize=7.0,
                    color="white" if (value-lower)/(upper-lower)>.63 else navy)
        ax.set_title(title,pad=10,loc="left")
        ax.set_xticks(range(4),list("ABCD"))
        ax.xaxis.tick_top()
        ax.set_yticks(range(7),labels if not k else [""]*7)
        ax.axhline(3.5,lw=2,color="white")
    export(fig,"allocation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-only",action="store_true")
    args=parser.parse_args()
    benchmark()
    if not args.benchmark_only:
        health()


