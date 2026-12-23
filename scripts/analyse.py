"""Rebuild every pilot estimate from complete logs. All percentages use 100 as the scale."""
from pathlib import Path
import json, re, csv
import numpy as np
from typography import FAMILY
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

cfg=json.loads(Path("configs/pilot.json").read_text())
raw=Path("results/raw")
out=Path("figures")
out.mkdir(exist_ok=True)
seeds=cfg["seeds"]
assert len(seeds)==5  # t critical for df=4
prices=cfg["price_multipliers"]
navy,teal,blue,grey,grid="#142D45","#00756C","#4455A5","#52697A","#DDE5EB"
plt.rcParams.update({"font.size":8,"font.family":FAMILY,"axes.titlesize":9,
    "axes.titleweight":"bold","axes.spines.top":False,"axes.spines.right":False,
    "axes.spines.left":False,"axes.spines.bottom":False,"xtick.major.size":0,
    "ytick.major.size":0,"axes.labelcolor":navy,"text.color":navy,"xtick.color":grey,
    "ytick.color":grey,"axes.titlecolor":navy,"pdf.fonttype":42,"svg.fonttype":"none"})

def save(fig,name):
    mpl.rcParams["svg.hashsalt"] = "BIOE70077"
    for ext in ("pdf","svg","png"):
        md={"CreationDate":None} if ext=="pdf" else {"Date":None} if ext=="svg" else {}
        fig.savefig(out/f"{name}.{ext}",dpi=220,bbox_inches="tight",pad_inches=.06,metadata=md)
        if ext=="svg":
            svg=out/f"{name}.svg"
            lines=svg.read_text(encoding="utf8").splitlines()
            svg.write_text("".join(line.rstrip() + "\n" for line in lines),encoding="utf8")
    plt.close(fig)

def ci(x):
    return np.mean(x,axis=0), np.std(x,axis=0,ddof=1)*2.776445/np.sqrt(5)

def write(name,header,rows):
    with Path(f"results/{name}.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(header.split())
        w.writerows(rows)

curves=[]
stats=[]
for seed in seeds:
    log=(raw/f"pendulum-{seed}.log").read_text()
    assert log.count("SPS:")==cfg["benchmark_steps"]//2048
    x,y=np.array(re.findall(r"global_step=(\d+), episodic_return=\[\s*([\d.]+)\]",log),float).T
    curves.append([y[(x>i)&(x<=i+4096)].mean() for i in range(0,cfg["benchmark_steps"],4096)])
    stats.append([seed,len(x),np.mean(y[:10]),np.mean(y[-10:]),int(log.split("SPS:")[-1])])
write("benchmark","seed episodes first10 last10 steps_per_second",stats)
print(stats,ci(np.array(stats)[:,3]))
fig,a=plt.subplots(figsize=(6.9,2.4))
a.grid(axis="y",color=grid,lw=.6)
u=np.arange(1,len(curves[0])+1)*4.096
for c in curves:
    a.plot(u,c,lw=.8,color=blue,alpha=.4)
mean,err=ci(curves)
a.fill_between(u,np.min(curves,axis=0),np.max(curves,axis=0),color=teal,alpha=.13,lw=0)
a.plot(u,mean,color=teal,lw=2,marker="o",ms=3,zorder=4)
a.axhline(1000,color=grey,ls=":",lw=.9)
a.set(xlabel="Environment steps (thousands)",ylabel="Episode return",xlim=(0,67))
a.set_title("InvertedPendulum-v4    /    PPO learning curves",loc="left",pad=10)
a.legend([Line2D([],[],color=blue),Line2D([],[],color=teal,lw=2)],
         ["Single seed","Mean and seed range"],loc="lower right",frameon=False)
save(fig,"01-benchmark")

metrics=["coverage","gap","minimum"]
values={}
rows=[]
reference=None
for method in ("equal","demand","ppo0","ppo2"):
    for seed in seeds if method.startswith("ppo") else [0]:
        data=[json.loads(s) for s in (raw/f"{method}-{seed}.jsonl").read_text().splitlines()]
        expected=[(p,s,t) for p in prices for s in range(*cfg["test_seeds"]) for t in range(1,cfg["horizon"]+1)]
        assert [(v["price"],v["scenario"],v["quarter"]) for v in data]==expected
        shocks=[(v["demand"],v["cost"]) for v in data]
        if reference is None: reference=shocks
        assert shocks==reference
        assert all(abs(sum(v["spend"])-cfg["budget"])<1e-6 for v in data)
        for p in prices:
            vals=np.array([[v[k] for k in metrics] for v in data if v["price"]==p]).mean(axis=0)*100
            rows.append([method,p,seed,*vals])
            values.setdefault((method,p),[]).append(vals)
write("evaluation","policy price seed coverage_pct gap_pp worst_pct",rows)
effects=[]
for p in prices:
    d=np.array(values["ppo2",p])-values["ppo0",p]
    m,h=ci(d)
    for k,mu,half in zip(metrics,m,h):
        effects.append([p,k,mu,mu-half,mu+half])
write("paired","price metric difference_pp low95 high95",effects)
print(effects)
fig,axes=plt.subplots(1,3,figsize=(7.05,2.75))
fig.subplots_adjust(wspace=.38,left=.13,bottom=.26,top=.76)
for j,(a,title) in enumerate(zip(axes,["a   Total coverage","b   Access gap","c   Lowest access"])):
    a.set_title(title,loc="left",pad=10)
    a.grid(axis="x",color=grid,lw=.6)
    a.set_axisbelow(True)
    for h,p in enumerate(prices):
        for i,(method,color,marker) in enumerate(zip(["equal","demand","ppo0","ppo2"],[grey,grey,blue,teal],["|","D","s","o"])):
            v=np.array(values[method,p])[:,j]
            y=h*5+i
            if len(v)>1:
                mu,half=ci(v)
                a.errorbar(mu,y,xerr=half,fmt=marker,ms=4.5,color=color,capsize=2,lw=1.25)
            else:
                a.plot(v,[y],marker=marker,color=color,ms=5)
    a.axhline(4,lw=.7,color=grid)
    a.set(ylim=(8.7,-.7),xlabel="Percentage points" if j==1 else "Demand served (%)")
    a.set_yticks([0,1,2,3,5,6,7,8],["Equal","Demand","PPO","Equity PPO"]*2 if j==0 else [""]*8)
    a.locator_params(axis="x",nbins=4)
    a.margins(x=.12)
for y,label in [(1.5,"Base price"),(6.5,"Price +25%")]:
    axes[0].text(-.66,y,label,transform=axes[0].get_yaxis_transform(),ha="center",va="center",
                 rotation=90,weight="bold",fontsize=7.5)
save(fig,"02-access")


# Trace the mechanism in the common, unstressed test set.
fig,axes=plt.subplots(2,2,figsize=(7.05,3.8),sharex=True,sharey="row")
fig.subplots_adjust(hspace=.28,wspace=.09)
q=np.arange(1,21)
colors=["#344B78","#31838C","#CA6E32","#8362A1"]
details=[]
for col,method in enumerate(["ppo0","ppo2"]):
    traces=[]
    for seed in seeds:
        data=[json.loads(s) for s in (raw/f"{method}-{seed}.jsonl").read_text().splitlines()]
        traces.append(np.array([[v["spend"],v["access"]] for v in data if v["price"]==1]).reshape(-1,20,2,4).mean(0))
    arr=np.array(traces)*100
    arr[:,:,0,:]/=cfg["budget"]
    assert np.allclose(arr[:,:,0,:].sum(-1),100)
    m,h=ci(arr)
    a,b=axes[:,col]
    a.set_title(["Standard PPO","Equity-aware PPO"][col],loc="left")
    a.stackplot(q,m[:,0,:].T,colors=colors)
    a.set_ylim(0,100)
    a.set_xlim(1,20)
    for i,label in enumerate("ABCD"):
        y=m[:,1,i]
        e=h[:,1,i]
        b.fill_between(q,y-e,y+e,color=colors[i],alpha=.14,lw=0)
        b.plot(q,y,color=colors[i],lw=1.45,ls=["-","--","-.",":"][i])
        for k in range(20):
            details.append([method,label,k+1,m[k,0,i],h[k,0,i],y[k],e[k]])
    b.grid(axis="y",lw=.55,color=grid)
    b.set_xticks([1,5,10,15,20])
    b.set_xlabel("Quarter")
axes[0,0].set_ylabel("Capital share (%)")
axes[1,0].set_ylabel("Demand served (%)")
fig.legend(axes[1,0].lines,["Region "+i for i in "ABCD"],loc="upper center",bbox_to_anchor=(.52,1.07),ncol=4,frameon=False)
write("trajectory","policy region quarter share_pct share_half95 access_pct access_half95",details)
save(fig,"03-mechanism")
