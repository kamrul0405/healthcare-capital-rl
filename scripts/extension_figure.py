"""Publication figures for the examiner-response controls, using recorded results."""
import argparse
import csv
import re
from pathlib import Path
import tempfile
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from typography import FAMILY

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"figures/extension"
BLUE="#4059A4"; TEAL="#00796F"; RUST="#BC4B24"; INK="#243649"; GRID="#D9E3E8"
plt.rcParams.update({
    "font.family":FAMILY,"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
    "axes.spines.left":False,"axes.spines.bottom":False,"axes.axisbelow":True,
    "axes.labelcolor":INK,"text.color":INK,"xtick.color":INK,"ytick.color":INK,
    "pdf.fonttype":42,"svg.fonttype":"none","svg.hashsalt":"EquityPPO-extension",
})


def read(path):
    with (ROOT/path).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def save(fig,dest,name):
    dest.mkdir(parents=True,exist_ok=True)
    for ext in ("pdf","png","svg"):
        md={"CreationDate":None} if ext=="pdf" else {"Date":None} if ext=="svg" else {}
        fig.savefig(dest/f"{name}.{ext}",dpi=320,metadata=md)
    svg=dest/f"{name}.svg"
    svg.write_text("".join(s.rstrip()+"\n" for s in svg.read_text(encoding="utf8").splitlines()),encoding="utf8")
    plt.close(fig)


def comparator(dest):
    rows=read("results/study/summary.csv")
    plan=read("results/planning/comparison.csv")
    fig, (a,b)=plt.subplots(1,2,figsize=(7.1,3.3))
    fig.subplots_adjust(left=.10,right=.97,bottom=.24,top=.83,wspace=.56)
    def pt(method,metric):
        r=next(x for x in rows if x["scenario"]=="base" and x["method"]==method and x["metric"]==metric)
        return float(r["mean"]), float(r["lower"] or r["mean"]), float(r["upper"] or r["mean"])
    # Show the measured trade-off rather than claim a continuous Pareto frontier.
    labels={"equal":"Equal","demand":"Demand","shortfall":"Shortfall","worst":"Priority"}
    for method,label in labels.items():
        x=pt(method,"gap")[0]; y=pt(method,"coverage")[0]
        a.scatter(x,y,color="#8A949E",s=20,marker="D")
        off={"equal":(-4,-11),"demand":(4,6),"shortfall":(3,5),"worst":(12,-1)}[method]
        a.annotate(label,(x,y),xytext=off,textcoords="offset points",fontsize=7,color="#59656F")
    for w in (0,.25,2):
        m=f"w{w}"; x,xlo,xhi=pt(m,"gap"); y,ylo,yhi=pt(m,"coverage")
        a.errorbar(x,y,xerr=[[x-xlo],[xhi-x]],yerr=[[y-ylo],[yhi-y]],fmt="o",
                   color=TEAL,capsize=2,lw=1.0,label="PPO" if w==0 else None)
        a.annotate(str(w),(x,y),xytext={0:(-8,-13),.25:(9,-12),2:(-17,-13)}[w],textcoords="offset points",fontsize=7,color=TEAL)
        p=lambda key:float(next(r for r in plan if r["scenario"]=="main" and float(r["weight"])==w and r["metric"]==key)["planner"])
        px,py=p("gap_pp"),p("coverage_pp")
        a.scatter(px,py,color=BLUE,marker="s",s=25,label="Planner" if w==0 else None)
        a.annotate(str(w),(px,py),xytext={0:(3,-9),.25:(-13,9),2:(-20,1)}[w],textcoords="offset points",fontsize=7,color=BLUE)
    a.set(xlabel="Regional gap (pp; smaller is better)",ylabel="Coverage (%; higher is better)")
    a.set_title("a  Observed coverage–equity trade-off",loc="left",fontsize=10,color=TEAL,weight="bold")
    a.grid(color=GRID,lw=.5)
    a.legend(loc="upper left",frameon=False,fontsize=7,ncol=2)
    # Moderate PPO minus model-based planner by stress case.
    names=["main","holdout","growth","volatility","budget","capacity","joint"]
    labels_b=["Main","Fresh","Growth","Volatility","Budget cut","Capacity loss","Combined"]
    for metric,marker,col,sign,label,off in [
        ("coverage_pp","o",TEAL,1,"Coverage gain",-.13),
        ("gap_pp","s",BLUE,-1,"Gap reduction",.13)]:
        points=[next(r for r in plan if r["scenario"]==name and float(r["weight"])==.25 and r["metric"]==metric) for name in names]
        vals=sign*np.array([float(r["ppo_minus_planner"]) for r in points])
        lim=sign*np.array([[float(r["lo"]),float(r["hi"])] for r in points])
        low,high=lim.min(1),lim.max(1)
        b.errorbar(vals,np.arange(len(names))+off,xerr=np.stack((vals-low,high-vals)),
                   fmt=marker,color=col,lw=1,capsize=2,ms=3.8,label=label)
    b.axvline(0,color="#82909C",lw=.7)
    b.set_yticks(np.arange(len(names)),labels_b);b.invert_yaxis()
    b.set_xlabel("PPO benefit vs planner (pp)")
    b.set_title("b  Moderate PPO vs planner",loc="left",fontsize=10,color=TEAL,weight="bold")
    b.legend(frameon=False,fontsize=7,loc="upper center",bbox_to_anchor=(.5,-.20),ncol=2)
    b.grid(axis="x",color=GRID,lw=.5)
    for ax in (a,b): ax.tick_params(length=0,pad=3)
    fig.text(.10,.92,"Independent model-based control",fontsize=16,weight="bold")
    fig.text(.10,.025,"Intervals: five paired PPO seeds, fixed matched paths. Rule and planner points are deterministic conditional on paths.",fontsize=7)
    save(fig,dest,"planning")


def budget(dest):
    rows=read("results/budget/summary.csv")
    fig,ax=plt.subplots(2,2,figsize=(7.1,4.5))
    fig.subplots_adjust(left=.11,right=.94,top=.79,bottom=.15,hspace=.60,wspace=.43)
    for j,w in enumerate((0,.25)):
        a=ax[0,j]
        for steps,col,folder in [(65536,BLUE,"results/study/raw"),(98304,TEAL,"results/budget/raw")]:
            series=[]
            for seed in range(11,16):
                log=(ROOT/f"{folder}/w{w}-{seed}.log").read_text()
                values=[(int(x),float(y)) for x,y in re.findall(r"global_step=(\d+), episodic_return=\[([-\d.eE+]+)\]",log)]
                e=np.array(values)
                bins=np.arange(8192,steps+1,8192)
                series.append([e[(e[:,0]>s-8192)&(e[:,0]<=s),1].mean()/20 for s in bins])
            v=np.array(series);mu=v.mean(0)
            a.fill_between(bins/1000,v.min(0),v.max(0),color=col,alpha=.13)
            a.plot(bins/1000,mu,color=col,lw=1.6,label=f"{steps:,} steps")
        a.set_title(f"{'a' if j==0 else 'b'}  Learning: w = {w}",loc="left",color=TEAL,weight="bold",fontsize=10)
        a.set_xlabel("Environment steps (thousands)")
        a.set_ylabel("Raw reward / quarter")
        a.grid(color=GRID,lw=.5);a.legend(frameon=False,fontsize=7)
    for i,metric in enumerate(("coverage_pp","gap_pp")):
        a=ax[1,i]
        for w,col,mark,off in [(0,BLUE,"s",-0.09),(.25,TEAL,"o",.09)]:
            selected=[next(r for r in rows if int(r["steps"])==steps and float(r["weight"])==w and r["metric"]==metric) for steps in (65536,98304)]
            mean=np.array([float(r["mean"]) for r in selected])
            lo=np.array([float(r["lo"]) for r in selected]);hi=np.array([float(r["hi"]) for r in selected])
            a.errorbar(np.arange(2)+off,mean,yerr=np.stack((mean-lo,hi-mean)),fmt=mark+"-",color=col,
                       capsize=3,lw=1.4,label=f"w = {w}")
        a.set_xticks([0,1],["65,536","98,304"]); a.set_xlabel("Training steps")
        a.set_ylabel("Coverage (%)" if i==0 else "Gap (pp)")
        a.set_title("c  Held-out coverage" if i==0 else "d  Held-out access disparity",loc="left",color=TEAL,weight="bold",fontsize=10)
        a.grid(axis="y",color=GRID,lw=.5);a.legend(frameon=False,fontsize=7)
    for a in ax.flat:a.tick_params(length=0,pad=3)
    fig.text(.10,.94,"Does a longer training budget improve allocation?",fontsize=15,weight="bold")
    fig.text(.10,.89,"Separate within-objective learning traces; common metrics on 128 fresh matched paths.",fontsize=8)
    fig.text(.10,.035,"Upper panels: mean and seed range; lower panels: 95% seed-level intervals. Annealing duration also changes.",fontsize=7)
    save(fig,dest,"budget")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--planning-only",action="store_true")
    args=parser.parse_args()
    def draw(dest):
        comparator(dest)
        if not args.planning_only: budget(dest)
    if args.verify:
        with tempfile.TemporaryDirectory() as folder:
            dest=Path(folder);draw(dest)
            names=list(dest.iterdir())
            print(f"Extension figures: {len(names)} exports rebuilt; {sum(p.read_bytes()==(OUT/p.name).read_bytes() for p in names)} identical.")
    else:
        draw(OUT)


if __name__=="__main__":
    main()
