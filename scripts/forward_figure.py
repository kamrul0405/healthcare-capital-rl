"""Visualise chronological load and held-out minimum-access reward contrasts."""
import argparse
import tempfile
from pathlib import Path
import numpy as np
from extension_figure import plt,read,save,BLUE,TEAL,RUST,INK,GRID,ROOT
DEST=ROOT/"figures/forward"

def draw(dest):
    with np.load(ROOT/"results/forward/outcomes.npz",allow_pickle=False) as z:factors=z["factors"]
    rows=read("results/forward/contrasts.csv");summ=read("results/forward/summary.csv")
    fig,ax=plt.subplots(1,2,figsize=(7.1,3.6))
    fig.subplots_adjust(left=.10,right=.97,top=.77,bottom=.26,wspace=.60)
    for i,(name,c) in enumerate([("Echo",TEAL),("MRI",BLUE)]):
        f=factors[i];q=np.arange(12)
        low,hi=np.quantile(f,[.1,.9],axis=0)
        ax[0].fill_between(q,low,hi,color=c,alpha=.14,lw=0)
        ax[0].plot(q,f.mean(0),color=c,lw=1.8,marker="o",ms=3,label=name)
    ax[0].axvspan(7.5,11.5,color="#E8EEF2",zorder=-3);ax[0].axhline(1,c="#80909B",lw=.65)
    ax[0].set_xticks([1.5,5.5,9.5],["2023-24","2024-25","2025-26"]);ax[0].set_xlim(-.3,11.5)
    ax[0].set_ylabel("Activity / 2023-24 quarterly mean")
    ax[0].set_title("a  Actual chronological workload",loc="left",fontsize=10,weight="bold",color=TEAL)
    ax[0].legend(frameon=False,fontsize=7,loc="upper left",ncol=2)
    cases=[("ECHOCARDIOGRAPHY","original"),("ECHOCARDIOGRAPHY","pressure_ranked"),("MRI","original"),("MRI","pressure_ranked")]
    labels=["Echo / original","Echo / pressure","MRI / original","MRI / pressure"]
    for key,sign,c,mark,lab,off in [("coverage_pp",1,TEAL,"o","Coverage gain",-.19),("gap_pp",-1,BLUE,"s","Gap reduction",0),("minimum_pp",1,RUST,"^","Minimum gain",.19)]:
        rec=[next(r for r in rows if r["modality"]==m and r["regime"]==s and r["window"]=="2025-26" and r["method"]=="minimum" and r["metric"]==key) for m,s in cases]
        vals=sign*np.array([float(r["mean"]) for r in rec]);lim=sign*np.array([[float(r["lo"]),float(r["hi"])] for r in rec])
        ax[1].errorbar(vals,np.arange(4)+off,xerr=np.stack([vals-lim.min(1),lim.max(1)-vals]),fmt=mark,color=c,capsize=2,lw=1,ms=4,label=lab)
    ax[1].set_yticks(np.arange(4),labels);ax[1].invert_yaxis();ax[1].axvline(0,c="#80909B",lw=.7)
    ax[1].set_xlabel("Benefit of minimum reward (pp)")
    ax[1].set_title("b  Held-out 2025-26 transfer",loc="left",fontsize=10,weight="bold",color=TEAL)
    ax[1].legend(loc="upper center",bbox_to_anchor=(.5,-.18),ncol=2,fontsize=7,frameon=False)
    ax[0].grid(axis="y",color=GRID,lw=.5);ax[1].grid(axis="x",color=GRID,lw=.5)
    for a in ax:a.tick_params(length=0,pad=3)
    fig.text(.055,.93,"Forward workload replay and equity objective",fontsize=15,weight="bold")
    fig.text(.055,.85,"42 ICBs; 36 months; observed completed activity profiles, synthetic investment dynamics.",fontsize=8)
    fig.text(.055,.025,"a: 10th-90th ICB percentiles, late-year holdout shaded. b: paired 95% seed intervals; positive favours minimum reward.",fontsize=7)
    save(fig,dest,"forward")
    compact,a=plt.subplots(figsize=(3.45,1.65))
    compact.subplots_adjust(left=.16,right=.98,top=.94,bottom=.24)
    for i,(name,c) in enumerate([("Echo",TEAL),("MRI",BLUE)]):
        f=factors[i];q=np.arange(12);lo,hi=np.quantile(f,[.1,.9],axis=0)
        a.fill_between(q,lo,hi,color=c,alpha=.13,lw=0)
        a.plot(q,f.mean(0),color=c,lw=1.35,marker="o",ms=2.5,label=name)
    a.axvspan(7.5,11.5,color="#E8EEF2",zorder=-3);a.axhline(1,c="#80909B",lw=.6)
    a.set_xticks([1.5,5.5,9.5],["2023-24","2024-25","2025-26"])
    a.set_xlim(-.3,11.5);a.set_ylabel("Relative activity",fontsize=8);a.grid(axis="y",color=GRID,lw=.5)
    a.tick_params(labelsize=7,length=0,pad=3);a.legend(frameon=False,fontsize=7,loc="upper left",ncol=2)
    save(compact,dest,"forward_profiles")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--verify",action="store_true");a=p.parse_args()
    if a.verify:
        with tempfile.TemporaryDirectory() as d:
            draw(Path(d))
            for name in ("forward","forward_profiles"):
                for ext in ("pdf","png","svg"):
                    p=Path(d)/f"{name}.{ext}"
                    if not p.stat().st_size:raise ValueError("Empty figure")
                    print(f"Forward figure {name} {ext}: {'exact' if p.read_bytes()==(DEST/p.name).read_bytes() else 'renderer differs'}")
    else:draw(DEST)
