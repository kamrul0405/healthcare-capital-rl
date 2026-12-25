"""Plot all pre-specified domain-generalisation contrasts."""
import argparse
import tempfile
from pathlib import Path
import numpy as np
from extension_figure import plt, read, save, BLUE, TEAL, RUST, INK, GRID, ROOT

DEST=ROOT/"figures/randomisation"

def draw(dest):
    rows=read("results/randomisation/contrasts.csv")
    primary=read("results/randomisation/non_nominal.csv")
    rule=read("results/randomisation/priority.csv")
    ids=["nominal","mixed","reversal","extrapolation","budget_cut","average"]
    names=["Nominal","Mixed","Capacity shift","Extrapolation","Budget cut","Stress mean"]
    fig,ax=plt.subplots(1,2,figsize=(7.1,3.65))
    fig.subplots_adjust(left=.21,right=.97,bottom=.28,top=.76,wspace=.65)
    for key,sign,colour,fmt,label,offset in [("coverage_pp",1,TEAL,"o","Coverage gain",-.19),("gap_pp",-1,BLUE,"s","Gap reduction",0),("reward_pp",1,RUST,"^","Reward gain",.19)]:
        rec=[next(r for r in rows if r["scenario"]==s and float(r["weight"])==.25 and r["metric"]==key) for s in ids[:-1]]
        rec.append(next(r for r in primary if float(r["weight"])==.25 and r["metric"]==key))
        v=sign*np.array([float(r["mean"]) for r in rec])
        lr=sign*np.array([[float(r["lo"]),float(r["hi"])] for r in rec])
        ax[0].errorbar(v,np.arange(6)+offset,xerr=np.stack([v-lr.min(1),lr.max(1)-v]),fmt=fmt,color=colour,capsize=2,lw=1,ms=4,label=label)
    for method,colour,fmt,offset in [("nominal",BLUE,"s",-.13),("randomised",TEAL,"o",.13)]:
        rec=[next(r for r in rule if r["scenario"]==s and r["method"]==method and float(r["weight"])==.25 and r["metric"]=="reward_pp") for s in ids[:-1]]
        v=np.array([float(r["mean"]) for r in rec])
        lo=np.array([float(r["lo"]) for r in rec]);hi=np.array([float(r["hi"]) for r in rec])
        ax[1].errorbar(v,np.arange(5)+offset,xerr=np.stack([v-lo,hi-v]),fmt=fmt,color=colour,capsize=2,lw=1,ms=4,label=method.title())
    for a in ax:
        a.axvline(0,c="#80909B",lw=.75);a.grid(axis="x",color=GRID,lw=.5)
        a.tick_params(length=0,pad=4)
    ax[0].set_yticks(np.arange(6),names);ax[0].set_ylim(5.6,-.6);ax[0].set_xlabel("Benefit of randomised training (pp)")
    ax[1].set_yticks(np.arange(5),names[:-1]);ax[1].set_ylim(5.6,-.6);ax[1].set_xlabel("PPO minus priority rule (pp)")
    ax[0].set_title("a  Equity PPO: paired changes",loc="left",fontsize=10,weight="bold",color=TEAL)
    ax[1].set_title("b  Reward versus rule",loc="left",fontsize=10,weight="bold",color=TEAL)
    for a in ax:a.legend(loc="upper center",bbox_to_anchor=(.5,-.16),fontsize=7,frameon=False,ncol=2)
    fig.text(.06,.92,"Generalisation through uncertain training environments",fontsize=14,weight="bold")
    fig.text(.06,.85,"Same PPO, weight 0.25, 98,304 steps; 5 matched seeds and 256 new paths per scenario.",fontsize=8)
    fig.text(.06,.025,"Positive favours the first method. 95% paired seed intervals, conditional on matched paths.",fontsize=7)
    save(fig,dest,"domain")

def main():
    p=argparse.ArgumentParser();p.add_argument("--verify",action="store_true");args=p.parse_args()
    if args.verify:
        with tempfile.TemporaryDirectory() as d:
            draw(Path(d))
            for ext in ("pdf","png","svg"):
                path=Path(d)/f"domain.{ext}"
                if not path.stat().st_size:raise ValueError("Empty figure")
                print(f"Domain figure {ext}: {'exact' if path.read_bytes()==(DEST/path.name).read_bytes() else 'renderer differs'}")
    else:draw(DEST)

if __name__=="__main__":
    main()
