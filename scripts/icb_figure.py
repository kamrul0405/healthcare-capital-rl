"""Plot the observed regional activity profiles and resulting policy contrasts."""
import argparse
import tempfile
from pathlib import Path
import sys
import numpy as np
from extension_figure import plt, read, save, BLUE, TEAL, RUST, INK, GRID, ROOT

DEST=ROOT/"figures/randomisation"

def draw(dest):
    with np.load(ROOT/"results/icb/outcomes.npz",allow_pickle=False) as data:
        factors=data["factors"]
    rows=read("results/icb/contrasts.csv")
    fig,ax=plt.subplots(1,2,figsize=(7.1,3.3))
    fig.subplots_adjust(left=.12,right=.97,bottom=.22,top=.77,wspace=.55)
    q=np.arange(4)
    for line in factors: ax[0].plot(q,line,color=BLUE,alpha=.22,lw=.65)
    ax[0].plot(q,factors.mean(0),color=TEAL,lw=2,marker="o",ms=4,label="ICB mean")
    ax[0].axhline(1,c="#80909B",lw=.7)
    ax[0].set_xticks(q,["Apr-Jun","Jul-Sep","Oct-Dec","Jan-Mar"])
    ax[0].set_ylabel("Activity / ICB quarterly mean")
    ax[0].set_title("a  Observed ICB activity profiles",loc="left",fontsize=10,weight="bold",color=TEAL)
    ax[0].legend(loc="upper left",fontsize=7,frameon=False)
    for k,key,sign,col,fmt,label,off in [(0,"coverage_pp",1,TEAL,"o","Coverage gain",-.18),(1,"gap_pp",-1,BLUE,"s","Gap reduction",0),(2,"reward_pp",1,RUST,"^","Reward gain",.18)]:
        rec=[next(r for r in rows if r["case"]==s and float(r["weight"])==.25 and r["metric"]==key) for s in ("baseline","icb_profiles")]
        val=sign*np.array([float(r["mean"]) for r in rec]);lim=sign*np.array([[float(r["lo"]),float(r["hi"])] for r in rec])
        ax[1].errorbar(val,np.arange(2)+off,xerr=np.stack([val-lim.min(1),lim.max(1)-val]),fmt=fmt,color=col,capsize=2,lw=1,ms=4,label=label)
    ax[1].axvline(0,c="#80909B",lw=.7);ax[1].set_yticks([0,1],["No load shift","ICB profiles"]);ax[1].set_ylim(1.6,-.6)
    ax[1].set_xlabel("Randomised minus nominal (pp)")
    ax[1].set_title("b  Transfer of moderate equity PPO",loc="left",fontsize=10,weight="bold",color=TEAL)
    ax[1].legend(loc="upper center",bbox_to_anchor=(.5,-.20),fontsize=7,ncol=2,frameon=False)
    ax[0].grid(axis="y",color=GRID,lw=.5);ax[1].grid(axis="x",color=GRID,lw=.5)
    for a in ax:a.tick_params(length=0,pad=3)
    fig.text(.06,.92,"Regional activity-informed workload stress",fontsize=15,weight="bold")
    fig.text(.06,.85,"42 commissioning boards; 2024-25 NHS England echocardiography completed activity.",fontsize=8)
    fig.text(.06,.025,"Observed activity is not demand. Intervals: five paired seed effects across all matched panels/paths.",fontsize=7)
    save(fig,dest,"icb")

def main():
    p=argparse.ArgumentParser();p.add_argument("--verify",action="store_true");args=p.parse_args()
    if args.verify:
        with tempfile.TemporaryDirectory() as d:
            draw(Path(d))
            for ext in ("pdf","png","svg"):
                path=Path(d)/f"icb.{ext}"
                if not path.stat().st_size:raise ValueError("Empty figure")
                print(f"ICB figure {ext}: {'exact' if path.read_bytes()==(DEST/path.name).read_bytes() else 'renderer differs'}")
    else:draw(DEST)

if __name__=="__main__":main()
