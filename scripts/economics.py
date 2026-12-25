"""Price structure sensitivity and the economics of an additional visit."""

import json
from pathlib import Path

import numpy as np
from journal import BLUE, GRID, INK, LITE, REG, RUST, SUB, TEAL, P, Sheet, read
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MP


def price():
    b = Sheet(211)
    b.head(0, "a", "Repricing the original spending")
    b.head(263, "b", "Break-even contribution")
    b.line(249, 1, 249, 209)
    b.text(0, 27, "Coverage cost of the equity policy (pp)", 7.6, SUB)
    b.text(263, 27, "Capital units per 100 additional visits  ·  4% rate", 7.5, SUB)
    a = b.panel(25, 44, 214, 126)
    rows = [x for x in read(P / "sweep.csv") if x["metric"] == "coverage"]
    x, m, l, h = np.array(
        [[float(r[k]) for k in ("convergence", "mean", "lo", "hi")] for r in rows]
    ).T
    x *= 100
    cross = float(read(P / "crossings.csv")[0]["convergence"]) * 100
    a.set(xlim=(0, 100), ylim=(-0.25, 1.35), xticks=[0, 25, 50, 75, 100], yticks=[0, 0.4, 0.8, 1.2])
    a.grid(axis="y", color=GRID, lw=0.5)
    a.axhspan(-0.25, 0, color=LITE, zorder=-2)
    a.axhline(0, c=TEAL, lw=0.65)
    a.fill_between(x, l, h, color="#CEDAEF", alpha=0.9, lw=0)
    for i in range(11, 16):
        a.plot(x, [float(r[f"s{i}"]) for r in rows], color=BLUE, lw=0.5, alpha=0.55)
    a.plot(x, m, lw=1.9, c=INK)
    a.plot([cross, cross], [0, 0.81], color=RUST, lw=0.8, ls=(0, (2, 2)))
    a.scatter(cross, 0, color=RUST, s=24, ec="white", lw=0.65, zorder=7)
    a.text(cross, 0.96, f"{cross:.1f}%", color=RUST, weight="bold", ha="center", fontsize=10)
    a.text(cross, 0.825, "Crossover", ha="center", fontsize=7.3, color=INK)
    a.text(3, -0.17, "Coverage gain", color=TEAL, fontsize=7.2, weight="bold")
    b.text(132, 197, "Regional purchasing power gap removed (%)", 7.8, INK, ha="center")
    tab = read(P / "summary.csv")
    for n, (label, method) in enumerate(
        [
            ("PPO 0", "w0"),
            ("PPO 0.25", "w0.25"),
            ("Equal", "equal"),
            ("Demand", "demand"),
            ("Shortfall", "shortfall"),
            ("Priority rule", "worst"),
        ]
    ):
        y = 58 + 22 * n
        if n == 2:
            b.line(261, y - 11, 488, y - 11)
        b.text(263, y, label, 7.5, INK, "bold" if n < 2 else "normal")
        for j, (case, c, mkr) in enumerate([("regional", BLUE, "s"), ("common", TEAL, "o")]):
            (row,) = [
                v
                for v in tab
                if v["case"] == case and v["method"] == method and v["metric"] == "break_even_4"
            ]
            mean = float(row["mean"]) * 100
            X = lambda v: 323 + (v - 10) * 38
            yy = y + (j - 0.5) * 7
            if row["lo"]:
                b.line(X(100 * float(row["lo"])), yy, X(100 * float(row["hi"])), yy, c, 1.2)
            b.bg.scatter(X(mean), yy, marker=mkr, s=22, fc=c, ec="white", lw=0.4, zorder=5)
            b.text(456 + j * 30, y, f"{mean:.2f}", 7.2, c, "bold" if n < 2 else "normal", "right")
    for j, (label, c, sym) in enumerate(
        [("Regional medians", BLUE, "s"), ("Common median", TEAL, "o")]
    ):
        b.bg.scatter(266 + j * 112, 195, s=22, c=c, marker=sym)
        b.text(274 + j * 112, 195, label, 7.5, c, "bold")
        b.bg.scatter(446 + j * 30, 41, s=21, c=c, marker=sym)
    for tick in (10, 11, 12):
        b.line(X(tick), 50, X(tick), 176, GRID, 0.5, zorder=0)
        b.text(X(tick), 41, str(tick), 7.1, SUB, ha="center")
    b.save("price")


def decision():
    """State, inherited actor-critic and custom purchasing transition."""
    b = Sheet(166)
    cfg = json.loads(Path("configs/study.json").read_text())
    b.head(0, "a", "Observed state")
    b.head(157, "b", "Actor-critic policy")
    b.head(345, "c", "Service transition")
    b.text(0, 25, "Initial capacity / median demand", 7.2, SUB)
    for i, y in enumerate([43, 58, 73, 88]):
        frac = cfg["capacity"][i] / cfg["demand"][i]
        b.text(1, y, "ABCD"[i], 8, INK, "bold")
        b.rect(15, y-3.2, 85, 6.4, "#E6ECF1")
        b.rect(15, y-3.2, 85*frac, 6.4, REG[i])
        b.text(125, y, f"{100*frac:.1f}%", 7.4, INK, "bold", "right")
    b.text(0, 108, "13 inputs: capacity, demand,", 7.5, SUB)
    b.text(0, 119, "prices, horizon fraction", 7.5, SUB)
    b.text(0, 133, "Normalise and clip", 7.5, TEAL, "bold")
    def arrow(x,y,x1,y1,color=INK):
        b.bg.annotate("",xy=(x1,y1),xytext=(x,y),
                      arrowprops=dict(arrowstyle="-|>",color=color,lw=.85,shrinkA=0,shrinkB=0))
    arrow(133,72,157,72)
    b.rect(160,38,70,69,"#EDF3F7")
    b.text(195,47,"Actor",8.2,INK,"bold","center")
    b.text(195,61,"64 → 64 tanh",7.5,SUB,ha="center")
    b.text(195,75,"4 Gaussian means",7.2,SUB,ha="center")
    b.text(195,89,"+ learned log SD",7.0,SUB,ha="center")
    b.rect(160,112,70,24,"#EDF3F7")
    b.text(195,118,"Critic",7.5,INK,"bold","center")
    b.text(195,129,"64 → 64 → value",7.0,SUB,ha="center")
    arrow(230,72,244,72)
    b.rect(245,38,87,69,"#E9F6F1")
    b.text(288.5,47,"Feasible spending",8.0,TEAL,"bold","center")
    b.text(288.5,62,"Clip logits",7.5,SUB,ha="center")
    b.text(288.5,76,"exp(2 × action)",7.5,SUB,ha="center")
    b.text(288.5,89,"Allocate budget = 3",7.2,SUB,ha="center")
    arrow(332,72,344,72)
    b.rect(346,38,140,34,"#EDF3F7")
    b.text(416,48,"Install next quarter",8.2,INK,"bold","center")
    b.text(416,61,"Depreciate + purchased stock",7.3,SUB,ha="center")
    arrow(416,73,416,79)
    b.rect(346,80,140,43,"#E9F6F1")
    b.text(416,90,"Coverage H and regional gap G",7.8,TEAL,"bold","center")
    b.text(416,105,"Demand realised after order",7.2,SUB,ha="center")
    b.text(416,116,"Reward H − wG",7.5,TEAL,"bold","center")
    b.line(416,123,416,151,TEAL,.8)
    b.line(416,151,195,151,TEAL,.8)
    arrow(195,151,195,137,TEAL)
    b.line(237,151,237,95,TEAL,.8)
    arrow(237,95,230,95,TEAL)
    b.text(305,151,"  GAE / PPO clipped update  ",7.4,TEAL,"bold","center",
           bbox={"facecolor":"white","edgecolor":"none","pad":0})
    b.text(0,153,"Frozen evaluation uses mean action.",7.0,SUB)
    b.save("decision")


if __name__ == "__main__":
    price()
    decision()
