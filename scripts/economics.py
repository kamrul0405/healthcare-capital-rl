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
    """A single investment step, using actual initial-condition ratios."""
    b = Sheet(129)
    cfg = json.loads(Path("configs/study.json").read_text())
    b.head(0, "a", "Initial capacity")
    b.head(178, "b", "Quarterly investment")
    b.head(359, "c", "Service delivered")
    b.text(0, 26, "Share of median demand (%)", 7.4, SUB)
    b.text(178, 26, "One budget, four spending shares", 7.4, SUB)
    b.text(359, 26, "Demand after installation", 7.3, SUB)
    # Capacity at initial median demand, distinct from realised rates.
    ys = [43, 60, 77, 94]
    for i, y in enumerate(ys):
        frac = cfg["capacity"][i] / cfg["demand"][i]
        b.text(2, y, "ABCD"[i], 8, INK, "bold")
        b.rect(16, y - 3.5, 87, 7, "#E6ECF1")
        b.rect(16, y - 3.5, 87 * frac, 7, REG[i])
        b.text(130, y, f"{100 * frac:.1f}", 7.8, INK, "bold", "right")
    b.line(143, 68, 181, 68, INK, 0.9)
    b.bg.fill([181, 175, 175], [68, 65.5, 70.5], color=INK)
    # Branches denote the four controls, not quantities.
    for y, c in zip(ys, REG):
        b.bg.add_patch(
            PathPatch(
                MP([(206, 68), (239, 68), (227, y), (252, y)], [1, 4, 4, 4]),
                ec=c,
                fc="none",
                lw=1.6,
            )
        )
        b.bg.scatter(255, y, c=c, s=22, lw=0)
        b.line(262, y, 309, y, c, 1.35)
    b.bg.scatter(195, 68, s=880, fc=INK, ec="none", zorder=4)
    b.text(195, 68, "PPO", 8, "white", "bold", ha="center", zorder=5)
    for x in [274, 292]:
        b.line(x, 37, x, 101, SUB, 0.7, ls=(0, (1, 2)))
    b.line(315, 68, 349, 68, INK, 0.9)
    b.bg.fill([349, 343, 343], [68, 65.5, 70.5], color=INK)
    b.text(360, 47, "Coverage", 8.2, TEAL, "bold")
    b.text(360, 59, "Total served / total demand", 7.3, SUB)
    b.text(360, 79, "Access gap", 8.2, RUST, "bold")
    b.text(360, 91, "Highest rate − lowest rate", 7.3, SUB)
    b.text(195, 99, "Policy", 7, SUB, ha="center")
    b.text(283, 108, "Installation", 7, SUB, ha="center")
    b.line(430, 100, 430, 120, TEAL, 0.85)
    b.line(430, 120, 195, 120, TEAL, 0.85)
    b.line(195, 120, 195, 108, TEAL, 0.85)
    b.bg.fill([195, 192.5, 197.5], [104, 110, 110], color=TEAL)
    b.text(
        316,
        120,
        "  Reward  =  coverage − weight × gap  ",
        7.5,
        TEAL,
        "bold",
        "center",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0},
    )
    b.save("decision")


if __name__ == "__main__":
    price()
    decision()
