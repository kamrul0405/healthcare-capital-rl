"""Standalone graphical abstract from study tables, with all labels in print points."""

import numpy as np
from journal import GRID, INK, REG, RUST, SUB, TEAL, P, S, Sheet, read
from matplotlib.patches import PathPatch
from matplotlib.path import Path


def signed(x, digits=2):
    return f"{x:+.{digits}f}".replace("-", "−")


def overview():
    b = Sheet(866, 640)
    t = b.text
    # One typographic measure, using the same four region colours as Figure 5.
    mint = "#9FE4D0"
    b.rect(0, 0, 640, 132, INK)
    t(34, 26, "HEALTHCARE SYSTEMS ENGINEERING", 9, mint, "bold")
    t(606, 26, "SIMULATION    /    20 QUARTERS", 8.5, "white", ha="right")
    t(33, 68, "The price of closing the gap", 43, "white", "bold")
    t(
        35,
        109,
        "Can a fixed investment budget improve access without reducing total care?",
        12,
        "white",
    )
    t(34, 161, "01", 11, TEAL, "bold")
    t(60, 161, "Improving access in Region C reduces service elsewhere", 16, INK, "bold")
    t(
        34,
        185,
        "Region C starts with the least capacity relative to demand and the highest equipment price.",
        10,
        SUB,
    )
    t(34, 201, "Penalising the access gap raises C’s share of capital and reduces its unmet demand.", 10, SUB)

    data = read(S / "quarterly.csv")

    def means(key):
        return np.array(
            [
                [
                    np.mean([float(row[key + i]) for row in data if row["method"] == m])
                    for i in "ABCD"
                ]
                for m in ("w0", "w0.25")
            ]
        )

    shares, access = means("share_"), means("access_")
    b.line(338, 222, 338, 426)
    t(34, 230, "Share of investment", 11, INK, "bold")
    t(358, 230, "Regional demand served", 11, INK, "bold")
    t(34, 250, "Standard PPO", 9, SUB)
    t(320, 250, "Equity PPO", 9, TEAL, "bold", ha="right")
    t(358, 250, "Standard to equity PPO (%)", 9, SUB)
    t(606, 250, "Change", 9, SUB, ha="right")
    tops = np.array([266.0, 266.0])
    for j, label in enumerate("ABCD"):
        color = REG[j]
        bot = tops + 1.24 * shares[:, j]
        u, v = tops
        r, s = bot
        path = Path(
            [(98, u), (170, u), (182, v), (254, v), (254, s), (182, s), (170, r), (98, r), (98, u)],
            [1, 4, 4, 4, 2, 4, 4, 4, 79],
        )
        b.bg.add_patch(PathPatch(path, fc=color, ec="none"))
        for k, (x, ha) in enumerate([(91, "right"), (261, "left")]):
            t(
                x,
                (tops[k] + bot[k]) / 2,
                f"{label}  {shares[k, j]:.1f}%",
                10,
                TEAL if j == 2 else INK,
                "bold",
                ha=ha,
            )
        tops = bot + 7
    for tick in range(60, 101, 10):
        xx = 390 + 3.55 * (tick - 60)
        b.line(xx, 262, xx, 403, GRID, 0.55)
        t(xx, 416, str(tick), 8, SUB, ha="center")
    for j, label in enumerate("ABCD"):
        a, c = access[:, j]
        y = 280 + 36 * j
        x1, x2 = 390 + 3.55 * (a - 60), 390 + 3.55 * (c - 60)
        b.rect(358, y - 7, 3, 14, REG[j])
        t(367, y, label, 10, INK, "bold")
        b.line(x1, y, x2, y, REG[j], 2.2)
        b.bg.scatter(x1, y, s=37, fc="white", ec=INK, lw=1.1, zorder=5)
        b.bg.scatter(x2, y, s=39, fc=TEAL, ec="white", lw=0.55, zorder=5)
        t(606, y, signed(c - a, 1) + " pp", 11, TEAL if c > a else INK, "bold", "right")
    for i, (x, name) in enumerate([(397, "Standard"), (475, "Equity")]):
        b.bg.scatter(x, 435, s=31, fc=TEAL if i else "white", ec=TEAL if i else INK, lw=1)
        t(x + 8, 435, name, 8.4, SUB)
    primary = {
        r["metric"]: float(r["benefit"])
        for r in read(S / "effects.csv")
        if r["scenario"] == "base" and r["method"] == "w0.25"
    }
    t(
        34,
        427,
        f"Access gap down {primary['gap']:.2f} pp  /  Coverage down {-primary['coverage']:.2f} pp",
        9,
        INK,
        "bold",
    )
    t(34, 441, "128 matched paths and five training seeds.", 8.7, SUB)
    b.line(34, 455, 606, 455, INK, 0.85)
    t(34, 480, "02", 11, TEAL, "bold")
    t(60, 480, "Equalising regional price medians reverses the coverage loss", 15, INK, "bold")
    t(
        34,
        504,
        "On 256 new paths, we removed persistent regional price differences while preserving expected",
        10,
        SUB,
    )
    t(
        34,
        520,
        "purchasing power for an equal split of the budget. Regional prices still varied each quarter.",
        10,
        SUB,
    )
    t(34, 548, "Equipment prices", 9, INK, "bold")
    t(260, 548, "Change in coverage (pp)", 9, INK, "bold")
    t(606, 548, "Mean and 95% interval", 9, INK, "bold", "right")

    def pos(x):
        return 257 + 145 * (x + 1.25)

    for tick in (-1.25, -1, -0.75, -0.5, -0.25, 0, 0.25):
        x = pos(tick)
        b.line(x, 562, x, 664, INK if tick == 0 else GRID, 0.8 if tick == 0 else 0.48)
        t(x, 675, ("0" if tick == 0 else f"{tick:g}").replace("-", "−"), 8, SUB, ha="center")
    tests = read(P / "contrasts.csv")
    for j, (name, desc) in enumerate(
        [
            ("regional", "Regional medians"),
            ("replay", "Same orders, common median"),
            ("common", "Retrained, common median"),
        ]
    ):
        (row,) = [r for r in tests if r["case"] == name and r["metric"] == "coverage"]
        mean, lo, hi = [-float(row[k]) for k in ("effect", "hi", "lo")]
        y = 577 + 36 * j
        color = TEAL if mean > 0 else RUST
        t(34, y, desc, 10, INK, "bold" if j != 1 else "normal")
        b.line(pos(lo), y, pos(hi), y, color, 2)
        b.bg.scatter(pos(mean), y, s=55, fc=color, ec="white", lw=0.9, zorder=6)
        t(606, y, f"{signed(mean)}   [{signed(lo)}, {signed(hi)}]", 9.4, color, "bold", "right")

    b.rect(0, 698, 640, 112, "#E9F4F0")
    t(34, 720, "03", 11, TEAL, "bold")
    t(60, 720, "What 60 capital units bought", 15, INK, "bold")
    summary = read(P / "summary.csv")

    def value(case, method, metric):
        (row,) = [
            r
            for r in summary
            if r["case"] == case and r["metric"] == metric and r["method"] == method
        ]
        return float(row["mean"])

    for j, (case, label) in enumerate(
        [("regional", "Regional medians"), ("common", "Common median")]
    ):
        x = 34 + 295 * j
        visits = [value(case, k, "added_visits") for k in ("w0", "w0.25")]
        t(x, 747, label, 10, SUB, "bold")
        t(x, 776, f"{visits[0]:.0f}  →  {visits[1]:.0f}", 21, INK, "bold")
        t(x + 110, 777, "extra appointments", 9.5, TEAL, "bold")
    t(
        34,
        797,
        "Each pair compares standard PPO with equity PPO. Extra appointments are measured against five years without purchases.",
        8.8,
        SUB,
    )
    t(
        34,
        827,
        "PPO = proximal policy optimisation. Equity weight 0.25 versus 0. Intervals pair five training seeds. pp = percentage points.",
        8.25,
        SUB,
    )
    t(
        34,
        845,
        "Four synthetic regions. Data from results/study and results/prices. Algorithm from Schulman et al. (2017).",
        8.25,
        SUB,
    )
    b.save("overview")


if __name__ == "__main__":
    overview()
