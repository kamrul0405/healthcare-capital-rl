"""Journal graphics. Coordinates in typographic points at a 488 pt text width."""

import csv
import re
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from typography import FAMILY
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MP

OUT = Path("figures/journal")
OUT.mkdir(parents=True, exist_ok=True)
S = Path("results/study")
P = Path("results/prices")
INK = "#142C45"
SUB = "#445B71"
GRID = "#D3DEE4"
TEAL = "#00796F"
BLUE = "#4059A4"
RUST = "#BC4B24"
LITE = "#E9F6F1"
REG = ["#425D9D", "#82ACCD", "#00877A", "#D39A4B"]
mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "BIOE70077",
        "text.color": INK,
        "font.family": FAMILY,
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.axisbelow": True,
        "axes.labelcolor": SUB,
        "xtick.color": SUB,
        "ytick.color": SUB,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.labelsize": 8.1,
        "ytick.labelsize": 8.1,
        "lines.solid_capstyle": "round",
        "axes.unicode_minus": True,
    }
)


def read(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def ci(x):
    a = np.asarray(x)
    return a.mean(0), 2.776445105 * a.std(0, ddof=1) / np.sqrt(len(a))


class Sheet:
    def __init__(self, height, width=488):
        self.w, self.h = width, height
        self.fig = plt.figure(figsize=(width / 72, height / 72))
        self.bg = self.fig.add_axes([0, 0, 1, 1])
        self.bg.set(xlim=(0, width), ylim=(height, 0))
        self.bg.axis("off")

    def panel(self, x, y, w, h):
        return self.fig.add_axes([x / self.w, 1 - (y + h) / self.h, w / self.w, h / self.h])

    def text(self, x, y, s, size=8, c=INK, weight="normal", ha="left", **kw):
        self.bg.text(
            x,
            y,
            s,
            va="center",
            ha=ha,
            fontsize=size * (1.10 if size < 15 else 1),
            color=c,
            weight=weight,
            family=FAMILY,
            **kw,
        )

    def head(self, x, letter, title):
        self.text(x, 9, letter, 10, TEAL, "bold")
        self.text(x + 15, 9, title, 10, INK, "bold")

    def line(self, x, y, x1, y1, c=GRID, lw=0.6, **kw):
        self.bg.plot([x, x1], [y, y1], lw=lw, color=c, **kw)

    def rect(self, x, y, w, h, c):
        self.bg.add_patch(Rectangle((x, y), w, h, facecolor=c, edgecolor="none"))

    def save(self, stem):
        for ext in ("pdf", "svg", "png"):
            md = {"CreationDate": None} if ext == "pdf" else {"Date": None} if ext == "svg" else {}
            file = OUT / f"{stem}.{ext}"
            self.fig.savefig(file, dpi=320, metadata=md)
            if ext == "svg":
                # Canonicalise whitespace around line breaks in vector paths.
                lines = file.read_text(encoding="utf8").splitlines()
                file.write_text("".join(line.rstrip() + "\n" for line in lines), encoding="utf8")
        plt.close(self.fig)


def allocation():
    board = Sheet(224)
    board.head(1, "a", "Share of the capital budget")
    board.head(258, "b", "Change in demand served")
    board.line(246, 1, 246, 217)
    board.text(1, 27, "Standard PPO", 8, SUB, "bold")
    board.text(233, 27, "Equity PPO", 8, TEAL, "bold", "right")
    board.text(258, 27, "Equity PPO minus standard PPO, percentage points", 7.6, SUB)
    quarters = read(S / "quarterly.csv")
    q = np.arange(1, 21)

    def matrix(key, policy):
        return np.array(
            [[float(row[key + i]) for i in "ABCD"] for row in quarters if row["method"] == policy]
        ).reshape(5, 20, 4)

    split = np.stack([matrix("share_", k).mean(axis=1) for k in ("w0", "w0.25")])
    shares = split.mean(1)
    widths = np.stack([ci(x)[1] for x in split])
    assert np.allclose(shares.sum(1), 100)
    # The two edges alone carry observations. The connecting ribbons are guides.
    left, right = 56, 178
    tops = np.array([46.0, 46.0])
    for j, label in enumerate("ABCD"):
        bot = tops + shares[:, j] * 1.38
        u, v = tops
        r, s = bot
        points = [
            (left, u),
            (111, u),
            (123, v),
            (right, v),
            (right, s),
            (123, s),
            (111, r),
            (left, r),
            (left, u),
        ]
        patch = PathPatch(MP(points, [1, 4, 4, 4, 2, 4, 4, 4, 79]), fc=REG[j], ec="none")
        board.bg.add_patch(patch)
        for k, (x, align) in enumerate([(50, "right"), (184, "left")]):
            y = (tops[k] + bot[k]) / 2 + (2 if k == 1 and j == 1 else 0)
            board.text(
                x,
                y - 4.6,
                f"{label}   {shares[k, j]:.1f}%",
                8.4,
                TEAL if j == 2 else INK,
                "bold",
                align,
            )
            board.text(x, y + 6, f"± {widths[k, j]:.1f} pp", 7.2, SUB, "normal", align)
        tops = bot + 6
    board.text(117, 211, "Mean share ± 95% interval half-width", 7.1, SUB, ha="center")
    diff = matrix("access_", "w0.25") - matrix("access_", "w0")
    for j in range(4):
        top = 43 + 40 * j
        mu, h = ci(diff[:, :, j])
        m, e = ci(diff[:, :, j].mean(1))
        a = board.panel(291, top, 133, 36)
        a.set(xlim=(1, 20), ylim=(-16, 33), xticks=[], yticks=[])
        a.axhline(0, color="#A3B5C1", lw=0.65)
        a.set_yticks([0, 20], ["0", "+20"])
        a.tick_params(axis="y", labelsize=7.6)
        a.axhline(20, color=GRID, lw=0.45, ls=":")
        a.fill_between(q, mu - h, mu + h, color=REG[j], alpha=0.27, linewidth=0)
        a.plot(q, mu, lw=1.5, c=INK if j != 2 else TEAL)
        a.plot(20, mu[-1], marker="o", color=INK if j != 2 else TEAL, ms=3, clip_on=False)
        board.rect(258, top + 12, 4, 14, REG[j])
        board.text(267, top + 19, "ABCD"[j], 9, INK, "bold")
        board.text(
            485,
            top + 12,
            f"{m:+.1f} pp".replace("-", "−"),
            9,
            TEAL if m > 0 else INK,
            "bold",
            "right",
        )
        board.text(485, top + 25, f"± {e:.1f}", 7.4, SUB, ha="right")
    board.text(483, 42, "Mean", 7, SUB, ha="right")
    for i in [1, 5, 10, 15, 20]:
        board.text(291 + 133 * (i - 1) / 19, 205, str(i), 7.2, SUB, ha="center")
    board.text(357, 217, "Service quarter", 7.4, SUB, ha="center")
    board.save("allocation")


def benchmark():
    b = Sheet(160)
    b.head(1, "a", "Learning on InvertedPendulum")
    b.head(318, "b", "Final 100 episodes")
    b.line(307, 2, 307, 155)
    b.text(1, 27, "Mean return per 4,096-step window", 7.4, SUB)
    b.text(318, 27, "Mean return by training seed", 7.4, SUB)
    a = b.panel(29, 42, 267, 92)
    a.set(
        xlim=(0, 135), ylim=(0, 1060), xticks=[0, 32, 64, 96, 128], yticks=[0, 250, 500, 750, 1000]
    )
    a.grid(axis="y", color=GRID, lw=0.55)
    means = []
    ends = np.arange(4096, 131073, 4096)
    for seed in range(11, 16):
        log = (S / f"raw/pendulum-{seed}.log").read_text()
        x, y = np.array(
            re.findall(r"global_step=(\d+), episodic_return=\[\s*([\d.]+)\]", log), float
        ).T
        means.append([y[(x > e - 4096) & (x <= e)].mean() for e in ends])
    xx = ends / 1000
    a.fill_between(xx, np.min(means, axis=0), np.max(means, axis=0), color="#D3EAE8", lw=0)
    a.plot(xx, np.array(means).T, lw=0.46, color="#689AA1", alpha=0.7)
    a.plot(xx, np.mean(means, 0), color=TEAL, lw=1.8)
    source = read(S / "landmarks.csv")
    t = np.array([int(z["step"]) / 1000 for z in source])
    z = np.array([int(v["paper_approx"]) for v in source])
    a.plot(t, z, ls="none", marker="D", ms=5, c=RUST, mec="white", mew=0.6)
    a.annotate(
        str(int(z[0])),
        xy=(t[0], z[0]),
        xytext=(7, 0),
        textcoords="offset points",
        va="center",
        color=RUST,
        fontsize=7.5,
        weight="bold",
    )
    a.plot([65, 72], [330, 330], lw=2, c=TEAL)
    a.text(76, 330, "Local PPO · five seeds", va="center", fontsize=7.3)
    a.plot(68.5, 155, marker="D", ms=4, c=RUST)
    a.text(76, 155, "Schulman et al. · Fig. 3", va="center", fontsize=7.3)
    b.text(163, 155, "Environment steps (thousands)", 7.5, SUB, ha="center")
    for i, r in enumerate(read(S / "replication.csv")):
        y = 48 + 19 * i
        v = float(r["last100"])
        b.text(318, y, "Seed " + r["seed"], 7.7)
        b.line(358, y, 441, y, GRID, 1)
        b.line(358, y, 358 + 0.83 * (v - 900), y, TEAL, 1.5)
        b.bg.scatter(358 + 0.83 * (v - 900), y, s=24, c=TEAL, edgecolors="white", lw=0.7, zorder=5)
        b.text(487, y, f"{v:,.2f}", 8, INK, "bold", "right")
    for x, value in [(358, "900"), (399.5, "950"), (441, "1,000")]:
        b.text(x, 142, value, 7.1, SUB, ha="center")
    b.save("replication")


def effects():
    """A forest plot aligned to an exact-value column for each endpoint."""
    b = Sheet(189)
    tab = read(S / "effects.csv")
    b.rect(0, 40, 488, 44, "#F0F6F6")
    for j, (item, title, limit, end, ticks) in enumerate(
        [
            ("gap", "Gap reduction", 5, 18, [0, 5, 10, 15]),
            ("coverage", "Coverage lost", 1, 1.35, [0, 0.5, 1]),
            ("worst", "Minimum access gain", None, 13, [0, 5, 10]),
        ]
    ):
        x = 86 + 137 * j
        b.head(x, "abc"[j], title)
        b.text(x, 26, "Percentage points", 7.2, SUB)
        w = 92

        def X(v, x=x, end=end, w=w):
            return x + v / end * w

        for u in ticks:
            b.line(X(u), 38, X(u), 169, GRID, 0.55)
            b.text(X(u), 181, f"{u:g}", 7.1, SUB, ha="center")
        if limit:
            b.line(X(limit), 38, X(limit), 169, RUST, 1.1, ls=(0, (2, 2)))
        for i, sc in enumerate(("base", "higher", "activity")):
            y = 53 + 43 * i
            for n, (m, col, sym) in enumerate([("w0.25", TEAL, "o"), ("w2", BLUE, "s")]):
                (row,) = [
                    z
                    for z in tab
                    if z["metric"] == item and z["scenario"] == sc and z["method"] == m
                ]
                v, lo, hi = [float(row[k]) for k in ("benefit", "low95", "high95")]
                if j == 1:
                    v, lo, hi = -v, -hi, -lo
                Y = y + 16 * n
                b.line(X(lo), Y, X(hi), Y, col, 1.5)
                b.bg.scatter(X(v), Y, s=39, marker=sym, fc=col, ec="white", lw=0.7, zorder=5)
                b.text(x + 124, Y, f"{v:.2f}", 8, col, "bold", "right")
    b.text(0, 9, "Scenario", 8.5, INK, "bold")
    b.text(0, 26, "PPO weight", 7.2, SUB)
    for i, label in enumerate(["Base", "Price +25%", "NHS pattern"]):
        y = 53 + 43 * i
        b.text(2, y + 8, label, 7.4, INK, "bold")
        b.text(73, y, "0.25", 7.3, TEAL, "bold", "right")
        b.text(73, y + 16, "2", 7.3, BLUE, "bold", "right")
    for y in (39, 83, 126, 169):
        b.line(0, y, 488, y, GRID, 0.6)
    b.save("effects")


def trajectory():
    q = np.arange(1, 21)
    tab = read(S / "quarterly.csv")
    b = Sheet(136, 231)
    a = b.panel(23, 18, 147, 95)
    a.set(xlim=(1, 20), ylim=(55, 93), yticks=[60, 70, 80, 90], xticks=[1, 5, 10, 15, 20])
    a.grid(axis="y", lw=0.5, c=GRID)
    b.text(1, 6, "Demand served in Region C (%)", 8, INK, "bold")
    for method, c, l, style, offset in [
        ("w0", INK, "PPO 0", "--", 0),
        ("w0.25", TEAL, "PPO 0.25", "-", 3),
        ("worst", RUST, "Priority rule", ":", -3),
    ]:
        vals = np.array([float(r["access_C"]) for r in tab if r["method"] == method]).reshape(
            -1, 20
        )
        m = vals.mean(0)
        if len(vals) > 1:
            e = ci(vals)[1]
            a.fill_between(q, m - e, m + e, color=c, alpha=0.11, lw=0)
        a.plot(q, m, c=c, ls=style, lw=1.6)
        y = 18 + (93 - m[-1]) * 2.5
        b.line(170, y, 177, y - offset, c, 0.75)
        b.text(180, y - offset, l, 7.5, c, "bold")
    b.text(96, 131, "Service quarter", 7.2, SUB, ha="center")
    b.save("trajectory")


if __name__ == "__main__":
    benchmark()
    effects()
    allocation()
    trajectory()
