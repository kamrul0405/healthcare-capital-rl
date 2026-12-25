"""A four-panel figure for the separate exploratory stress-test supplement."""
import argparse
import csv
from pathlib import Path
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from typography import FAMILY

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures/stress"
SCENARIOS = ("holdout", "growth", "volatility", "budget", "capacity", "joint")
LABELS = (
    "Fresh baseline", "Faster demand growth", "Higher volatility",
    "Budget cut", "Region C capacity loss", "Combined stress",
)


def draw(dest):
    dest.mkdir(parents=True, exist_ok=True)
    with (ROOT / "results/stress/contrasts.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    plt.rcParams.update({
        "font.family": FAMILY, "font.size": 10, "axes.labelcolor": "#243649",
        "text.color": "#243649", "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.spines.bottom": False, "axes.axisbelow": True,
        "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "BIOE70077-stress",
    })
    fig, panels = plt.subplots(2, 2, figsize=(10, 6.5))
    fig.subplots_adjust(left=.24, right=.96, top=.81, bottom=.12, hspace=.52, wspace=.38)
    fig.text(.045, .96, "Does the equity policy withstand planning shocks?", fontsize=19, weight="bold")
    fig.text(.045, .913, "Frozen moderate-equity PPO on 512 new matched paths per scenario", fontsize=11)
    y = np.arange(len(SCENARIOS))
    metrics = [
        ("coverage_pp", 1, "a  Coverage change"),
        ("gap_pp", -1, "b  Access-gap reduction"),
        ("minimum_pp", 1, "c  Minimum regional access change"),
        ("low_access_quarters_pp", -1, "d  Reduction in low-access quarters"),
    ]
    colors = {"w0": "#00796F", "worst": "#4059A4"}
    for idx, (ax, (metric, sign, title)) in enumerate(zip(panels.flat, metrics)):
        for comparator, off, marker in (("w0", -.14, "o"), ("worst", .14, "s")):
            ordered = [
                next(r for r in rows if r["scenario"] == scenario and r["first"] == "w0.25"
                     and r["second"] == comparator and r["metric"] == metric)
                for scenario in SCENARIOS
            ]
            mean = sign * np.array([float(r["mean"]) for r in ordered])
            ends = sign * np.array([[float(r["lo"]), float(r["hi"])] for r in ordered])
            low, high = ends.min(1), ends.max(1)
            ax.errorbar(mean, y + off, xerr=np.vstack((mean - low, high - mean)),
                        fmt=marker, ms=4.8, lw=1.2, capsize=2, color=colors[comparator],
                        label="vs standard PPO" if comparator == "w0" else "vs priority rule")
        ax.axvline(0, color="#7D8992", lw=.8)
        ax.set_yticks(y)
        ax.set_yticklabels(LABELS if idx % 2 == 0 else [""] * len(y))
        ax.set_ylim(len(y)-.6, -.6)
        ax.tick_params(axis="both", length=0, pad=4)
        ax.grid(axis="x", color="#D9E3E8", lw=.6)
        ax.set_title(title, loc="left", color="#00685F", fontsize=11.5, fontweight="bold", pad=7)
        ax.set_xlabel("Percentage points (positive favors equity PPO)", fontsize=9)
    handles, legends = panels[0, 0].get_legend_handles_labels()
    fig.legend(handles, legends, loc="upper left", bbox_to_anchor=(.038, .891), frameon=False, ncol=2)
    fig.text(.045, .035, "Exploratory, hypothetical stress scenarios. Bars: paired 95% seed-level t intervals; five seeds.", fontsize=9)
    for ext in ("pdf", "png", "svg"):
        metadata = {"CreationDate": None} if ext == "pdf" else {"Date": None} if ext == "svg" else {}
        fig.savefig(dest / f"stress.{ext}", dpi=320, metadata=metadata)
    svg = dest / "stress.svg"
    svg.write_text("".join(line.rstrip() + "\n" for line in svg.read_text(encoding="utf8").splitlines()), encoding="utf8")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify:
        draw(OUT)
        return
    with tempfile.TemporaryDirectory(prefix="bioe-stress-figure-") as temp:
        dest = Path(temp)
        draw(dest)
        exact = sum((dest / f"stress.{ext}").read_bytes() == (OUT / f"stress.{ext}").read_bytes()
                    for ext in ("pdf", "png", "svg"))
        print(f"Stress figure: 3 exports rebuilt, {exact} byte-identical (renderer differences are diagnostic).")


if __name__ == "__main__":
    main()
