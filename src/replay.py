"""Cross-build replay of a single policy. Run in the stable environment."""

import csv
import json
from pathlib import Path

import numpy as np

from src.evaluate import CFG
from src.investment import Investment, load_policy


def main(traces=False):
    out = Path("results/study")
    rows = []
    with np.load(out / "raw/shocks.npz") as data:
        demand = data["demand"][0]
    for folder in ["raw", "stable"]:
        with np.load(out / f"{folder}/eval-w0.25-11.npz") as data:
            cap = data["capacity"][0]
            before, spend = data["before"][0], data["spend"][0]
        with np.load(out / "raw/shocks.npz") as data:
            price = data["price"][0]
        np.testing.assert_allclose(before[:, 1:], cap[:, :-1])
        np.testing.assert_allclose(cap, before * (1 - CFG["depreciation"]) + spend / price)
        if not traces:
            policy = load_policy(out / f"{folder}/w0.25-11.npz")
            env = Investment(CFG)
            for i, path in enumerate(range(*CFG["test_seeds"])):
                obs, _ = env.reset(seed=path)
                for t in range(CFG["horizon"]):
                    obs, _, _, _, info = env.step(policy(obs))
                    np.testing.assert_allclose(info["capacity"], cap[i, t], atol=1e-6)
        y = np.minimum(cap, demand)
        rec = json.loads((out / f"{folder}/w0.25-11.json").read_text())
        rows.append(
            [
                folder,
                100 * (y.sum(-1) / demand.sum(-1)).mean(),
                100 * np.ptp(y / demand, axis=-1).mean(),
                rec["elapsed_s"],
                rec["peak_or_end_mib"],
            ]
        )
    with (out / "replay.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["build", "coverage_pct", "gap_pp", "time_s", "peak_mib"])
        w.writerows(rows)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--traces", action="store_true", help="Analyse logged orders without fitted weights"
    )
    main(parser.parse_args().traces)
