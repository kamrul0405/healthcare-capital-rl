"""Post hoc price interpolation and sampling check. No extra training."""

import numpy as np

from .prices import PATHS, RAW, SEEDS, W, interval, report, simulate, write


def main():
    with np.load(RAW / "paths.npz") as bank:
        known, old, flat, demand = [bank[k] for k in ("known", "price", "common", "demand")]
    schedules = {}
    for case in ("regional", "common"):
        for m in W:
            for seed in SEEDS:
                with np.load(RAW / f"{case}-{m}-{seed}.npz") as f:
                    schedules[case, m, seed] = f["spend"]

    def evaluate(case, cost):
        values = []
        for seed in SEEDS:
            paths = []
            for m in W:
                sp = schedules[case, m, seed]
                cap, _ = simulate(known, cost, schedule=sp)
                outcomes, _ = report(cap, sp, demand)
                paths.append(outcomes)
            values.append((paths[0] - paths[1]) * [1, 1, -1, 1])
        return np.array(values)

    grid = np.linspace(0, 1, 41)
    paths = [evaluate("regional", 1 / ((1 - p) / old + p / flat)) for p in grid]
    retrained = evaluate("common", flat)
    summary = []
    for p, x in zip(grid, paths):
        for j, label in enumerate(("coverage", "gap", "minimum", "visits")):
            v = x[:, :, j].mean(1)
            summary.append([p, label, *interval(v), *v])
    write("sweep", "convergence metric mean lo hi s11 s12 s13 s14 s15", summary)

    # Pair all policies within each resampled seed and path. Resample paths,
    # never individual quarters. Joint draws are shared across price cases.
    rng = np.random.default_rng(6473)
    n = 5000
    s = rng.multinomial(len(SEEDS), np.full(len(SEEDS), 1 / len(SEEDS)), n) / len(SEEDS)
    p = rng.multinomial(len(PATHS), np.full(len(PATHS), 1 / len(PATHS)), n) / len(PATHS)
    b = []
    for case, mat in [
        ("regional", paths[0]),
        ("common", retrained),
        ("interaction", paths[0] - retrained),
    ]:
        for j, k in enumerate(["coverage", "gap"]):
            d = mat[:, :, j]
            v = ((s @ d) * p).sum(1)
            low, high = np.quantile(v, [0.025, 0.975])
            b.append([case, k, d.mean(), low, high])
    write("bootstrap", "case metric estimate lo hi", b)
    cost = np.array(paths)[:, :, :, 0].mean(2)
    assert (cost[0] > 0).all() and (cost[-1] < 0).all()
    assert (np.diff(cost, axis=0) < 0).all()
    crossings = []
    for key, vec in zip(["mean"] + SEEDS, np.column_stack([cost.mean(1), cost]).T):
        crossings.append([key, np.interp(0, vec[::-1], grid[::-1])])
    write("crossings", "series convergence", crossings)


if __name__ == "__main__":
    main()
