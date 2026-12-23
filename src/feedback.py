"""Post hoc control: freeze an actor's typical quarterly plan using separate paths.

The goal is to distinguish responsive choices from a good static time schedule.
For each training seed estimate mean spending shares on 64 disjoint calibration
paths. Replay that same schedule on all 128 base-price evaluation paths. Since
the feasible share ratios obey linear inequalities, their average is feasible.
"""

import csv

import numpy as np

from .evaluate import CFG, RAW
from .investment import Investment, load_policy

CAL = range(31000, 31064)
out = RAW.parent
assert not set(CAL).intersection(range(*CFG["test_seeds"]))


def run(actor):
    env = Investment(CFG)
    sample = []
    for seed in CAL:
        obs, _ = env.reset(seed=seed)
        spend = []
        for t in range(CFG["horizon"]):
            obs, _, _, _, info = env.step(actor(obs))
            spend.append(info["spend"])
        sample.append(spend)
    sample = np.array(sample)
    plan = sample.mean(0)
    assert np.max(plan.max(1) / plan.min(1)) <= np.exp(4) + 1e-7
    np.testing.assert_allclose(plan.sum(1), CFG["budget"])
    return sample, plan


def metrics(cap, demand):
    f = np.minimum(cap / demand, 1)
    h = np.minimum(cap, demand).sum(-1) / demand.sum(-1)
    return 100 * np.stack([h, np.ptp(f, axis=-1), f.min(-1)], axis=-1).mean((0, 1))


def main(traces=False):
    with np.load(RAW / "shocks.npz") as bank:
        demand, price = bank["demand"][0], bank["price"][0]
    rows, summary = [], []
    for weight in CFG["weights"]:
        policy = f"w{weight}"
        effects = []
        for seed in CFG["seeds"]:
            stem = f"{policy}-{seed}"
            if traces:
                with np.load(RAW / f"plan-{stem}.npz") as log:
                    sample = log["calibration_spend"]
                    plan = sample.mean(0)
                    np.testing.assert_allclose(plan, log["steps"])
                    np.testing.assert_allclose(plan.sum(1), CFG["budget"])
            else:
                sample, plan = run(load_policy(RAW / f"{stem}.npz"))
            fixed = np.empty_like(price)
            old = np.array(CFG["capacity"])
            for t, spend in enumerate(plan):
                old = old * (1 - CFG["depreciation"]) + spend / price[:, t]
                fixed[:, t] = old
            if not traces:
                np.savez_compressed(RAW / f"plan-{stem}.npz", calibration_spend=sample, steps=plan)
            with np.load(RAW / f"eval-{stem}.npz") as trace:
                live = metrics(trace["capacity"][0], demand)
            frozen = metrics(fixed, demand)
            d = live - frozen
            rows.append([policy, seed, *live, *frozen, *d])
            effects.append(d)
        for i, metric in enumerate(["coverage", "gap", "worst"]):
            a = np.array(effects)[:, i]
            h = 2.776445105 * a.std(ddof=1) / np.sqrt(len(a))
            summary.append([policy, metric, a.mean(), a.mean() - h, a.mean() + h])
    for name, labels, values in [
        (
            "open_loop",
            "method seed live_H live_G live_min fixed_H fixed_G fixed_min delta_H delta_G delta_min",
            rows,
        ),
        ("feedback", "method metric live_minus_fixed_pp low95 high95", summary),
    ]:
        with (out / f"{name}.csv").open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(labels.split())
            w.writerows(values)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--traces", action="store_true", help="Analyse logged orders without fitted weights"
    )
    main(parser.parse_args().traces)
