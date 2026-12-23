"""Paired pricing experiment and incremental investment accounting.

Run from the project root with python -m src.prices. A full replay needs only
the compact actors and data in Git. No PyTorch import is needed for evaluation.
"""

import csv
import json
import time
from pathlib import Path

import numpy as np

from .investment import Investment, load_policy, rule
from .price_fit import BASE, COMMON, EXT, FLAT, RAW, ROOT

ORIGINAL = Path("results/study/raw")
SEEDS = BASE["seeds"]
PATHS = np.arange(*EXT["paths"])
W = [f"w{n}" for n in EXT["weights"]]
RULES = ["equal", "demand", "shortfall", "worst"]
KEYS = [
    "coverage",
    "gap",
    "minimum",
    "added_visits",
    "break_even_0",
    "break_even_4",
    "break_even_8",
]
CASES = ["regional", "replay", "common"]


def write(name, columns, rows):
    with (ROOT / f"{name}.csv").open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(columns.split())
        out.writerows(rows)


def interval(x):
    a = np.asarray(x)
    assert len(a) == 5
    mid = a.mean(0)
    radius = 2.776445105 * a.std(0, ddof=1) / np.sqrt(5)
    return mid, mid - radius, mid + radius


def paths():
    """Generate one common bank for both structures using the training simulator."""
    e = Investment(BASE)
    samples = []
    for seed in PATHS:
        e.reset(seed=int(seed))
        case = []
        for _ in range(BASE["horizon"]):
            info = e.step(np.zeros(len(e.base)))[-1]
            case.append([info[k] for k in ("known_demand", "price", "demand")])
        samples.append(case)
    known, cost, demand = np.moveaxis(np.asarray(samples), 2, 0)
    equal = cost / BASE["unit_price"] * COMMON
    np.testing.assert_allclose(known[:, 1:], demand[:, :-1])
    return known, cost, equal, demand


def simulate(known, prices, actor=None, schedule=None):
    """Batched simulation. Prices and current demand are visible before the order."""
    n, t, r = known.shape
    capacity = np.broadcast_to(np.array(BASE["capacity"], float), (n, r))
    stock, orders = [], []
    for i in range(t):
        if schedule is None:
            obs = np.column_stack([capacity, known[:, i], prices[:, i], np.full(n, i / t)]).astype(
                "f"
            )
            action = actor(obs)
            shares = np.exp(2 * np.asarray(action, float).clip(-1, 1))
            spend = BASE["budget"] * shares / shares.sum(1, keepdims=True)
        else:
            spend = schedule[:, i]
        capacity = capacity * (1 - BASE["depreciation"]) + spend / prices[:, i]
        stock.append(capacity)
        orders.append(spend)
    return np.stack(stock, 1), np.stack(orders, 1)


def incremental(cap, demand):
    """Path-by-quarter service added relative to the depreciating inherited stock."""
    q = np.arange(1, cap.shape[1] + 1)
    inherited = np.array(BASE["capacity"]) * (1 - BASE["depreciation"]) ** q[:, None]
    return (np.minimum(cap, demand) - np.minimum(inherited, demand)).sum(-1)


def report(cap, spend, demand):
    y = np.minimum(cap, demand)
    f = y / demand
    extra = incremental(cap, demand)
    if (extra < -1e-8).any():
        raise ValueError("Investment cannot reduce capacity relative to no investment")
    values = [
        100 * (y.sum(-1) / demand.sum(-1)).mean(1),
        100 * np.ptp(f, axis=-1).mean(1),
        100 * f.min(-1).mean(1),
        extra.sum(1),
    ]
    ratios = []
    for rate in EXT["rates"]:
        discount = (1 + rate) ** (-np.arange(demand.shape[1] + 1) / 4)
        costs = spend.sum(-1) @ discount[:-1]
        visits = extra @ discount[1:]
        ratios.append(costs.mean() / visits.mean())
    return np.column_stack(values), np.r_[np.mean(values, axis=1), ratios]


def validate(cap, spend, price):
    np.testing.assert_allclose(spend.sum(-1), BASE["budget"])
    assert np.isfinite(cap).all() and spend.min() > 0
    assert (spend.max(-1) / spend.min(-1) <= np.exp(4) + 1e-6).all()
    old = np.concatenate([np.broadcast_to(BASE["capacity"], cap[:, :1].shape), cap[:, :-1]], axis=1)
    np.testing.assert_allclose(cap, old * (1 - BASE["depreciation"]) + spend / price)


def account(cap, demand):
    """Service is installed capacity less unused slots, quarter by quarter.

    The first three columns are percentage points of system demand.
    The last three are counts summed over the horizon, averaged over paths.
    """
    idle = np.maximum(cap - demand, 0.0)
    slots = cap.sum(-1)
    spare = idle.sum(-1)
    used = np.minimum(cap, demand).sum(-1)
    np.testing.assert_allclose(slots - spare, used)
    values = np.stack([slots, spare, used], axis=-1)
    frac = 100 * values / demand.sum(-1, keepdims=True)
    return np.r_[frac.mean(axis=(0, 1)), values.sum(1).mean(0)]


def evaluate(traces=False):
    known, price, common, demand = paths()
    flat_costs = []
    for m in W:
        for seed in SEEDS:
            name = f"{m}-{seed}"
            r = json.loads((RAW / f"{name}.json").read_text())
            orig = json.loads((ORIGINAL / f"{name}.json").read_text())
            assert r["config"] == FLAT and r["steps"] == BASE["steps"]
            assert orig["args"] == r["args"] and orig["config"] == BASE
            assert (RAW / f"{name}.log").read_text().count("SPS:") == 32
            flat_costs.append([m, seed, r["elapsed_s"], r["peak_or_end_mib"]])
    write("compute", "method seed seconds peak_mib", flat_costs)
    np.savez_compressed(
        RAW / "paths.npz", seed=PATHS, known=known, price=price, common=common, demand=demand
    )
    results = {}
    service = {}
    rows, summary = [], []
    for method in RULES + W:
        for seed in SEEDS if method in W else [0]:
            name = f"{method}-{seed}"
            prior = None
            for case in CASES:
                if case == "replay" and method in RULES:
                    continue
                cost = price if case == "regional" else common
                folder = ORIGINAL if case == "regional" else RAW
                actor = None
                schedule = prior if case == "replay" else None
                if traces and case != "replay":
                    with np.load(RAW / f"{case}-{name}.npz") as log:
                        schedule = log["spend"]
                elif case == "replay":
                    if prior is None:
                        raise ValueError("Regional orders required for repricing")
                elif method in W:
                    actor = load_policy(folder / f"{name}.npz")
                else:

                    def actor(x, method=method):
                        return np.stack([rule(method, r) for r in x])

                cap, orders = simulate(known, cost, actor, schedule)
                validate(cap, orders, cost)
                if case == "regional":
                    prior = orders
                if case == "replay":
                    np.testing.assert_array_equal(orders, prior)
                _, vector = report(cap, orders, demand)
                # Shared exogenous arrays plus all orders suffice to reconstruct capacity.
                if not traces and case != "replay":
                    np.savez_compressed(RAW / f"{case}-{name}.npz", spend=orders)
                if method in W:
                    service.setdefault((case, method), []).append(account(cap, demand))
                rows.append([case, method, seed, *vector])
                results.setdefault((case, method), []).append(vector)
    for (case, method), values in results.items():
        for j, label in enumerate(KEYS):
            v = np.array(values)[:, j]
            summary.append(
                [case, method, label, *(interval(v) if len(v) > 1 else (v.item(), "", ""))]
            )
    write("outcomes", "case method seed " + " ".join(KEYS), rows)
    write("summary", "case method metric mean lo hi", summary)
    effects = {}
    for case in CASES:
        # Positive = coverage lost, gap reduced, minimum raised, added service lost,
        # or higher contribution needed to break even.
        effects[case] = (np.array(results[case, W[0]]) - results[case, W[1]]) * [
            1,
            1,
            -1,
            1,
            -1,
            -1,
            -1,
        ]
    # Post hoc accounting, equity minus standard. Saving idle slots offsets lost capacity.
    accounts = []
    for case in CASES:
        a = np.array(service[case, W[1]]) - service[case, W[0]]
        np.testing.assert_allclose(a[:, 2], -effects[case][:, 0])
        np.testing.assert_allclose(a[:, 5], -effects[case][:, 3])
        for j, label in enumerate(
            ("slots_pp", "unused_pp", "served_pp", "slots", "unused", "served")
        ):
            accounts.append([case, label, *interval(a[:, j]), *a[:, j]])
    write("capacity", "case metric change lo hi s11 s12 s13 s14 s15", accounts)
    effects["pricing"] = effects["regional"] - effects["replay"]
    effects["adaptation"] = effects["replay"] - effects["common"]
    effects["interaction"] = effects["regional"] - effects["common"]
    np.testing.assert_allclose(effects["interaction"], effects["pricing"] + effects["adaptation"])
    write(
        "contrasts",
        "case metric effect lo hi",
        [
            [name, label, *interval(a[:, j])]
            for name, a in effects.items()
            for j, label in enumerate(KEYS)
        ],
    )
    print("Common median", COMMON)
    for case, mat in effects.items():
        print(case, np.round(np.array(interval(mat)).T[:2], 3))


if __name__ == "__main__":
    start = time.perf_counter()
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--traces", action="store_true", help="Analyse logged orders without fitted weights"
    )
    evaluate(parser.parse_args().traces)
    print(f"Wall time {time.perf_counter() - start:.1f}s")
