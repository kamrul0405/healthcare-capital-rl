"""Post hoc, independent-bank stress test of frozen regional-price policies."""
import argparse
import csv
import json
from pathlib import Path
import tempfile

import numpy as np

from .investment import Investment, load_policy, rule

ROOT = Path(__file__).resolve().parents[1]
BASE = json.loads((ROOT / "configs/study.json").read_text(encoding="utf8"))
SPEC = json.loads((ROOT / "configs/stress.json").read_text(encoding="utf8"))
RAW = ROOT / "results/study/raw"
OUT = ROOT / "results/stress"
RULES = ("equal", "demand", "shortfall", "worst")
SEEDS = BASE["seeds"]
POLICIES = [(m, 0) for m in RULES] + [
    (f"w{w}", s) for w in BASE["weights"] for s in SEEDS
]
PATHS = np.arange(*SPEC["paths"])
METRICS = SPEC["metrics"]
SCENARIOS = SPEC["scenarios"]
THRESHOLD = SPEC["low_access_threshold"]
T95 = 2.7764451051977987


def shock_bank(seeds, cfg):
    """Match the sequence of Gymnasium reset/step draws in the original environment."""
    h, n = cfg["horizon"], len(cfg["demand"])
    return np.stack([
        np.random.default_rng(int(s)).normal(size=(h + 1, 2, n)) for s in seeds
    ])


def paths(cfg, shocks):
    t = np.arange(cfg["horizon"] + 1)[None, :, None]
    demand = np.array(cfg["demand"]) * (1 + cfg["growth"]) ** t
    demand = demand * np.exp(cfg["demand_sd"] * shocks[:, :, 0, :])
    price = np.array(cfg["unit_price"]) * np.exp(cfg["price_sd"] * shocks[:, :, 1, :])
    return demand, price


def simulate(cfg, shocks, actor):
    """Vectorised original one-period purchase-to-service transition."""
    demand, cost = paths(cfg, shocks)
    n, h, r = len(shocks), cfg["horizon"], len(cfg["capacity"])
    cap = np.broadcast_to(np.array(cfg["capacity"], dtype=float), (n, r)).copy()
    values = np.empty((n, h, len(METRICS)), dtype=float)
    for q in range(h):
        obs = np.column_stack((cap, demand[:, q], cost[:, q], np.full(n, q / h))).astype("f")
        actions = np.asarray(actor(obs), dtype=float)
        if actions.shape != (n, r) or not np.isfinite(actions).all():
            raise ValueError("Invalid actor output")
        unnormalised = np.exp(2 * actions.clip(-1, 1))
        spend = cfg["budget"] * unnormalised / unnormalised.sum(1, keepdims=True)
        np.testing.assert_allclose(spend.sum(1), cfg["budget"])
        cap = cap * (1 - cfg["depreciation"]) + spend / cost[:, q]
        served = np.minimum(cap, demand[:, q + 1])
        regional = served / demand[:, q + 1]
        values[:, q] = np.column_stack((
            100 * served.sum(1) / demand[:, q + 1].sum(1),
            100 * np.ptp(regional, axis=1),
            100 * regional.min(1),
            served.sum(1),
            100 * (regional.min(1) < THRESHOLD),
        ))
    result = values.mean(1)
    result[:, 3] *= h
    return result


def scalar_reference(cfg, seed, policy):
    """One-path reference using the original Gymnasium environment."""
    env = Investment(cfg)
    obs, _ = env.reset(seed=int(seed))
    rows = []
    for _ in range(cfg["horizon"]):
        obs, _, _, _, info = env.step(policy(obs))
        regional = info["access"]
        rows.append([
            100 * info["coverage"], 100 * info["gap"], 100 * regional.min(),
            info["treated"], 100 * (regional.min() < THRESHOLD),
        ])
    result = np.mean(rows, axis=0)
    result[3] *= cfg["horizon"]
    return result


def run_actors():
    shocks = shock_bank(PATHS, BASE)
    out = np.empty((len(SCENARIOS), len(POLICIES), len(PATHS), len(METRICS)))
    for i, sc in enumerate(SCENARIOS):
        cfg = dict(BASE, **sc["overrides"])
        for j, (method, seed) in enumerate(POLICIES):
            if seed:
                single = load_policy(RAW / f"{method}-{seed}.npz")
                actor = single
            else:
                def single(row, method=method):
                    return rule(method, row)

                def actor(obs, method=method):
                    return np.stack([rule(method, row) for row in obs])
            out[i, j] = simulate(cfg, shocks, actor)
            # Guard batched math/timing against the existing simulator in every scenario.
            for k in (0, len(PATHS) // 2, len(PATHS) - 1):
                np.testing.assert_allclose(
                    out[i, j, k], scalar_reference(cfg, PATHS[k], single),
                    rtol=2e-6, atol=2e-5,
                )
        print(f"{sc['label']}: {len(POLICIES)} policies evaluated on {len(PATHS)} paths", flush=True)
    return out


def labels():
    return dict(
        scenarios=np.array([x["id"] for x in SCENARIOS]),
        policies=np.array([x[0] for x in POLICIES]),
        training_seeds=np.array([x[1] for x in POLICIES]),
        paths=PATHS,
        metrics=np.array(METRICS),
    )


def validate_cube(cube):
    expected = (len(SCENARIOS), len(POLICIES), len(PATHS), len(METRICS))
    if cube.shape != expected or not np.isfinite(cube).all():
        raise ValueError("Invalid stress-test dimensions or non-finite result")
    metric = cube[..., [0, 1, 2, 4]]
    if (metric < -1e-8).any() or (metric > 100 + 1e-8).any() or (cube[..., 3] <= 0).any():
        raise ValueError("Stress-test outcome outside feasible range")
    if (cube[..., 2] > cube[..., 0] + 1e-8).any():
        raise ValueError("Minimum regional access cannot exceed system coverage")


def read_cube(path):
    with np.load(path, allow_pickle=False) as z:
        for key, value in labels().items():
            np.testing.assert_array_equal(z[key], value)
        cube = z["outcomes"]
    validate_cube(cube)
    return cube


def interval(v):
    if len(v) == 1:
        return float(v[0]), "", ""
    if len(v) != len(SEEDS) or len(SEEDS) != 5:
        raise ValueError("This frozen protocol assumes five training seeds")
    mid = v.mean()
    half = T95 * v.std(ddof=1) / np.sqrt(len(v))
    return mid, mid - half, mid + half


def write_csv(path, header, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def tables(cube, dest):
    validate_cube(cube)
    means = cube.mean(axis=2)
    table, contrast = [], []
    order = list(dict.fromkeys(m for m, _ in POLICIES))
    for i, scenario in enumerate(SCENARIOS):
        by_method = {
            method: means[i, [j for j, (m, _) in enumerate(POLICIES) if m == method]]
            for method in order
        }
        for method, mat in by_method.items():
            for k, metric in enumerate(METRICS):
                table.append([scenario["id"], method, metric, *interval(mat[:, k])])
        for a, b in (("w0.25", "w0"), ("w2", "w0"), ("w0.25", "worst")):
            delta = by_method[a] - by_method[b]
            for k, metric in enumerate(METRICS):
                contrast.append([scenario["id"], a, b, metric, *interval(delta[:, k]), *delta[:, k]])
    dest.mkdir(parents=True, exist_ok=True)
    write_csv(dest / "summary.csv", ("scenario", "method", "metric", "mean", "lo", "hi"), table)
    write_csv(dest / "contrasts.csv", ("scenario", "first", "second", "metric", "mean", "lo", "hi", *(f"s{s}" for s in SEEDS)), contrast)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--traces", action="store_true", help="Use bundled path-level outcomes, not weights")
    cli.add_argument("--verify", action="store_true", help="Compare in isolation without overwriting bundled evidence")
    args = cli.parse_args()
    original = OUT / "outcomes.npz"
    cube = read_cube(original) if args.traces else run_actors()
    validate_cube(cube)
    if args.verify:
        from scripts.verify import check_table
        np.testing.assert_allclose(cube, read_cube(original), rtol=2e-6, atol=2e-5)
        with tempfile.TemporaryDirectory(prefix="bioe-stress-") as temp:
            dest = Path(temp)
            tables(cube, dest)
            for name in ("summary.csv", "contrasts.csv"):
                check_table(dest / name, OUT / name)
        print("Stress-test cube and both tables verified.")
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        if not args.traces:
            np.savez_compressed(original, outcomes=cube, **labels())
        tables(cube, OUT)


if __name__ == "__main__":
    main()
