"""Independent finite-candidate receding-horizon planner for the original MDP."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from .investment import load_policy
from .stress import BASE, PATHS, SCENARIOS, METRICS, SEEDS, POLICIES, simulate, shock_bank, read_cube

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT / "configs/extension.json").read_text())["planner"]
OUT = ROOT / "results/planning"
CANDIDATES = np.array(list(itertools.product(SPEC["logits"], repeat=4)), dtype=float)
raw_shares = np.exp(2 * CANDIDATES)
raw_shares /= raw_shares.sum(1, keepdims=True)
# Different offsets of logits can map to the exact same relative shares.
_, indices = np.unique(np.round(raw_shares, 12), axis=0, return_index=True)
ACTIONS = CANDIDATES[np.sort(indices)]
SHARES = raw_shares[np.sort(indices)]


def planner(cfg, w):
    """At each observed state plan constant shares, then apply only the first action."""
    h = cfg["horizon"]
    budget, decay = cfg["budget"], 1 - cfg["depreciation"]
    base, median_price = np.array(cfg["demand"]), np.array(cfg["unit_price"])
    gamma = SPEC["gamma"]
    fixed = budget * SHARES[None, :, :] / median_price

    def act(obs):
        t = int(round(float(obs[0, -1]) * h))
        if not np.allclose(obs[:, -1], t/h, atol=1e-6):
            raise ValueError("Batch must use the same decision time")
        if not 0 <= t < h:
            raise ValueError("Invalid decision time")
        cap = np.asarray(obs[:, :4], float)[:, None, :]
        actual_price = np.asarray(obs[:, 8:12], float)[:, None, :]
        stock = cap * decay + budget * SHARES[None, :, :] / actual_price
        score = np.zeros(stock.shape[:2], dtype=float)
        for q in range(t + 1, h + 1):
            if q > t + 1:
                stock = stock * decay + fixed
            demand = base * (1 + cfg["growth"]) ** q
            served = np.minimum(stock, demand)
            rates = served / demand
            score += gamma ** (q - t - 1) * (
                served.sum(-1) / demand.sum() - w * np.ptp(rates, axis=-1)
            )
        return ACTIONS[np.argmax(score, axis=1)]
    return act


def compute():
    scenarios = [{"id": "main", "label": "Main original paths", "overrides": {}}] + SCENARIOS
    # The main bank has 128 paths; pad nothing, store separate arrays per scenario.
    data = {}
    for sc in scenarios:
        seeds = np.arange(*BASE["test_seeds"]) if sc["id"] == "main" else PATHS
        cfg = dict(BASE, **sc["overrides"])
        shocks = shock_bank(seeds, cfg)
        arr = np.stack([simulate(cfg, shocks, planner(cfg, w)) for w in SPEC["weights"]])
        data[sc["id"]] = arr
        print(f"{sc['id']}: {len(ACTIONS)} candidates per decision, {len(seeds)} matched paths", flush=True)
    return data


def summarize(data, dest):
    import csv
    from .stress import interval
    # Main PPO path outcomes reconstructed from the original saved service and demand, no weights.
    with np.load(ROOT / "results/study/raw/shocks.npz", allow_pickle=False) as bank:
        demand = bank["demand"][0]
    base = {}
    for m in ("w0", "w0.25", "w2"):
        vals = []
        for s in SEEDS:
            with np.load(ROOT / f"results/study/raw/eval-{m}-{s}.npz", allow_pickle=False) as z:
                cap = z["capacity"][0]
            served = np.minimum(cap, demand)
            f = served / demand
            vals.append(np.column_stack((
                100 * (served.sum(-1) / demand.sum(-1)).mean(1),
                100 * np.ptp(f,axis=-1).mean(1),
                100 * f.min(-1).mean(1),
                served.sum((1,2)),
                100 * (f.min(-1) < 0.5).mean(1),
            )))
        base[m] = np.stack(vals)
    stress = read_cube(ROOT / "results/stress/outcomes.npz")
    rows = []
    for scenario, cube in data.items():
        if cube.shape != (len(SPEC["weights"]), 128 if scenario == "main" else len(PATHS), len(METRICS)):
            raise ValueError("Unexpected planner shape")
        if not np.isfinite(cube).all():
            raise ValueError("Non-finite planner results")
        for j, w in enumerate(SPEC["weights"]):
            m = f"w{w}"
            if scenario == "main":
                ppo = base[m]
            else:
                i = next(i for i, v in enumerate(SCENARIOS) if v["id"] == scenario)
                ppo = stress[i, [k for k, (method, _) in enumerate(POLICIES) if method == m]]
            plan = cube[j].mean(0)
            learned = ppo.mean(1)
            for k, metric in enumerate(METRICS):
                mean, lo, hi = interval(learned[:, k] - plan[k])
                rows.append([scenario, w, metric, plan[k], learned[:,k].mean(), mean, lo, hi])
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "comparison.csv").open("w", encoding="utf8", newline="") as f:
        wr=csv.writer(f, lineterminator="\n")
        wr.writerow(["scenario","weight","metric","planner","ppo","ppo_minus_planner","lo","hi"])
        wr.writerows(rows)


def main():
    import tempfile
    from scripts.verify import check_table
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--traces", action="store_true")
    args = parser.parse_args()
    original = OUT / "outcomes.npz"
    if args.traces:
        with np.load(original, allow_pickle=False) as z:
            data = {name:z[name] for name in z.files}
    else:
        data = compute()
    if args.verify:
        with np.load(original, allow_pickle=False) as z:
            if set(z.files) != set(data):
                raise ValueError("Missing scenario")
            for k, v in data.items():
                np.testing.assert_allclose(v, z[k], rtol=2e-6, atol=2e-5)
        with tempfile.TemporaryDirectory() as d:
            summarize(data, Path(d))
            check_table(Path(d)/"comparison.csv", OUT/"comparison.csv")
        print("Independent planner evidence verified.")
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        if not args.traces:
            np.savez_compressed(original, **data)
        summarize(data, OUT)


if __name__ == "__main__":
    main()
