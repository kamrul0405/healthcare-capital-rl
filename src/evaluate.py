"""Evaluate frozen PPO actors and deterministic comparators on paired paths."""
import time
import json
from pathlib import Path
import numpy as np
from .investment import Investment, load_policy, rule

CFG = json.loads(Path("configs/study.json").read_text())
RAW = Path("results/study/raw")
RULES = ["equal","demand","shortfall","worst"]
FIELDS = ["before","price","known_demand","spend","capacity","demand"]


def jobs():
    for name in RULES:
        yield name, 0
    for weight in CFG["weights"]:
        for seed in CFG["seeds"]:
            yield f"w{weight}", seed


class ActivityPattern(Investment):
    """Supplementary stress only. First service quarter uses April–June index."""
    totals = np.loadtxt("data/echo.csv", delimiter=",", skiprows=1, usecols=2).reshape(4,3).sum(1)
    pattern = totals / totals.mean()

    def observe(self):
        obs = super().observe()
        self.demand *= self.pattern[(self.t-1) % 4]
        n = len(self.base)
        obs[n:2*n] = self.demand
        return obs


def evaluate(name, seed, activity=False):
    if seed:
        path = RAW / f"{name}-{seed}.npz"
        policy = load_policy(path)
    else:
        def policy(x):
            return rule(name, x)
    folder = RAW / "activity" if activity else RAW
    folder.mkdir(exist_ok=True)
    prices = [1] if activity else CFG["price_multipliers"]
    paths = range(*CFG["test_seeds"])
    shape = (len(prices), len(paths), CFG["horizon"], len(CFG["demand"]))
    traces = {f: np.empty(shape) for f in FIELDS}
    for p, price in enumerate(prices):
        env = (ActivityPattern if activity else Investment)(CFG, price=price)
        for i, scenario in enumerate(paths):
            obs,_ = env.reset(seed=scenario)
            for t in range(CFG["horizon"]):
                obs,_,done,_,info = env.step(policy(obs))
                assert done == (t == CFG["horizon"]-1)
                for f in FIELDS:
                    traces[f][p,i,t] = info[f]
    # Store the common shock bank once, verify exact equality for every other method.
    shared = {key: traces.pop(key) for key in ("price","known_demand","demand")}
    shocks = folder / "shocks.npz"
    if name == "equal":
        np.savez_compressed(shocks, **shared, seeds=list(paths), prices=prices)
    with np.load(shocks) as reference:
        for key, value in shared.items():
            np.testing.assert_array_equal(value,reference[key])
    np.savez_compressed(folder / f"eval-{name}-{seed}.npz", **traces)


if __name__ == "__main__":
    start = time.perf_counter()
    for name, seed in jobs():
        evaluate(name,seed)
        evaluate(name,seed,activity=True)
    print(f"Evaluation completed in {time.perf_counter()-start:.2f} seconds")

