"""Outpatient capital decisions, followed by a quarter of service.

All inputs are synthetic. Quantities are divisible quarterly appointment capacity
and arbitrary units of capital. No economic or clinical calibration is assumed.
"""
from pathlib import Path
import numpy as np
from .regions import Regions


class Investment(Regions):
    """The pilot charged the current service rate before installation.

    Here the reward for the investment in t measures its service in t+1.
    Demand and costs are observed before acting, next demand is hidden.
    """

    def step(self, action):
        a = np.asarray(action, dtype=float)
        if a.shape != self.base.shape or not np.isfinite(a).all():
            raise ValueError("One finite action required per region")
        shares = np.exp(2 * a.clip(-1, 1))
        spend = self.c["budget"] * shares / shares.sum()
        before = self.capacity
        price, demand = self.cost, self.demand
        self.capacity = (1 - self.c["depreciation"]) * before + spend / price
        self.t += 1
        obs = self.observe()
        served = np.minimum(self.capacity, self.demand)
        access = served / self.demand
        coverage = served.sum() / self.demand.sum()
        gap = np.ptp(access)
        info = dict(before=before, price=price, known_demand=demand, spend=spend,
                    capacity=self.capacity, demand=self.demand, access=access,
                    coverage=coverage, gap=gap, treated=served.sum())
        return obs, float(coverage - self.weight * gap), self.t == self.c["horizon"], False, info


def save_policy(state, path: Path):
    """Keep just the deterministic evaluation actor and frozen normalisation."""
    import gymnasium as gym
    env = state["envs"].envs[0]
    while not isinstance(env, gym.wrappers.NormalizeObservation):
        env = env.env
    model = state["agent"].actor_mean.eval()
    layers = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    np.savez_compressed(path, mean=env.obs_rms.mean, var=env.obs_rms.var,
                        epsilon=env.epsilon, **layers)
    # Compare NumPy evaluation against the source actor before releasing it.
    import torch
    inputs = np.random.default_rng(423).standard_normal((64,len(env.obs_rms.mean)))
    x = (inputs * np.sqrt(env.obs_rms.var + env.epsilon) + env.obs_rms.mean)
    reference = model(torch.as_tensor(inputs, dtype=torch.float32)).detach().cpu().numpy()
    np.testing.assert_allclose(load_policy(path)(x), reference, atol=5e-6, rtol=2e-5)


def load_policy(path):
    with np.load(path, allow_pickle=False) as f:
        params = dict(f)

    def act(obs):
        z = (obs - params["mean"]) / np.sqrt(params["var"] + params["epsilon"])
        z = z.clip(-10,10).astype(np.float32)
        for i in (0,2,4):
            z = z @ params[f"{i}.weight"].T + params[f"{i}.bias"]
            if i != 4:
                z = np.tanh(z)
        return z
    return act


def rule(name, obs):
    """Choose using only the pre-decision observation. Shared action limits."""
    capacity, demand, _ = np.split(obs[:-1],3)
    if name == "equal":
        return np.zeros_like(capacity)
    if name == "worst":
        a = -np.ones_like(capacity)
        a[np.argmin(capacity / demand)] = 1
        return a
    if name == "demand":
        score = demand
    elif name == "shortfall":
        score = np.maximum(0, demand - capacity)
        if not score.any():
            return np.zeros_like(capacity)
    else:
        raise ValueError(name)
    # Ratios larger than exp(4) are infeasible. Give zeros the smallest share.
    return 1 + np.log(np.maximum(np.exp(-4), score/score.max())) / 2
