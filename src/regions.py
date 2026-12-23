"""A stylised, fully synthetic quarterly outpatient capacity model."""
import numpy as np
import gymnasium as gym


class Regions(gym.Env):
    def __init__(self, cfg, weight=0., price=1.):
        self.c, self.weight, self.price = cfg, weight, price
        self.base = np.array(cfg["demand"], float)
        n = len(self.base)
        self.action_space = gym.spaces.Box(-1., 1., (n,), np.float32)
        self.observation_space = gym.spaces.Box(0., np.inf, (3*n+1,), np.float32)

    def observe(self):
        c = self.c
        shock = self.np_random.normal(size=(2,len(self.base)))
        self.demand = self.base*(1+c["growth"])**self.t*np.exp(c["demand_sd"]*shock[0])
        self.cost = self.price*np.array(c["unit_price"])*np.exp(c["price_sd"]*shock[1])
        return np.r_[self.capacity, self.demand, self.cost, self.t/c["horizon"]].astype("f")

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        self.capacity = np.array(self.c["capacity"],float)
        return self.observe(), {}

    def step(self, action):
        a = np.clip(np.asarray(action,float),-1,1)
        shares = np.exp(2*a)
        spend = self.c["budget"] * shares/shares.sum()
        # Orders enter service next quarter. Only today's capacity treats today's demand.
        served = np.minimum(self.demand,self.capacity)
        access = served/self.demand
        coverage = served.sum()/self.demand.sum()
        gap = np.ptp(access)
        info = dict(coverage=coverage,gap=gap,minimum=access.min(),treated=served.sum(),
                    spend=spend.tolist(),demand=self.demand.tolist(),cost=self.cost.tolist(),
                    access=access.tolist(),capacity=self.capacity.tolist())
        self.capacity = self.capacity*(1-self.c["depreciation"])+spend/self.cost
        self.t += 1
        return self.observe(), coverage-self.weight*gap, self.t==self.c["horizon"], False, info
