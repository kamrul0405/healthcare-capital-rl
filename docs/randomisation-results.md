# Domain generalisation and regional workload transfer (exploratory)

## Controlled design
The [protocol](randomisation-protocol.md) was committed as a13cad9 before the new training. Both objectives (w=0 and w=0.25) use 98,304 environment steps, five paired seeds, one CPU thread per worker and the same pinned PPO implementation as the earlier budget extension. Ten new randomised fits completed 983,040 environment steps in 17.27 worker-minutes (101.7–109.2 s each). Randomisation is restricted to independently sampled growth, demand volatility and starting capacity; no changes to prices, budget, network, or reward during this contrast. The ensemble-training idea has precedent in [Rajeswaran et al., ICLR 2017](https://arxiv.org/abs/1610.01283); our simple uniform episode sampling is not their adversarial EPOpt algorithm.

All twenty actors plus worst-access-first were replayed on 256 new matched paths in each of five pre-specified scenarios (26,880 trajectories). Positive coverage/reward differences favour randomised PPO; negative gap differences denote narrowing. The table is randomised minus nominal **moderate equity PPO** (w=.25), percentage points, paired 95% t intervals conditional on the test bank.

| Case | Coverage change | Gap change | Objective change (H-0.25G) |
|---|---:|---:|---:|
| Nominal | +0.60 (0.32, 0.89) | +6.04 (3.44, 8.63) | -0.91 (-1.32, -0.50) |
| Mixed | +0.62 (0.33, 0.91) | +4.31 (0.96, 7.65) | -0.46 (-1.00, 0.09) |
| Capacity shift | +1.16 (0.69, 1.64) | -4.99 (-6.99, -2.99) | +2.41 (1.80, 3.02) |
| Extrapolation | +0.08 (-0.15, 0.31) | +0.76 (-2.01, 3.52) | -0.11 (-0.57, 0.36) |
| Budget cut | +0.37 (0.17, 0.58) | +3.86 (2.19, 5.52) | -0.59 (-0.83, -0.35) |
| Mean of four nonnominal cases | +0.56 (0.29, 0.83) | +0.98 (-0.97, 2.94) | +0.31 (0.02, 0.60) |

The pre-specified mean reward objective rises, but the improvement is concentrated in the capacity-shift case where region A becomes the relative bottleneck. The training distribution improves response to changed initial capacity rankings; it also moves policy spending away from persistent shortfalls in the nominal environment. The capacity-shift case approaches (does not exceed) the priority rule's objective: randomized PPO minus rule -0.25 pp (-0.64, 0.15), rather than nominal PPO's -2.66 (-3.14, -2.18). It is not generally superior. Under the unseen budget cut the nominal actor slightly exceeds the priority rule (+0.12 pp, 0.09–0.14), whereas the randomised actor loses -0.47 (-0.74,-0.21). The unpenalised randomised actor's mean reward change across four nonnominal cases is -0.05 pp (-0.26, 0.15). All five metrics, both weights, all individual seed differences and rule comparisons are in the CSVs; no tuning or selective reporting.

![Domain generalisation](../figures/randomisation/domain.png)

## Observed regional workload transfer
The [regional protocol](icb-protocol.md) was committed as 26c2a00 before evaluation. Twelve full NHS England DM01 monthly extracts from April 2024–March 2025 were hash-checked against the established national dataset. The 42 identified commissioner-parent integrated care boards (ICBs) contributed 1,992,996 completed echocardiography procedures, with 16,876 remaining national procedures outside the qualifying ICB groups (national total 2,009,872). Across quarterly ICB profiles, the relative activity factor ranged 0.828–1.307. These are aggregate completed procedures, not referrals, unmet need or prevalence. All 504 ICB-month totals and original archive hashes are in [data/icb_echo.csv](../data/icb_echo.csv).

Every ICB was assigned to every synthetic region position once through 42 cyclic panels, with 128 fresh matched paths per panel (112,896 trajectories including the priority rule; 115,584 including the unchanged baseline). The repeated quarterly factors multiply synthetic demand; neither capacity nor equipment prices are empirically calibrated. On this regional workload perturbation:
- Moderate nominal PPO: coverage 80.53%, gap 22.03 pp, reward 75.02 pp.
- Moderate randomised PPO: coverage 81.05%, gap 26.94 pp, reward 74.31 pp.
- Priority rule: coverage 80.60%, gap 22.56 pp, reward 74.96 pp.
- Randomised minus nominal: coverage +0.52 pp (0.26, 0.77), gap +4.91 pp (2.80, 7.02), minimum access -3.12 pp (-4.39, -1.84), reward -0.71 pp (-1.05, -0.37). Without the workload perturbation the reward difference is -0.89 (-1.29, -0.48).
- The unpenalised randomised actor had coverage -0.22 pp (-0.40, -0.04) and gap -2.94 pp (-5.42, -0.46) relative to nominal unpenalised PPO.

![ICB workload](../figures/randomisation/icb.png)

Thus generic domain randomisation helped transfer specifically when the spatial bottleneck moved, but not when observed regional workload variation was superimposed on the original structure. The point is a trade-off between robustness to structural change and performance on near-nominal cases, not a claim of a clinically validated or universally better policy. The five training-seed intervals condition on the fixed paths and panels. Overlapping cyclic panels do not constitute 42 independent datasets; no adjustment for multiple exploratory contrasts or clinical inference is attempted.

## Reproduction
```powershell
python -m src.randomised_fit --workers 2
python -m src.randomisation_eval --verify
python -m src.icb_workload --verify
python scripts/randomisation_figure.py --verify
python scripts/icb_figure.py --verify
```
The supplementary archive excludes fitted actors; use `--verify --traces` for both numerical evaluators to audit the recorded outcomes. For source rebuild use `python -m src.icb_workload --extract paper/dm01 --verify` with the twelve original hash-matched NHS extracts. Initial parameter ranges and every held-out scenario are fixed in the committed configuration. No actual clinical, financial or capital allocation recommendations are implied.
