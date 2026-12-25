# Alternative equity reward and chronological NHS workload replay

## Design and provenance

The [protocol](forward-protocol.md) was committed at a345278 before the new data download, training and evaluation. We added five matched 98,304-step PPO fits (491,520 transitions, 8.60 worker-minutes, 92.8–109.1 s each) in exactly the original environment. The alternative reward is H+0.25 min(access), which removes the explicit penalty on the highest-served region from the original H−0.25G. Both terms are dimensionless and common evaluation scores are computed from physical outcomes rather than comparing training reward scales. No weight tuning, checkpoint selection or suppression of negative results.

We downloaded the official revised full provider–commissioner extracts for fiscal years [2023–24](https://www.england.nhs.uk/statistics/statistical-work-areas/diagnostics-waiting-times-and-activity/monthly-diagnostics-waiting-times-and-activity/monthly-diagnostics-data-2023-24/) and [2025–26](https://www.england.nhs.uk/statistics/statistical-work-areas/diagnostics-waiting-times-and-activity/monthly-diagnostics-waiting-times-and-activity/monthly-diagnostics-data-2025-26/), and reprocessed the 12 prior 2024–25 files. All 36 monthly archive hashes, URLs, 3,024 aggregate modality-ICB-month rows and national reconciliation checks are recorded. Every one of the previous 504 2024–25 ICB echo activity counts is exactly reproduced. All 42 commissioner-parent ICBs have complete positive activity series for both modalities and all months. No patient-level data.

| Modality | 2023–24 completed activity | 2024–25 | 2025–26 | Total |
|---|---:|---:|---:|---:|
| Echocardiography | 1,800,092 | 1,992,996 | 2,046,102 | 5,839,190 |
| MRI | 4,331,724 | 4,765,482 | 4,986,566 | 14,083,772 |
| Total | 6,131,816 | 6,758,478 | 7,032,668 | 19,922,962 |

These are ICB-assigned completed procedures, not unique patients, total national activity, actual demand or capacity. The quarterly factors across both modalities ranged 0.687–1.543 relative to the first-year mean. March 2024 waitlist divided by preceding quarterly activity ranged 0.132–0.607; this ratio only determines the order of synthetic initial access in the pressure-ranked scenario. Waiting-list data, including 13+ weeks counts, are audited but not used as observed policy outcomes.

## Results

The fresh synthetic comparison (256 paired paths per case) evaluates standard PPO, nominal range PPO, randomised range PPO, minimum-access PPO and priority rule. Relative to nominal range PPO, the minimum objective produced:
- On base: coverage +0.27 pp (0.04, 0.50), gap +2.71 pp (1.15, 4.26), minimum access −1.42 pp (−2.26, −0.58), common minimum objective −0.09 pp (−0.18, 0.01). A direct minimum bonus did not automatically improve minimum access.
- Capacity shift: coverage +0.68 pp (−0.14, 1.50), gap −2.11 pp (−5.85, 1.63), minimum access +1.31 pp (0.07, 2.55), common range objective +1.21 pp (−0.43, 2.85). Priority still achieves higher coverage and lower gap than the alternative. This is evidence about transfer to an altered initial configuration, not a conclusive algorithm comparison.

Chronological replay starts with Jan–Mar 2024 factors, then follows the next eight actual quarterly factors without repetition. Capacity carries over between fiscal years. 2025–26 is held out in time and MRI is a new modality. Each modality uses 42 cyclic panels, two starting-state regimes and 128 independent matched paths per panel/regime from a new bank. The four policy groups (five actors each) plus priority produce 451,584 eight-quarter trajectories, alongside 10,752 new synthetic trajectories. The table reports minimum-objective minus nominal range PPO on the 2025–26 holdout, paired 95% intervals conditional on paths and panels.

| Modality / starting stock | Coverage change (pp) | Gap change (pp) | Minimum access change (pp) |
|---|---:|---:|---:|
| Echo / original | +0.11 (0.01, 0.21) | +1.29 (0.67, 1.91) | −0.79 (−1.23, −0.35) |
| Echo / pressure-ranked | +0.37 (−0.01, 0.76) | −0.73 (−1.99, 0.53) | +0.67 (−0.15, 1.50) |
| MRI / original | +0.14 (0.03, 0.25) | +1.77 (0.86, 2.69) | −0.90 (−1.53, −0.27) |
| MRI / pressure-ranked | +0.38 (0.01, 0.75) | −0.60 (−1.97, 0.78) | +0.32 (−0.25, 0.89) |

Under original stock, the minimum objective slightly increased total coverage but worsened equity in both modalities. Under pressure-ranked stock, all three contrasts point in a favourable direction, though only MRI coverage clears zero; no joint gain is established. Randomised range PPO also improves the pressure-ranked comparison to nominal range PPO, but the priority rule remains a strong comparator. For example on pressure-ranked MRI, nominal range PPO has 70.67% coverage, 30.84 pp gap and 56.57% minimum; randomised range PPO has 71.35%, 27.55 pp and 58.39%; minimum objective 71.05%, 30.25 pp and 56.89%; priority 71.33%, 23.31 pp and 61.05%. In pressure-ranked echo the priority rule has the best mean coverage and minimum, and lowest gap, of these tested policies. This reinforces the main conclusion: selection of reward and model assumptions matters more than complexity alone.

![Forward workload replay](../figures/forward/forward.png)

## Limits and reproduction

This is a temporal and modality transfer test inside a synthetic simulator, not clinical validation or a causal estimate. Completed procedures are jointly determined by capacity, need and reporting; a waiting-list stock/flow ratio is only a pressure proxy. Cyclic panels overlap and conditional seed intervals do not measure clinical, regional or temporal sampling uncertainty. No multiplicity adjustment or real-world policy recommendation.

```powershell
python -m src.minimum_fit --workers 2
python -m src.forward_data --fetch
python -m src.forward_eval --verify
python scripts/forward_figure.py --verify
```
The source rebuild uses 24 new raw archives in paper/dm01-forward and the 12 prior archives in paper/dm01. For offline verification of the published supplement, use python -m src.forward_eval --verify --traces. Original data are retained in the aggregate tables with hashes; full raw archives can be recovered from the identified sources. All results and paired intervals include both years, both modality groups, both stock regimes and every actor.
