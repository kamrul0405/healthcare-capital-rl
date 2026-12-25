# Exploratory stress-testing results

No additional training was performed. The original protocol and reported results are unchanged. This follow-up uses the separate [stress protocol](stress-protocol.md) and a fresh matched bank of 512 paths per scenario. Absolute policy levels and every planned contrast are available in the [summary](../results/stress/summary.csv) and [contrast table](../results/stress/contrasts.csv).

![Four panels comparing moderate equity PPO against standard PPO and the priority rule](../figures/stress/stress.png)

## Moderate equity PPO versus standard PPO

All values are percentage points, means and paired 95% seed-level t intervals. Across six scenarios and 19 policies, 58,368 twenty-quarter trajectories were evaluated (1,167,360 allocation decisions), with matched shocks rather than independent trajectories across policies. Coverage **cost**, gap **reduction**, minimum access **gain**, and low-access-quarter **reduction** are shown with positive magnitudes. A low-access quarter has at least one region serving under 50% of demand.

|Scenario|Coverage cost|Gap reduction|Minimum access gain|Low-access-quarter reduction|
|---|---:|---:|---:|---:|
|Fresh baseline|0.97 [0.69, 1.26]|12.73 [10.71, 14.75]|8.71 [7.28, 10.15]|0.96 [0.16, 1.77]|
|Growth|0.90 [0.61, 1.19]|11.34 [9.45, 13.22]|7.46 [6.32, 8.60]|24.59 [17.89, 31.29]|
|Volatility|0.45 [0.28, 0.63]|7.38 [5.95, 8.81]|5.55 [4.47, 6.63]|8.68 [6.11, 11.26]|
|Budget cut|0.82 [0.59, 1.05]|11.19 [9.03, 13.35]|7.60 [6.17, 9.03]|1.73 [0.41, 3.05]|
|Capacity loss|0.82 [0.49, 1.15]|14.99 [8.21, 21.77]|10.56 [5.45, 15.67]|35.04 [0.48, 69.60]|
|Combined|0.47 [0.23, 0.70]|7.90 [3.98, 11.82]|5.52 [2.71, 8.34]|23.86 [15.36, 32.36]|

The fresh baseline closely reproduces the originally reported trade-off on an independent path bank. In all six scenarios, the estimated penalty reduces the access gap and improves the minimum regional access, while mean coverage falls. Under combined stress the interval for gap reduction extends below the original 5 pp modelling preference, despite a smaller coverage cost. The original confirmatory decision is not replaced; these exploratory interval comparisons are descriptive, with no multiplicity correction.

## Moderate equity PPO versus worst-access-first

Coverage change is moderate PPO minus priority; gap reduction is priority minus moderate PPO. Negative gap reduction means the rule has a smaller gap.

|Scenario|Coverage change|Gap reduction|Minimum access change|Low-access-quarter reduction|
|---|---:|---:|---:|---:|
|Fresh baseline|-0.06 [-0.27, 0.15]|-0.96 [-1.48, -0.45]|-0.69 [-0.99, -0.38]|-0.00 [-0.00, -0.00]|
|Growth|0.03 [-0.17, 0.24]|-0.94 [-1.57, -0.30]|-0.62 [-1.09, -0.15]|-0.23 [-0.54, 0.08]|
|Volatility|-0.11 [-0.30, 0.07]|0.25 [-0.01, 0.52]|0.12 [-0.02, 0.25]|0.14 [-0.00, 0.29]|
|Budget cut|-0.00 [-0.14, 0.13]|-0.73 [-1.16, -0.31]|-0.56 [-0.82, -0.30]|-0.01 [-0.02, 0.00]|
|Capacity loss|0.15 [0.10, 0.20]|-1.94 [-2.17, -1.72]|-1.53 [-1.76, -1.30]|-3.02 [-4.40, -1.65]|
|Combined|0.18 [0.12, 0.24]|-2.15 [-2.84, -1.46]|-1.50 [-1.97, -1.02]|-8.36 [-10.90, -5.82]|

The priority rule remains difficult to beat. Under the combined stress it has mean minimum regional access of 50.05%, compared with 48.55% for moderate equity PPO and 43.03% for standard PPO. Low-access quarters occur on average 50.74% of the time under the rule, 59.10% under moderate equity PPO, and 82.96% under standard PPO. The strong penalty (weight 2) has mean gap 32.10 pp, minimum access 50.31%, and coverage 66.97% in this scenario, compared with 32.57 pp, 50.05%, 67.00% for the rule; these policy levels do not establish an optimal penalty or superiority.

## Caveats

- The shocks and thresholds are hypothetical design choices, not clinically estimated quantities. The original structure, independent lognormal shocks and action bounds are retained. Changing parameters does not search for the worst possible failure case.
- Confidence intervals are conditional on the new matched bank and only five fitted seeds. They do not incorporate uncertainty in clinical model structure or scenario choice, and the 50% low-access cutoff is illustrative.
- The policy is frozen; no conclusions are drawn about policies retrained under stress. The simple rule is a valid, strong comparator in every condition.
- In the full Git clone, the batched evaluator was cross-checked against the original Gymnasium environment at three paths for each policy and scenario. The supplementary archive contains outcomes, not actor weights, and can reproduce only the summaries and artwork.

## Reproduction

Run `python -m src.stress --verify` in the full clone, or `python -m src.stress --verify --traces` with the supplementary archive. The separate figure can be checked with `python scripts/stress_figure.py --verify`. The main verifier runs these checks too.
