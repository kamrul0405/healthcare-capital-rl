# Independent controls and longer-budget outcomes

All analyses are exploratory follow-ups to the original protocol; no policies or results were removed. The extension protocol was committed before evaluation. All generated outcomes are recorded and independently verifiable.

## Random control
Five seeds and 100 episodes per seed in the original InvertedPendulum-v4 environment yielded mean return 6.182, with seed means 5.63–6.87. The original training final-100 mean was 987.94, demonstrating learning above this random controller. Evaluation and training windows differ; the v1 published curve is only a qualitative reproduction. See [episodes](../results/random_control/episodes.csv).

## Model-based comparator
The planner selects one of 65 feasible constant-share sequences by evaluating median demand and price predictions over the remaining horizon. The immediate price is observed, and future actual random shocks are unavailable. It reapplies this calculation after every quarter. Unlike PPO, it knows model dynamics; its discrete candidate set is not an optimal MPC solution.

On the main matched paths, moderate-equity PPO has a larger gap than the planner (0.63 pp, paired 95% interval 0.09–1.16) and coverage difference −0.17 pp (−0.38 to 0.04). Strong-equity PPO achieves a 0.67 pp smaller gap than its planner, but sacrifices 0.18 pp coverage. The standard PPO versus its planner also trades aggregate coverage for a lower disparity despite a coverage-only reward; finite training and the finite planner candidate set may both matter. See [all planning comparisons](../results/planning/comparison.csv), including all six stress scenarios.

## Matched budget sensitivity
Ten new regional-price PPO fits used 98,304 steps, retaining w=0 and w=0.25 and five matched seeds. Both budgets were evaluated on an independent 128-path bank. The longer schedule also lengthens the learning-rate anneal.

|Comparison|Coverage change (pp)|Gap reduction (pp)|Minimum access change (pp)|
|---|---:|---:|---:|
|Equity vs standard, 65,536 steps|-0.96 (-1.24---0.68)|12.46 (10.60--14.32)|8.53 (7.14--9.92)|
|Equity vs standard, 98,304 steps|-1.14 (-1.29---0.99)|15.68 (13.51--17.85)|10.87 (9.38--12.36)|
|Longer vs original, standard|0.19 (0.14--0.25)|-2.09 (-2.89---1.29)|-1.55 (-1.91---1.19)|
|Longer vs original, equity|0.02 (-0.11--0.14)|1.13 (0.64--1.62)|0.79 (0.49--1.09)|

All means with paired 95% seed-level intervals conditional on the matched test bank. The longer equity model narrows its own gap with little coverage change. Standard PPO becomes more coverage-focused and more unequal. Relative equity policy gains are therefore larger, but the estimated coverage cost exceeds one pp; the original joint condition is not established. This is a budget/schedule sensitivity and does not establish convergence.

See [all seed-level contrasts](../results/budget/contrasts.csv), [levels](../results/budget/summary.csv), and [compute records](../results/budget/compute.csv). Raw 20-fit metadata and logs link the original and new conditions. The budget figure shows within-objective raw rewards and matched held-out outcomes; raw rewards for different equity weights are not directly comparable.
