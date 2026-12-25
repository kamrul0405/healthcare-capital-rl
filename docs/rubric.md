# Evidence guide

The paper covers a scaled PPO reproduction, the main investment comparison and a separate test of regional equipment prices. All inputs are synthetic except for the source curve readings and the national activity pattern used in a sensitivity check.

|Research component|Where to find the evidence|
|---|---|
|Question and contribution|[Initial investment protocol](protocol.md) fixed the thresholds before the main fits. [Price protocol](price-protocol.md) defined the subsequent price comparison.|
|Method and literature|[Methods and sources](methods.md), [implementation](../vendor/ppo_continuous_action.py), [licence](../vendor/LICENSE) and [data provenance](../data/README.md).|
|Reproduction and design|[Benchmark](../results/study/replication.csv), [source comparison](../results/study/landmarks.csv), [training settings](../configs/study.json) and [price settings](../configs/prices.json).|
|Results and interpretation|[Main effects](../results/study/effects.csv), [priority rule](../results/study/priority.csv), [fixed schedules](../results/study/feedback.csv), [price contrasts](../results/prices/contrasts.csv) and [capacity accounting](../results/prices/capacity.csv).|
|Reporting and reproducibility|[Environment](environment.md), [offline verifier](../scripts/verify.py), [figure exports](../figures/journal) and [README](../README.md).|

## Paper and analysis files

|Pages|Figures and tables|Supporting files|
|---|---|---|
|1–3|Tables 1 and 2. Initial conditions and PPO settings.|[Simulator](../src/investment.py), [configuration](../configs/study.json), [training records](../results/study/raw).|
|4–5|Figures 1 and 2, Table 3. Decision timing, matched steps and compute.|[Source readings](../results/study/figure3_reference.csv), [local windows](../results/study/landmarks.csv), [fit times](../results/study/compute.csv), [price fit times](../results/prices/compute.csv).|
|6|Figure 3, Table 4. Primary test and two sensitivity checks.|[Effects](../results/study/effects.csv), [policy levels](../results/study/summary.csv), [national activity](../data/echo.csv).|
|7|Figure 4, Table 5. Pricing, coverage and capital recovery.|[Paired contrasts](../results/prices/contrasts.csv), [price sweep](../results/prices/sweep.csv), [capital recovery](../results/prices/summary.csv), [bootstrap](../results/prices/bootstrap.csv).|
|8|Figures 5 and 6, Table 6. Regional access, investment and utilisation.|[Quarterly outcomes](../results/study/quarterly.csv), [service accounting](../results/prices/capacity.csv), [fixed spending controls](../results/study/feedback.csv).|
|9|Limitations, conclusions, availability and references.|[Methods and limitations](methods.md), [research software](../README.md#research-software).|

The main contrast uses 128 paths. All estimates in the second price experiment use a separate set of 256 paths. The earlier [pilot](study.md) uses a different service timing convention. Its observations are excluded from both sets.

## Exploratory stress-test supplement

The later [stress protocol](stress-protocol.md) and [stress results](stress-results.md) document a separate post hoc evaluation of frozen policies. All original evidence and conclusions remain unchanged. The path-level outcome cube, two summary tables and four-panel figure are reproducible using the additional verifier checks.
