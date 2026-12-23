# Study design and evidence

## Motivation and scope

[Iyer et al., BMJ Global Health 5, e003493 (2020)](https://doi.org/10.1136/bmjgh-2020-003493) examine physical accessibility and efficiency using geographic data. Their travel-time measure differs from the capacity-based proxy here. [Fair Continuous Resource Allocation with Equality of Impact (NeurIPS 2025)](https://proceedings.neurips.cc/paper_files/paper/2025/file/0adaa5445b5edda3463219e43689d55c-Paper-Conference.pdf) motivates looking at outcomes rather than equal inputs. This pilot examines quarterly capital commitments, delayed service availability and equipment price stress. These papers do not calibrate the simulator or establish novelty.

## Process

Each state contains regional capacities, demand, purchase prices and normalised time. Four Gaussian actions are clipped to [-1,1] and mapped to budget shares by softmax(2a). Three capital units are spent every quarter. Prices are capital units per extra appointment of recurring quarterly capacity. Installation takes one quarter. Next capacity is 0.998 times current capacity plus expenditure divided by price. No saving, debt, resale, staffing constraints or patient prices are modelled. Independent standard normal shocks multiply demand and price via exp(0.08 z) and exp(0.10 z), respectively. Median demand grows 0.6% per quarter. Test prices are either unchanged or multiplied by 1.25 throughout.

Each region serves the lesser of demand and available capacity. Coverage is total served divided by total demand. Regional access is the corresponding within-region ratio. The gap is the largest minus smallest regional ratio. Reward is coverage minus weight times gap. Weight zero trains for throughput and weight two penalises a one-point access gap as much as two points of coverage. This is an exploratory preference, not a social valuation. Equal spending and current demand shares provide simple controls. The demand rule passes through the same action clipping as PPO.

## Algorithm

For a sampled action, the ratio r is its density under the current actor divided by its density under the rollout actor. PPO maximises the sample mean of min(r A, clip(r,0.8,1.2) A), where A estimates the advantage over the critic's predicted value. Clipping limits the incentive to push favourable changes much further in one update. It does not guarantee improvement. The ratio is computed for sampled Gaussian actions before environment clipping. Different actions can induce the same allocation.

The critic learns discounted return targets. Generalised advantage estimation sums discounted temporal-difference residuals with discount 0.99 and trace parameter 0.95. Separate two-layer 64-unit tanh networks, 2,048-step rollouts, ten epochs, 32 minibatches, annealed Adam learning rate starting at 0.0003, critic weight 0.5 and gradient norm cap 0.5 follow CleanRL. Observation and reward normalisation and clipping are inherited. The two reward settings can change normalisation statistics.

## Scaled benchmark

[CleanRL](https://docs.cleanrl.dev/rl-algorithms/ppo/) reports 963.09 ± 22.20 on InvertedPendulum-v4 (pr-424). This pilot takes 32 complete rollouts (65,536 steps instead of the default million) to assess early learning on a laptop. The shorter schedule accelerates learning-rate decay. Five CPU seeds replace three in the benchmark command. Tracking and video are off. The current pinned trainer and package versions can differ from the benchmark release. Each seed rose from a first-ten mean below 9 to a last-ten mean of at least 636.6. Four reached 1,000 for the last ten episodes. The mean of the five last-ten averages was 927.32, sample SD 162.52. This is a qualitative replication of learning. The upstream aggregation window has not been verified, so the two summaries are not interchangeable.

Figure 1 bins completed episodes by ending step in 4,096-step windows. The seed envelope shows observed spread. Endpoint summaries in benchmark.csv use ten episodes and therefore differ from the final plotted window.

## Paired comparison

Each reward variant received 32,768 steps per seed (1–5), identical optimisers and no tuning. The final deterministic mean policy uses frozen training observation moments and no updates. Test paths 10001–10032 are paired across methods and both price regimes. Per-seed outcomes average all 20 quarters and 32 paths. Intervals use paired seed differences with Student t, four degrees of freedom. This conditions on the chosen test paths and excludes calibration uncertainty. Quarters are not independent repetitions. Figures 2 and 3 show marginal seed intervals, not paired effect intervals. Fixed rules have no training randomness.

At base prices the gap decreased by 11.23 percentage points (95% interval 10.19–12.26), while coverage fell by 1.02 (0.98–1.06). Worst-region access rose by 7.05 (6.18–7.93). With prices 25% higher the gap reduction was 9.85 (7.05–12.65) and the coverage loss was 0.73 (0.57–0.89). See paired.csv. The worst region can change quarter by quarter.

Region C is initially short of capacity and expensive to expand. The modified policy directs about 82% of first-quarter spending there. Reduced dispersion reflects both improvement in C and deterioration elsewhere. At base prices the demand rule achieved 81.37% coverage versus 81.32% for standard PPO. No general advantage for RL follows. A simple shortfall-first rule or longer training might explain much of the observed trade-off. The range ignores middle regions, and identical quarterly spending precludes conclusions about savings, net present value or profitability. The last action cannot affect measured access. These are development results. Freeze the next protocol and use new test paths before confirmatory claims.
