# ReinforcementLearningEquityPPO

**Equipment prices and equitable outpatient investment with proximal policy optimisation**

**BIOE70077 · Reinforcement Learning for Bioengineers**

How much coverage does a health system give up when it invests in the region with the poorest access? In four simulated outpatient regions, an equity penalty reduced the gap in service rates by **12.57 percentage points** and reduced total coverage by **0.94 points**. The uncertainty interval extended above the one-point limit set before training. A simple rule that prioritised the lowest capacity-to-demand ratio achieved a smaller gap at similar coverage.

[Graphical abstract](figures/journal/overview.pdf) · [Study design](docs/protocol.md) · [Price experiment](docs/price-protocol.md) · [Methods and limitations](docs/methods.md) · [Evidence guide](docs/rubric.md) · [NHS data](data/README.md)

## What the investment bought

![Regional capital shares and changes in the percentage of demand served over 20 quarters](figures/journal/allocation.png)

Each policy invests three units of capital per quarter for five years. **Standard PPO** maximises system coverage. **Equity PPO** subtracts a quarter of the gap between the highest and lowest regional service rates from its reward. Both policies order equipment at the current price and receive the capacity one quarter later.

The two ends of each ribbon show the same region under the two policies. Region C starts with the largest relative shortage and the highest equipment price. Its share rises from 17.3% to 60.2%. It serves an additional 14.2 percentage points (pp) of demand on average. Service falls in the other three regions.

[Quarterly decision model](figures/journal/decision.pdf) · [Region C through time](figures/journal/trajectory.pdf) · [Raw regional results](results/study/quarterly.csv)

## Reproducing one published result

The starting point is Schulman, Wolski, Dhariwal, Radford and Klimov, [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347v2), arXiv:1707.06347v2 (2017), sections 6.1–6.2, Figure 3 and Table 3. We reproduce the early part of the InvertedPendulum PPO (Clip) curve using the [CleanRL implementation](https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo_continuous_action.py) at commit fe8d8a0, described by [Huang et al., JMLR 23(274), 1–18 (2022)](https://www.jmlr.org/papers/v23/21-1342.html). The trainer is unchanged and its [MIT licence](vendor/LICENSE) is included.

We initialise new networks for the healthcare application. The outpatient simulator, equity objective, four allocation rules, price experiment and capital recovery analysis were developed for this project.

![Mean and range of local PPO returns compared with four readings from the source paper](figures/journal/replication.png)

Mean return over the final 100 completed episodes was 987.94 across five training seeds. At 32,768 steps the local mean was already 1,000, compared with about 296 on the published curve. The scaled run reproduces near-ceiling performance but differs in early learning. The implementation, simulator version and training horizon differ. Diamonds are approximate readings of the source plot.

## Main experiment on 128 matched paths

The prespecified question was whether equity PPO could narrow the gap by more than 5 pp at a coverage cost below 1 pp. Both paired 95% intervals had to clear their thresholds.

![Gap reduction, coverage cost and minimum regional access gain with paired 95% intervals](figures/journal/effects.png)

The gap fell by 12.57 pp (10.61–14.53) at a coverage cost of 0.94 pp (0.67–1.22). Only the gap criterion was established. Minimum regional access rose by 8.60 pp and maximum access fell by 3.97 pp. The [priority rule](results/study/priority.csv) produced a gap 1.02 pp smaller than equity PPO (0.49–1.56). The [fixed spending comparison](results/study/feedback.csv) found little added coverage from reacting to each new observation.

## Why prices matter

We evaluated the original policies on 256 fresh paths, then compared them with ten additional fits under the [price protocol](docs/price-protocol.md). This second set of paths gives a separate estimate of the original coverage loss. In the second price structure we replaced the four regional price medians with their harmonic mean. This preserves expected purchasing power when capital is divided equally. Quarterly price shocks remain. Reported intervals pair five training seeds and condition on the test paths. Positive changes in coverage and visits favour equity PPO. A positive gap reduction means inequality decreased.

|Price experiment|Change in coverage (pp)|Reduction in regional gap (pp)|Change in five-year appointments|
|---|---:|---:|---:|
|Original medians|−0.96 [−1.25, −0.67]|12.65 [10.70, 14.61]|−84.1 [−109.2, −58.9]|
|Original orders repriced|+0.13 [0.10, 0.16]|10.22 [8.74, 11.70]|+10.6 [7.5, 13.7]|
|Common median and retraining|+0.10 [0.07, 0.14]|7.75 [5.70, 9.80]|+8.6 [5.9, 11.3]|

The coverage cost changed by 1.06 pp [0.79, 1.34]. At regional prices, equity PPO supplied 102.9 fewer slots and left 18.8 fewer idle, a net loss of 84.1 visits. After retraining at the common median, it supplied 2.6 more slots and left 6.0 fewer idle. The exploratory curve below holds orders fixed and plots coverage **cost**, the negative of the coverage change above. The crossover measures convergence of purchasing power. It does not estimate a procurement discount.

![How the price structure changes coverage costs and the net contribution required to recover capital](figures/journal/price.png)

Capital recovery uses the additional appointments above a no-purchase path with depreciating inherited equipment. At a hypothetical annual discount rate of 4%, the required contribution per 100 extra appointments rose from 10.41 to 12.11 capital units under regional medians. At the common median it fell from 10.40 to 10.25. The model has no real-world currency, clinical outcomes or operating cost estimates. See [table and figure provenance](docs/methods.md) and [numeric contrasts](results/prices/contrasts.csv).

## Check the evidence without training

Tested on Windows with Python 3.11.9. Run in the project root. No GPU, external data download or PyTorch installation is needed to replay the evidence. Installation requires package access. Verification runs offline in a temporary folder and leaves the original logs untouched.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-analysis.txt
.\.venv\Scripts\python -m pip check
.\.venv\Scripts\python scripts/verify.py
~~~

- **Supplementary ZIP.** The verifier uses logged orders and service trajectories. It regenerates 20 tables, the price path bank and 21 figure files in about 10–20 seconds on the test laptop. The actor test is skipped. The ZIP excludes fitted weights and the paper. The verifier rejects missing evidence and partial actor sets.
- **Full Git clone.** Clone [the repository](https://github.com/kamrul0405/ReinforcementLearningEquityPPO) and check out the revision in the paper. The [study actors](https://github.com/kamrul0405/ReinforcementLearningEquityPPO/tree/main/results/study/raw), [price actors](https://github.com/kamrul0405/ReinforcementLearningEquityPPO/tree/main/results/prices/raw) and [stable-build actor](https://github.com/kamrul0405/ReinforcementLearningEquityPPO/tree/main/results/study/stable) allow a new evaluation of all policies. This took 18–29 seconds on the test laptop, including the original 16 tests. The current suite contains 38 tests, including completeness, table structure, array integrity, stress-path pairing and independent planning controls. All 20 CSVs, 84 arrays or trajectory bundles and 21 figure exports matched in our Windows test. The verifier accepts numerical differences up to absolute 0.00001 plus relative 0.000001. It reports renderer differences separately.
- **Regenerate in place.** Run the same Python executable with scripts/rebuild.py to write the analysis outputs, or scripts/rebuild.py --figures-only for the six manuscript figures and the graphical abstract. The current figures are in figures/journal in PDF, editable SVG and 320 dpi PNG. The figures use Times New Roman installed on Windows. Other systems can use Liberation Serif or STIXGeneral for previews. Earlier study and pilot figures remain in separate directories because they document different experiment stages; only the journal figures are the manuscript artwork.

## Independent frozen-policy stress test (exploratory)

The original study remains unchanged. A separately specified, post hoc
[stress protocol](docs/stress-protocol.md) assesses the 15 frozen PPO actors and
four rules on 512 new matched paths under six synthetic conditions. These include
faster growth, higher volatility, a capital cut, loss of initial Region C
capacity, and all four together. No retraining or test-set tuning was performed.

![Four robustness contrasts](figures/stress/stress.png)

The moderate equity policy still reduces the regional gap versus standard PPO
in all six scenarios, but its coverage and fairness trade-offs change. The
priority rule remains a strong alternative. Under combined stress, moderate
equity PPO improves coverage by 0.18 pp over the priority rule but has a gap
2.15 pp larger. The results are exploratory, conditional on hypothetical
stress settings and five paired training seeds, not real-world forecasts.

[Full interpretation](docs/stress-results.md) | [Policy levels](results/stress/summary.csv) |
[Paired contrasts](results/stress/contrasts.csv) | [Path-level outcomes](results/stress/outcomes.npz)

Full clone: replay the frozen actors; supplementary archive: recompute
all summaries from the recorded path-level outcomes (cannot independently
rerun actors without weights). Both modes are included in scripts/verify.py.

~~~powershell
python -m src.stress --verify
python -m src.stress --verify --traces
python scripts/stress_figure.py --verify
~~~

## Independent planner and training-budget check

The [follow-up protocol](docs/examiner-extension-protocol.md) defines three separate controls:
an independent 500-episode random InvertedPendulum policy, a 65-candidate receding-horizon
model-based planner, and 10 matched longer-budget PPO fits (98,304 instead of 65,536 steps).
The random policy averaged 6.18 return per episode; the trained original policy's mean
over the final 100 training episodes was 987.94. These windows are not identical evaluation
protocols, and the scaled reproduction does not establish superior sample efficiency.

![Independent planning comparator](figures/extension/planning.png)

The model-based planner is given the simulator dynamics and future median parameters,
but no realised future shocks. In the main experiment moderate-equity PPO has a 0.63 pp
larger gap than the planner (95% interval 0.09–1.16), with a coverage difference of
−0.17 pp (−0.38 to 0.04). The strong-penalty PPO has a smaller gap than its corresponding
planner, at a modest coverage cost. These are measured trade-offs, not an optimal frontier.

![Training-budget comparison](figures/extension/budget.png)

Increasing both matched budgets to 98,304 steps narrowed the moderate policy's own gap
by 1.13 pp while changing coverage by only +0.02 pp. Standard PPO gained 0.19 pp coverage
but widened its gap by 2.09 pp. The moderate-versus-standard coverage cost grew from
0.96 to 1.14 pp, so the original joint thresholds remain unsupported. [Detailed interpretation](docs/examiner-extension-results.md).

[Planner comparisons](results/planning/comparison.csv) |
[Random control](results/random_control/summary.csv) |
[Budget sensitivity](results/budget/contrasts.csv)

The full clone can rerun all actor evaluations; the supplementary ZIP excludes fitted
actors but includes all logged training runs and matched outcomes. Run the original
random controller in the training environment and reproduce the analysis offline:

~~~powershell
python -m src.random_control --verify
python -m src.planning --verify
python -m src.longer_fit --workers 2
python -m src.budget_eval --verify
python scripts/extension_figure.py --verify
~~~

To reproduce the longer fits without overwriting the recorded evidence, first make
the fresh rerun tree described below. Copy the original budget actors or fit the
original budget in that tree; then run the longer fits and python -m src.budget_eval.
The 50% larger budget also lengthens the default learning-rate anneal. No checkpoint
or reward weight was chosen from the held-out outcomes.

## Release and typography checks

All 22 figure PDFs embed Times New Roman. The manuscript uses Times New Roman
for prose and NewTX for mathematical symbols. To inspect the embedded fonts,
install the optional PyMuPDF dependency (not needed for the numerical replay):

~~~powershell
.\.venv\Scripts\python -m pip install PyMuPDF==1.27.2.3
.\.venv\Scripts\python scripts/check_fonts.py
# If the manuscript PDF is available locally:
.\.venv\Scripts\python scripts/check_fonts.py --paper paper/study.pdf
~~~

Create a supplementary archive directly from a committed revision, rather than
copying the working directory. This prevents stale local build files and
uncommitted changes from entering the release; fitted actors, font files and
the manuscript are excluded. The archive records the full revision and a
SHA-256 manifest of its contents.

~~~powershell
python scripts/package.py ..\Outpatient-investment_supplementary.zip
~~~

Use a new filename for every release. The packager refuses to overwrite an
existing archive. Extract and run the verifier from that extracted folder
before distribution. The verifier checks packaged file hashes before recomputing results.

## Domain-randomised PPO and regional NHS workload transfer (exploratory)

Training across uncertain starting capacity, demand growth and demand volatility adds ten matched 98,304-step fits (983,040 new training transitions), keeping the original PPO implementation, both reward objectives and five seeds. The 256-path independent evaluation found a moderate-equity PPO reward gain of 0.31 pp (0.02–0.60) averaged across four nonnominal scenarios, dominated by a shift in the relative capacity shortfalls (+2.41 pp, 1.80–3.02). On the nominal scenario reward instead fell 0.91 pp (0.50–1.32 loss). This is a generalisation trade-off, not proof of algorithm superiority.

![Domain randomisation contrasts](figures/randomisation/domain.png)

A separate workload stress uses actual completed echocardiography activity from 42 NHS commissioner-parent ICBs, comprising 1,992,996 procedures over 12 months (504 ICB-month totals). The 42 cyclic ICB panels place every observed regional quarterly profile in each synthetic slot, on 128 fresh matched paths per panel. Under this perturbation randomized moderate PPO gains 0.52 pp coverage but widens the gap by 4.91 pp and loses 0.71 pp in reward relative to nominal training. The priority rule remains competitive. These are observed workload shapes imposed on a synthetic environment, not actual demand or clinical validation.

![Regional workload stress](figures/randomisation/icb.png)

[Protocol](docs/randomisation-protocol.md) | [Regional protocol](docs/icb-protocol.md) | [Results and limitations](docs/randomisation-results.md) | [Data source and licence](data/README.md) | [Full contrasts](results/randomisation/contrasts.csv) | [ICB contrasts](results/icb/contrasts.csv)

The full clone re-evaluates all actors; the offline supplementary archive retains path-level outcomes and training logs and verifies tables using `--traces`. Use the verifier for both extensions.

## Forward multi-year workload and minimum-access reward

Five additional matched fits use the alternative H + 0.25 minimum-access objective, keeping the original environment and 98,304-step training budget (491,520 extra transitions). On the fresh base synthetic bank, relative to range-penalised PPO, coverage rose 0.27 pp but the access gap widened 2.71 pp and minimum access decreased 1.42 pp. Under the changed-capacity case, minimum access instead improved 1.31 pp. A minimum bonus is not automatically a better policy.

We downloaded 24 additional official NHS DM01 files and audited all 36 months from April 2023 to March 2026, including 5.84 million echo and 14.08 million MRI completed procedures across 42 complete ICBs. Actual chronological activity profiles are normalised only to 2023–24 and followed through 2024–25 into a new 2025–26 time holdout. A second synthetic initial stock scenario ranks capacity ratios by historical waitlist pressure. Across both modalities, the minimum objective slightly increased coverage but worsened equity under original stocks; pressure-ranked results point in a more favourable direction but do not establish joint improvement. The priority comparator remains strong. This is empirical workload-informed transfer within a synthetic simulator, not real patient-level validation.

![Forward workload replay](figures/forward/forward.png)

[Pre-specified protocol](docs/forward-protocol.md) | [Results and limitations](docs/forward-results.md) | [Source manifest](data/forward_sources.csv) | [Full contrasts](results/forward/contrasts.csv)

## Training from scratch

Install the training packages in the virtual environment and use a separate fresh copy without any prior fits. Keep the original evidence untouched. The following makes that copy from the repository root in PowerShell. Choose an unused destination. Run the analysis commands shown below inside the new folder. A job with matching metadata is skipped on resume.

~~~powershell
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $python -m pip install -r requirements-replay.txt
& $python -m pip check
New-Item -ItemType Directory ../allocation-rerun -ErrorAction Stop
Copy-Item -Recurse src,vendor,configs,scripts,data,tests ../allocation-rerun
New-Item -ItemType Directory ../allocation-rerun/results/study -Force
Copy-Item results/study/figure3_reference.csv ../allocation-rerun/results/study/
Set-Location ../allocation-rerun
& $python -m src.fit benchmark --workers 2
& $python -m src.fit health --workers 2
& $python -m src.price_fit --workers 2
& $python scripts/rebuild.py
~~~

[Main configuration](configs/study.json) · [Price experiment](configs/prices.json) · [Original and stable installations](docs/environment.md)

Both tasks use five seeds (11–15), 2,048-step rollouts, minibatches of 64, 10 epochs, clip width 0.2, initial learning rate 0.0003, gamma 0.99 and GAE lambda 0.95. The benchmark uses 131,072 steps per seed. Each healthcare policy receives 65,536 steps. Regional weights are 0, 0.25 and 2. Common-median weights are 0 and 0.25. See the JSON next to each training log for every trainer argument. The additional stable-build check is described separately in the methods.

On this Ryzen 7 260 laptop with 15.3 GiB usable RAM, the five benchmark fits took 138–144 seconds each, the 15 regional fits 64–85 seconds and the ten common-median fits 50–57 seconds. Total worker time was 39.2 minutes for these 30 fits. Allow approximately 45–55 minutes sequentially or 22–35 minutes with two workers, excluding installation. The largest recorded worker peak was below 605 MiB. Workers use one numerical thread each. The launcher caps concurrency at three and lowers it when memory is limited. Use one worker if other programs occupy most of the RAM. Stable builds may change fitted policies slightly. Always compare paired conditions from the same build.

## Source checks

The source paper and the coursework manuscript are excluded. To re-read the published reference points, download [version 2](https://arxiv.org/pdf/1707.06347v2) and run the following optional commands with the PDF path substituted. The reader checks the grid, line colour and span. It uses PyMuPDF only for this step. The CSV of five reference points is already included.

~~~powershell
.\.venv\Scripts\python -m pip install PyMuPDF==1.27.2.3
.\.venv\Scripts\python scripts/paper_points.py path/to/1707.06347v2.pdf
~~~

For NHS data see the [separate rebuild instructions](data/README.md). For the [exploratory pilot](docs/study.md) only, use scripts/benchmark.py, python -m src.pilot and scripts/analyse.py with configs/pilot.json. That study measured service one period earlier. Never pool its estimates with those in results/study.

## Research software

Training uses CleanRL, Gymnasium and PyTorch. NumPy replays logged decisions and Matplotlib produces the figures. The reported results come from the recorded experiments. Source-plot readings and NHS activity totals are identified separately.

## Research provenance and acknowledgement

The research contribution concerns the outpatient investment formulation, equity
objective, controlled allocation comparisons and interpretation. The two-layer
actor–critic architecture and PPO training routine are inherited from the cited
CleanRL implementation, not claimed as a new neural architecture.

OpenAI ChatGPT/Codex (GPT-6.3 Astra, as identified by the author; [ChatGPT](https://chatgpt.com/),
[Codex](https://openai.com/codex/)) supported prototyping, implementation,
experiment execution, figures and technical review. The OpenAI ChatGPT assistant
Zero and integrated web search, computer-use and GitHub tools assisted source
checks, local experiments, validation and repository maintenance. Results are
from recorded simulator runs, not generated numerical claims. The author is
responsible for reviewing the results, research decisions and disclosure before
submission.
