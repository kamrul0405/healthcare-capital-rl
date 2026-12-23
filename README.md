# Regional investment in outpatient capacity

**BIOE70077 • exploratory pilot • synthetic inputs only**

Does adding a regional disparity penalty to proximal policy optimisation (PPO) reduce the access gap at fixed expenditure, and how much aggregate coverage is lost? Can the trade-off survive a 25% increase in equipment prices?

![Quarterly capital allocation and demand served](figures/03-mechanism.png)

At base prices, bands in the upper panels show mean shares of the quarterly budget. Lower curves show regional demand served with pointwise 95% Student intervals across five training seeds. All seeds face the same 32 evaluation paths. Each order affects capacity one quarter later. Quarter 20 orders have no benefit within this horizon.

## What changed

[Schulman et al. (2017)](https://arxiv.org/abs/1707.06347) introduced PPO. The primary implementation paper is [Huang et al. (2022), JMLR 23(274)](https://www.jmlr.org/papers/v23/21-1342.html). The unchanged continuous-action trainer and its [licence notices](vendor/LICENSE) come from [CleanRL fe8d8a0](https://github.com/vwxyzjn/cleanrl/tree/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb). See the [exact benchmark table](https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/docs/benchmark/ppo_continuous_action.md).

Project additions include a four-region simulator, the penalty experiment, price stress test, two allocation rules, frozen evaluation and the audit scripts. [Study design and evidence](docs/study.md) · [Rubric audit](docs/rubric.md).

## Reproduction on Windows

Python 3.11.9. From the repository root, use a fresh environment. For plots alone, only NumPy 1.26.4 and Matplotlib 3.10.8 are needed. The raw observations are included. No patient records or external data downloads are required.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install numpy==1.26.4 matplotlib==3.10.8
.\.venv\Scripts\python scripts/analyse.py
~~~

For training, see [environment notes](docs/environment.md). After installation run these commands in a separate clone. Retraining replaces the tracked pilot logs. Keep the tagged originals for comparison.

~~~powershell
.\.venv\Scripts\python -m unittest discover -s tests
.\.venv\Scripts\python scripts/benchmark.py
.\.venv\Scripts\python -m src.pilot
.\.venv\Scripts\python scripts/analyse.py
~~~

[Configuration](configs/pilot.json) fixes both tasks and the test seed range (upper bound excluded). Full PPO defaults are in the vendor script and each healthcare run's JSON. Each log is named by policy and training seed. Each JSONL line identifies a price, test seed and quarter. Seed 0 denotes fixed allocation rules without training. The analysis checks trial completeness, matched shocks and budgets. It regenerates all CSV tables in results and all three figures in PDF, SVG and PNG. Preserve a copy of raw outputs before changing any settings.

On a Ryzen 7 260 laptop with 16 logical processors and approximately 16 GB RAM, CPU only, OMP_NUM_THREADS=1, each healthcare fit took 34.9–42.1 seconds excluding evaluation. The benchmark logged 918–1,425 steps/s at completion, approximately 46–71 seconds per seed excluding startup. Some runs overlapped. Allow additional time for imports and evaluation. Runs can differ between builds.

## Disclosure and limits

OpenAI Codex (GPT-6, [OpenAI](https://openai.com/codex/)) assisted with planning, literature searches, environment implementation, launching local runs, analysis, figure generation, writing and Git management. Tools included OpenAI web search, computer use for browser availability, the GitHub connector for account identification, and local Git and GitHub CLI for repository operations. No human collaboration has been recorded for this pilot. Review and update this disclosure before submission. All plotted experimental values derive from the included runs. This simulation provides no clinical or NHS policy evidence. The private coursework paper is excluded from this repository.
