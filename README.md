# Equity-aware PPO for regional outpatient investment

**BIOE70077 · working analysis · December 2026**

Does penalising the gap between regional service rates narrow that gap by more than five percentage points while keeping the loss in overall coverage below one point? All policies receive the same capital. The test concerns appointments delivered, not actual clinical effects.

**Primary source.** J. Schulman, F. Wolski, P. Dhariwal, A. Radford and O. Klimov, [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347v2), arXiv:1707.06347v2 (2017), sections 6.1–6.2, Figure 3 and Table 3. The brief permits arXiv. The replication covers the PPO (Clip) InvertedPendulum trace. The publication describing the implementation is [Huang et al., JMLR 23(274), 1–18, 2022](https://www.jmlr.org/papers/v23/21-1342.html). Unmodified [CleanRL trainer at fe8d8a0](https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo_continuous_action.py) and [MIT licence and notices](vendor/LICENSE). The study transfers the algorithm, not trained parameters. The synthetic simulator, delayed installation, equity objective, heuristics and analyses are project-specific.

[Protocol before fitting](docs/protocol.md) · [Methods and limitations](docs/methods.md) · [Assessment audit](docs/rubric.md) · [Open-data provenance](data/README.md) · [Earlier pilot](docs/study.md)

![Replication and source readings](figures/study/replication.png)

The local five-seed mean over the final 100 episodes was 987.94. At 32,768 steps all local curves reached 1,000 within the last 4,096-step bin, compared with about 296 on the published line. Only the rise towards near-ceiling returns is replicated. The implementation, simulator version and time budget differ. Original markers are from the plotted line, not author-provided raw observations.

![Paired regional effects](figures/study/effects.png)

At base prices the moderate policy reduced the gap by 12.57 pp (95% interval 10.61–14.53) but cost 0.94 pp of coverage (0.67–1.22). The joint criterion was not met. A simple lowest-ratio rule had a 1.02 pp smaller gap than moderate PPO (0.49–1.56). Results are conditional on the synthetic model and test paths.

## Quick verification

Use Windows and Python 3.11.9. Run these commands from the root of a fresh clone or the supplementary folder. No personal data, GPU, cloud training or API key is needed. All evaluation inputs ship with the code. The stable environment below was tested separately from the original training installation described in [environment notes](docs/environment.md).

~~~powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-replay.txt
.\.venv\Scripts\python -m pip check
.\.venv\Scripts\python -m unittest discover -s tests
.\.venv\Scripts\python scripts/study.py
.\.venv\Scripts\python scripts/trajectory.py
~~~

The last two steps use raw logs and traces, producing Figures 1–4 and CSV tables. To regenerate the paired traces and additional diagnostics from compact saved actors, run the following in order. This replaces the derived files in your working copy.

~~~powershell
.\.venv\Scripts\python -m src.evaluate
.\.venv\Scripts\python -m src.feedback
.\.venv\Scripts\python -m src.replay
.\.venv\Scripts\python scripts/study.py
.\.venv\Scripts\python scripts/trajectory.py
~~~

## Training from scratch

Use a separate fresh copy without results/study/raw. Keep the original evidence untouched. The following makes that copy from the repository root in PowerShell. Choose an unused destination. Run the analysis commands shown below inside the new folder. A job with matching metadata is skipped on resume.

~~~powershell
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
New-Item -ItemType Directory ../allocation-rerun -ErrorAction Stop
Copy-Item -Recurse src,vendor,configs,scripts,data,tests ../allocation-rerun
New-Item -ItemType Directory ../allocation-rerun/results/study -Force
Copy-Item results/study/figure3_reference.csv ../allocation-rerun/results/study/
Set-Location ../allocation-rerun
& $python -m src.fit benchmark --workers 2
& $python -m src.fit health --workers 2
& $python -m src.evaluate
& $python -m src.feedback
& $python scripts/study.py
& $python scripts/trajectory.py
~~~

[Full configuration](configs/study.json). Workers default to one, allow at most three and reduce concurrency when free memory is limited. Close other large programs if memory is tight. The trainer uses one thread per numerical backend. On the Ryzen 7 260 laptop (15.3 GiB usable RAM) five benchmark fits took 138–144 s each and 15 healthcare fits took 64–85 s each. Total measured worker time was 30.2 minutes. Budget about 35–45 minutes sequentially including imports and evaluation, or about 15–25 minutes with two workers. Times vary. Measured peak working set per worker was at most 605 MiB. This excludes the OS and other programs. Allow several GB for packages. The second study results folder is under 20 MB.

## Source checks

The paper PDF is excluded. To re-read the published reference points, download [version 2](https://arxiv.org/pdf/1707.06347v2) and run the following optional commands with the PDF path substituted. The reader checks the grid, line colour and span. It uses PyMuPDF only for this step. The CSV of five reference points is already included.

~~~powershell
.\.venv\Scripts\python -m pip install PyMuPDF==1.27.2.3
.\.venv\Scripts\python scripts/paper_points.py path/to/1707.06347v2.pdf
~~~

For NHS data see the [separate rebuild instructions](data/README.md). For the exploratory pilot only, use scripts/benchmark.py, python -m src.pilot and scripts/analyse.py with configs/pilot.json. That study measured service one period earlier. Never pool its estimates with those in results/study.

## Disclosures

OpenAI Codex (GPT-6, [OpenAI](https://openai.com/codex/)) assisted with planning, literature searches, coding, local experiment execution, graphics, drafting and Git management. The OpenAI tools supplied with Codex included web search and PDF inspection for sources and coursework rules, computer use for browser availability, and the GitHub connector for account identification. Git, Git Credential Manager and GitHub CLI handled repository operations. No human collaboration has been recorded. The student must verify this disclosure and confirm any additional support before submission. Experiment claims come from the included logs and trace analysis. The source-figure readings and NHS aggregate data are labelled separately. This repository excludes the manuscript.
