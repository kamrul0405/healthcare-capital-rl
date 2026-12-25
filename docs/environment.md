# Environment

The pilot and main study used Windows, CPython 3.11.9 and the exact direct package versions in requirements.txt. Torch is the existing CUDA 12.8 nightly build, used entirely on CPU. Its package comes from the official nightly index. The original environment inherited system packages and pinned NumPy locally. Unused global imagecodecs and pytensor packages expect newer NumPy. Use a clean virtual environment to avoid those unrelated conflicts.

~~~powershell
.\.venv\Scripts\python -m pip install --pre torch==2.12.0.dev20260408+cu128 --index-url https://download.pytorch.org/whl/nightly/cu128
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m pip check
~~~

Nightly builds can expire. The alternative requirements-replay.txt environment was installed in a separate venv with stable CPU-capable PyTorch 2.12.0. Pip check and the original eight tests passed. We regenerated the study tables from frozen actors with the same CSV contents and repeated a single fit with small differences. See results/study/replay.csv. If unavailable, record a stable CPU build and rerun both conditions together before comparing them. No GPU, API keys, hosted tracking or rendering are required. Tyro warns about two unused optional parameters with None defaults. The Gymnasium checker warns about the unbounded observation space because simulated prices are lognormal.


The ten additional price fits used the original training installation. The lightweight requirements-analysis.txt environment was built separately with no Torch or MuJoCo. Its package check passed. The current full-clone test suite contains 38 tests; the supplementary archive omits fitted actors, so the actor-batching test is skipped. Both workflows reproduce all 20 analysis CSVs and all seven graphics in three formats. Use scripts/verify.py to repeat this check. Numerical replay uses single-threaded BLAS. Font rendering may vary across operating systems.

The matched longer-budget fits use the same original CPU training installation, with 48 rollouts and both original PPO objectives. The independent random InvertedPendulum control was run with that original installation; Gymnasium MuJoCo imports imageio even for non-rendered evaluation, now pinned in both training requirements. The lightweight verifier checks the logged random episodes without requiring MuJoCo, and replays or audits the independent planner and budget outcomes separately.

The domain-randomised extension uses the identical original CPU trainer and 48-rollout budget for ten more fits, paired by seed with the earlier nominal 48-rollout fits. The separate random-number stream controls episode-level parameter sampling while preserving the simulator shock generation. Two workers completed the ten fits in 17.27 worker-minutes. The verifier replays both new independent evaluation banks in the complete clone, or reconstructs the published contrasts from their bundled outcome cubes in the supplementary archive.

The minimum-access reward extension adds five fixed-budget fits on the same CPU training environment (total 8.60 worker-minutes). The chronological replay verifies both the independent synthetic bank and forward empirical workload arrays in the full clone, or from the stored arrays in the offline supplement.
