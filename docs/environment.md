# Environment

The pilot and main study used Windows, CPython 3.11.9 and the exact direct package versions in requirements.txt. Torch is the existing CUDA 12.8 nightly build, used entirely on CPU. Its package comes from the official nightly index. The original environment inherited system packages and pinned NumPy locally. Unused global imagecodecs and pytensor packages expect newer NumPy. Use a clean virtual environment to avoid those unrelated conflicts.

~~~powershell
.\.venv\Scripts\python -m pip install --pre torch==2.12.0.dev20260408+cu128 --index-url https://download.pytorch.org/whl/nightly/cu128
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m pip check
~~~

Nightly builds can expire. The alternative requirements-replay.txt environment was installed in a separate venv with stable CPU-capable PyTorch 2.12.0. Pip check and all eight tests passed. We regenerated the study tables from frozen actors with the same CSV contents and repeated a single fit with small differences. See results/study/replay.csv. If unavailable, record a stable CPU build and rerun both conditions together before comparing them. No GPU, API keys, hosted tracking or rendering are required. Tyro warns about two unused optional parameters with None defaults. The Gymnasium checker warns about the unbounded observation space because simulated prices are lognormal.

