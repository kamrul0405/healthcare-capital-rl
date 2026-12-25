"""Regenerate the evidence in isolation, then check it against the supplied outputs.

Numerical tolerances allow for small BLAS differences. Image identity is diagnostic
only, as the PDF renderer and fonts can vary between platforms.
"""

import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STUDY = Path("results/study")
PRICES = Path("results/prices")


def inventory(root=ROOT):
    """Explicit evidence inventory; missing files must never reduce coverage."""
    study = json.loads((root / "configs/study.json").read_text(encoding="utf8"))
    prices = json.loads((root / "configs/prices.json").read_text(encoding="utf8"))
    rules = [f"{name}-0" for name in ("equal", "demand", "shortfall", "worst")]
    actors = [f"w{w}-{seed}" for w in study["weights"] for seed in study["seeds"]]
    price_actors = [f"w{w}-{seed}" for w in prices["weights"] for seed in study["seeds"]]
    weights = [
        *(STUDY / "raw" / f"{name}.npz" for name in actors),
        *(PRICES / "raw" / f"{name}.npz" for name in price_actors),
        STUDY / "stable/w0.25-11.npz",
    ]
    tables = {
        STUDY: "compute effects feedback landmarks open_loop outcomes priority quarterly regions replay replication summary",
        PRICES: "bootstrap capacity compute contrasts crossings outcomes summary sweep",
    }
    outputs = {
        folder / f"{name}.csv"
        for folder, names in tables.items()
        for name in names.split()
    }
    traces = {PRICES / "raw/paths.npz"}
    for folder in (STUDY / "raw", STUDY / "raw/activity"):
        traces.add(folder / "shocks.npz")
        traces.update(folder / f"eval-{name}.npz" for name in rules + actors)
    traces.update(STUDY / "raw" / f"plan-{name}.npz" for name in actors)
    for case in ("regional", "common"):
        traces.update(PRICES / "raw" / f"{case}-{name}.npz" for name in rules + price_actors)

    return set(weights), outputs, traces


def generated(root=ROOT):
    weights, outputs, traces = inventory(root)
    available = [path for path in weights if (root / path).is_file()]
    if available and len(available) != len(weights):
        missing = sorted(set(weights) - set(available))
        raise ValueError(f"Incomplete actor set; missing {', '.join(map(str, missing))}")

    # Logged trajectories are inputs rather than outputs in the supplementary ZIP.
    required = outputs | traces | {STUDY / "stable/eval-w0.25-11.npz"}
    missing = sorted(path for path in required if not (root / path).is_file())
    if missing:
        raise FileNotFoundError(f"Missing evidence: {', '.join(map(str, missing))}")
    return outputs | (traces if available else {PRICES / "raw/paths.npz"})


def check_manifest(root=ROOT):
    """Check accidental corruption in a packaged release before rebuilding."""
    manifest = root / "SHA256SUMS.txt"
    if not manifest.is_file():
        return 0  # Git checkouts use their own object integrity.
    seen = set()
    for line in manifest.read_text(encoding="utf8").splitlines():
        digest, sep, name = line.partition("  ")
        path = PurePosixPath(name)
        if (
            not sep or not re.fullmatch(r"[a-f0-9]{64}", digest)
            or not name or path.is_absolute() or ".." in path.parts
            or "\\" in name or name in seen
        ):
            raise ValueError(f"Malformed or duplicate manifest item: {name}")
        target = root / path
        if not target.is_file() or not target.resolve().is_relative_to(root.resolve()):
            raise FileNotFoundError(f"Missing manifest file: {name}")
        if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch: {name}")
        seen.add(name)
    if not seen:
        raise ValueError("Empty archive manifest")
    return len(seen)


def check_table(first, second):
    def rows(file):
        with file.open(newline="", encoding="utf8") as f:
            return list(csv.reader(f))

    actual, expected = rows(first), rows(second)
    if not actual or not expected:
        raise ValueError(f"Empty table: {first.name}")
    if actual[0] != expected[0]:
        raise ValueError(f"Header mismatch: {first.name}")
    if len(actual) != len(expected) or any(len(a) != len(b) for a, b in zip(actual, expected)):
        raise ValueError(f"Table dimensions differ: {first.name}")
    if actual == expected:
        return True
    x, y = [], []
    for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
        for col, (v, w) in enumerate(zip(a, b, strict=True)):
            if v != w:
                try:
                    x.append(float(v))
                    y.append(float(w))
                except ValueError as exc:
                    raise AssertionError(f"{first.name} row {i + 1} column {col + 1}") from exc
    np.testing.assert_allclose(x, y, rtol=1e-6, atol=1e-5, equal_nan=False, err_msg=first.name)
    return False


def check_arrays(first, second):
    exact = True
    with np.load(first, allow_pickle=False) as a, np.load(second, allow_pickle=False) as b:
        if set(a.files) != set(b.files):
            raise ValueError(f"Field mismatch in {first.name}")
        for key in a.files:
            x, y = a[key], b[key]
            if x.shape != y.shape or x.dtype != y.dtype:
                raise ValueError(f"Shape or dtype mismatch in {first.name}/{key}")
            if np.issubdtype(x.dtype, np.number):
                if not np.isfinite(x).all() or not np.isfinite(y).all():
                    raise ValueError(f"Non-finite value in {first.name}/{key}")
            if not np.array_equal(x, y):
                exact = False
                np.testing.assert_allclose(
                    x, y, rtol=1e-6, atol=1e-5, equal_nan=False, err_msg=f"{first.name}/{key}"
                )
    return exact


def main():
    if not __debug__:
        raise RuntimeError("Run Python without optimisation to enable the study checks")
    checked = check_manifest()
    if checked:
        print(f"SHA-256: {checked} packaged files verified", flush=True)
    outputs = set(generated())
    counts = {"csv": [], "npz": [], "art": []}
    with tempfile.TemporaryDirectory(prefix="bioe-replay-") as folder:
        dest = Path(folder)
        # Only copy inputs. A missing generation step cannot inherit an old answer.
        for name in ("configs", "data", "src", "scripts", "tests", STUDY, PRICES):
            for file in (ROOT / name).rglob("*"):
                rel = file.relative_to(ROOT)
                if file.is_file() and rel not in outputs and "__pycache__" not in rel.parts:
                    (dest / rel).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(file, dest / rel)
        subprocess.run([sys.executable, "scripts/rebuild.py"], cwd=dest, check=True)
        for rel in sorted(outputs):
            suffix = rel.suffix[1:]
            compare = check_table if suffix == "csv" else check_arrays
            counts[suffix].append(compare(dest / rel, ROOT / rel))
        for name in (
            "decision",
            "replication",
            "effects",
            "price",
            "allocation",
            "trajectory",
            "overview",
        ):
            for fmt in ("pdf", "svg", "png"):
                rel = Path("figures/journal") / f"{name}.{fmt}"
                if not (dest / rel).stat().st_size:
                    raise ValueError(f"Empty output {rel}")
                if fmt == "svg":
                    same = (ROOT / rel).read_text(encoding="utf8") == (dest / rel).read_text(
                        encoding="utf8"
                    )
                else:
                    same = (ROOT / rel).read_bytes() == (dest / rel).read_bytes()
                counts["art"].append(same)
    for tag, flags in counts.items():
        if not flags:
            raise ValueError(f"No {tag} files to compare")
        print(f"{tag}: {len(flags)} checked, {sum(flags)} exact matches")

    if (ROOT / "configs/stress.json").is_file():
        flags = [] if (ROOT / STUDY / "raw/w0-11.npz").is_file() else ["--traces"]
        subprocess.run([sys.executable, "-m", "src.stress", "--verify", *flags], cwd=ROOT, check=True)
        subprocess.run([sys.executable, "scripts/stress_figure.py", "--verify"], cwd=ROOT, check=True)

    if (ROOT / "configs/extension.json").is_file():
        subprocess.run([sys.executable, "-m", "src.random_control", "--verify", "--traces"], cwd=ROOT, check=True)
        subprocess.run([sys.executable, "-m", "src.planning", "--verify"], cwd=ROOT, check=True)
        flags = [] if (ROOT / "results/budget/raw/w0-11.npz").is_file() else ["--traces"]
        subprocess.run([sys.executable, "-m", "src.budget_eval", "--verify", *flags], cwd=ROOT, check=True)
        subprocess.run([sys.executable, "scripts/extension_figure.py", "--verify"], cwd=ROOT, check=True)


    if (ROOT / "configs/randomisation.json").is_file():
        actors = ROOT / "results/randomisation/raw/w0-11.npz"
        flags = [] if actors.is_file() else ["--traces"]
        subprocess.run([sys.executable, "-m", "src.randomisation_eval", "--verify", *flags], cwd=ROOT, check=True)
        subprocess.run([sys.executable, "scripts/randomisation_figure.py", "--verify"], cwd=ROOT, check=True)
        subprocess.run([sys.executable, "-m", "src.icb_workload", "--verify", *flags], cwd=ROOT, check=True)
        subprocess.run([sys.executable, "scripts/icb_figure.py", "--verify"], cwd=ROOT, check=True)

    if (ROOT / "configs/forward.json").is_file():
        flags = [] if (ROOT / "results/minimum/raw/minimum-11.npz").is_file() else ["--traces"]
        subprocess.run([sys.executable, "-m", "src.forward_eval", "--verify", *flags], cwd=ROOT, check=True)
        subprocess.run([sys.executable, "scripts/forward_figure.py", "--verify"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
