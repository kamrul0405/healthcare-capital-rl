"""Export a commit as an offline supplementary archive, excluding actor weights."""
import argparse
import hashlib
import io
from pathlib import Path, PurePosixPath
import re
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ACTOR = re.compile(r"results/(study|prices|budget|randomisation)/(raw|stable)/w[0-9.]+-[0-9]+\.npz$")


def eligible(name):
    path = PurePosixPath(name)
    return (
        bool(path.parts) and not path.is_absolute() and ".." not in path.parts
        and path.parts[0] in {
            ".gitattributes", ".gitignore", "README.md", "configs", "data",
            "docs", "figures", "results", "scripts", "src", "tests", "vendor",
            "requirements.txt", "requirements-analysis.txt", "requirements-replay.txt",
        }
        and not ACTOR.fullmatch(name)
        and not re.fullmatch(r"results/minimum/raw/minimum-[0-9]+\.npz", name)
        and path.suffix not in {".ttf", ".otf", ".ckpt", ".cleanrlmodel", ".pyc"}
        and ".env" not in path.parts
    )


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def export(destination, revision="HEAD"):
    commit = git("rev-parse", "--verify", revision + "^{commit}").decode().strip()
    data = git("archive", "--format=zip", commit)
    # Exclusive creation protects the previous release from being overwritten.
    manifest = []
    with zipfile.ZipFile(io.BytesIO(data)) as source, zipfile.ZipFile(
        destination, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as out:
        out.comment = commit.encode("ascii")
        for item in sorted(source.infolist(), key=lambda item: item.filename):
            name = item.filename
            if item.is_dir() or not eligible(name):
                continue
            payload = source.read(item)
            out.writestr(item, payload)
            manifest.append(f"{hashlib.sha256(payload).hexdigest()}  {name}")
        out.writestr("SHA256SUMS.txt", "\n".join(manifest) + "\n")
        out.writestr("REVISION.txt", commit + "\n")

    with zipfile.ZipFile(destination) as out:
        if out.testzip() is not None:
            raise ValueError("Corrupt archive")
        for line in out.read("SHA256SUMS.txt").decode().splitlines():
            digest, name = line.split("  ", 1)
            if hashlib.sha256(out.read(name)).hexdigest() != digest:
                raise ValueError(f"Hash mismatch: {name}")
    print(f"Exported {len(manifest)} tracked files from {commit[:7]} to {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--revision", default="HEAD", help="Committed revision to export")
    args = parser.parse_args()
    export(args.destination, args.revision)
