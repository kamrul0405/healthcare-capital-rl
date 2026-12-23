"""Build the national echocardiography activity index. Do not include CDC subsets twice."""
from pathlib import Path
import argparse, csv, io, zipfile
from urllib.request import urlretrieve
import hashlib

parser = argparse.ArgumentParser()
parser.add_argument("directory", type=Path)
parser.add_argument("--fetch", action="store_true")
args = parser.parse_args()
args.directory.mkdir(exist_ok=True,parents=True)
sources = Path("data/dm01_sources.txt").read_text().splitlines()[::-1]
assert len(set(sources)) == 12
counts = []
for i,url in enumerate(sources):
    assert url.startswith("https://www.england.nhs.uk/statistics/") and "CDC" not in url
    path = args.directory / url.split("/")[-1]
    if args.fetch and not path.exists():
        urlretrieve(url,path)
    total = 0
    period = path.name.split("-full-extract")[0]
    with zipfile.ZipFile(path) as z:
        name, = z.namelist()
        with io.TextIOWrapper(z.open(name),encoding="latin-1") as f:
            for row in csv.DictReader(f):
                if row["Diagnostic Tests"].strip().upper() != "ECHOCARDIOGRAPHY":
                    continue
                assert row["Period"]==period
                value = int(row["Total Activity"])
                assert value == sum(int(row[x]) for x in (
                    "Waiting List Activity","Planned Activity","Unscheduled Activity"))
                total += value
    assert total > 0
    counts.append([period, i//3+1, total, hashlib.sha256(path.read_bytes()).hexdigest()])
with open("data/echo.csv","w",newline="") as f:
    out=csv.writer(f,lineterminator="\n")
    out.writerow(["period","fiscal_quarter","activity","archive_sha256"])
    out.writerows(counts)
