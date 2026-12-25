"""Fetch official NHS England full monthly archives and aggregate ICB workload."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from decimal import Decimal
from .stress import write_csv

ROOT=Path(__file__).resolve().parents[1]
SPEC=json.loads((ROOT/"configs/forward.json").read_text())
NHS="https://www.england.nhs.uk/statistics/statistical-work-areas/diagnostics-waiting-times-and-activity/monthly-diagnostics-waiting-times-and-activity/"
MANIFEST=ROOT/"data/forward_sources.csv"
DATA=ROOT/"data/forward_icb.csv"
TOTALS=ROOT/"data/forward_totals.csv"
MONTHS=("APRIL","MAY","JUNE","JULY","AUGUST","SEPTEMBER","OCTOBER","NOVEMBER","DECEMBER","JANUARY","FEBRUARY","MARCH")
FIELDS=["Total Activity","Total WL","13+ Weeks"]
BANDS=["00 < 01 Week","01 < 02 Weeks","02 < 03 Weeks","03 < 04 Weeks","04 < 05 Weeks","05 < 06 Weeks","06 < 07 Weeks","07 < 08 Weeks","08 < 09 Weeks","09 < 10 Weeks","10 < 11 Weeks","11 < 12 Weeks","12 < 13 Weeks","13+ Weeks"]

def count(x):
    v=Decimal(x)
    if not v.is_finite() or v<0 or v!=v.to_integral_value():
        raise ValueError(f"Invalid noninteger count {x}")
    return int(v)

def discover():
    import requests
    from bs4 import BeautifulSoup
    records=[]
    prior=(ROOT/"data/dm01_sources.txt").read_text().splitlines()[::-1]
    for y,year in enumerate(SPEC["years"]):
        page=NHS+"monthly-diagnostics-data-"+year+"/"
        if year=="2024-25": urls=prior
        else:
            response=requests.get(page,timeout=45);response.raise_for_status()
            soup=BeautifulSoup(response.text,"html.parser")
            urls=[a["href"] for a in soup.find_all("a",href=True) if "csv extract" in a.get_text(" ",strip=True).lower() and "all provider" in a.get_text(" ",strip=True).lower() and ".zip" in a["href"].lower() and "cdc" not in a.get_text(" ",strip=True).lower()]
            urls=urls[::-1]
        assert len(urls)==12 and len(set(urls))==12
        for m,(month,url) in enumerate(zip(MONTHS,urls,strict=True)):
            expected=f"DM01-{month}-{2023+y+(m>=9)}"
            assert expected in url.upper() and url.startswith("https://www.england.nhs.uk/statistics/")
            records.append((year,expected,url,page))
    return records

def download(record,directory,old):
    import requests
    year,period,url,page=record
    path=(old if year=="2024-25" else directory)/url.split("/")[-1]
    if not path.exists():
        r=requests.get(url,timeout=90);r.raise_for_status()
        data=r.content
        with zipfile.ZipFile(io.BytesIO(data)) as z:assert z.testzip() is None
        path.write_bytes(data)
    return [year,period,url,page,hashlib.sha256(path.read_bytes()).hexdigest()]

def make_manifest(directory,old):
    directory.mkdir(parents=True,exist_ok=True)
    records=discover()
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(lambda x:download(x,directory,old),records))
    original={r["period"]:r["archive_sha256"] for r in csv.DictReader((ROOT/"data/echo.csv").open())}
    for y,p,u,h,s in rows:
        if y=="2024-25":assert s==original[p]
    write_csv(MANIFEST,["fiscal_year","period","url","source_page","sha256"],rows)
    print(f"{len(rows)} archives downloaded/verified",flush=True)

def extract(directory,old,dest=DATA,totals=TOTALS):
    rows=[];audit=[]
    with MANIFEST.open(encoding="utf8") as f:manifest=list(csv.DictReader(f))
    assert len(manifest)==36
    for ref in manifest:
        path=(old if ref["fiscal_year"]=="2024-25" else directory)/ref["url"].split("/")[-1]
        assert hashlib.sha256(path.read_bytes()).hexdigest()==ref["sha256"]
        agg=defaultdict(lambda:[0,0,0]);names={};national=defaultdict(lambda:[0,0,0])
        with zipfile.ZipFile(path) as z:
            name,=z.namelist()
            with io.TextIOWrapper(z.open(name),encoding="latin1") as f:
                for row in csv.DictReader(f):
                    test=row["Diagnostic Tests"].strip().upper()
                    if test not in SPEC["tests"]:continue
                    assert row["Period"]==ref["period"]
                    vals=[count(row[k]) for k in FIELDS]
                    assert vals[0]==sum(count(row[k]) for k in ("Waiting List Activity","Planned Activity","Unscheduled Activity"))
                    assert vals[1]==sum(count(row[k]) for k in BANDS)
                    for i,v in enumerate(vals):national[test][i]+=v
                    code=row["Commissioner Parent Org Code"].strip();label=row["Commissioner Parent Name"].strip()
                    if code and label.upper().endswith("INTEGRATED CARE BOARD"):
                        for i,v in enumerate(vals):agg[(test,code)][i]+=v
                        names[code]=label
        for (test,code),vals in sorted(agg.items()):rows.append([ref["fiscal_year"],ref["period"],test,code,names[code],*vals,ref["sha256"]])
        for test,n in sorted(national.items()):
            assigned=[sum(v[i] for (t,c),v in agg.items() if t==test) for i in range(3)]
            assert all(a<=b for a,b in zip(assigned,n))
            audit.append([ref["fiscal_year"],ref["period"],test,*n,*assigned,*[b-a for a,b in zip(assigned,n)]])
        print(ref["period"],len(agg),flush=True)
    write_csv(dest,["fiscal_year","period","modality","icb_code","icb_name","activity","waitlist","wait_13plus","archive_sha256"],rows)
    write_csv(totals,["fiscal_year","period","modality","national_activity","national_waitlist","national_wait_13plus","assigned_activity","assigned_waitlist","assigned_wait_13plus","excluded_activity","excluded_waitlist","excluded_wait_13plus"],audit)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory",type=Path,default=ROOT/"paper/dm01-forward")
    p.add_argument("--old",type=Path,default=ROOT/"paper/dm01")
    p.add_argument("--fetch",action="store_true")
    p.add_argument("--verify",action="store_true")
    a=p.parse_args()
    if a.fetch:make_manifest(a.directory,a.old)
    if a.verify:
        import tempfile
        from scripts.verify import check_table
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);extract(a.directory,a.old,d/"icb.csv",d/"totals.csv")
            check_table(d/"icb.csv",DATA);check_table(d/"totals.csv",TOTALS)
    else:extract(a.directory,a.old)
