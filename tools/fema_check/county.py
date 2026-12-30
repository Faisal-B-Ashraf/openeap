"""Get what FEMA publishes for a county: the volumes of its Flood Insurance Study now in force, from the Map Service Center, and the database of its flood map. No key and no sign-in.

    python county.py <folder> 21047C 31021C ..."""

from __future__ import annotations

import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from openeap.hec.fema_study import own

MSC = "https://msc.fema.gov"
MAPS = "https://hazards.fema.gov/nfhlv2/output/County/"
KEEP = ("product_NAME", "product_FILE_PATH", "product_EFFECTIVE_DATE_STRING")


def again(do, tries: int = 4):
    for i in range(tries):
        try:
            return do()
        except requests.RequestException:
            if i == tries - 1:
                raise
            time.sleep(2 * 2**i)


def products(home: Path, county: str) -> dict:
    """county: FEMA's id of the map, such as 21047C."""
    f = home / county / "products.json"
    if not f.exists():
        fips = county[:5]
        form = dict(selstate=fips[:2], selcounty=fips, selcommunity=county, searchedCid=county, method="search")
        d = again(lambda: requests.post(MSC + "/portal/advanceSearch", data=form, timeout=90)).json()
        maps = (d.get("EFFECTIVE") or {}).get("NFHL_COUNTY_DATA") or []
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"fis": [{k: x.get(k) for k in KEEP} for x in d.get("FIS_REPORT") or []], "nfhl": [{k: x.get(k) for k in KEEP} for x in maps]}))
    return json.loads(f.read_text())


def report(home: Path, county: str) -> list[dict]:
    """The volumes of the county's newest report. Those of single towns before it are left out."""
    rows = [x for x in products(home, county)["fis"] if x["product_NAME"].startswith(county + "V")]
    if not rows:
        return []
    when = lambda x: time.strptime(x["product_EFFECTIVE_DATE_STRING"], "%m/%d/%Y")  # noqa: E731
    last = max(when(x) for x in rows)
    volumes = {re.search(r"V(\d+)", x["product_NAME"])[1]: x for x in rows if when(x) == last}
    return [volumes[k] for k in sorted(volumes)]


def get(url: str, f: Path) -> Path:
    if not f.exists():
        r = again(lambda: requests.get(url, timeout=170))
        r.raise_for_status()
        part = f.with_name(f.name + ".part")
        part.write_bytes(r.content)
        part.replace(f)
    return f


def fetch(home: Path, county: str) -> list[str]:
    """What could not be had, as words. The files that could stand in home/county."""
    lost = []
    if x := own(products(home, county)["nfhl"], county):
        get(MAPS + x["product_FILE_PATH"], home / county / "nfhl.zip")
    for x in report(home, county):
        path = x["product_FILE_PATH"]  # an old report lies under /data, a new one is sent on from another host
        url = MSC + "/data" + path if path.startswith("/") else MSC + "/portal/downloadProduct?productTypeID=FINAL_PRODUCT&productSubTypeID=FIS_REPORT&productID=" + x["product_NAME"]
        try:
            get(url, home / county / (x["product_NAME"] + ".pdf"))
        except requests.RequestException as e:
            lost.append(f"{x['product_NAME']}: {type(e).__name__}")
    return lost


if __name__ == "__main__":
    base = Path(sys.argv[1])

    def one(c: str) -> str:
        try:
            return "; ".join(fetch(base, c)) or "ok"
        except (requests.RequestException, ValueError) as e:
            return f"nothing: {type(e).__name__}"

    with ThreadPoolExecutor(3) as pool:
        for c, said in zip(sys.argv[2:], pool.map(one, sys.argv[2:])):
            print(c, said, flush=True)
