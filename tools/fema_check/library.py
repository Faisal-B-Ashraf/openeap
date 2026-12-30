"""FEMA's Engineering Library: the models and the survey behind its flood studies, as far as FEMA lets everybody download them. No key and no sign-in, the same requests as its web page makes.

    python library.py MD 24025            what it has for a county under "Hydraulic"
    python library.py MD 24025 Rock Creek the files whose path names that stream"""

from __future__ import annotations

import html
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import requests

HOST = "https://hazards.fema.gov"
PAGE = HOST + "/wps/portal/frisel"
FILES = HOST + "/femaportal/wps/PA_MIPSearchEngine/FileDownloadServlet"
HYDRAULIC = "DevHydraulicData"


@dataclass
class Found:
    case: str
    name: str
    number: str  # the library's own; empty: only on request
    date: str
    details: str


class Library:
    def __init__(self):
        self.s = requests.Session()

    def _ask(self, how: str, url: str, tries: int = 5, **more) -> requests.Response:
        for i in range(tries):
            try:
                r = self.s.request(how, url, timeout=170, **more)
                r.raise_for_status()
                return r
            except requests.RequestException:
                if i == tries - 1:
                    raise
                time.sleep(2 * 2**i)
        raise AssertionError

    def search(self, state: str, county: str, kind: str = HYDRAULIC) -> list[Found]:
        """state: its two letters; county: five digits."""
        t = self._ask("GET", PAGE).text
        i = t.index('name="advancedSearchForm"')
        f = t[t.rfind("<form", 0, i):t.index("</form>", i)]
        d = {n: "-1" for n in re.findall(r'<select name="([^"]*)"', f)}
        for m in re.findall(r"<input[^>]*>", f):
            n, v = re.search(r'name="([^"]*)"', m), re.search(r'value="([^"]*)"', m)
            if n and 'type="submit"' not in m:
                d[n[1]] = v[1] if v else ""
        d |= {"advancedSearchDto.stAbbrev": state, "advancedSearchDto.countyFips": county, "advancedSearchDto.productTypeId": kind}
        t = self._ask("POST", HOST + html.unescape(re.search(r'action="([^"]*)"', f)[1]), files={k: (None, v) for k, v in d.items()}).text
        out = []
        while True:
            for part in re.split(r'<tr style="height:20px;">', t)[1:]:
                words = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]*>", " ", part)))
                case = re.search(r"FEMA Case Number:\s*(.*?) - ", words)
                if not case:
                    continue
                number, link = re.search(r"downloadLink\('(\d+)'", part), re.search(r'href="([^"]*resultDetai[^"]*)"', part)
                name, date = re.search(r"Project ID/Name:\s*(.*?)\s*\|", words), re.search(r"Effective Date:\s*([\d/]*)", words)
                out.append(Found(case[1], name[1] if name else "", number[1] if number else "", date[1] if date else "", HOST + html.unescape(link[1]) if link else ""))
            more = re.search(r'href="([^"]*)"[^>]*>\s*(?:<[^>]*>\s*)*(?:Next|&gt;|&rsaquo;)', t)
            if not more or len(out) > 500 or not more[1].startswith("/"):
                return out
            t = self._ask("GET", HOST + html.unescape(more[1])).text

    def files(self, x: Found) -> dict[str, str]:
        """{path: number} of all files of a result."""
        t = self._ask("GET", x.details).text
        got = re.search(r'id="regId"[^>]*value="(\d+)"', t) or re.search(r"registrationId!(\d+)", x.details)
        x.number = x.number or got[1]
        return {html.unescape(p): n for n, p in re.findall(r'<input type="checkbox"[^>]*value="(\d+)"[^>]*>\s*&nbsp;\s*</td>\s*<td><label[^>]*>([^<]*)</label>', t)}

    def download(self, x: Found, numbers: list[str], to: Path, wait_s: float = 600.0, say=lambda s: None) -> list[Path]:
        """to: a folder. The library zips the files first, which can take minutes."""
        t = self._ask("GET", FILES, params={"operation": "generateId", "regId": x.number, "nspcasenum": x.case, "regFileIds": ",".join(numbers)}).text
        found = re.search(r"bundleBeanID\s*=\s*['\"]?([^'\";\s]+)", t)
        if not found:
            raise ValueError("the library gave no number for the download")
        d = self._ask("POST", FILES, data={"operation": "bundle", "bundleId": found[1]}).json()
        begin = time.time()
        while time.time() - begin < wait_s:
            say(f"{d.get('status')}: {d.get('message')}")
            if d.get("status") == "ERROR":
                raise ValueError(f"the library: {d.get('message')}")
            if d.get("status") == "COMPLETED":
                out = []
                for i in range(1, int(d["dto"]["numberOfZipFiles"]) + 1):
                    name = d["dto"]["baseZipFileName"] + (f"_{i}" if i > 1 else "") + ".zip"
                    f = to / name
                    f.write_bytes(self._ask("GET", requests.compat.urljoin(HOST, d["baseZipUrl"] + "/" + name)).content)
                    out.append(f)
                return out
            time.sleep(5)
            d = self._ask("GET", FILES, params={"operation": "checkStatus", "bundleId": found[1]}).json()
        raise TimeoutError("the library did not finish the zip")


if __name__ == "__main__":
    lib = Library()
    for q in lib.search(*sys.argv[1:3]):
        print(q.case, "|", q.name, "|", q.date, "|", "open" if q.details else "on request")
        if len(sys.argv) > 3 and q.details:
            words = " ".join(sys.argv[3:]).lower()
            for p in lib.files(q):
                if words in p.lower():
                    print("   ", p)
