"""A real dam and its valley from bulk public data, answering the questions OpenEAP's research asks the web services.

Each dam has a folder (a "pack", made by the bulk scripts) with its National Inventory of Dams record, the NHDPlus V2.1 rivers and
watersheds around it, USGS 3DEP terrain, ESA WorldCover land cover and Census roads. `PackHttp` answers from the pack in the services'
own format, so that OpenEAP's real research, hydrology, HEC-HMS and HEC-RAS steps run on the training server unchanged and without
thousands of requests to public services.

Two things are stand-ins, and the training record says so: the soil group is one per dam (drawn from A to D), and the storm depths are one
NOAA Atlas 14 table scaled to the region. Both only set the size of the flood.
"""

from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path

import numpy as np

from openeap.research import sources as S

FT = 0.3048
# ESA WorldCover class -> the NLCD class with the same meaning
COVER = {10: 41, 20: 52, 30: 81, 40: 82, 50: 22, 60: 31, 70: 12, 80: 11, 90: 95, 95: 90, 100: 72}
# 100-year 24-hour rain by state, inches, rounded: the size of the frequency storms, not a design value
RAIN = {"CT": 8.0, "NH": 6.8, "VT": 6.0, "MA": 7.8, "ME": 6.5, "RI": 8.5, "NY": 6.5, "PA": 6.8, "NJ": 8.3, "MD": 8.3, "VA": 8.0, "DE": 8.7, "WV": 5.6,
        "NC": 8.0, "SC": 8.8, "GA": 8.2, "OH": 5.4, "IN": 6.2, "KY": 6.6, "TN": 7.2, "AL": 8.5, "MS": 9.0, "IA": 7.2, "WI": 6.4, "MO": 8.0, "IL": 7.2,
        "MN": 6.6, "NE": 6.6, "KS": 7.8, "OK": 9.4, "AR": 8.8, "CO": 4.5}
BASE_100YR_24H = 8.34  # the table that is scaled (Atlas 14 at 39.114, -77.1295)
DAM_TYPE = {"Earth": 8, "Rockfill": 5, "Gravity": 7, "Concrete": 7, "Masonry": 9, "Arch": 1, "Buttress": 6, "Stone": 3}
HAZARD = {"L": 2, "S": 3, "H": 4}


class Grid:
    def __init__(self, z, at):
        self.z, (self.x0, self.y1, self.d) = z, at

    def bilinear(self, lon, lat):
        c, r = (np.asarray(lon) - self.x0) / self.d - 0.5, (self.y1 - np.asarray(lat)) / self.d - 0.5
        ok = (c >= 0) & (r >= 0) & (c <= self.z.shape[1] - 1) & (r <= self.z.shape[0] - 1)
        c0, r0 = np.clip(np.floor(c).astype(int), 0, self.z.shape[1] - 2), np.clip(np.floor(r).astype(int), 0, self.z.shape[0] - 2)
        u, v = c - c0, r - r0
        z = self.z
        out = (z[r0, c0] * (1 - u) + z[r0, c0 + 1] * u) * (1 - v) + (z[r0 + 1, c0] * (1 - u) + z[r0 + 1, c0 + 1] * u) * v
        return np.where(ok, out, np.nan)

    def nearest(self, lon, lat):
        c, r = np.floor((np.asarray(lon) - self.x0) / self.d).astype(int), np.floor((self.y1 - np.asarray(lat)) / self.d).astype(int)
        ok = (c >= 0) & (r >= 0) & (c < self.z.shape[1]) & (r < self.z.shape[0])
        return np.where(ok, self.z[np.clip(r, 0, self.z.shape[0] - 1), np.clip(c, 0, self.z.shape[1] - 1)], 0)


class Pack:
    """One dam's folder."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.id = self.folder.name
        self.nhd = json.loads((self.folder / "nhd.json").read_text())
        self.nid = self.nhd["nid"]
        self.lon, self.lat = float(self.nid["Longitude"]), float(self.nid["Latitude"])  # the research finds the dam from here
        t = np.load(self.folder / "terrain.npz")
        self.fine, self.coarse, self.cover = Grid(t["z"], t["at"]), Grid(t["zc"], t["atc"]), Grid(t["cover"], t["atl"])
        r = self.folder / "roads.json"
        self.roads = json.loads(r.read_text()) if r.exists() else []
        self.rng = random.Random(self.id)
        self.soil = self.rng.choices("ABCD", (1, 4, 4, 3))[0]

    def z(self, lon, lat):
        a = self.fine.bilinear(lon, lat)
        gap = np.isnan(a)
        if gap.any():
            a = np.where(gap, self.coarse.bilinear(lon, lat), a)
        return a

    @property
    def rain_factor(self) -> float:
        return RAIN.get(self.nid["State"], 7.5) / BASE_100YR_24H

    def record(self) -> dict:
        """The dam's record in the form the NID web service gives."""
        n = self.nid
        v = lambda k: None if n.get(k) in (None, "", 0, 0.0) else n[k]  # noqa: E731
        return {"nidId": n["NID_ID"], "name": str(n["Dam_Name"]).title(), "latitude": self.lat, "longitude": self.lon, "state": n["State"], "county": str(n.get("County") or "").title(),
                "riverName": str(n.get("River") or "").title() or None, "yearCompleted": v("Year_Completed"), "hazardId": HAZARD.get(n.get("hazard"), 4), "damHeight": v("NID_Height"),
                "damLength": v("Dam_Length"), "normalStorage": v("Normal_Storage"), "maxStorage": v("Max_Storage"), "surfaceArea": v("Surface_Area"), "drainageArea": v("Drainage_Area"),
                "maxDischarge": v("Max_Discharge"), "spillwayWidth": v("Spillway_Width"), "primaryDamTypeId": DAM_TYPE.get(n.get("Dam_Type"), 8), "spillwayTypeId": 3}


class PackHttp(S.Http):
    def __init__(self, pack: Pack):
        super().__init__()
        self.p = pack
        n = pack.nhd
        self.lines = {q["comid"]: q for k in ("down", "up", "side") for q in n[k]}

    # ---- rivers and watersheds (NLDI, NHDPlus)
    def _nearest(self, lon, lat) -> dict:
        kx = math.cos(math.radians(lat))

        def off(q):
            a = np.array(q["line"])
            a, b = a[:-1], a[1:]
            v = (b - a) * (kx, 1)
            w = (np.array([lon, lat]) - a) * (kx, 1)
            t = np.clip((v * w).sum(1) / np.maximum((v * v).sum(1), 1e-18), 0, 1)
            return float(np.hypot(*(w - t[:, None] * v).T).min())
        return min(self.lines.values(), key=off)

    @staticmethod
    def _line(q) -> dict:
        return {"properties": {"nhdplus_comid": q["comid"]}, "geometry": {"type": "LineString", "coordinates": q["line"]}}

    def get_json(self, url, params=None):
        self.seen.append(url)
        n = self.p.nhd
        if url.endswith("/comid/position"):
            x, y = map(float, re.search(r"POINT\((\S+) (\S+)\)", params["coords"]).groups())
            near = math.hypot((x - self.p.lon) * math.cos(math.radians(y)), y - self.p.lat) * 111_320 < 1000  # the dam itself: its watershed is kept for the reach at the inventory's point
            q = self.lines[n["comid"]] if near else self._nearest(x, y)
            return {"features": [{"properties": {"identifier": str(q["comid"])}, "geometry": self._line(q)["geometry"]}]}
        m = re.search(r"/comid/(\d+)/navigation/(DM|UM)/(\w+)$", url)
        if m:
            c, way, what = int(m.group(1)), m.group(2), m.group(3)
            if what != "flowlines":
                return {"features": []}
            if way == "UM":
                q = n["up"] if c == n["comid"] else n["side_um"].get(str(c)) or [self.lines[c]]
            else:
                ids = [k["comid"] for k in n["down"]]
                q = n["down"][ids.index(c):] if c in ids else [self.lines[c]]
            out, km = [], 0.0
            for k in q:
                if km > float(params["distance"]):
                    break
                out.append(self._line(k))
                km += k["km"]
            return {"features": out}
        m = re.search(r"/comid/(\d+)/basin$", url)
        if m:
            return {"features": [{"geometry": n["basins"][m.group(1)]}]}
        if "nhdflowline_network/items" in url:
            if params.get("offset"):
                return {"features": []}
            ids = {int(v) for v in re.search(r"\(([\d,]+)\)", params["filter"]).group(1).split(",")}
            key = "comid" if params["filter"].startswith("comid") else "dnhydroseq"
            rows = [q for q in self.lines.values() if q[key] in ids] if key == "dnhydroseq" else [q for q in self.lines.values() if q["comid"] in ids]
            flow = {"NE": 0.35, "KS": 0.5, "OK": 0.6, "IA": 0.7, "CO": 0.4}.get(self.p.nid["State"], 1.3)  # mean flow, cfs per square mile
            return {"features": [{"properties": {"comid": q["comid"], "gnis_name": q["name"], "totdasqkm": q["sqkm"], "hydroseq": q["hydroseq"], "dnhydroseq": q["dnhydroseq"],
                                                 "divergence": q["divergence"], "qe_ma": round(q["sqkm"] * 0.3861 * flow, 2)}, "geometry": {"type": "LineString", "coordinates": q["line"]}} for q in rows]}
        if "/TIGERweb/" in url:
            return {"features": self._roads(url)}
        return {"features": []}  # flood insurance study, buildings, bridges: nothing found

    def _roads(self, url) -> list[dict]:
        layer = int(url.split("/MapServer/")[1].split("/")[0])
        want = {2: ("S1100",), 6: ("S1200",), 8: ("S1400", "S1500", "S1630", "S1640", "S1730", "S1740"), 9: ("R1011",)}.get(layer, ())
        return [{"attributes": {"NAME": r["name"], "MTFCC": r["mtfcc"]}, "geometry": {"paths": [r["line"]]}} for r in self.p.roads if r["mtfcc"] in want]

    # ---- elevations (3DEP)
    def post_json(self, url, data):
        self.seen.append(url)
        if "/TIGERweb/" in url:
            return {"features": self._roads(url)}
        a = np.array(json.loads(data["geometry"])["points"], float).reshape(-1, 2)
        z = self.p.z(a[:, 0], a[:, 1]) * FT
        return {"samples": [{"locationId": i, "value": "NoData" if np.isnan(v) else float(v)} for i, v in enumerate(z)]}

    def get_bytes(self, url, params=None):
        from pyproj import Transformer
        from rasterio.io import MemoryFile
        from rasterio.transform import from_bounds

        if "3DEPElevation" not in url:
            raise ConnectionError(url)
        b = [float(v) for v in params["bbox"].split(",")]
        w, h = map(int, params["size"].split(","))
        px, py = (b[2] - b[0]) / w, (b[3] - b[1]) / h
        X, Y = np.meshgrid(b[0] + (np.arange(w) + 0.5) * px, b[3] - (np.arange(h) + 0.5) * py)
        lon, lat = Transformer.from_crs(int(params["bboxSR"]), 4326, always_xy=True).transform(X.ravel(), Y.ravel())
        z = self.p.z(lon, lat).reshape(h, w) * FT
        z = np.where(np.isnan(z), -9999.0, z).astype("float32")
        with MemoryFile() as m:
            with m.open(driver="GTiff", width=w, height=h, count=1, dtype="float32", nodata=-9999.0, crs=f"EPSG:{int(params['imageSR'])}", transform=from_bounds(*b, w, h)) as f:
                f.write(z, 1)
            return m.read()

    # ---- land cover, soils, rain
    def get_text(self, url, params=None):
        self.seen.append(url)
        if "hdsc.nws.noaa.gov" in url:
            return storm_table(self.p)
        sub = [v for k, v in params if k == "subset"]
        y0, y1 = map(float, sub[0][4:-1].split(","))
        x0, x1 = map(float, sub[1][5:-1].split(","))
        a, c, b, d = 0.0003, -0.0003, -180.0, 90.0
        col0, col1, row0, row1 = round((x0 - b) / a), round((x1 - b) / a), round((y1 - d) / c), round((y0 - d) / c)
        lon, lat = np.meshgrid(b + a * np.arange(col0, col1 + 1), d + c * np.arange(row0, row1 + 1))
        k = self.p.cover.nearest(lon, lat)
        codes = np.zeros(k.shape, int)
        for u, v in COVER.items():
            codes[k == u] = v
        head = (f"Grid range: GeneralGridEnvelope[{col0}..{col1}, {row0}..{row1}]\nGrid to world: PARAM_MT[\"Affine\", \n"
                f'  PARAMETER["elt_0_0", {a}], \n  PARAMETER["elt_0_2", {b}], \n  PARAMETER["elt_1_1", {c}], \n  PARAMETER["elt_1_2", {d}]]\nContents:\nBand 0:\n')
        return head + "\n".join(" ".join(map(str, r)) for r in codes) + "\n"

    def post_body(self, url, payload):
        q = payload["query"]
        if "SDA_Get_Mukey" in q:
            return {"Table": [["id", "mukey"]] + [[i, "1001"] for i in re.findall(r"SELECT (\d+) AS id", q)]}
        return {"Table": [["mukey", "comppct_r", "hydgrp"], ["1001", "100", self.p.soil]]}


def storm_table(p: Pack) -> str:
    text = (Path(__file__).resolve().parents[2] / "examples" / "lake_needwood" / "inputs" / "atlas14_39.114_-77.1295.csv").read_text()
    f = p.rain_factor
    out = []
    for ln in text.splitlines():
        m = re.match(r"^(\S+:), ([\d.,]+)$", ln)
        out.append(f"{m.group(1)}, " + ",".join(f"{float(v) * f:.3g}" for v in m.group(2).split(",")) if m else ln)
    return "\n".join(out) + "\n"


STEPS = ("The dam's place (USGS 3DEP lidar)", "USGS NLDI flow path", "Drainage area from NHDPlus basin", "Watershed length and land slope (for the lag time)", "Curve number from land cover and soils (MRLC NLCD, NRCS SSURGO)",
         "3DEP lidar crest, toe and pool", "Side streams below the dam (NHDPlus)", "Downstream locations (roads, buildings, facilities)")


def make_project(p: Pack, folder: Path, say=lambda s: None):
    """The dam's project folder as the guided setup would leave it after looking everything up: project.yaml and research/facts.json."""
    from openeap.guide.engine import Draft, autofill
    from openeap.guide.lookup import run_research

    folder = Path(folder)
    (folder / "inputs").mkdir(parents=True, exist_ok=True)
    (folder / "inputs" / "atlas14.csv").write_text(storm_table(p))
    d = Draft.from_nid(folder / "project.yaml", p.id, fetch=lambda i: p.record())
    d.data.setdefault("hydrology", {})["atlas14_csv"] = "inputs/atlas14.csv"
    d.sources["hydrology.atlas14_csv"] = "file: lab storm table"
    if p.nid["Longitude"] < -104.9:  # HMR-51, OpenEAP's source for the PMP, ends at 105 degrees west; a user enters the state's value there
        d.data["hydrology"].update(pmp_24hr_in=round(3.2 * RAIN.get(p.nid["State"], 5.0), 1), pmp_source="lab value: 3.2 times the 100-year, 24-hour rain")
        d.sources["hydrology.pmp_24hr_in"] = "file: lab value"
    d.save()
    http = PackHttp(p)
    run_research(d, http, printer=say, only=STEPS)
    autofill(d)
    d.save()
    return http
