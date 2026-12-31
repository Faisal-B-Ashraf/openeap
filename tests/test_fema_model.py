"""The search for FEMA's own model of the river below a dam: the library's pages, the choice of files, the trial with FEMA's flow, and the user's yes."""

import io
import json
import re
import time
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest
import requests
from click.testing import CliRunner
from pyproj import CRS, Transformer
from shapely.geometry import LineString

from openeap.cli import main
from openeap.hec import fema_check, fema_model, session, survey, their_model
from openeap.hec.fema_check import Study, StudySection
from openeap.hec.hms_model import HecError
from openeap.hec.ras_scene import FT_PER_MI, Reach, folder, projection
from openeap.research import fema_library as L
from test_hec_models import PROG, dam, fake, researched  # noqa: F401 - the fixtures
from test_their_model import xs

RIVER = [[-77.90, 38.90], [-77.88, 38.89], [-77.86, 38.89], [-77.84, 38.88]]  # Virginia
SYSTEM = 2283  # its state plane there, in feet


def geometry(river, places, name="Creek", epsg=SYSTEM, bend=False) -> bytes:
    """A geometry file with cross sections of 800 ft across the river at these miles, in its own coordinate system, which it does not name."""
    line = LineString(np.column_stack(Transformer.from_crs(4326, epsg, always_xy=True).transform(*np.array([p[:2] for p in river], float).T)))
    text = ["Geom Title=x", "", f"River Reach={name:<16},Main            "]
    for i, mi in enumerate(places):
        a, b = (np.array(line.interpolate(mi * 5280 + d).coords[0]) for d in (-1, 1))
        across = np.array([-(b - a)[1], (b - a)[0]]) / np.hypot(*(b - a))
        mid = (a + b) / 2
        cut = [mid - 400 * across, mid + 400 * across] if not bend else [mid - 400 * across, mid + 40 * across, mid - 500 * across + 300 * (b - a)]
        block = xs(str(1000 - i), 0.0, "500,500,500" if i < len(places) - 1 else "0,0,0")
        at = block.index("XS GIS Cut Line=2")
        numbers = "".join(f"{v:16.4f}" for p in cut for v in p)
        block[at:at + 2] = [f"XS GIS Cut Line={len(cut)}", *(numbers[k:k + 64] for k in range(0, len(numbers), 64))]
        text += block
    return "\r\n".join([*text, "Storage Area=none"]).encode()


def flows(name="Creek", first="1000", q=2500.0, profile="1% ACE (100-YR)") -> bytes:
    return "\r\n".join(["Flow Title=x", "Number of Profiles= 1 ", f"Profile Names={profile}", f"River Rch & RM={name:<16},Main            ,{first:<8}", f"{q:8g}"]).encode()


def beside(g: bytes, f: bytes, stem="Creek") -> dict[str, bytes]:
    return {f"{stem}.prj": b"Proj Title=x\nCurrent Plan=p01\nEnglish Units\n", f"{stem}.p01": b"Plan Title=x\nGeom File=g01\nFlow File=f01\n", f"{stem}.g01": g, f"{stem}.f01": f}


def packed(files: dict[str, bytes]) -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for n, c in files.items():
            z.writestr(n, c)
    return b.getvalue()


class Web:
    """The library's web page, as far as the search needs it. studies: (case number, name, its files)."""

    def __init__(self, studies, broken=()):
        self.studies, self.broken, self.asked, self.headers = studies, set(broken), [], {}
        self.only = {}  # by a county's number, the cases that stand under it; else all do

    def request(self, how, url, timeout=None, params=None, data=None, files=None, stream=False):
        r = requests.Response()
        r.status_code, r.url = 200, url
        r.raw = io.BytesIO(self.answer(how, url, params or data or {}, files))
        return r

    def answer(self, how, url, q, files) -> bytes:
        if url == L.PAGE:
            return b'<form action="/other"></form><form name="advancedSearchForm" action="/go?a=1&amp;b=2"><select name="advancedSearchDto.region"></select><input name="token" value="t"/><input type="submit" name="x"/></form>'
        if url.endswith("/go?a=1&b=2"):
            assert files["token"] == (None, "t") and files["advancedSearchDto.region"] == (None, "-1") and "x" not in files
            self.asked.append((files["advancedSearchDto.stAbbrev"][1], files["advancedSearchDto.countyFips"][1]))
            rows = [f'<tr style="height:20px;"><td>FEMA Case Number: {c} - Hydraulic</td><td>Project ID/Name: <b>{n}</b> | Effective Date: 10/01/2013</td>'
                    + (f'<td><a href="/p?i={i}&amp;resultDetails=1">list</a><a onclick="downloadLink(\'{i}\')">all</a></td>' if f is not None else "<td>on request</td>") for i, (c, n, f) in enumerate(self.studies) if c in self.only.get(self.asked[-1][1], [c])]
            return ("<table>" + "".join(rows) + "</table>").encode()
        if m := re.search(r"/p\?i=(\d+)&resultDetails=1", url):
            return "".join(f'<tr> <td> <input type="checkbox" name="files[{k}].selected" value="{m[1]}{k:03}" id="filecheckbox_{k}"/> &nbsp; </td> <td><label for="filecheckbox_{k}">{p}</label> </td> </tr>'
                           for k, p in enumerate(self.studies[int(m[1])][2])).encode()
        if url == L.FILES and q["operation"] == "generateId":
            self.numbers = q["regFileIds"].split(",")
            return b"var bundleBeanID = '5';"
        if url == L.FILES:
            if self.broken & set(self.numbers):
                return b'{"status": "ERROR", "message": "There is a problem creating zip files."}'
            return b'{"status": "COMPLETED", "baseZipUrl": "/zips", "dto": {"numberOfZipFiles": 1, "baseZipFileName": "b"}}'
        assert url.endswith("/zips/b.zip")
        out = {}
        for n in self.numbers:
            all_files = self.studies[int(n[:-3])][2]
            path = list(all_files)[int(n[-3:])]
            out[path] = all_files[path]
        return packed(out)


def library(monkeypatch, *studies, broken=()) -> Web:
    web = Web(studies, broken)
    monkeypatch.setattr(L, "session", lambda: web)
    monkeypatch.setattr(L.time, "sleep", lambda s: None)
    return web


def test_what_is_left_of_a_rivers_name():
    assert L.core("Blue Eye Creek Tributary 2") == L.core("TR BLUE EYE CR") == L.core("Blue_Eye_Creek") == "blueeye"
    near = L.nearness(["A/Blue Eye Creek/Sim/x.g01", "A/BlueEyeCreekHydra/x.g02", "A/Mill Creek/Mill.g01", "A/Blue Eye Creek/Sim/x.f01", "A/Blue Eye Creek.zip", "A/Blue Eye Creek/Terrain.zip", "BLE/Blue Eye Creek.g01"], ["TR BLUE EYE CREEK"])
    assert near == {"A/Blue Eye Creek/Sim/x.g01": 0, "A/BlueEyeCreekHydra/x.g02": 1, "A/Mill Creek/Mill.g01": 2, "A/Blue Eye Creek.zip": 0}
    assert set(L.nearness(["A/Mill Creek/Mill.g01"], ["TR", "Run"]).values()) == {2}  # a name of which nothing is left fits nothing


def test_the_library_gives_the_files_of_this_river(monkeypatch, tmp_path):
    right, other = geometry(RIVER, [0.2, 0.6, 1.0]), geometry([[x + 0.3, y] for x, y in RIVER], [0.2, 0.6, 1.0])
    in_archive = packed({"Sim/Creek.zip": packed(beside(geometry(RIVER, [1.2, 1.6]), flows()))})
    web = library(monkeypatch, ("11-1S", "County-wide", {"A/Middle River/Creek.g01": right, "A/Middle River/Creek.p01": beside(right, b"")["Creek.p01"], "A/Middle River/Creek.prj": b"SI Units", "A/Middle River/Creek.f01": flows(),
                                                          "A/Middle River/Backup.g01": right, "A/Middle River/far.g01": other, "A/Hill/far.g01": right}),
                  ("11-1S", "County-wide", {"B/Middle River.zip": in_archive, "B/Middle River/again.g01": right}), ("12-2S", "Closed", None))
    said = []
    got = L.look(RIVER, "51059", ["Middle River"], tmp_path / "x", said.append)
    assert web.asked == [("VA", "51059")] and [(x.case, bool(x.details)) for x in got.studies] == [("11-1S", True), ("11-1S", True), ("12-2S", False)]
    assert [(m.sections, m.from_mi, m.to_mi, m.file) for m in got.models] == [(3, 0.2, 0.6 + 0.4, "A/Middle River/Creek.g01"), (2, 1.2, 1.6, "B/Middle River.zip!Sim/Creek.zip!Creek.g01")]  # each file once
    assert got.models[0].flows == flows() and got.models[0].metric and got.models[1].flows == flows() and not got.models[1].metric
    assert (got.files, got.left, got.lost) == (4, 1, 0) and "getting 4 files" in said[0]
    assert not list((tmp_path / "x").iterdir())  # the downloads are gone again
    lib = L.Library()
    assert [m.file for m in L.look(RIVER, "51059", ["Middle River"], tmp_path / "x", stage=2, lib=lib).models] == ["A/Hill/far.g01"]
    L.look(RIVER, "51059", ["Middle River"], tmp_path / "x", stage=1, lib=lib)
    assert len(web.asked) == 2  # the second stage asks nothing again
    with pytest.raises(L.LibraryError, match="No state"):
        L.look(RIVER, "99001", [], tmp_path / "x")


def test_a_file_that_the_library_cannot_pack_is_left_out(monkeypatch, tmp_path):
    files = {f"A/Middle River/{i}.g01": geometry(RIVER, [0.2, 0.6, 1.0 + i / 100]) for i in range(8)}
    library(monkeypatch, ("11-1S", "x", files), broken=["0003"])
    got = L.look(RIVER, "51059", ["Middle River"], tmp_path / "x")
    assert len(got.models) == 7 and got.lost == 1 and got.models[0].flows is None
    web = library(monkeypatch, ("11-1S", "x", files), broken=[f"{i:04}" for i in range(8)])
    packs = []
    monkeypatch.setattr(web, "answer", lambda how, url, q, files, real=web.answer: packs.append(1) and None or real(how, url, q, files) if q.get("operation") == "bundle" else real(how, url, q, files))
    got = L.look(RIVER, "51059", ["Middle River"], tmp_path / "x")
    assert got.models == [] and got.lost == 8 and len(packs) == 2 + L.GIVES_NOTHING  # it does not go on for ever


def test_an_answer_of_another_kind_is_said(monkeypatch, tmp_path):
    web = library(monkeypatch)
    monkeypatch.setattr(web, "answer", lambda *a: b"<html>new page</html>")
    with pytest.raises(L.LibraryError, match="looks different now"):
        L.look(RIVER, "51059", [], tmp_path)

    def gone(*a, **k):
        raise requests.ConnectionError("reset")

    monkeypatch.setattr(web, "request", gone)
    with pytest.raises(L.LibraryError, match="did not answer .ConnectionError.. Try again later"):
        L.look(RIVER, "51059", [], tmp_path)


def test_sections_with_bends_are_placed_on_the_river():
    """From end to end in a straight line they would miss it."""
    import tempfile
    from pathlib import Path

    river = np.column_stack(Transformer.from_crs(4326, 26918, always_xy=True).transform(*np.array(RIVER).T))
    with tempfile.TemporaryDirectory() as d:
        (f := Path(d) / "a.g01").write_bytes(geometry(RIVER, [0.3, 0.6, 0.9], bend=True))
        assert their_model.coordinates(their_model.read(f), 26918, RIVER[1], [], river) == SYSTEM


@pytest.fixture
def searched(dam, fake, monkeypatch):  # noqa: F811
    """A project whose river FEMA has mapped. each: the difference from FEMA's levels that a file gives, by the river's name in it."""
    run = dam.hms_run(dam())
    line = Reach.of(run).line
    study = Study("Middle River", "FEMA 51059C", [StudySection(str(i), 100.0 + i, line=[[p[0] - 0.01, p[1]], [p[0] + 0.01, p[1]]], stream="Middle River") for i, p in enumerate(line[:6])])
    along, below = [fema_check.County("51059C", "51059", 0.0)], fema_model.study_below
    monkeypatch.setattr(fema_model, "study_below", lambda run, say=None, http=None: (study, along))
    monkeypatch.setattr(time, "sleep", lambda s: None)  # with run.offline = False the list asks for the land cover, four times over, and there is no network here
    tried, find = [], fema_model.find

    def ready(each, *studies):
        def run_1d(run, study, prog, say, http, farthest_mi, name, theirs):
            who = theirs[0][0].river
            tried.append((who, [x.river for x in theirs[0]], round(farthest_mi, 2)))
            if isinstance(each[who], str):
                raise HecError(each[who])
            rows = each[who](tried[-1][1]) if callable(each[who]) else each[who]
            rows = rows if isinstance(rows, dict) else {0.5 + i: d for i, d in enumerate(rows)}
            return {"table": [{"xs": f"{mi:g}", "river_mile": mi, "fema_ft": 100.0, "model_ft": 100.0 + d, "diff_ft": d, "counts": True} for mi, d in rows.items()] + [{"counts": False}]}

        monkeypatch.setattr(fema_check, "run_1d", run_1d)
        go.web = library(monkeypatch, *studies)

    def go(each, *studies):
        ready(each, *studies)
        return find(run, PROG, lambda s: None)

    go.ready, go.below = ready, below
    go.run, go.line, go.tried, go.limits, go.along, go.study = run, line, tried, run.limits["fema_validation"], along, study
    go.epsg = next(c for c, _ in L.rivers(line) if "foot" in CRS.from_epsg(c).axis_info[0].unit_name)
    return go


def test_the_file_behind_femas_levels_is_found_and_taken_after_a_yes(searched):
    line, run = searched.line, searched.run
    file = lambda name, places: beside(geometry(line, places, name, searched.epsg), flows(name), name)  # noqa: E731
    old, right, on, small = file("Old", [0.1, 0.5, 0.9, 1.3]), file("Right", [0.1, 0.5, 0.9]), file("On", [1.0, 1.4]), file("Small", [0.2, 0.4])
    d = searched({"Old": [2.0, 2.1, 1.9, 2.0, 2.2], "Right": [0.1, 0.0, -0.4, 0.2, 0.9]},
                 ("11-1S", "First study", {f"A/Middle River/{n}": b for n, b in old.items()}), ("12-2S", "New study", {f"B/Middle River/{n}": b for n, b in {**right, **on, **small}.items()}), ("13-3S", "Closed", None))
    assert [t[1] for t in searched.tried] == [["Old"], ["Right", "On"]]  # the longest first; a file that goes on below another one comes with it; no small file after the right one
    b = fema_model.best(d)
    assert (b["case"], b["study"], b["river"], b["files"], b["compared"], b["within"], b["validated"]) == ("12-2S", "New study", "Middle River", ["B/Middle River/Right.g01", "B/Middle River/On.g01"], 5, 4, True)
    assert (b["from_mi"], b["to_mi"], b["worst"]["diff_ft"]) == (0.5, 4.5, 0.9)
    said = fema_model.in_words(d, searched.limits)
    assert "study 12-2S, New study, 10/01/2013, Right.g01 and On.g01" in said and "4 of 5 sections (80%) within 0.5 ft" in said and "+0.9 ft at mile 4.5" in said and "behind FEMA's levels" in said
    assert not their_model.mark(run) and fema_model.source(run) is None and fema_model.last(run) == json.loads(json.dumps(d))  # nothing in the project has changed so far
    fema_model.take(run)
    assert their_model.mark(run) and (s := fema_model.source(run))["case"] == "12-2S" and s["within"] == 4
    assert [x.river for x in their_model.load(run, int(fema_model.RS.ras(run).values()["epsg"])).reaches] == ["Right", "On"]
    their_model.keep_stood(run, [["1000", 528.0, 99.5, 900.0]])
    their_model.save(run, fema_model.kept_study(run), [(fema_model.folder(run) / "fema_library" / "1.g01", fema_model.folder(run) / "fema_library" / "1.f01")], int(fema_model.RS.ras(run).values()["epsg"]), line[3])
    assert fema_model.source(run) is None and their_model.stood(run) == []  # other files, given by the user


def test_a_creek_that_runs_into_a_larger_river_is_tried_without_it(searched):
    """347: below a dam in Kansas (KS02524) FEMA's file of the creek is right at 9 of 9 sections. The file of the Kansas River came with it, because it goes on where the creek ends. The river's own 100-year flood stood 1.4 ft too high in the
    creek, whose levels FEMA had computed without it, and the search passed over the right file."""
    f = beside(geometry(searched.line, [0.1, 0.5, 0.9], "Creek", searched.epsg), flows("Creek"), "Creek") | beside(geometry(searched.line, [1.0, 1.4], "River", searched.epsg), flows("River"), "River")
    d = searched({"Creek": lambda rivers: [0.0, 0.1, 0.1, 1.3, 1.4] if "River" in rivers else [0.0, 0.1, 0.1, 0.2, 0.1], "River": [1.0]}, ("11-1S", "First study", {f"A/Creek/{n}": b for n, b in f.items()}))
    assert [t[1] for t in searched.tried] == [["Creek", "River"], ["Creek"]]
    b = fema_model.best(d)
    assert b["files"] == ["A/Creek/Creek.g01"] and b["validated"] and b["within"] == b["compared"] == 5


def test_what_is_said_when_no_file_is_right(searched, monkeypatch):
    file = lambda name, places: {f"A/Middle River/{n}": b for n, b in beside(geometry(searched.line, places, name, searched.epsg), flows(name), name).items()}  # noqa: E731
    d = searched({"Old": [2.0, 0.1, 1.9, 2.0, 2.2]}, ("11-1S", "First study", file("Old", [0.1, 0.5, 0.9])), ("13-3S", "Closed", None))
    said = fema_model.in_words(d, searched.limits)
    assert "1 of 5 sections (20%) within 0.5 ft" in said and "does not recommend it" in said and "1 more study of this county only on request" in said and fema_model.REQUEST in said
    said = fema_model.in_words(searched({"Old": [0.1, 0.1]}, ("11-1S", "First study", file("Old", [0.1, 0.5, 0.9]))), searched.limits)
    assert "too few of FEMA's sections" in said and "only on request" not in said
    d = searched({"Old": "HEC-RAS refused the data."}, ("11-1S", "First study", file("Old", [0.1, 0.5, 0.9])))
    assert fema_model.best(d) is None and "none could be compared with FEMA's levels: HEC-RAS refused the data." in fema_model.in_words(d, searched.limits)
    with pytest.raises(HecError, match="found no FEMA model"):
        fema_model.take(searched.run)
    assert "none of the 1 HEC-RAS files" in fema_model.in_words(searched({}, ("11-1S", "x", {"A/Middle River/a.g01": geometry(RIVER, [0.1, 0.5])})), searched.limits)
    assert "none of them has HEC-RAS files that everybody can download" in fema_model.in_words(searched({}, ("13-3S", "Closed", None)), searched.limits)
    assert "no hydraulic study of this county" in fema_model.in_words(searched({}), searched.limits)
    # files that the library lists and then does not give, for a while or for good
    assert "it gave none of the HEC-RAS files that OpenEAP asked for. The library did not give 7 of the files that it lists" in fema_model.in_words({**d, "files": 0, "lost": 7, "models": [], "tried": []}, searched.limits)
    assert "none could be compared" in (said := fema_model.in_words({**d, "lost": 2}, searched.limits)) and "did not give 2 of the files" in said
    d = json.loads((at := fema_model.folder(searched.run) / "fema_library" / "found.json").read_text())
    at.write_text(json.dumps({**d, "river": "another"}))
    assert fema_model.last(searched.run) is None


def test_the_search_follows_the_river_into_the_next_county(searched):
    """TN03707 and KS02524: FEMA's model ends at the county line, 1.5 and 2.0 miles below the dam, and the next county has a study of its own."""
    line, epsg = searched.line, searched.epsg
    file = lambda name, places: {f"A/Middle River/{n}": b for n, b in beside(geometry(line, places, name, epsg), flows(name), name).items()}  # noqa: E731
    here, there, both = ("11-1S", "First county", file("Here", [0.1, 0.5, 0.9])), ("12-2S", "Second county", file("There", [1.2, 1.5, 1.9, 2.1])), ("13-3S", "Both", file("Here", [0.1, 0.5, 0.9]))
    river = np.column_stack(projection(epsg).transform(*np.array([p[:2] for p in line], float).T))
    last = fema_check.place(searched.study, river, epsg)[-1].s / FT_PER_MI  # the last of FEMA's sections with a level
    searched.along.append(fema_check.County("51107C", "51107", last - 0.3))
    ends, said = {"Here": {0.1: 0.1, 0.2: 0.0, 0.3: -0.4, 0.4: 0.2, 0.5: 0.1}}, []
    ends["There"] = {**ends["Here"], 1.2: 0.1, 1.5: 0.9, 1.9: 0.0}
    searched.ready(ends, here, there, both)
    searched.web.only = {"51059": ["11-1S", "13-3S"], "51107": ["12-2S", "13-3S"]}
    d = fema_model.find(searched.run, PROG, said.append)
    assert searched.web.asked == [("VA", "51059"), ("VA", "51107")] and d["counties"] == ["51059", "51107"] and any("runs on into another county" in x for x in said)
    assert [m["county"] for m in d["models"]] == ["51059", "51107"] and [t[1] for t in searched.tried] == [["Here"], ["There", "Here"]]  # the file that both counties have comes once
    b = fema_model.best(d)  # more miles of the river, though one section of the eight misses
    assert (b["models"], b["within"], b["compared"], b["case"], b["study"], b["to_mi"]) == ([2, 1], 7, 8, "12-2S and 11-1S", "Second county and First county", 1.9)
    assert "hydraulic studies of these 2 counties" in fema_model.in_words({**d, "tried": [], "models": []}, searched.limits)
    searched.ready({"Here": {**ends["Here"], last: 0.0}}, here, there)  # the first model reaches FEMA's last level: nobody waits for a second search
    searched.web.only = {"51059": ["11-1S"]}
    assert fema_model.find(searched.run, PROG, said.append)["counties"] == ["51059"] and searched.web.asked == [("VA", "51059")]


def test_a_file_that_begins_past_the_end_of_the_model_is_not_tried(searched, monkeypatch):
    """TN18731: the file of the next county begins 12 miles below the dam. The project's model ended at mile 8, and HEC-RAS ran once more, on the same sections as before."""
    line, sheet = searched.line, fema_model.RS.ras
    file = lambda name, places: {f"A/Middle River/{n}": b for n, b in beside(geometry(line, places, name, searched.epsg), flows(name), name).items()}  # noqa: E731

    def shorter(run, *a, **k):
        s = sheet(run, *a, **k)
        monkeypatch.setattr(s, "values", lambda v=s.values(): {**v, "length_mi": 1.3})
        return s

    monkeypatch.setattr(fema_model.RS, "ras", shorter)
    d = searched({"Here": [2.0, 0.1, 1.9, 2.0, 2.2]}, ("11-1S", "First study", {**file("Here", [0.1, 0.5, 0.9]), **file("There", [1.2, 1.5, 1.9, 2.1])}))
    assert [t[1] for t in searched.tried] == [["Here"]] and sum(m["flows"] for m in d["models"]) == 2
    d = searched({}, ("11-1S", "First study", file("There", [1.2, 1.5, 1.9, 2.1])))  # on the stream's line, which begins 0.07 miles above the dam
    assert not searched.tried[1:] and "none could be compared with FEMA's levels: the file begins 1.1 miles below the dam, and the HEC-RAS model of this project ends at mile 1.3." in fema_model.in_words(d, searched.limits)


def test_the_miles_of_the_search_count_from_the_dam(searched, monkeypatch):
    """413: the stream's line on file begins where the map's piece of stream does, here a mile above the dam. At 35 of 214 dams it was more than a mile, at one 6.6, and a FEMA model below such a dam was past the 6 miles that OpenEAP
    looks down. The counties at the lower end were not asked, and a short model seemed to end above FEMA's first section."""
    run, line, said, seen = searched.run, searched.line, [], []
    dam = run.project.dam
    dam.latitude = line[0][1] - 1.0 / 69.09  # the river runs due south
    monkeypatch.setattr(L, "FIRST_MI", 1.0)
    file = beside(geometry(line, [1.2, 1.5, 1.8, 2.1, 2.4], "Right", searched.epsg), flows("Right"), "Right")
    searched.ready({"Right": [0.1, 0.0, -0.1, 0.2, 0.3]}, ("12-2S", "New study", {f"B/Middle River/{n}": b for n, b in file.items()}))
    (m,) = fema_model.find(run, PROG, said.append)["models"]
    assert (m["sections"], m["from_mi"], m["to_mi"]) == (5, pytest.approx(0.2, abs=0.02), pytest.approx(1.4, abs=0.02)) and any("5 cross sections on this river from mile 0.2 to 1.4" in x for x in said)
    monkeypatch.setattr(fema_check, "counties", lambda line, far, http=None: seen.append(line) or searched.along)
    monkeypatch.setattr(fema_check, "levels", lambda run, along, say=None: searched.study)
    assert searched.below(run) == (searched.study, searched.along)
    monkeypatch.setattr(fema_check, "levels", lambda run, along, say=None: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        fema_check.check(run, PROG)
    for got in seen:
        assert got[0] == pytest.approx((dam.longitude, dam.latitude), abs=1e-4) and got[-1] == tuple(line[-1][:2]) and L.miles(got) == pytest.approx(L.miles(line) - 1.0, abs=0.01)
    assert len(seen) == 2
    across = lambda mi: [[line[0][0] - 0.01, line[0][1] - mi / 69.09], [line[0][0] + 0.01, line[0][1] - mi / 69.09]]  # noqa: E731
    study = Study("Middle River", "FEMA 51059C", [StudySection(n, 100.0, line=across(mi), stream="Middle River") for n, mi in (("A", 1.5), ("B", 2.0))])
    assert fema_check.length_for(run, study, 0.9, flows_known=True) == 0.9  # the first one stands half a mile below the dam
    with pytest.raises(HecError, match="no section with a flow in the first 0.4 miles"):
        fema_check.length_for(run, study, 0.4, flows_known=True)


def test_a_right_file_is_not_lost_beside_a_wrong_one(searched, monkeypatch):
    """A file goes through HEC-RAS with others that go on where it ends. An old one below it that misses FEMA's levels must not make it a wrong one."""
    file = lambda name, places: {f"A/Middle River/{n}": b for n, b in beside(geometry(searched.line, places, name, searched.epsg), flows(name), name).items()}  # noqa: E731
    searched.ready({}, ("11-1S", "Study", {**file("Right", [0.2, 0.5, 0.8, 1.1]), **file("Old", [1.3, 1.6])}))
    tried, off = [], lambda mi: 3.0 if mi > 1.2 else 0.1

    def run_1d(run, study, prog, say, http, farthest_mi, name, theirs):
        tried.append([x.river for x in theirs[0]])
        return {"table": [{"xs": f"{mi}", "river_mile": mi, "fema_ft": 100.0, "model_ft": 100.0 + off(mi), "diff_ft": off(mi), "counts": True} for mi in (0.3, 0.4, 0.5, 0.6, 0.7, 1.4, 1.5, 1.6) if mi < farthest_mi]}

    monkeypatch.setattr(fema_check, "run_1d", run_1d)
    b = fema_model.best(fema_model.find(searched.run, PROG, lambda s: None))
    assert tried == [["Right", "Old"], ["Right"]] and b["validated"] and (b["models"], b["compared"], b["within"]) == ([1], 5, 5)

    def refused(*a, theirs, **k):
        if len(theirs[0]) > 1:
            raise HecError("HEC-RAS refuses the data.")
        return run_1d(*a, theirs=theirs, **k)

    monkeypatch.setattr(fema_check, "run_1d", refused)
    tried.clear()
    d = fema_model.find(searched.run, PROG, lambda s: None)
    assert "refuses" in d["tried"][0]["error"] and tried == [["Right"]] and fema_model.best(d)["models"] == [1]  # a whole one is right, and the other one needs no try


@pytest.mark.parametrize("rows, out", [
    ([("21113C", "21", "113", "F", [[2.0, -1.0], [2.0, 1.0], [9.0, 1.0], [9.0, -1.0], [2.0, -1.0]]), ("210067", "21", "067", "F", [[-1.0, -1.0], [-1.0, 1.0], [2.0, 1.0], [2.0, -1.0], [-1.0, -1.0]])], [("210067", "21067"), ("21113C", "21113")]),
    ([("21113C", "21", "113", "T", [[-1.0, -1.0], [-1.0, 1.0], [9.0, 1.0], [9.0, -1.0], [-1.0, -1.0]]), ("21067C", None, "", "F", [[-1.0, -1.0], [-1.0, 1.0], [9.0, 1.0], [9.0, -1.0], [-1.0, -1.0]])], [("21067C", "21067")])])
def test_the_counties_along_the_river(rows, out, monkeypatch):
    """KY00209 in Lexington, Kentucky: the flood map there is the town's and has a number of another kind, 210067. The library knows its county as 21067, and the search asked it for 21006."""
    from openeap.hec.fema_study import NoLevels
    from openeap.research import sources

    asked = []
    line = [[0.0, 0.0], [0.05, 0.0], [5.0, 0.0]]
    monkeypatch.setattr(sources, "nfhl_query", lambda http, layer, **k: asked.append((layer, json.loads(k["geometry"])["paths"][0])) or [
        {"attributes": {"DFIRM_ID": m, "ST_FIPS": s, "CO_FIPS": c, "ANI_TF": t}, "geometry": {"rings": [ring]}} for m, s, c, t, ring in rows])
    got = fema_check.counties(line, 200.0, http=1)
    assert [(c.flood_map, c.number) for c in got] == out and got[0].from_mi == 0.0 and all(130 < c.from_mi < 145 for c in got[1:])
    assert asked[0][0] == fema_check.POLITICAL and 2.85 < asked[0][1][-1][0] < 2.95  # only as far as the model goes
    monkeypatch.setattr(sources, "nfhl_query", lambda *a, **k: [])
    with pytest.raises(NoLevels, match="no digital flood map along this river"):
        fema_check.counties(line, 200.0, http=1)
    monkeypatch.setattr(sources, "nfhl_query", lambda *a, **k: (_ for _ in ()).throw(requests.ConnectionError("x")))
    with pytest.raises(HecError, match="did not say which flood maps") as e:
        fema_check.counties(line, 200.0, http=1)
    assert not isinstance(e.value, NoLevels)  # the next run asks again


def test_the_levels_of_several_counties(dam, fake, monkeypatch):  # noqa: F811
    from openeap.hec import fema_study as S

    run, got = dam.hms_run(dam()), []
    line = LineString([p[:2] for p in Reach.of(run).line])
    here = lambda i: [[(p := line.interpolate(i / 5, normalized=True)).x - 0.01, p.y - 0.001], [p.x + 0.01, p.y + 0.001]]  # noqa: E731
    section = lambda m, i, level, datum="NAVD88", name="A", unit="Feet": ({"DFIRM_ID": m, "XS_LN_ID": "7", "XS_LTR": name, "WSEL_REG": level, "WTR_NM": "Long Creek", "V_DATUM": datum, "LEN_UNIT": unit,
                                                                          "STRMBED_EL": level - 2}, here(i))  # noqa: E731
    row = lambda m, area: {"DFIRM_ID": m, "XS_LN_ID": "7", "AREA_UNIT": "Square Feet", "XS_AREA": area, "VELOCITY": 2.0, "WSEL": 90.0, "EVENT_TYP": "1 Percent Chance"}  # noqa: E731
    tables = {"S_XS": [section("1C", 1, 99.0), section("2C", 1, 99.1), section("2C", 3, 90.0, name="B"), section("2C", 4, 80.0, "NGVD29")], "L_XS_ELEV": [row("2C", 300.0), row("1C", 100.0)]}
    monkeypatch.setattr(S, "table", lambda county, name, shapes=False: tables.get(name, []))

    def fetch(county, to, say, name, fips):
        got.append((county, to.name, name, fips))
        if county == "3C":
            raise S.NoLevels("no database")
        to.mkdir(parents=True, exist_ok=True)
        (to / name).write_bytes(b"")

    monkeypatch.setattr(S, "fetch", fetch)
    along = [fema_check.County("1C", "00001", 0.0), fema_check.County("3C", "00003", 1.0), fema_check.County("2C", "00002", 2.0)]
    s = fema_check.levels(run, along)
    assert got == [("1C", "1C", "nfhl.zip", "00001"), ("3C", "1C", "nfhl_3C.zip", "00003"), ("2C", "1C", "nfhl_2C.zip", "00002")]
    # the river is the county line at the first section: both maps have it, and it counts once. Both counties number their sections anew. NGVD 29 lies feet beside the lidar
    assert [(x.xs, x.level, x.area) for x in s.sections] == [("A", 99.0, 100.0), ("B", 90.0, 300.0)] and s.source == "FEMA 1C, 2C" and s.datum == "NAVD88"
    # Ringgold County in Iowa has its levels in meters: FEMA's model of Walnut Creek, right within 0.1 ft, looked 747 ft too high. In 36 counties the unit is that of the stations, with levels in feet
    tables["S_XS"] = [section("1C", 1, 99.0), section("2C", 1, 30.18, unit="Meters"), section("2C", 3, 30.0, name="B", unit="METERS"), section("1C", 4, 80.0, name="C", unit="Miles")]
    tables["L_XS_ELEV"] = [{**row("2C", 300.0), "WSEL": 98.5}, {**row("2C", 700.0), "WSEL": 40.0, "LEN_UNIT": "Meters"}]
    assert [(x.xs, x.level, x.bed, x.area) for x in fema_check.levels(run, along).sections] == [("A", 99.0, 97.0, None), ("B", 98.43, 91.86, 300.0), ("C", 80.0, 78.0, None)]
    tables["S_XS"] = [section("1C", 1, 99.0, "NGVD29"), section("1C", 2, 99.0, "NGVD29")]
    with pytest.raises(S.NoLevels, match=r"another datum \(NGVD29\)"):
        fema_check.levels(run, along)
    tables["S_XS"] = []
    with pytest.raises(S.NoLevels, match="no cross sections with levels"):
        fema_check.levels(run, along)
    with pytest.raises(S.NoLevels, match="no database"):
        fema_check.levels(run, along[1:2])
    assert all(S.on_navd88(x) for x in (None, "", "NP", "NAVD88", "navd 88", "NGVD88")) and not any(S.on_navd88(x) for x in ("NGVD29", "MSL", "LOCAL TIDAL DATUM"))


def test_a_request_that_femas_map_service_breaks_off_is_sent_again(tmp_path, monkeypatch):
    """One of six broke off on a night in December 2026, and a dam failure in Lexington, Kentucky was computed without FEMA's model of the river."""
    from openeap.hec import fema_study as S

    asked, slept, bad = [], [], [requests.ConnectionError("reset"), "<html>busy</html>"]

    def post(url, data, timeout):
        asked.append(data["selcommunity"])
        if bad and isinstance(bad[0], Exception):
            raise bad.pop(0)
        r = requests.Response()
        r.status_code, r.raw = 200, io.BytesIO((bad.pop(0) if bad else json.dumps({"EFFECTIVE": {"NFHL_COUNTY_DATA": [{"product_FILE_PATH": "19173C_1.zip"}, {"product_FILE_PATH": "19159C_2.zip"}]}})).encode())
        return r

    monkeypatch.setattr(S, "session", lambda: SimpleNamespace(post=post))
    monkeypatch.setattr(S, "_download", lambda web, url, f, say: f.write_text(url))
    monkeypatch.setattr(S.time, "sleep", slept.append)
    assert S.fetch("19159C", tmp_path).read_text() == S.MAPS + "19159C_2.zip" and asked == ["19159C"] * 3 and slept == [2, 4]
    bad += [requests.ConnectionError("reset")] * 4
    with pytest.raises(HecError, match=r"did not give the database of the flood map 21047C \(ConnectionError\)"):
        S.fetch("21047C", tmp_path / "b")
    assert len(asked) == 7


def test_the_first_run_looks_for_femas_model_and_takes_it(searched, monkeypatch):
    """Nobody has to know that FEMA has a model of the river. The list says beforehand what will happen, and there the user can say no."""
    from openeap.hec import level, timing
    from openeap.hec.ras_settings import ras

    run, checked, said = searched.run, [], []
    run.project.models.ras["method"] = "1d"
    step = lambda: [x.key for x in timing.ras_steps(run, ras(run))][0]  # noqa: E731
    longer = lambda **more: "runs that flood again" in timing.ahead(run, "ras", more)["note"]  # noqa: E731 (in Michigan the six floods had to run again 21 times in all, for the tables of its bridges)
    monkeypatch.setattr(fema_check, "check", lambda run, prog, say, http, study: checked.append((their_model.mark(run), len(study.sections))))
    run.offline = True
    assert not fema_model.due(run) and step() == "ground" and "without the internet" in ras(run).var("river_model").why and "ran without the internet" in fema_model.noted(run)[0]
    run.offline = False
    assert not longer() and fema_model.due(run) and step() == "fema" and "looks for FEMA's in FEMA's Engineering Library first" in ras(run).var("river_model").why and fema_model.noted(run) == []
    f = beside(geometry(searched.line, [0.1, 0.5, 0.9], "Right", searched.epsg), flows("Right"), "Right")
    searched.ready({"Right": [0.1, 0.0, -0.4, 0.2, 0.9]}, ("12-2S", "New study", {f"B/Middle River/{n}": b for n, b in f.items()}))
    fema_model.first(run, PROG, said.append)
    assert checked == [(their_model.mark(run), len(fema_model.kept_study(run).sections))] and their_model.mark(run) and level.whose(run) == level.FEMAS and fema_model.source(run)["case"] == "12-2S" and not fema_model.due(run) and step() == "ground"
    assert longer() and not longer(method="2d") and not longer(river_model="leave") and any("runs that flood again" in x for x in said)
    assert any("become part of this model" in x for x in said) and "This project has FEMA's HEC-RAS model of Middle River (study 12-2S" in ras(run).var("river_model").why
    monkeypatch.setattr(fema_model, "find", lambda *a: pytest.fail("it looks only once"))
    fema_model.first(run, PROG, said.append)
    assert len(checked) == 1 and fema_model.noted(run) == []
    was = their_model.mark(run)
    run.project.models.ras["river_model"] = "leave"
    fema_model.first(run, PROG, said.append)
    assert not their_model.mark(run) and their_model.load(run, searched.epsg) is None and level.whose(run) == "" and their_model.kept(run) == was and len(checked) == 1 and not fema_model.due(run)
    assert "leaves out the HEC-RAS model of the river that the project has" in fema_model.noted(run)[0] and "This project has FEMA's" in ras(run).var("river_model").why
    del run.project.models.ras["river_model"]
    assert their_model.mark(run) == was


def test_in_2d_the_first_run_says_what_it_takes(searched, monkeypatch):
    """412: in 2D only the channel and the bridges are FEMA's, and OpenEAP said that FEMA's cross sections become part of the model."""
    from openeap.hec.ras_settings import ras

    run, said, whole = searched.run, [], "1D takes its cross sections whole, and that is the way to a model that FEMA's levels confirm. 2D takes only its channel and its bridges."
    why = lambda: ras(run).var("method").why  # noqa: E731
    run.project.models.ras["method"], run.offline = "2d", True
    assert whole not in why()
    run.offline = False
    assert why().endswith("and the next run looks for one here. " + whole) and "channel" in ras(run).var("river_model").choices["take"]
    monkeypatch.setattr(fema_check, "check", lambda *a, **k: pytest.fail("in 2D it takes up to two hours and stays with the user"))
    f = beside(geometry(searched.line, [0.1, 0.5, 0.9], "Right", searched.epsg), flows("Right"), "Right")
    searched.ready({"Right": [0.1, 0.0, -0.4, 0.2, 0.9]}, ("12-2S", "New study", {f"B/Middle River/{n}": b for n, b in f.items()}))
    fema_model.first(run, PROG, said.append)
    (told,) = [x for x in said if "become part of" in x]
    assert "Its channel with the roughness there, and its bridges, become part of this 2D model. A 1D model takes its cross sections whole" in told and their_model.mark(run)
    assert why().endswith("This project has a HEC-RAS model of the river. " + whole)
    run.project.models.ras["river_model"] = "leave"
    assert whole not in why()


def test_whether_a_model_is_fitted_to_a_dam_failure_is_a_choice_on_the_list(searched):
    """348: FEMA's models are made for steady floods. Somebody's own one can have been calibrated in unsteady flow, and then its lengths and roughness are right for a dam failure already."""
    from openeap.hec import level
    from openeap.hec.ras_settings import ras

    run = searched.run
    run.project.models.ras["method"] = "1d"
    v = ras(run).var("river_fit")
    assert v.value == "fit" and v.advanced and their_model.fits(run) and "without a steady flow file" not in v.why
    (folder(run) / their_model.FOLDER).mkdir(parents=True, exist_ok=True)
    marks = [fema_check.river_mark(run)]
    for whose, steady, usual in ((level.FEMAS, True, "fit"), (level.YOURS, True, "fit"), (level.YOURS, False, "as_is")):
        level.keep_whose(run, whose, steady)
        v = ras(run).var("river_fit")
        assert v.value == usual and their_model.fits(run) == (usual == "fit") and ("Your model came without a steady flow file" in v.why) == (usual == "as_is")
    marks.append(fema_check.river_mark(run))
    run.project.models.ras["river_fit"] = "fit"
    assert their_model.fits(run)
    marks.append(fema_check.river_mark(run))
    assert marks[0] == marks[2] != marks[1]  # a comparison with FEMA's levels holds for one of the two only
    del run.project.models.ras["river_fit"]
    run.project.models.ras["method"] = "2d"
    assert all(x.key != "river_fit" for x in ras(run).vars)


def test_two_files_that_are_not_of_the_same_model_are_not_taken(searched, tmp_path):
    """The flows of another river's file were left aside without a word, and FEMA's published ones went through the model."""
    run, study, g, f = searched.run, fema_check.Study("Middle River", "FEMA", []), tmp_path / "a.g01", tmp_path / "a.f01"
    g.write_text("\n".join(["River Reach=Creek           ,Main            ", *xs("300", 900.0), *xs("200", 800.0), *xs("100", 700.0, "0,0,0"), ""]))
    f.write_text("\n".join(["Number of Profiles= 1 ", "Profile Names=100YR", "River Rch & RM=Brook           ,Main            ,300     ", "    1000", ""]))
    with pytest.raises(HecError, match="the two are not of the same model"):
        fema_check.check(run, PROG, http=object(), study=study, model=(g, f))
    assert not (folder(run) / their_model.FOLDER).exists()


def test_the_reason_why_a_level_does_not_count_or_is_farther_off_is_told(searched, monkeypatch):
    """The Harpeth River in Tennessee is so flat that the level at the model's lower end moves all of FEMA's 48 sections in the first five miles. All of them are within 0.2 ft, and none of them counts: a model twice as long is needed.
    And where HEC-RAS's level goes up and down for ever the kept comparison left out by how much, so that nobody was told (find 373)."""
    run, limits, moves, roads = searched.run, searched.limits, [0.02, 0.05, 0.3, 0.4, 0.5, 0.6], []
    run.project.models.ras["method"] = "1d"
    searched.ready({"Right": [0.1, 0.0, -0.4, 0.2, 0.1, 0.1]}, ("12-2S", "New study", {"B/Middle River/Right.g01": b""}))
    study = fema_check.Study("Middle River", "FEMA", [])
    folder(run).mkdir(parents=True, exist_ok=True)

    def run_1d(run, study, prog, say, http, farthest_mi, used=False, **k):
        return {"solver": "unsteady", "above_the_roads": roads, "table": [{"xs": f"{i}", "river_mile": 1.0 + i, "fema_ft": 100.0, "model_ft": 100.2, "diff_ft": 0.2, "moves_with_the_end_ft": m, "counts": m < 0.1, **({"swings_ft": 0.8} if i == 1 else {})}
                                                for i, m in enumerate(moves)]}

    monkeypatch.setattr(fema_check, "run_1d", run_1d)
    said = fema_check.in_words(d := fema_check.check(run, PROG, http=object(), study=study), limits)
    assert d["sections"] == 2 and d["at_the_end"] == 4 and "It went up and down by up to 0.8 ft (mile 2.0, section 1)" in said
    assert said.endswith('At 4 more sections the level comes from the model\'s lower end, so they say nothing. Where FEMA\'s study goes on farther down the river, a longer model can tell: "Length of river modeled" on the HEC-RAS list.')
    moves[:] = [0.0] * 5 + [0.3]
    assert fema_check.check(run, PROG, http=object(), study=study)["at_the_end"] == 1 and "lower end" not in fema_check.in_words(fema_check.done(run), limits)  # the last ones never count, and here enough do
    moves[:] = [0.3] * 6
    assert "at all of them the level comes from the model's lower end. Where FEMA's study goes on" in fema_check.in_words(fema_check.check(run, PROG, http=object(), study=study), limits)
    # above a highway's culvert in South Carolina the solver holds FEMA's flood 1.9 ft higher than FEMA's own model, whatever the roughness (380)
    moves[:], roads[:] = [0.0] * 6, [["1000", 4.0 * FT_PER_MI, 1.89]]
    says = lambda: fema_check.in_words(fema_check.check(run, PROG, http=object(), study=study), limits)  # noqa: E731
    assert "Above one of FEMA's bridges and culverts the solver of the dam failure has this flood at another level than FEMA's own model, at mile 4.0 (section 1000), by +1.9 ft." in says()
    roads.insert(0, ["2000", 2.0 * FT_PER_MI, -0.4])
    assert "Above 2 of FEMA's bridges and culverts" in (said := says()) and "most of all at mile 4.0 (section 1000), by +1.9 ft." in said


def test_a_level_that_the_fitted_lengths_move_is_told(searched, monkeypatch):
    """344: in the search FEMA's sections keep FEMA's lengths beside the channel, in the project they have those that a dam failure needs. Above a railroad in Colorado that lowers FEMA's flood by 4 ft."""
    run, asked, known, steady = searched.run, [], [], [["1000", 528.0, 99.5, 900.0], ["999", 2640.0, 97.5, 900.0]]
    run.project.models.ras["method"] = "1d"
    run.offline = False
    f = beside(geometry(searched.line, [0.1, 0.5, 0.9], "Right", searched.epsg), flows("Right"), "Right")
    f = {n: b.replace(b"500,500,500", b"2500,500,500", 1) for n, b in f.items()}  # the length left of the channel at the first section
    searched.ready({"Right": [0.1, 0.0, -0.4, 0.2, 0.1, 0.1]}, ("12-2S", "New study", {f"B/Middle River/{n}": b for n, b in f.items()}))
    search = fema_check.run_1d

    def run_1d(run, study, prog, say, http, farthest_mi, name="", used=False, theirs=None, stood=()):
        if not used:
            return search(run, study, prog, say, http, farthest_mi, name, theirs)
        asked.append(used)
        known.append(stood)
        return {"solver": "unsteady", "stood": steady, "above_the_roads": [], "table": [{"xs": f"{mi:g}", "river_mile": mi, "fema_ft": 100.0, "model_ft": 100.0 + d, "diff_ft": d, "counts": True} for mi, d in zip((0.5, 1.5, 2.5, 3.5, 4.5, 5.5), (0.1, -0.3, -2.0, -0.5, 0.0, 0.1))]}

    monkeypatch.setattr(fema_check, "run_1d", run_1d)
    fema_model.first(run, PROG, lambda s: None)
    d = fema_check.done(run)
    assert asked == [True] and [x.get("own_lengths_ft") for x in d["table"]] == [None, None, 99.6, 100.2, None, None]
    # what the flood does in FEMA's own model stays with it: the model of the dam failure is made after it, and so is the next comparison
    fema_check.check(run, PROG, http=object(), study=fema_model.kept_study(run))
    assert known == [[], steady] and their_model.stood(run) == steady
    # a bridge whose table came out right only in another way: the floods of the project begin with that way, and the comparison is one of the river that has it
    keeps = lambda run, sc: (folder(run) / their_model.FOLDER / their_model.ALONE).write_text(json.dumps([sc]))  # noqa: E731
    monkeypatch.setattr(their_model, "keep_alone", keeps)
    plain = fema_check.run_1d
    monkeypatch.setattr(fema_check, "run_1d", lambda run, *a, **k: run.cache.update({fema_check.HELD: "1000"}) or plain(run, *a, **k))
    fema_check.check(run, PROG, http=object(), study=fema_model.kept_study(run))
    assert their_model.alone(run) == ["1000"] and not fema_check.done(run)["old"]
    said = fema_check.in_words(d, searched.limits)
    assert "by more than half a foot at 2 of these sections, most of all at mile 2.5 (section 2.5), by -1.6 ft." in said and fema_check.Agreement(d["table"], searched.limits).validated
    assert "lengths" not in fema_check.in_words({**d, "table": d["table"][:2]}, searched.limits)
    assert [(x["xs"], x["beside_ft"], x["channel_ft"]) for x in d["odd_lengths"]] == [("1000", 2500.0, 500.0)] and "slip" not in said
    # in Colorado the reason is one length in FEMA's file. One that lies elsewhere, or a level that went up, has nothing to do with it
    odd = {"river_mile": 2.4, "xs": "15166", "beside_ft": 4298.58, "channel_ft": 322.55}
    assert "FEMA's file has 4,299 ft beside the channel at its section 15166 there, where the channel runs 323 ft." in fema_check.in_words({**d, "odd_lengths": [{**odd, "river_mile": 0.5}, odd]}, searched.limits)
    assert "slip" not in fema_check.in_words({**d, "odd_lengths": [{**odd, "river_mile": 0.5}]}, searched.limits)
    up = [{**x, "own_lengths_ft": 90.0} if x["xs"] == "2.5" else x for x in d["table"]]
    assert "by +8.0 ft." in fema_check.in_words({**d, "table": up, "odd_lengths": [odd]}, searched.limits) and "slip" not in fema_check.in_words({**d, "table": up, "odd_lengths": [odd]}, searched.limits)



def test_the_input_tests_run_on_femas_model_and_move_its_roughness(searched, tmp_path):
    """385: the copy of the project that they run in had no FEMA model. HEC-RAS computed a river out of the lidar there, under the words "the values of your project", and the ranking was that river's. And the roughness of FEMA's sections stands in
    FEMA's file: 20% more on the list of variables would have moved only our own sections right below the dam."""
    from openeap.hec import input_tests, ras_model

    run = searched.run
    run.project.models.ras["method"] = "1d"
    before = input_tests.mark(run)
    f = beside(geometry(searched.line, [0.1, 0.3, 0.5, 0.7, 0.9], "Right", searched.epsg), flows("Right"), "Right")
    searched({"Right": [0.1, 0.0, -0.4, 0.2, 0.9]}, ("12-2S", "New study", {f"B/Middle River/{n}": b for n, b in f.items()}))
    fema_model.take(run)
    assert input_tests.mark(run) != before  # the tests of the lidar's river are old now
    rough = next(t for t in input_tests.tests(run) if t.key == "roughness")
    n = {}
    for by in (1.0, *rough.theirs):
        r = input_tests._copy(run, tmp_path / "try", {}, 1.0, theirs=by)
        assert their_model.mark(r) == their_model.mark(run)
        n[by] = [(x.n, x.theirs.n) for x in ras_model.write_model(r, http=object())[0].scene.valley if x.theirs is not None]
    assert len(n[1.0]) >= 3
    for by in rough.theirs:
        for was, now in zip(n[1.0], n[by]):
            assert [[(a, pytest.approx(by * v, abs=3e-4)) for a, v in k] for k in was] == [list(k) for k in now]
    kept = tmp_path / "try" / "hec" / "ras" / their_model.FOLDER / their_model.ALONE  # what a flood of the first run finds out about a bridge holds for the others
    kept.write_text('["1000"]')
    assert their_model.alone(input_tests._copy(run, tmp_path / "try", {}, 1.0)) == ["1000"] and not their_model.alone(run)


def test_right_below_the_dam_femas_sections_get_the_roughness_that_hec_advises(searched):
    """388: OpenEAP doubles Manning's n right below the dam, as HEC's dam break guidance advises, and goes back to the normal one over half a mile. FEMA's sections had the study's n from the first one on, so the water came out too low
    there, and the list of variables said something else."""
    from openeap.hec import ras_model, ras_settings

    run = searched.run
    run.project.models.ras["method"] = "1d"
    f = beside(geometry(searched.line, [0.1, 0.3, 0.5, 0.7, 0.9], "Right", searched.epsg), flows("Right"), "Right")
    searched({"Right": [0.1, 0.0, -0.4, 0.2, 0.9]}, ("12-2S", "New study", {f"B/Middle River/{n}": b for n, b in f.items()}))
    fema_model.take(run)
    n = {}
    for how in ({}, {"near_dam_n": 1.0}, {"river_fit": "as_is"}):
        run.project.models.ras.update(how)
        b, _, prj, _ = ras_model.write_model(run, http=object())
        v, file = b.scene.valley, prj.with_suffix(".g01").read_text()
        n[tuple(how)] = [(x.s - v[0].s, x.theirs.n) for x in v if x.theirs is not None]
        assert any("stand within 2,640 ft of the dam" in q for q in b.notes) == ("times its normal value here, so close to the dam" in file) == (not how)
        said = ras_settings.ras(run).var("near_dam_n").why
        assert ("stays as it is" if "river_fit" in how else "It counts for the roughness of FEMA's or your own HEC-RAS model as well") in said
        for k in how:
            del run.project.models.ras[k]
    double, plain, theirs = n.values()
    assert len(double) >= 3 and double[0][0] < 1500 and double[-1][0] > 2640
    for (s, a), (_, b) in zip(double, plain):
        assert [q for _, q in a] == pytest.approx([(1 + max(1 - s / 2640, 0)) * q for _, q in b], abs=1e-3)
    assert {q for _, k in theirs for _, q in k} == {0.08, 0.04}


def test_a_river_that_the_floods_have_changed_is_held_against_femas_levels_once_more(searched, monkeypatch):
    """345: in Kentucky HEC-RAS got through only with other ground without flow on FEMA's sections. The model was a validated one when the run began, and at its end the comparison was that of another model."""
    from openeap.hec import ras_model

    run, said, checked = searched.run, [], []
    run.project.models.ras["method"], run.offline = "1d", False

    def check(run, prog, say, http, study):
        checked.append(len(study.sections))
        (folder(run) / fema_check.CHECKED).write_text(json.dumps({"mark": fema_check.river_mark(run), "table": []}))

    monkeypatch.setattr(fema_check, "check", check)
    assert not fema_model.held(run)
    f = beside(geometry(searched.line, [0.1, 0.5, 0.9], "Right", searched.epsg), flows("Right"), "Right")
    searched.ready({"Right": [0.1, 0.0, -0.4, 0.2, 0.9]}, ("12-2S", "New study", {f"B/Middle River/{n}": b for n, b in f.items()}))
    fema_model.first(run, PROG, said.append)
    assert fema_model.held(run) and len(checked) == 1
    fema_model.again(run, PROG, said.append)
    assert len(checked) == 1 and not fema_check.by_an_older_one(run)  # the floods have changed nothing
    monkeypatch.setattr(ras_model, "BUILT", ras_model.BUILT + 1)  # 450: an update builds the model in another way, and the user has changed nothing
    assert not fema_model.held(run) and fema_check.by_an_older_one(run)
    fema_model.again(run, PROG, said.append)
    assert len(checked) == 2 and fema_model.held(run) and not fema_check.by_an_older_one(run) and said[-1].startswith("An older OpenEAP had compared this river with FEMA's published levels")
    kept = folder(run) / their_model.FOLDER / their_model.CALM_THERE
    kept.write_text('["1000"]')
    assert not fema_model.held(run) and not fema_check.by_an_older_one(run)
    fema_model.again(run, PROG, said.append)
    assert checked == [checked[0]] * 3 and fema_model.held(run) and said[-1].startswith("OpenEAP had to change how") and "once more, as they are in the model now" in said[-1]
    kept.write_text('["1000", "999"]')
    monkeypatch.setattr(fema_check, "check", lambda *a, **k: (_ for _ in ()).throw(HecError("HEC-RAS is not there.")))
    fema_model.again(run, PROG, said.append)  # the floods stay
    assert "HEC-RAS is not there. The results say that the comparison with FEMA's levels is from before that change" in said[-1] and fema_check.done(run)["old"]
    run.project.models.ras["method"], many = "2d", len(said)
    fema_model.again(run, PROG, said.append)
    assert len(said) == many  # half an hour to two hours: that stays with the user


def test_the_comparison_names_ground_that_a_flood_needed_in_another_way(searched):
    row = lambda mi, d, own=None: {"way": "1d", "xs": f"{mi:g}", "river_mile": mi, "fema_ft": 100.0, "model_ft": 100.0 + d, "diff_ft": d, **({"own_lengths_ft": own} if own else {})}  # noqa: E731
    d = {"their_model": True, "table": [row(k / 2, 0.1) for k in range(1, 7)]}
    says = lambda **k: fema_check.in_words({**d, **k}, searched.limits)  # noqa: E731
    assert "above its rim" not in says() and says(calm=3).endswith("At 3 of FEMA's sections ground beside the stream carries only the water above its rim, because HEC-RAS did not get through the dam failure with FEMA's own setting there.")
    both = says(calm=3, table=[*d["table"], row(4.0, 0.9, 100.2)])
    assert "for a dam failure. At 3 of FEMA's sections ground" in both and "setting there. With these changes the level of FEMA's flood differs from the one in FEMA's own model by more than half a foot at 1 of these sections, most of all at mile 4.0 (section 4), by +0.7 ft." in both
    assert "for a dam failure. With these changes the level of FEMA's flood differs" in says(table=[*d["table"], row(4.0, 0.9, 100.2)])


def test_a_search_without_a_result_is_noted_and_never_stops_the_flood(searched, monkeypatch):
    from openeap.hec.ras_settings import ras

    run, said = searched.run, []
    run.offline, find = False, fema_model.find
    for error, words in ((HecError("FEMA's site does not answer."), "FEMA's site does not answer. It tries again"), (KeyError("x"), "KeyError")):
        monkeypatch.setattr(fema_model, "find", lambda *a, error=error: (_ for _ in ()).throw(error))
        fema_model.first(run, PROG, said.append)
        assert words in said[-1] and fema_model.noted(run) == [said[-1]] and fema_model.due(run)
    run.cache.clear()
    monkeypatch.setattr(fema_model, "find", find)
    f = beside(geometry(searched.line, [0.1, 0.5, 0.9], "Old", searched.epsg), flows("Old"), "Old")
    searched.ready({"Old": [2.0, 2.1, 1.9, 2.0, 2.2]}, ("11-1S", "First study", {f"A/Middle River/{n}": b for n, b in f.items()}))
    fema_model.first(run, PROG, said.append)
    assert not their_model.kept(run) and not fema_model.due(run) and "does not recommend it" in fema_model.noted(run)[0] and "does not recommend it" in ras(run).var("river_model").why
    run.project.models.ras["river_model"] = "leave"
    assert fema_model.noted(run) == []  # there is nothing to leave out


def test_a_river_without_femas_levels_is_not_searched_again(searched, monkeypatch):
    """The usual case at a small dam in the country. It is no failure, and it must not be tried at every run."""
    from openeap.hec import fema_study

    run = searched.run
    run.offline = False
    monkeypatch.setattr(fema_model, "study_below", lambda *a: (_ for _ in ()).throw(fema_study.NoLevels("FEMA has no digital flood map at this dam, so there is nothing to compare the model with.")))
    fema_model.first(run, PROG, lambda s: None)
    assert not fema_model.due(run) and fema_model.best(fema_model.last(run)) is None and not their_model.kept(run)
    assert fema_model.noted(run) == [fema_model.in_words(fema_model.last(run), searched.limits)] and "so it has not looked for one here" in fema_model.noted(run)[0]


def test_a_survey_of_the_river_goes_before_femas_model(searched, monkeypatch):
    """Nobody looks for FEMA's sections then, which would take the survey's place. Where a model is in the project already, OpenEAP asks which one of the two makes the river (387: it took FEMA's, and its notes said that the riverbed comes from the survey)."""
    from openeap.hec.ras_settings import ras

    run = searched.run
    run.offline = False
    f = run.project.path("survey.csv")
    f.write_text("section,x,y,elevation\n" + "".join(f"{k},{p[0] + d},{p[1]},{100 - 3 * (d == 0)}\n" for k, p in enumerate(searched.line[:2]) for d in (-0.0002, 0, 0.0002)))
    run.project.models.ras["survey_file"] = "survey.csv"
    v = ras(run).var("river_model")
    assert v.value == "leave" and "FEMA's would take their place" in v.why and not fema_model.due(run)
    run.project.models.ras["river_model"] = "take"
    assert fema_model.due(run)
    del run.project.models.ras["river_model"]
    monkeypatch.setattr(their_model, "kept", lambda run: "mark")
    s = ras(run)
    assert s.get("river_model") == "take" and their_model.mark(run) == "mark" and [x.key for x in s.open] == ["river_model"] and "your survey counts only where the model has no cross sections" in s.unanswered()
    assert survey.beside(run, {"method": "1d"}).endswith("they count and not the survey.") and survey.beside(run, {"method": "2d"}).endswith("the deeper one of the two channels counts.")
    run.project.models.ras["river_model"] = "leave"
    assert not ras(run).open and not survey.beside(run, {"method": "1d"})


def test_in_2d_the_comparison_stays_with_the_user(searched, monkeypatch):
    """It takes half an hour to two hours there."""
    run = searched.run
    run.offline = False
    run.project.models.ras["method"] = "2d"
    monkeypatch.setattr(fema_check, "check", lambda *a, **k: pytest.fail("not in 2D"))
    f = beside(geometry(searched.line, [0.1, 0.5, 0.9], "Right", searched.epsg), flows("Right"), "Right")
    searched.ready({"Right": [0.1, 0.0, -0.4, 0.2, 0.3]}, ("12-2S", "New study", {f"B/Middle River/{n}": b for n, b in f.items()}))
    fema_model.first(run, PROG, lambda s: None)
    assert their_model.mark(run) and fema_model.noted(run) == []


def test_a_run_of_hec_ras_begins_with_the_search(dam, fake, monkeypatch):  # noqa: F811
    from openeap.hec import brought_in, roads

    did = []
    dam.hms_run(dam())
    monkeypatch.setattr(roads, "waiting", lambda s: False)
    monkeypatch.setattr(session, "_need", lambda what: [("ras", PROG)])
    monkeypatch.setattr(session, "_storm_wrong", lambda r: "")
    monkeypatch.setattr(session, "_look_over", lambda *a: None)
    monkeypatch.setattr(brought_in, "beside", lambda r: None)
    monkeypatch.setattr(session, "_run_one", lambda project, r, program, *a: did.append(program) or r)
    monkeypatch.setattr(fema_model, "first", lambda r, prog, say: did.append((r.offline, prog)))
    monkeypatch.setattr(fema_model, "again", lambda r, prog, say: did.append("again"))
    session.run_programs(dam.path, "ras", lambda s: None, offline=True)
    assert did == [(True, PROG), "ras"]
    monkeypatch.setattr(fema_model, "held", lambda r: True)  # FEMA's levels have confirmed the river: they have to confirm the one that the floods ran through
    session.run_programs(dam.path, "ras", lambda s: None, offline=True)
    assert did[2:] == [(True, PROG), "ras", "again"]
    monkeypatch.setattr(fema_model, "held", lambda r: False)
    monkeypatch.setattr(fema_check, "by_an_older_one", lambda r: True)  # they had, before an update
    session.run_programs(dam.path, "ras", lambda s: None, offline=True)
    assert did[5:] == [(True, PROG), "ras", "again"]


def test_whoever_takes_a_model_lets_it_in(dam, fake, monkeypatch):  # noqa: F811
    """After a no on the list, the button "Use FEMA's model in mine" is a yes, and so is a model that the user gives."""
    from openeap.guide import Draft

    monkeypatch.setattr(session, "_need", lambda what: [("ras", PROG)])
    monkeypatch.setattr(time, "sleep", lambda s: None)  # the public services are tried over and over, and there is no network here
    monkeypatch.setattr(fema_model, "take", lambda r: None)
    seen = []
    monkeypatch.setattr("openeap.hec.level.keep_whose", lambda r, who: None)
    monkeypatch.setattr(fema_model, "kept_study", lambda r: None)
    monkeypatch.setattr(fema_check, "check", lambda r, prog, say, *a, **k: seen.append(their_model.let_in(r)) or {})
    no = lambda: session.edit(dam.path, session.open_run(dam.path, offline=True), "ras", {"river_model": "leave"})  # noqa: E731
    session.prepare(r := session.open_run(dam.path, offline=True))
    session.edit(dam.path, r, "ras", {"river_model": "leave"})
    assert Draft.load(dam.path).data["models"]["ras"]["river_model"] == "leave"
    session.check_fema(dam.path)
    assert seen == [False]  # the river from the terrain, as the user wants it
    session.check_fema(dam.path, model=(dam.path, None))
    assert seen == [False, True] and "river_model" not in Draft.load(dam.path).data["models"]["ras"]
    no()
    session.take_fema(dam.path)
    assert seen == [False, True, True]


def test_the_comparison_needs_no_answer_about_the_roads(dam, monkeypatch):  # noqa: F811
    """331: who looked for FEMA's model first was asked whether the bridges are blocked, although they stand open in the comparison whatever the answer is. 1D or 2D makes a difference there."""
    import yaml

    monkeypatch.setattr(session, "_need", lambda what: [("ras", PROG)])
    y = yaml.safe_load(dam.path.read_text())
    del y["models"]["ras"]["roads"]
    dam.path.write_text(yaml.safe_dump(y))
    r, _ = session._river_ready(dam.path, None, True)
    assert [v.key for v in session.sheet(r, "ras").open] == ["roads"] and "roads" not in r.project.models.ras  # it is still a question for the dam failures
    del y["models"]["ras"]["method"]
    dam.path.write_text(yaml.safe_dump(y))
    with pytest.raises(HecError, match="1D or a 2D"):
        session._river_ready(dam.path, None, True)


def test_the_command_asks_before_it_takes_the_model(dam, monkeypatch):  # noqa: F811
    from openeap.gates import load_limits

    rows = [{"way": "1d", "xs": str(i), "river_mile": 1.0 + i, "fema_ft": 100.0, "model_ft": 100.0, "diff_ft": 0.0} for i in range(5)]
    t = {"models": [1], "validated": True, "compared": 5, "within": 5, "from_mi": 1.0, "to_mi": 5.0, "worst": rows[0], "error": "", "table": rows}
    found = {"stream": "Middle River", "studies": [], "files": 1, "left": 0, "models": [{"n": 1, "case": "11-1S", "study": "x", "date": "", "file": "a.g01", "sections": 9, "why_not": ""}], "tried": [t]}
    taken = []
    monkeypatch.setattr(session, "find_fema", lambda *a: found)
    monkeypatch.setattr(session, "take_fema", lambda *a: taken.append(1) or {"table": rows, "their_model": True})
    go = lambda *words, say="": CliRunner().invoke(main, ["fema-check", str(dam.path), *words], input=say)  # noqa: E731
    out = go("--find", say="n\n")
    assert out.exit_code == 0 and "5 of 5 sections (100%) within 0.5 ft" in out.output and "into your model?" in out.output and not taken
    out = go("--find", say="y\n")
    assert out.exit_code == 0 and taken == [1] and "come from FEMA's own model" in out.output
    out = go("--find", "--done-file", str(dam.path.parent / "done.json"))
    assert out.exit_code == 0 and taken == [1] and "into your model?" not in out.output  # the page asks for itself
    assert go("--take").exit_code == 0 and taken == [1, 1]
    found["tried"][0] = {**t, "validated": False, "within": 1, "table": [{**x, "diff_ft": 3.0} for x in rows]}
    assert "into your model?" not in go("--find").output
    assert "share_within" in load_limits()["fema_validation"]
    out = CliRunner().invoke(main, ["fema-check", str(dam.path), "--find", "--offline"])
    assert out.exit_code == 0 or "internet" in out.output
