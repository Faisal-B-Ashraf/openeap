"""Steep falls of the ground in a 1D model: the water that HEC-RAS holds up above them is found in a finished run, and a low weir there brings it down."""

import re
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from openeap.expert import checks, signs
from openeap.expert.case import Case
from openeap.hec import falls, ras1d_run, ras_model, ras_read, ras_run
from openeap.hec.falls import Fall, Weir
from openeap.hec.hms_model import HecError
from test_hec_models import PROG, dam, fake  # noqa: F401 - the fixtures
from test_ras1d import one  # noqa: F401 - the fixture
from test_research import researched  # noqa: F401 - the fixture


def river(beds, long=100.0, roads=(), joins=(), fema=()):
    """A made-up model with these beds at its cross sections, from the dam down. roads, joins, fema: the numbers of the sections above a road, of those where a side stream comes in, and of those above a bridge or weir of FEMA's
    own model."""
    v = [SimpleNamespace(rs=str(100 * (len(beds) - i)), s=i * long, bed=float(b), lengths=(long,) * 3, theirs=SimpleNamespace(after=[["Type RM Length L Ch R = 5 ,1,,,"]] if i in fema else []) if fema else None)
         for i, b in enumerate(beds)]
    return SimpleNamespace(valley=v, nodes=[SimpleNamespace(up=v[i]) for i in roads], inflows=[SimpleNamespace(name=v[i].rs) for i in joins], falls={})


BEDS = [109, 101, 100, 92, 91, 83, 82, 74, 73, 65]  # falls of 8 ft below the sections 0, 2, 3 to 4 not, 4, 6 and 8


def test_a_steep_fall_is_one_between_two_sections_without_a_structure_beside_it():
    assert falls.steep(river(BEDS)) == [2, 4, 6]  # not right below the dam, and HEC-RAS wants two sections below a structure
    assert falls.steep(river(BEDS, roads=[5])) == [2] and falls.steep(river(BEDS, roads=[7])) == [2, 4]
    assert falls.steep(river(BEDS, fema=[2])) == [4, 6] and falls.steep(river(BEDS, fema=[5])) == [2]  # an old mill dam in FEMA's model: two structures between the same two sections, and HEC-RAS waits with a window
    assert falls.steep(river(BEDS, long=1000.0)) == []  # 8 ft in 1,000 ft are no fall


def fall(sc, i, high=2.0, covered=-1.0):
    return Fall(sc.valley[i].rs, sc.valley[i].s, 8.0, high, covered)


def test_only_a_fall_that_the_flood_runs_over_freely_gets_a_weir():
    sc, never = river(BEDS), set()
    got = falls.wanted(sc, [fall(sc, 2, 2.0), fall(sc, 4, 0.9), fall(sc, 6, 3.0, 0.6)], {}, never)
    assert got == {sc.valley[2].rs: Weir(2.0, falls.OVER_FT)} and not never  # one stands a little too high only, and the flood covers half of the other
    assert falls.wanted(sc, [fall(sc, 4, 0.9)], {}, never) is None  # nothing to change
    assert falls.wanted(river(BEDS, joins=[5]), [fall(sc, 4, 3.0)], {}, never) is None  # HEC-RAS takes no inflow beside a structure
    beside = falls.wanted(river([109, 101, 100, 92, 84, 83, 82, 81]), [fall(sc, 2, 2.0), fall(sc, 3, 3.0)], {}, never)
    assert list(beside) == [sc.valley[3].rs]  # two cross sections between two structures: the worse of two neighbors
    # the flood is higher now and covers a fall with a weir
    have = {sc.valley[2].rs: Weir(2.0, 0.4, True), sc.valley[4].rs: Weir(3.0, 0.8, True)}
    assert falls.wanted(sc, [fall(sc, 2, 0.4), fall(sc, 4, 0.7, 0.9)], have, never) == {sc.valley[2].rs: have[sc.valley[2].rs]} and never == {sc.valley[4].rs}
    assert falls.wanted(sc, [fall(sc, 4, 5.0)], {}, never) is None  # and it does not come back


def test_the_crest_starts_higher_where_the_bed_falls_above_it_and_has_to_bring_the_water_down():
    sc = river([112, 106, 100, 92, 91, 90, 89])
    assert falls.wanted(sc, [fall(sc, 2, 2.5)], {}, set()) == {sc.valley[2].rs: Weir(2.5, 1.5)}  # a quarter of 6 ft
    assert falls.wanted(sc, [fall(sc, 2, 1.8)], {}, set()) is None  # it would stand 1.5 ft over the ground, to win 0.3 ft


def test_a_run_that_broke_off_gets_higher_weirs_where_none_has_stood_yet():
    never = set()
    have = {"900": Weir(3.0, 0.4, True), "700": Weir(3.0, 0.4), "500": Weir(1.2, 0.4)}
    up = falls.higher(have, never)
    assert up == {"900": Weir(3.0, 0.4, True), "700": Weir(3.0, 0.8)} and never == {"500"}  # the last one could win no more than 0.4 ft
    assert falls.higher(falls.higher(up, never), never) == {"900": Weir(3.0, 0.4, True)} and never == {"500", "700"}


def test_a_flood_begins_with_the_weir_that_another_one_got_through_with():
    """At a dam in Connecticut HEC-RAS broke off at a second fall, and the weir at the first one was raised with the one there, from 0.9 ft, which had held in the flood before, to 3.7."""
    sc = river([112, 106, 100, 92, 91, 90, 89, 80, 79, 78])
    first, second = sc.valley[2].rs, sc.valley[6].rs
    sc.falls = {"sunny_day": {first: Weir(4.0, 0.9, True)}, "sdf": {first: Weir(4.0, 0.7, True)}}
    have = falls.wanted(sc, [fall(sc, 2, 4.0), fall(sc, 6, 3.0)], {}, set())
    assert have == {first: Weir(4.0, 0.9, held=True), second: Weir(3.0, 0.4)}  # not from 1.5 ft, a quarter of what the bed falls there
    never = set()
    up = falls.higher(have, never)
    assert up == {first: Weir(4.0, 0.9, held=True), second: Weir(3.0, 0.8)}
    assert falls.higher({first: up[first]}, never) == {first: Weir(4.0, 1.8, held=True)} and never == set()  # nothing else is left to raise
    assert falls.proven(up, never) == {first: up[first]} and never == {second}
    assert falls.wanted(sc, [fall(sc, 2, 1.2)], {}, set()) is None  # as high as the other flood needed it, it would win next to nothing here


def made(path, level, below, flow=1000.0, unit=1.0, inline=("0",), drop=12.0, pit=0.0):
    """The result file of a river 100 ft wide with a fall below its fourth cross section. level: of the solver's cell above it; below: of the section at its foot; unit: units per foot. pit: how
    much lower the ground lies beyond the right bank there."""
    beds, g = np.array([100, 99.9, 99.8, 99.7, *(99.7 - drop - 0.1 * k for k in range(4))]), "Geometry/Cross Sections"
    n, sta = len(beds), np.array([0.0, 0.1, 99.9, 100.0, 110.0, 111.0])
    ground = np.vstack([np.column_stack([sta, [b + 40, b, b, b + 40, b - pit * (i == 4), b + 40]]) for i, b in enumerate(beds)]) * unit
    rows = np.zeros(n, [("River", "S16"), ("Reach", "S16"), ("RS", "S8"), ("Len Channel", "f4"), ("Left Bank", "f4"), ("Right Bank", "f4")])
    rows["RS"], rows["Len Channel"], rows["Left Bank"], rows["Right Bank"] = [str(100 * (n - i)).encode() for i in range(n)], [100 * unit] * (n - 1) + [0], 0.1 * unit, 99.9 * unit
    with h5py.File(path, "w") as f:
        f[f"{g}/Attributes"], f[f"{g}/Station Elevation Values"], f[f"{g}/Station Elevation Info"] = rows, ground, np.array([[6 * i, 6] for i in range(n)])
        f[f"{g}/Manning's n Values"], f[f"{g}/Manning's n Info"] = np.array([[0.0, 0.035]] * n), np.array([[i, 1] for i in range(n)])
        f["Geometry/Structures/Attributes"] = np.array([(b"Inline", rows["RS"][int(i)]) for i in inline], [("Type", "S16"), ("US RS", "S8")])
        start = np.r_[beds[0] + 5, beds[0] + 5, beds + 0.5]  # one cell above each section and one more at the dam
        cells, wse = np.vstack([start + 30, start, start]), np.vstack([beds + 0.5] * 3)  # the first row is from before the run has settled
        cells[2, 1 + 3], wse[2, 4] = level, below
        f[f"{ras_read.SERIES}/Cross Sections/Cells"], f[f"{ras_read.SERIES}/Cross Sections/Water Surface"] = cells * unit, wse * unit
        f[f"{ras_read.SERIES}/Cross Sections/Flow"] = np.array([[25.0] * n, [25.0] * n, [flow] * n]) * unit ** 3
    return path


@pytest.mark.parametrize("unit", [1.0, 0.3048])
def test_the_water_above_a_fall_is_held_against_what_the_flow_needs(tmp_path, unit):
    """10 cfs per foot of width go over an edge 1.46 ft deep, and stand a little deeper before it."""
    def seen(**how):
        with h5py.File(made(tmp_path / "p.hdf", unit=unit, **how), "r") as f:
            return falls.measured(f, falls.places(f, 1 / unit), 1 / unit)

    q, = seen(level=104.0, below=89.0)
    assert (q.rs, round(q.drop_ft, 2), round(q.s)) == ("500", 12.0, 300) and q.covered == pytest.approx((89.0 - 99.7) / 1.46, rel=0.05)
    assert q.high_ft == pytest.approx(104.0 - 99.7 - 2.0, abs=0.1)  # its cell reaches halfway up to the section before it, where the river stands 1.1 ft higher than at the edge
    assert seen(level=102.0, below=89.0)[0].high_ft == pytest.approx(q.high_ft - 2.0, abs=0.1)
    assert seen(level=107.0, below=106.5)[0].high_ft < 1.0  # the water below holds it
    assert seen(level=104.0, below=89.0, drop=3.0) == seen(level=104.0, below=89.0, inline=("0", "3")) == []  # hardly a fall; a weir there already
    assert seen(level=104.0, below=96.0, drop=3.0, pit=9.0) == []  # lower ground beside the stream's bed at the next section


def test_the_highest_water_is_held_against_the_largest_flow_of_the_flood_too(tmp_path):
    """Where the flow jumps from minute to minute, the one with the highest water can have hardly any flow: 27 ft too high by that, in a canyon in Colorado. And a flood can stand highest before its peak."""
    def seen(name, then=None, tail=None, level=104.0, below=89.0, **how):
        p = made(tmp_path / name, level=level, below=below, **how)
        with h5py.File(p, "r+") as f:
            at = f[f"{ras_read.SERIES}/Cross Sections"]
            for k in ("Cells", "Water Surface", "Flow") if then else ():
                rows = at[k][()]
                more = np.full_like(rows[-1:], then) if k == "Flow" else rows[-1:] - 0.5 * (k == "Cells")
                if k == "Water Surface" and tail:
                    more[0, 4] = tail
                del at[k]
                at[k] = np.vstack([rows, more])
            return falls.measured(f, falls.places(f))[0]

    calm, jumps, small = seen("calm.hdf", flow=3000.0), seen("jumps.hdf", then=3000.0, flow=50.0), seen("small.hdf", flow=50.0)
    assert calm.high_ft < 1.0 < 3.0 < small.high_ft  # 50 cfs alone are held up there
    assert jumps.high_ft == pytest.approx(calm.high_ft, abs=0.01) and jumps.covered == pytest.approx(small.covered)
    assert seen("less.hdf", then=20.0, flow=50.0).high_ft == pytest.approx(small.high_ft)
    assert seen("backed.hdf", then=3000.0, tail=89.0, level=107.0, below=106.5, flow=50.0).high_ft < 1.0  # water that is backed up from below held it, and the largest flow came when that was gone


@pytest.fixture
def held(one, fake, monkeypatch):  # noqa: F811
    """As if HEC-RAS held the sunny-day flood 3 ft too high above one place without a weir. The design floods cover that fall. design: how much too high they stand there, and how much of it they cover."""
    monkeypatch.setattr(falls, "steep", lambda sc: [5])

    def seen(hdf, sc):
        x, sid = sc.valley[5], fake["plans"][int(hdf.stem[-2:]) - 1].sid
        weir = sc.falls.get(sid, {}).get(x.rs)
        high, covered = (3.0, -2.0) if sid == "sunny_day" else out.design
        return [Fall(x.rs, x.s, 12.0, high if weir is None else weir.over_ft, covered)]

    monkeypatch.setattr(falls, "seen", seen)
    run, said = one.hms_run(one()), []

    def go():
        meta = ras_model.run_model(run, said.append, PROG, http=object())
        folder = ras_model.model_folder(run, "1d")
        return meta["notes"], {f.name: f.read_text() for f in folder.glob("openeap.*") if re.fullmatch(r"prj|rasmap|[gp]\d\d", f.suffix[1:])}

    out = SimpleNamespace(design=(0.3, 1.5), go=go, said=said, plans=lambda: {pl.sid: i for i, pl in enumerate(fake["plans"], 1)}, weirs=lambda: fake["built"].scene.falls, scene=lambda: fake["built"].scene)
    return out


def test_a_flood_that_is_held_up_above_a_fall_runs_again_with_a_weir_of_its_own(held):
    notes, files = held.go()
    n, x, y = held.plans()["sunny_day"], *held.scene().valley[5:7]
    own = f"g{1 + n:02d}"
    assert held.weirs() == {"sunny_day": {x.rs: Weir(3.0, 0.4, True)}} and f"Geom File={own}" in files[f"openeap.p{n:02d}"]
    assert all("Geom File=g01" in files[f"openeap.p{i:02d}"] for i in held.plans().values() if i != n)
    assert files["openeap.prj"].count("Geom File=") == 2 and f"Geom File={own}" in files["openeap.prj"] and f".{own}.hdf" in files["openeap.rasmap"]
    assert "Steep fall" not in files["openeap.g01"] and files[f"openeap.{own}"].count("Node Name=Steep fall") == 1
    between = re.search(r"Type RM Length L Ch R = 5 ,(\S+) *,,,\s*Node Name=Steep fall", files[f"openeap.{own}"]).group(1)
    assert float(y.rs) < float(between) < float(x.rs)
    assert sum("HEC-RAS holds the water above a steep fall of the ground 3.0 ft higher than the flow needs" in s for s in held.said) == 1
    told, = [s for s in notes if "a weir stands across the river" in s]
    assert "In the sunny-day" in told and "up to 3.0 ft higher" in told and "0.4 ft above it" in told and own in told and not any("too high, about" in s for s in notes)


def test_a_flood_that_covers_half_of_the_fall_is_told_about(held):
    held.design = 3.0, 0.6
    notes, _ = held.go()
    assert list(held.weirs()) == ["sunny_day"]
    told = [s for s in notes if "too high, about 3.0 ft" in s]
    assert len(told) == 2 and all("covers a good part of that fall, so a weir there would be wrong, too" in s and "falls 12 ft" in s for s in told)


@pytest.mark.parametrize("holds", [1.0, 9.0])
def test_a_weir_that_hec_ras_breaks_off_with_gets_higher_until_it_is_no_use(held, monkeypatch, holds):
    hec, tried = ras_run.compute, []

    def compute(prog, prj, i, limit, say):
        there = held.weirs().get("sunny_day") if i == held.plans()["sunny_day"] else None
        if there:
            tried.extend(w.over_ft for w in there.values())
            if tried[-1] < holds:
                raise HecError("HEC-RAS did not finish the plan: Unsteady Went Unstable. It says: 1D Solution went unstable")
        return hec(prog, prj, i, limit, say)

    monkeypatch.setattr(ras_run, "compute", compute)
    notes, files = held.go()
    n = held.plans()["sunny_day"]
    assert tried == [0.4, 0.8, 1.6]
    if holds < 2:
        assert held.weirs()["sunny_day"][held.scene().valley[5].rs].over_ft == 1.6 and any("1.6 ft above it" in s for s in notes) and f"openeap.g{1 + n:02d}" in files
        told, = [s for s in notes if "too high, about" in s]
        assert "about 1.6 ft" in told and "also with the weir there" in told
    else:  # 3.2 ft would stand higher than the water did
        assert not held.weirs() and "Geom File=g01" in files[f"openeap.p{n:02d}"] and f"openeap.g{1 + n:02d}" not in files and files["openeap.prj"].count("Geom File=") == 1
        told, = [s for s in notes if "too high, about" in s]
        assert "about 3.0 ft" in told and "No weir helps there: HEC-RAS breaks off with a low one" in told and not any("a weir stands across the river" in s for s in notes)
        assert sum("does not get through with weirs" in s and "went unstable" in s and "without them" in s for s in held.said) == 1


def test_a_model_that_is_made_again_keeps_the_weirs(held, monkeypatch):
    real, broke = ras1d_run.compute, []

    def compute(prog, prj, i, pl, *a, **k):
        if pl.sid != "sunny_day" and not broke and held.weirs():
            broke.append(dict(held.weirs()))
            raise ras1d_run.Swings("it finished with a flow that jumps up and down", (8000.0, 9000.0))
        return real(prog, prj, i, pl, *a, **k)

    monkeypatch.setattr(ras1d_run, "compute", compute)
    _, files = held.go()
    assert held.weirs() == broke[0] and list(broke[0]) == ["sunny_day"] and sum("Putting them closer together there" in s for s in held.said) == 1
    assert sum("Running this flood again with a low weir" in s for s in held.said) == 1 and f"Geom File=g{1 + held.plans()['sunny_day']:02d}" in files["openeap.prj"]


def test_a_run_that_fails_for_another_reason_goes_on_without_the_weirs(held, monkeypatch):
    hec, tried = ras_run.compute, []

    def compute(prog, prj, i, limit, say):
        if held.weirs().get("sunny_day") and i == held.plans()["sunny_day"]:
            tried.append(i)
            raise HecError("HEC-RAS did not finish the plan: it wrote no results. It refused the data: Inline Structure must have two cross sections downstream")
        return hec(prog, prj, i, limit, say)

    monkeypatch.setattr(ras_run, "compute", compute)
    notes, _ = held.go()
    assert len(tried) == 1 and not held.weirs() and any("does not get through with weirs" in s and "two cross sections downstream" in s for s in held.said)
    assert sum("No weir helps there" in s for s in notes) == 1


def test_the_checks_ask_about_water_that_is_held_above_a_fall():
    c = Case(kind="1d", s=np.array([0.0, 5000.0, 10000.0]), t=np.arange(4.0), flow=np.ones((4, 3)), level=np.ones((4, 3)))
    c.along["path_s"], c.mesh = np.array([0.0, 5000.0, 5280.0, 10000.0]), {"stations": ["400", "300", "100"], "path_rs": ["400", "300", "200", "100"]}
    asked = lambda: [f for f in checks.examine(c, signs.signs(c)) if f.id == "fall_held_high"]  # noqa: E731
    assert not asked()
    c.mesh["falls"] = [{"rs": "300", "s_ft": 5000.0, "drop_ft": 5.0, "high_ft": 1.3, "covered": -1.0}, {"rs": "200", "s_ft": 5280.0, "drop_ft": 18.4, "high_ft": 6.0, "covered": -0.5}]
    q, = asked()
    assert q.severity == "check" and "Above river station 200 (1.00 miles below the dam) the water stands 6.0 ft higher" in q.says and "falls 18.4 ft" in q.says and "at 1 more place, less there" in q.says
    assert [p.says for p in q.places] == ["1.00 miles below the dam (river station 200)", "0.95 miles below the dam (river station 300)"]
