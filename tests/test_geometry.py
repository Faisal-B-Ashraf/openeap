"""Mistakes in the ground, the roughness and the ends of a model that nobody had thought of when the first checks were written. They were planted at dams set aside, and one in three got past the checks
(docs/training_record.md, the extra exam)."""
from types import SimpleNamespace

import numpy as np
import pytest

from openeap.expert import checks, geometry, ridges
from openeap.expert.case import Case, Reader, _beside, _held, _still
from test_expert import wave_1d
from test_ridges import section, written


def asked(c, id):
    return {f.id: f for f in checks.examine(c)}.get(id)


def valley(fall=0.004, winds=600.0, move=(0.0, 0.0), cell=50.0):
    """A stream that winds down a valley of 4 miles between slopes of 1 in 25: the cells of a 2D area over it, their ground, and the stream as the map and the lidar have it. move: the ground lies so far beside it."""
    from scipy.spatial import cKDTree

    x = np.linspace(0.0, 4 * 5280.0, 800)
    line = np.column_stack([x, winds * np.sin(x / 1800.0) + 0.3 * winds * np.sin(x / 700.0)])
    at = np.stack(np.meshgrid(np.arange(0.0, x[-1], cell), np.arange(-2000.0, 2000.0, cell)), axis=-1).reshape(-1, 2)
    off, i = cKDTree(line + np.array(move)).query(at)
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    low = 900.0 - fall * s[i] + 0.04 * np.maximum(off - 20.0, 0.0)
    known = {"river": [[*p, m] for p, m in zip(line.tolist(), (s / 5280.0).tolist())], "sections": [{"mile": m, "ground_ft": 900.0 - fall * m * 5280.0} for m in np.arange(0.1, s[-1] / 5280.0, 0.25)]}
    return at, low, known


# ------------------------------------------------------------------ the ground


@pytest.mark.parametrize("fall, winds", [(0.004, 600.0), (0.06, 600.0), (0.0005, 150.0)])
def test_ground_that_lies_beside_the_river_is_found_and_sound_ground_is_not(fall, winds):
    """A terrain on the wrong map projection. A steep stream has lower ground further down everywhere, and that is no sign of it."""
    def lies(move=(0.0, 0.0)):
        at, low, known = valley(fall, winds, move)
        r = SimpleNamespace(cells=SimpleNamespace(at=at, low=low, real=np.ones(len(at), bool)), c=Case(kind="2d", known={"reach": known}))
        _beside(r)
        return r.c

    assert asked(lies(), "terrain_shifted") is None and abs(lies().mesh["beside"]["lower_ft"]) < 0.5
    f = asked(lies((150.0, 300.0)), "terrain_shifted")
    if winds > 300:  # in a straight valley nothing tells how far the ground lies along it
        assert f.numbers["has"] == pytest.approx(335.0, abs=80.0) and "ft too far north" in f.says
    assert f.severity == "wrong" and f.numbers["lower"] > 3.0 and "above the streambed" in f.says
    assert asked(lies((-300.0, 40.0)), "terrain_shifted") is not None or winds < 300


def test_low_ground_beside_one_part_of_the_river_is_no_shifted_terrain():
    """A quarry beside the first miles: the ground there would lie lower under the river if it were moved, and higher everywhere else."""
    at, low, known = valley(winds=150.0)
    low[(at[:, 0] < 7000.0) & (at[:, 1] > 200.0) & (at[:, 1] < 500.0)] -= 80.0
    r = SimpleNamespace(cells=SimpleNamespace(at=at, low=low, real=np.ones(len(at), bool)), c=Case(kind="2d", known={"reach": known}))
    _beside(r)
    q = r.c.mesh["beside"]
    assert q["lower_ft"] > 5.0 and q["least_ft"] < 0.0 and asked(r.c, "terrain_shifted") is None


def test_ground_that_is_moved_off_a_narrow_mesh_proves_nothing():
    """A ditch along a hillside, in a mesh that ends 150 ft below it and only runs further down in a few side valleys. Most of the ditch would leave the mesh there, and those few low cells say nothing about it."""
    x = np.arange(0.0, 10_000.0, 50.0)
    at = np.vstack([np.stack(np.meshgrid(x, np.arange(-150.0, 151.0, 50.0)), axis=-1).reshape(-1, 2), np.stack(np.meshgrid(x[10::20], np.arange(-600.0, -199.0, 50.0)), axis=-1).reshape(-1, 2)])
    river, sections = [(a, 0.0, a / 5280.0) for a in x], [{"mile": m, "ground_ft": 500.0} for m in np.arange(0.1, 1.8, 0.2)]
    q = geometry.beside(at, 500.0 + 0.02 * at[:, 1], river, sections)
    assert q["lower_ft"] == pytest.approx(3.0, abs=0.3) and -225.0 <= q["north_ft"] <= -150.0


def test_ground_can_only_lie_beside_a_river_that_is_known():
    at, low, known = valley()
    assert geometry.beside(at, low, [], []) is None and geometry.beside(at, low, known["river"], known["sections"][:3]) is None
    assert geometry.beside(at + 50_000.0, low, known["river"], known["sections"]) is None  # the model is somewhere else
    c = Case(kind="2d")
    _beside(SimpleNamespace(c=c))
    assert "beside" not in c.mesh


def test_what_is_known_of_the_river_goes_along_when_a_run_is_measured(tmp_path, monkeypatch):
    from openeap.expert import case, context, doctor
    from openeap.hec import ras_model

    for i in (1, 3):
        (tmp_path / f"m.p{i:02d}.hdf").write_bytes(b"")
    monkeypatch.setattr(ras_model, "wanted", lambda run: ["sdf_no_breach", "sdf", "sunny_day"])
    monkeypatch.setattr(context, "from_run", lambda run, flood: {"flood": flood})
    monkeypatch.setattr(case, "read_ras", lambda hdf, known=None: Case(title=hdf.name, known=known))
    assert {k: (c.title, c.known["flood"]) for k, c in doctor.cases(None, str(tmp_path / "m.prj")).items()} == {"sdf_no_breach": ("m.p01.hdf", "sdf_no_breach"), "sunny_day": ("m.p03.hdf", "sunny_day")}


def cuts(n=20, seed=3):
    rng = np.random.default_rng(seed)
    return [np.column_stack([np.arange(0.0, 400.0, 20.0), 100.0 - k + np.abs(np.arange(-10, 10)) * 2.0 + rng.uniform(0, 1, 20)]).astype("float32").astype(float) for k in range(n)]


def test_a_row_of_cross_sections_with_the_same_ground_is_found():
    geo = cuts()
    assert geometry.copied(geo) is None
    for k in (5, 6, 7, 8):
        geo[k] = geo[4].copy()
    geo[12] = geo[11] - [0.0, 1.5]  # one more, set lower: the longest row counts
    assert geometry.copied(geo) == (4, 8, 0.0)
    for k in (5, 6, 7, 8):
        geo[k] = geo[4] - [0.0, 0.25 * (k - 4)]
    assert geometry.copied(geo) == (4, 8, pytest.approx(1.0))
    assert geometry.copied([geo[4]] * 20) is None  # a channel made up for a test


def test_a_copied_cross_section_may_have_other_ends():
    geo = cuts()
    for k in (5, 6, 7):
        geo[k] = geo[4].copy()
    geo[5][:2, 1] += 7.0  # raised at its left end, where the model holds the flood
    geo[5][-2:, 0] += 35.0  # and drawn out at its right one
    geo[6] = geo[6][3:]  # cut on the left
    geo[7] = geo[7][:-3] - [0.0, 0.5]  # cut on the right, and set lower
    assert geometry.copied(geo) == (4, 7, pytest.approx(0.5))
    geo[6] = geo[6][2:]  # now 13 of 20 points are the same
    assert geometry.copied(geo) == (4, 5, 0.0)
    flat = [np.column_stack([np.arange(8) * 50.0, [9.0, 6.0, 5.0, 2.0, 2.0, 5.0, 6.0, 9.0 + k]]) for k in range(3)]
    flat[1][:4, 1] += [0.6, 0.3, 0.4, 0.0]  # the same canal between banks of their own
    assert geometry.copied(flat + cuts(6)) is None


def test_what_openeap_says_of_copied_cross_sections():
    def said(own=True, first=4, many=5, down=0.0, **kw):
        c = wave_1d(copied={"first": first, "last": first + many - 1, "rs": ["2300", "1900"], "down_ft": down, "ft": 500.0 * (many - 1), **kw})
        c.known["reach"] = {"sections": [{"mile": m, "ground_ft": 600.0 - 52.8 * m} for m in (0.0, 1.0, 2.0, 3.0)]}
        if not own:
            c.known.pop("suggested")
        return asked(c, "sections_copied")

    f = said()
    assert f.severity == "wrong" and "From river station 2300 to 1900, 5 cross sections in a row have the same ground, point by point, at the same level. They stand for 2,000 ft of the river, and the streambed falls 20.0 ft on that way." in f.says
    assert len(f.places) == 2 and said(own=False).severity == "check" and "the last lies 4.0 ft lower than the first" in said(down=4.0).says and "1.0 ft higher" in said(down=-1.0).says
    assert said(many=2) is None and said(many=4, ft=300.0) is None and said(many=7, ft=600.0) is not None  # two alike, the four at a bridge, and seven close together
    assert said(own=False, many=3).severity == "note"  # HEC's own examples have three or four at a structure


# ------------------------------------------------------------------ what carries the flood


def test_a_flood_plain_that_carries_nothing_is_asked_about(tmp_path):
    h5py = pytest.importorskip("h5py")
    flat = np.array([[-1000.0, 40], [-1000, 10], [400, 10], [420, 2], [480, 2], [500, 10], [1100, 10], [1100, 40]])

    def still(block=None, si=1.0):
        with h5py.File(written(tmp_path / "x.hdf", si, block), "r") as f:
            r = Reader(f, tmp_path / "x.hdf")
            r.ft = si
            r.river = SimpleNamespace(keep=[0, 1, 2, 3, 0, 1], geo=[flat] * 6, top=np.full(6, 15.0), way=SimpleNamespace(called=lambda i: str(100 - i)))
            _still(r)
            return r.c.mesh.get("still")

    for si in (1.0, 1 / 0.3048):
        assert still(si=si) == {"share": 0.0, "many": 0, "of": 6, "carries": pytest.approx(0.83, abs=0.01), "at": []}  # 2,000 ft with 5 ft of water, and a channel of 100 ft with 13
        assert still((-1000, 400, 18, 0), si)["share"] == pytest.approx(0.7, abs=0.01) and still((-1000, 400, 13, 0), si)["share"] == 0.0  # one side; and an area that the flood has passed
    all_of_it = still((-1000, 1100, 18, 0))
    assert all_of_it["many"] == 6 and all_of_it["at"][0] == ["100", 15.0, [[-1000.0, 1100.0]]]
    both = {"share": 1.0, "many": 6, "of": 6, "carries": 0.71}
    f = asked(wave_1d(still=both), "plain_ineffective")
    assert f.severity == "wrong" and "At 6 of 6 cross sections the model lets no water flow beside the stream's own channel" in f.says and "71% of the flood" in f.says
    assert asked(wave_1d(still={**both, "share": 0.6}), "plain_ineffective") is None and asked(wave_1d(still={**both, "many": 2}), "plain_ineffective") is None
    # a small flood that stays below the rims of FEMA's own model is no mistake (OH00515), ground that somebody marked in FEMA's sections is one
    c = wave_1d(still={**both, "at": [["100", 15.0, [[-1000.0, 380.0], [520.0, 1100.0]]], ["99", 15.0, [[-1000.0, 380.0]]]]})
    row = lambda rs, top: [rs, 2.0, 420.0, 480.0, 500.0, 0.04, [[-1000.0, 380.5, top], [520.0, 1100.0, 1e6]]]  # noqa: E731
    c.known["fema"] = [row("100", 16.0), row("99", 16.0)]
    f = asked(c, "plain_ineffective")
    assert f.severity == "note" and "FEMA's own model has it so" in f.says and "the ground carries 71% of the flood" in f.says
    for rows in ([row("100", 16.0), row("99", 14.0)], [row("100", 16.0)], [row("100", 16.0)[:6], row("99", 16.0)[:6]]):  # its rim is below the flood, the section isn't FEMA's, and what an older version noted
        c.known["fema"] = rows
        assert asked(c, "plain_ineffective").severity == "wrong"
    # what follows from it is no question of its own
    c = wave_1d(still=both, edge_wet=20, edge_cells=30, edge_deepest_ft=5.0)
    assert {f.id for f in checks.examine(c)} & {"plain_ineffective", "sections_narrow"} == {"plain_ineffective"}


def test_the_same_roughness_everywhere_and_the_wrong_way_round():
    def flat(n=0.06, high=None, by="cover", default=0.06, own=True, **more):
        c = Case(kind="2d", known={"chosen": {"n_by": by}, **({"suggested": {"n": 0.08, "channel_n": 0.045}} if own else {})})
        c.mesh.update(n_10=n, n_50=n, n_90=n if high is None else high, default_n=default, **{"wet_cells": 900, **more})
        return asked(c, "n_default")

    f = flat()
    assert f.severity == "check" and "one Manning's n, 0.06" in f.says and "where no land cover belongs to the geometry" in f.says
    assert "where no land cover" not in flat(n=0.05).says and flat(high=0.1) is None and flat(by="one") is None and flat(own=False).severity == "note" and flat(wet_cells=40) is None
    assert flat(n=0.15, default=0.147, n_01=0.045) is None and flat(n=0.15, default=0.147, n_01=0.15) is not None  # woods all over the valley, and a stream in them or none
    # right below the dam OpenEAP takes more, and the ground there stays rougher when the land cover is lost
    f = flat(high=0.083, n_01=0.06)
    assert f.severity == "check" and "Most of the ground" in f.says and "0.06, and none has less" in f.says and flat(high=0.083, n_01=0.06, own=False).severity == "note"
    assert flat(high=0.083, n_01=0.038) is None  # the stream is smoother
    assert flat(0.071, 0.09, default=0.117, n_01=0.071) is None and flat(0.035, 0.09, default=0.035, n_01=0.035) is None  # a small flood in the channel right below the dam, and fields as smooth as a stream

    def turned(creek, beside, own=True):
        c = wave_1d()
        c.along.update(n_channel=np.full(31, creek), n_beside=np.full(31, beside))
        if not own:
            c.known.pop("suggested")
        return asked(c, "n_swapped")

    assert turned(0.04, 0.08) is None and turned(0.05, 0.045) is None  # a rough stream between mown fields
    f = turned(0.09, 0.04)
    assert f.severity == "wrong" and "0.09 in the stream and only 0.04 on the ground beside it" in f.says and turned(0.09, 0.04, own=False).severity == "check"


def test_a_breach_that_goes_down_below_the_streambed_is_asked_about():
    def said(bottom, kind="1d", foot=None, **known):
        t = np.arange(0.0, 6.0, 0.02)
        c = Case(kind=kind, t=t)
        c.series.update(pool=np.full(len(t), 138.0), dam_flow=8000.0 * np.exp(-(((t - 1.0) / 0.5) ** 2)))
        c.dam.update(breach=True, breach_hr=1.0, bottom_width_ft=60.0, bottom_ft=bottom, left_slope=1.0, right_slope=1.0, crest=[[0.0, 140.0], [500.0, 140.0]], set={"width_ft": 60.0})
        c.known = {"flood": "sunny_day", "dam": {"bed_ft": 100.0, "crest_ft": 140.0, "height_ft": 40.0, "foot_ft": foot, **known}}
        return asked(c, "breach_deep")

    assert said(100.0) is None and said(98.2) is None  # a little scour
    f = said(92.0)
    assert f.severity == "wrong" and "The breach goes down to 92.0 ft, 8.0 ft below the streambed at the dam" in f.says and f.numbers["expected"] == 100.0 and said(96.0).severity == "check"
    assert said(92.0, foot=91.5) is None and said(92.0, bottom_ft=92.0) is None  # the lidar has the ground there; its user has set the bottom
    assert said(92.0, kind="2d") is None  # the ground of the cells holds the water back there: breach_in_ground


# ------------------------------------------------------------------ what comes in and goes out


def test_the_level_that_a_section_needs_for_a_flow():
    s = section(ground=np.array([[-500.0, 60.0], [-500.0, 10.0], [500.0, 10.0], [500.0, 60.0]]), banks=(-500.0, 500.0), n=np.array([[-500.0, 0.05]]))
    for slope, deep in ((0.001, 5.0), (0.004, 12.0)):
        assert ridges.level_of(s, 1.486 / 0.05 * 1000.0 * deep ** (5 / 3) * slope**0.5, slope) == pytest.approx(10.0 + deep, abs=0.01)


def test_a_level_at_the_lower_end_is_held_against_the_valley(tmp_path):
    h5py = pytest.importorskip("h5py")
    ground = np.array([[-1000.0, 40], [-1000, 10], [1100, 10], [1100, 40]])

    def held(level, kind="stage hydrograph", si=1.0):
        s = np.arange(4) * 2000.0
        with h5py.File(written(tmp_path / "x.hdf", si), "r") as f:
            r = Reader(f, tmp_path / "x.hdf")
            r.ft = si
            r.c.ends["outlet"] = {"kind": kind}
            r.c.along.update(path_s=s, path_bed=10.0 + 0.002 * (s[-1] - s))
            r.river = SimpleNamespace(keep=[0, 1, 2, 3], geo=[ground] * 4, top=np.full(4, 15.0), peak=np.full(4, 20000.0), last=np.array([level, level, -9e9]), way=SimpleNamespace(called=lambda k: str(900 - 100 * k)))
            _held(r)
            return r.c.ends.get("held")

    for si in (1.0, 1 / 0.3048):
        q = held(35.0, si=si)
        want = 10.0 + (20000.0 / (1.486 / 0.05 * 2100.0 * 0.002**0.5)) ** 0.6
        assert q["level_ft"] == 35.0 and q["bed_ft"] == 10.0 and q["slope"] == pytest.approx(0.002) and q["normal_ft"] == pytest.approx(want, abs=0.02)
    assert held(35.0, "normal depth") is None

    def said(level, **reach):
        c = wave_1d()
        c.ends.update(outlet={"kind": "stage hydrograph"}, held={"level_ft": level, "least_ft": level, "bed_ft": 450.0, "normal_ft": 456.0, "flow_cfs": 900.0, "slope": 0.01, "rs": "0"})
        c.known["reach"] = {"modeled_mi": 2.8, "sections": [{"mile": m, "ground_ft": 600.0 - 52.8 * m} for m in (0.0, 1.0, 2.0, 3.0)], **reach}
        return asked(c, "end_level")

    f = said(480.0)
    assert f.severity == "wrong" and "holds the water at 480.0 ft, 30.0 ft above the streambed there" in f.says and "backs up from the end, over as much as 0.5 miles" in f.says and f.numbers["expected"] == 456.0
    assert said(457.5) is None and "pulled out of the model" in said(452.0).says
    assert said(480.0, river_end={"mile": 2.8, "tidal_from": None}) is None and said(480.0, large_river={"mile": 2.7}) is None  # there is a sea or a large river that can hold it
    assert said(480.0, large_river={"mile": 9.0}) is not None
    c = wave_1d()
    c.ends.update(held={"level_ft": 480.0, "bed_ft": 450.0, "normal_ft": 456.0, "slope": 0.01})
    assert asked(c, "end_level") is None  # a model about whose river nothing is known


def test_side_streams_that_come_in_at_another_place_are_asked_about():
    ht = np.arange(0.0, 24.01, 0.5)
    bell = lambda top: top * np.exp(-(((ht - 4.0) / 1.0) ** 2))  # noqa: E731

    def said(at, kind="1d", share=1.0):
        c = wave_1d()
        c.kind, c.t = kind, np.linspace(0.0, 12.0, len(c.t))
        volumes = [float(np.trapezoid(bell(q), ht)) * 3600 / 43560 for q in (900.0, 300.0)]
        c.along["side_acft"] = np.sum([share * v * (c.s >= mile * 5280.0) for v, mile in zip(volumes, at)], axis=0)
        c.series["in_flow"] = share * np.interp(c.t, ht, bell(1200.0))
        c.known.update(flood="sdf_no_breach", storm={"t": ht.tolist(), "inflow": bell(2000.0).tolist(), "outflow": bell(1000.0).tolist(), "pool": np.full(len(ht), 131.0).tolist(), "start_hr": 0.0,
                                                    "sides": [{"mile": 2.0, "mean_cfs": 1.0, "q": bell(900.0).tolist()}, {"mile": 1.0, "mean_cfs": 1.0, "q": bell(300.0).tolist()}]}, reach={"modeled_mi": 2.8})
        return asked(c, "side_at_first")

    assert said((2.0, 1.0)) is None and said((1.8, 1.2)) is None  # a cross section a little further up or down
    f = said((1.0, 1.0))  # all of them where the first one joins
    assert f.severity == "wrong" and "stands too high there" in f.says and f.numbers["has"] == pytest.approx(4 * f.numbers["expected"], rel=0.01)
    assert "stands too low there" in said((2.7, 1.0)).says
    assert said((1.0, 1.0), kind="2d") is None and said((1.0, 1.0), share=0.4) is None  # a 2D area gets them where their valleys enter it; and streams that lack their water are another question


def test_a_river_that_runs_into_the_lake_all_the_time_on_a_day_without_a_storm():
    def said(comes, mean=12.0, held=None, flood="sunny_day"):
        t = np.arange(0.0, 6.0, 0.02)
        c = Case(kind="2d", t=t)
        c.series.update(pool=np.full(len(t), 138.0), dam_flow=8000.0 * np.exp(-(((t - 1.0) / 0.5) ** 2)), pool_in=np.full(len(t), comes))
        c.known = {"flood": flood, "dam": {"bed_ft": 100.0, "crest_ft": 140.0, "height_ft": 40.0}, "reach": {"mean_cfs": mean, "held_cfs": held}}
        return asked(c, "pool_fed")

    assert said(24.0) is None and said(300.0) is None and said(1500.0, held=1500.0) is None  # twice the stream's flow as in 1D; little beside the flood; what an open spillway lets out
    f = said(1500.0)
    assert f.severity == "check" and "1,500 cfs flow into the reservoir all the time, on a day without a storm. The stream brings about 12 cfs. It is 19% of the flood" in f.says and said(2400.0).severity == "wrong"
    assert said(1500.0, mean=None) is None
