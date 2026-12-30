"""Low ground behind a levee or a hill that a 1D model floods although the stream's water has not got there."""
import numpy as np
import pytest

from openeap.expert import checks
from openeap.expert.ridges import Section, stretch, switches

# two valleys side by side, 1,000 ft wide, their floors at 10 ft, and a ridge up to 20 ft between them. The stream runs in the right one, between the banks at 400 and 500 ft
VALLEYS = np.array([[-1000.0, 40], [-1000, 10], [0, 10], [0, 20], [100, 20], [100, 10], [1100, 10], [1100, 40]])
OPEN = np.array([[-1000.0, 40], [-1000, 10], [1100, 10], [1100, 40]])  # no ridge here
BANKS, ROUGH = (400.0, 500.0), np.array([[-1000.0, 0.05]])


def section(level=15.0, ground=VALLEYS, banks=BANKS, n=ROUGH, **kw):
    return Section(ground, banks, level, n, **kw)


def alike(i, j, x):  # the sections lie one below the other, station by station
    return x


def three(*args, **kw):
    return stretch([section(*args, **kw)] * 3, np.full(2, 400.0), alike)


def test_ground_behind_a_ridge_counts_only_where_the_model_lets_water_flow():
    q = three()
    assert (q["first"], q["last"], q["many"], q["side"], q["long_ft"], q["below"]) == (0, 2, 3, "left", 800.0, False)
    assert (q["share"], q["ridge_ft"], q["rise_ft"]) == pytest.approx((0.5, 5.0, 5 * 2**0.6 - 5))  # one valley of the two alone would have to carry it all: 1.52 times as deep
    assert three(19.0)["rise_ft"] == pytest.approx(1.0, abs=1e-4)  # no more than up to the top of the ridge: then it runs over
    assert three(21.0) is None and three(9.0) is None  # over the ridge, and dry
    assert three(banks=(-700, -600))["side"] == "right"  # the stream in the left valley: the same to its right
    # what the model keeps the water out of is not flooded in it
    for blocks, levees, there in (([(-1000, 50, 18.0, 0)], None, False), ([(-1000, 50, 14.0, 0)], None, True), ([(-1000, 50, 14.0, 1)], None, False), ([(-1000, -30, 18.0, 0)], None, False),
                                  ([], ((50.0, 20.0), (np.nan, np.nan)), False), ([], ((50.0, 14.0), (np.nan, np.nan)), True), ([], ((np.nan, np.nan), (900.0, 20.0)), True)):
        assert (three(blocks=blocks, levees=levees) is not None) is there, (blocks, levees)
    # trees over the far valley: it carries a tenth of all then, and too little to speak of once it is still rougher
    n = lambda far: np.array([[-1000.0, far], [50.0, 0.05]])  # noqa: E731
    assert three(n=n(0.45))["share"] == pytest.approx(0.1) and three(n=n(2.0)) is None
    assert three(n=n(np.nan))["share"] == pytest.approx(0.5) and three(float("nan")) is None


def test_the_water_is_followed_from_section_to_section():
    here, bare = section(), section(ground=OPEN)
    narrow = section(ground=VALLEYS[3:])  # it ends on the ridge
    of = lambda rows, gap=400.0, onto=alike: stretch(rows, np.full(len(rows) - 1, gap), onto)  # noqa: E731
    q = of([narrow, here, here, here, narrow])
    assert (q["first"], q["last"], q["many"], q["side"], q["below"]) == (1, 3, 3, "left", False) and q["highest_ft"] == pytest.approx(5.0)
    assert of([narrow, here, here, narrow]) is None and of([narrow, here, here, narrow], gap=1100.0)["many"] == 2  # two sections that stand for a fifth of a mile
    assert of([bare, here, here, here]) is None  # one section further up the water runs over the whole width: it comes around the end of the ridge, and on behind it
    assert of([here, here, here, bare])["below"] is True  # from the lower end it can only fill that ground
    q = of([here, here, here, bare, here, here, here, here])
    assert (q["first"], q["last"]) == (0, 2)  # below the gap both sides carry the flood
    # further down the stream has gone over to the other side of the ridge. On the map the far water of the third section lies opposite to the stream's own of the second
    crossed = section(banks=(-700, -600))
    assert of([narrow, crossed, here, here, here]) is None and of([narrow, crossed, here, here, here], onto=lambda i, j, x: x + 1e4 * (j - i))["many"] == 3
    q = of([narrow, here, here, here, narrow, *[section(12.0)] * 5])
    assert q["first"] == 1  # the one that changes the water level most, with its length


def written(path, si=1.0, block=None, levee=None, lines=None):
    """The part of a 1D result file with four cross sections in it."""
    import h5py

    levees = ["Left Levee Sta", "Left Levee Elev", "Right Levee Sta", "Right Levee Elev"]
    path.unlink(missing_ok=True)
    with h5py.File(path, "w") as f:
        g = "Geometry/Cross Sections"
        f[f"{g}/Attributes"] = np.array([(400 / si, 500 / si, *((levee[0] / si, levee[1] / si, np.nan, np.nan) if levee else ()))] * 4, dtype=[(k, "f4") for k in ["Left Bank", "Right Bank", *(levees if levee else ())]])
        f[f"{g}/Manning's n Info"], f[f"{g}/Manning's n Values"] = np.array([[0, 1]] * 4), ROUGH / [si, 1.0]
        if block:
            f[f"{g}/Ineffective Info"] = np.array([[0, 1]] * 4)
            f[f"{g}/Ineffective Blocks"] = np.array([tuple(x / si for x in block)], dtype=[(k, "f4") for k in ("Left Sta", "Right Sta", "Elevation", "Permanent")])
        if lines is not None:
            f[f"{g}/Polyline Info"], f[f"{g}/Polyline Points"] = np.array([[2 * k, 2, k, 1] for k in range(4)]), np.array(lines, float).reshape(-1, 2) / si
    return path


def test_ground_that_begins_to_carry_flow_all_at_once_is_found_with_its_level():
    q, = switches(section(blocks=[(-1000, 50, 14.0, 0)]))  # as much again as the other valley, whose floor lies at the same height
    assert (q["level_ft"], q["gain"], q["wide_ft"], q["deep_ft"], q["levee"]) == (14.0, pytest.approx(1.0), pytest.approx(1000.0), pytest.approx(4.0), False)
    assert switches(section(blocks=[(-1000, 50, 14.0, 1)])) == [] and switches(section()) == []  # above a permanent one only the water over its level flows
    assert switches(section(blocks=[(-1000, 50, 9.0, 0)])) == []  # it lies under the ground
    q, = switches(section(levees=((50.0, 13.0), (np.nan, np.nan))))
    assert (q["level_ft"], q["gain"], q["levee"]) == (13.0, pytest.approx(1.0), True)
    q, = switches(section(blocks=[(-1000, 50, 14.0, 0)], n=np.array([[-1000.0, 0.45], [50.0, 0.05]])))
    assert q["gain"] == pytest.approx(1 / 9)  # the rougher, the less it matters: HEC's other cure


def test_a_run_that_broke_off_where_such_ground_switches_names_it(tmp_path):
    import h5py

    from types import SimpleNamespace

    from openeap.expert import doctor
    from openeap.expert.case import Reader, _switches
    from test_expert import wave_1d

    def of(levels, finished=False, named=None, si=1.0, **kw):
        with h5py.File(written(tmp_path / "x.hdf", si, **kw), "r") as f:
            r = Reader(f, tmp_path / "x.hdf")
            r.ft, r.si, r.c.finished = si, si != 1.0, finished
            r.c.quality["cells"] = [{"cell": k, "steps": v, "error_ft": v / 100} for k, v in (named or {}).items()]
            r.river = SimpleNamespace(keep=[0, 1, 2, 3], geo=[VALLEYS] * 4, top=np.full(4, 15.0), gap=np.full(4, 500.0), late=np.array(levels, float)[:, None] * np.ones(4),
                                      way=SimpleNamespace(called=lambda k: str(900 - 100 * k)))
            _switches(r)
            return r.c.mesh.get("switches")

    flat = {"block": (-1000, 50, 14.0, 0)}
    q = of([15.0, 14.6, 14.2, 1e6], **flat)  # the last level of a run that broke off is any number
    assert q["falls"] and q["rs"] == "900" and q["level_ft"] == pytest.approx(14.0) and q["gain"] == pytest.approx(1.0, abs=1e-3)
    assert of([15.0, 14.6, 14.2, 1e6], block=(-1000, 50, np.nan, 0)) is None  # some models name no level: that ground never carries flow
    assert of([18.0, 17.0, 16.0], **flat) is None and of([15.0, 14.6, 14.2]) is None and of([12.0, 13.8], levee=(50.0, 14.0))["levee"]
    metric = of([15.0, 14.6, 14.2], si=1 / 0.3048, **flat)
    assert metric["level_ft"] == pytest.approx(14.0 * 0.3048, abs=1e-3) and metric["unit"] == "m" and metric["wide_ft"] == pytest.approx(1000.0, abs=0.5)
    # a run that went through is asked about it only where HEC-RAS names the place or its neighbor as one that did not settle
    assert of([18.0, 18.0], True, **flat) is None and of([18.0, 18.0], True, {"500": 9}, **flat) is None and of([18.0, 18.0], True, {"700": 19}, **flat)["steps"] == 19
    assert of([18.0, 18.0], True, {"700": 19, "800": 60, "600": 900}, **flat)["error_ft"] == pytest.approx(0.6)  # its own and its neighbors', not the run's largest
    assert of([18.0, 18.0], True, {"700": 19}, **flat)["rs"] == "800"  # the one above the section that HEC-RAS names

    def said(q, finished=False, error=0.0):
        c = wave_1d(switches={**q, "at": 2})
        c.finished = finished
        c.quality["cells"], c.quality["at_most"], c.quality["iteration_error_ft"] = [{"cell": "700", "steps": 19, "error_ft": error}], 19, error
        c.known.pop("suggested")
        return c

    f, = [x for x in doctor.led_to_it(said(q)) if x.id == "still_switches"]
    assert f.severity == "check" and "This may have led to it: When HEC-RAS broke off, the water at river station 900 was just falling past 14.0 ft" in f.says and "1,000 ft of ground in an ineffective area stops carrying flow" in f.says
    assert "with its whole depth of 4.0 ft" in f.says and "shrinks by 50%" in f.says and len(f.places) == 1
    got = {x.id: x for x in checks.examine(said({**q, "steps": 19, "error_ft": 2.0}, True, 2.0))}
    assert "grows by 100%" in got["still_switches"].says and "did not settle at or beside river station 900" in got["still_switches"].says and "not_converged" not in got
    # in Utah and in New Hampshire it settled there within a few hundredths of a foot, and the run's largest error was that of another place
    assert "still_switches" not in {x.id for x in checks.examine(said({**q, "steps": 19, "error_ft": 0.04}, True, 2.0))}


def test_the_ground_behind_a_levee_is_read_from_the_results_and_asked_about(tmp_path):
    import h5py

    from types import SimpleNamespace

    from openeap.expert.case import Reader, _behind
    from test_expert import wave_1d

    def of(si=1.0, block=None, levee=None, ground=(VALLEYS,) * 4, lines=None):
        path = written(tmp_path / "x.hdf", si, block, levee, lines)
        with h5py.File(path, "r") as f:
            r = Reader(f, path)
            r.ft = si
            r.river = SimpleNamespace(keep=[0, 1, 2, 3], geo=list(ground), top=np.full(4, 15.0), gap=np.full(4, 500.0), way=SimpleNamespace(called=lambda k: str(900 - 100 * k)))
            _behind(r)
            return r.c.mesh.get("behind")

    for si in (1.0, 1 / 0.3048):
        assert of(si)["share"] == pytest.approx(0.5, abs=1e-4) and of(si)["many"] == 4
        assert of(si, block=(-1000, 50, 18, 0)) is None and of(si, block=(-1000, 50, np.nan, 0)) is None and of(si, block=(-1000, 50, 13, 0))["many"] == 4
        assert of(si, levee=(50, 20)) is None and of(si, levee=(50, 13))["many"] == 4
        # the first section ends on the ridge. On another map it lies further to the left, so its own water stands where the far valley is below it
        short = (VALLEYS[4:], VALLEYS, VALLEYS, VALLEYS)
        ends = lambda a: [[[a, 0], [a + 1000, 0]], *[[[-1000, -500 * k], [1100, -500 * k]] for k in (1, 2, 3)]]  # noqa: E731, B023
        assert of(si, ground=short, lines=ends(100))["many"] == 3 and of(si, ground=short, lines=ends(-900)) is None
        assert of(si, ground=short, lines=np.array(ends(-900)) / 7)["many"] == 3  # a sketch, not drawn to scale: the distance from the banks counts

    def said(own=False, **kw):
        c = wave_1d(behind={**of(), **kw})
        if not own:
            c.known.pop("suggested")
        return {f.id: f for f in checks.examine(c)}.get("behind_ridge")

    f = said()
    assert f.severity == "check" and "From river station 900 to 600, at 4 cross sections in a row, low ground on the left" in f.says and "50% of the flow" in f.says and "about 2.6 ft higher" in f.says
    assert len(f.places) == 2 and "show no way in. Is there one" in f.says and "only at the lower end" in said(below=True).says and f.numbers["has"] == pytest.approx(0.5, abs=1e-4)
    assert said(rise_ft=0.6) is None and said(ridge_ft=0.2) is None  # so little changes nothing in a plan
    assert said(own=True) is None  # in its own model OpenEAP has followed the water over the ground, between the sections too


def test_the_room_between_the_sections_is_held_against_the_ground(tmp_path):
    """A wide section and a narrow one in turn, 500 ft apart. From the middle of one overbank to the middle of the next it is 640 ft, and with that length the model holds a quarter too much."""
    import h5py

    from types import SimpleNamespace

    from openeap.expert import checks
    from openeap.expert.case import Reader, _room
    from openeap.expert.signs import signs
    from test_expert import wave_1d

    def of(beside, many=8, si=1.0, drawn=1.0, built=(), strip=0.0, told=True):
        geo, rows, lines, still = [], [], [], []
        for k in range(many):
            left = 1000.0 if k % 2 == 0 else 200.0
            wide = left + 20.0 + 300.0
            past = [[wide + 1, 9.0], [wide + strip, 9.0], [wide + strip + 1, 90.0]] if strip else []  # OpenEAP's strips past the end, which the line on the map does not show
            still.append((wide / si, (wide + strip + 1) / si, 90.0 / si, 1))
            geo.append(np.array([[0.0, 50.0], [0.1, 10.0], [left, 10.0], [left + 1, 5.0], [left + 19, 5.0], [left + 20, 10.0], [wide - 0.1, 10.0], [wide, 50.0], *past]))
            far = [beside, 500.0, 500.0] if k not in built else [30.0] * 3
            for near in (k - 1, k + 1):  # as OpenEAP does: the road's own stretch is short, and the ones above and below have the rest
                far = [x + 235.0 for x in far] if near in built and k not in built else far
            rows.append((left / si, (left + 20.0) / si, *(x / si for x in far)))
            lines += [[-left * drawn, -500.0 * k], [(wide - left) * drawn, -500.0 * k]]
        path = tmp_path / "x.hdf"
        path.unlink(missing_ok=True)
        with h5py.File(path, "w") as f:
            g = "Geometry/Cross Sections"
            f[f"{g}/Attributes"] = np.array(rows, dtype=[(k, "f4") for k in ("Left Bank", "Right Bank", "Len Left", "Len Channel", "Len Right")])
            f[f"{g}/Polyline Info"], f[f"{g}/Polyline Points"] = np.array([[2 * k, 2, k, 1] for k in range(many)]), np.array(lines) / si
            if strip and told:
                f[f"{g}/Ineffective Info"] = np.array([[k, 1] for k in range(many)])
                f[f"{g}/Ineffective Blocks"] = np.array(still, dtype=[(k, "f4") for k in ("Left Sta", "Right Sta", "Elevation")] + [("Permanent", "u1")])
        with h5py.File(path, "r") as f:
            r = Reader(f, path)
            r.ft, r.si = si, si != 1.0
            at = np.isin(np.arange(many - 1), built)
            r.river = SimpleNamespace(keep=list(range(many)), geo=geo, top=np.full(many, 20.0), across=at, stands=at, way=SimpleNamespace(called=lambda k: str(9000 - 500 * k)))
            _room(r)
            return r.c.mesh.get("room")

    q = of(640.0)
    left, rest = 600.0 * 10 * 500, 300.0 * 10 * 500 + (20.0 * 15 - 5.0) * 500  # one stretch: the mean width of 1,000 and 200 ft, 10 ft deep, and the 500 ft from line to line
    assert q["ground_acft"] == pytest.approx(7 * (left + rest) / 43560, rel=0.005) and q["model_acft"] == pytest.approx(7 * (left * 640 / 500 + rest) / 43560, rel=0.005)
    assert of(500.0)["model_acft"] == pytest.approx(of(500.0)["ground_acft"], rel=1e-3)  # the ground between the lines, divided by the mean width
    assert of(640.0, si=1 / 0.3048)["model_acft"] == pytest.approx(q["model_acft"], rel=0.001)
    assert of(640.0, drawn=0.01) is None and of(640.0, many=5) is None and of(640.0, built=(0, 1, 2)) is None  # a sketch, too few of them, and too few with nothing built between them
    assert of(640.0, strip=700.0)["model_acft"] == pytest.approx(q["model_acft"]) and of(640.0, strip=700.0)["ground_acft"] == pytest.approx(q["ground_acft"]) and of(640.0, strip=700.0, told=False) is None
    road = of(500.0, many=9, built=(3,))  # the ground from one foot of the bank to the other counts too, and the three stretches there are looked at as one
    assert road["model_acft"] == pytest.approx(road["ground_acft"], rel=0.002) and road["most_at"] != ["7500", "7000"]
    assert of(800.0, many=9, built=(3,))["most_at"] == ["8000", "6500"]

    def ask(room, keeps=0.5, flood="", own=False):
        c = wave_1d(**({"room": room} if room else {}))
        c.known.update(flood=flood, suggested={"xs_spacing_ft": 200.0} if own else {})
        c.along["q_peak"] = np.linspace(9000.0, 9000.0 * keeps, len(c.along["q_peak"]))
        assert signs(c)["sections.room"] == pytest.approx(np.log(room["model_acft"] / room["ground_acft"])) if room else np.isnan(signs(c)["sections.room"])
        return {f.id: f for f in checks.examine(c)}.get("room_between")

    f = ask(q)
    assert f.severity == "check" and "18% more" in f.says and "smaller and later it comes farther down, here by up to about 12%" in f.says and "river stations" in f.says
    f = ask(q, keeps=0.9)  # a flood that hardly fades on its way
    assert f.severity == "note" and "here by up to about 1.9%" in f.says and "here by less than 1%" in ask(q, keeps=1.0).says
    mine = ask(q, flood="sunny_day", own=True)  # one geometry for all floods, fitted to the largest: nothing that a user could decide
    assert mine.severity == "note" and "OpenEAP fits the lengths to the design flood" in mine.says and ask(q, flood="sdf", own=True).severity == ask(q, flood="sunny_day").severity == "check"
    assert ask(None) is None and ask(of(560.0)) is None and "less" in ask(of(300.0)).says
