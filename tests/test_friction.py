"""What HEC-RAS's 1D finite volume solver makes of friction, held against the table that HEC-RAS shows for each cross section."""

from types import SimpleNamespace

import numpy as np
import pytest

from openeap.expert import friction
from openeap.expert.case import FT, Case, _friction

COLS = ["Elevation", *(f"{k} {side}" for k in ("Area", "Conv", "WP", "Mann N") for side in friction.SIDES)]


def table(bed: float = 0.0, flat: float = 600.0, ft: float = 1.0) -> np.ndarray:
    """A channel 40 ft wide, beside it a shelf of 200 ft at 2 ft (n 0.06) and a flat at 10 ft (n 0.1), as HEC-RAS writes its table. ft: the length of a foot in the table's unit."""
    k, rows = 1.486 if ft == 1.0 else 1.0, []
    for h in np.arange(0.0, 20.01, 0.25):
        pieces = {"LOB": [], "Chan": [(40.0 * h, 40.0 + 2 * h, 0.045)], "ROB": [(200.0 * max(h - 2.0, 0.0), 208.0, 0.06), (flat * max(h - 10.0, 0.0), flat + 6.0, 0.1)]}
        row = {"Elevation": (bed + h) * ft}
        for side, p in pieces.items():
            p = [(a * ft**2, w * ft, n) for a, w, n in p if a > 0]
            each = [k * a ** (5 / 3) / w ** (2 / 3) / n for a, w, n in p]
            row |= {f"Area {side}": sum(a for a, _, _ in p), f"WP {side}": sum(w for _, w, _ in p), f"Conv {side}": sum(each),
                    f"Mann N {side}": sum(q * n for q, (_, _, n) in zip(each, p)) / sum(each) if p else 0.0}
        rows.append([row[c] for c in COLS])
    return np.array(rows)


def test_a_flat_under_shallow_water_slows_the_whole_side_in_the_solver_and_not_in_the_table():
    z, shown, solver = friction.carried(table(), COLS)
    assert (np.diff(shown) > 0).all() and solver[z <= 10.0] == pytest.approx(shown[z <= 10.0])  # one piece on each side: the same
    at = lambda h: int(np.abs(z - h).argmin())  # noqa: E731
    assert solver[at(10.5)] < 0.8 * solver[at(10.0)] and solver[at(20.0)] > 0.9 * shown[at(20.0)]
    low, high = friction.fold(z, solver, 18.0)
    assert low < 8.5 and 10.0 < high < 11.5 and np.interp(low, z, solver) == pytest.approx(np.interp(high, z, solver), rel=0.03)
    assert np.ptp(friction.fold(z, solver, 9.0)) == 0 and np.ptp(friction.fold(z, shown, 18.0)) == 0  # the flood stays below the flat; the table never falls
    assert friction.fold(z, solver, 10.1)[1] == 10.1 and friction.carried(table()[:, :4], COLS[:4]) is None


def reach(top: float = 11.0, sections: int = 12, slope: float = 0.002, gap: float = 500.0):
    """An even valley in which the water stands at the solver's own normal depth."""
    bed = slope * gap * np.arange(sections - 1, -1, -1)
    tables = [friction.carried(table(b), COLS) for b in bed]
    z, shown, solver = tables[-1]
    flow = np.interp(top, z, solver) * slope**0.5
    return tables, bed + top, np.full(sections, flow), np.full(sections, gap), np.zeros(sections - 1, bool), top - np.interp(np.interp(top, z, solver), shown, z)


def test_how_much_too_high_the_water_stands_follows_from_the_table_and_ends_at_a_road():
    tables, top, flow, gap, across, more = reach()
    assert more > 0.4
    assert friction.too_high(tables, top, flow, gap, across, normal=True) == pytest.approx(more, abs=0.05)
    known = friction.too_high(tables, top, flow, gap, across, normal=False)  # a known level at the lower end: nothing there, more with every section
    assert known[-1] == 0 and (np.diff(known) < 1e-6).all() and known[0] > 0.6 * more
    across[5], top[:6] = True, top[:6] + 3.0  # a road that holds back 3 ft: it rules the level above it
    held = friction.too_high(tables, top, flow, gap, across, normal=True)
    assert held[6:] == pytest.approx(more, abs=0.05) and held[5] == 0
    top[:6] -= 2.5  # a road that lies under water: what is below it reaches past it
    assert friction.too_high(tables, top, flow, gap, across, normal=True)[5] == pytest.approx(more, abs=0.05)


def looked_at(tmp_path, ft: float = 1.0, solver: str = "Finite Volume", tables: str = "Property Tables") -> Case:
    """The case that is read from a result file with the property tables of an even valley. ft: the length of a foot in the file's unit. tables: what this version of HEC-RAS calls them."""
    import h5py

    _, top, flow, gap, across, _ = reach()
    bed = top - 11.0
    with h5py.File(tmp_path / f"r{ft:.2f}.hdf", "w") as f:
        g, rows = f.create_group(f"Geometry/Cross Sections/{tables}"), [table(b, ft=ft) for b in bed]
        g["XSEC Info"] = np.array([[len(rows[0]) * i, len(rows[0])] for i in range(len(rows))])
        v = g.create_dataset("XSEC Value", data=np.vstack(rows))
        v.attrs["Variables"] = np.array([[c.encode()] for c in COLS])
        c = Case(kind="1d", plan={"method_1d": solver.lower()}, ends={"normal_depth_slopes": [0.002]})
        _friction(SimpleNamespace(f=f, c=c, si=ft != 1.0, ft=1 / ft, cfs=1 / ft**3, river=SimpleNamespace(keep=range(len(rows)), top=top, peak=flow, gap=gap, across=across)))
    return c


def test_the_measure_is_the_same_in_feet_and_in_metres_and_only_for_the_finite_volume_solver(tmp_path):
    a, b = looked_at(tmp_path), looked_at(tmp_path, ft=FT)
    assert a.along["path_high"] == pytest.approx(reach()[-1], abs=0.05) and a.along["path_carries"].max() < 0.95
    c = looked_at(tmp_path, tables="Hyd Property Tables")  # HEC-RAS 6.2: the check kept silent there
    for k in ("path_high", "path_carries", "path_fold"):
        assert b.along[k] == pytest.approx(a.along[k], rel=0.02, abs=0.02) and c.along[k] == pytest.approx(a.along[k])
    assert not looked_at(tmp_path, solver="Finite Difference").along


def said(high, less=None, fold=None, swings: bool = False) -> dict:
    """The findings about a flood in an even valley, with this much too high a level at each section."""
    from openeap.expert import checks

    t, s = np.arange(0.0, 12.01, 1 / 60), np.arange(0.0, 15001.0, 500.0)
    bed, one = 600.0 - s / 500, np.ones(31)
    c = Case(kind="1d", t=t, s=s)
    c.flow = np.column_stack([20000.0 * np.exp(-(((t - 2.0 - x / 14400) / 1.0) ** 2)) + 50.0 for x in s])
    if swings:
        c.flow[:, 25] += 4000.0 * np.sin(2 * np.pi * t / 0.1) * ((t > 2) & (t < 5))
    c.level = bed + 5.0 + c.flow / 2000
    c.series.update(dam_flow=c.flow[:, 0], out_flow=c.flow[:, -1])
    c.dam.update(breach=True)
    c.along.update(bed=bed, top=c.level.max(axis=0), q_peak=c.flow.max(axis=0), t_peak=t[c.flow.argmax(axis=0)], t_top=t[c.level.argmax(axis=0)], area=3000.0 * one, width=400.0 * one, n=0.05 * one, path_s=s, path_bed=bed,
                   path_top=c.level.max(axis=0), path_high=np.asarray(high, float), path_carries=one if less is None else less, path_fold=np.column_stack([one, one]) if fold is None else fold)
    c.mesh.update(path_rs=[f"{15000 - x:.0f}" for x in s], stations=[f"{15000 - x:.0f}" for x in s])
    c.known = {"flood": "sdf", "dam": {"crest_ft": 650.0, "bed_ft": 600.0, "height_ft": 50.0}}
    return {f.id: f for f in checks.examine(c)}


def test_water_that_stands_too_high_through_the_solver_is_named_with_its_place_and_its_two_levels():
    here = np.arange(31) == 25
    less, fold = np.where(here, 0.7, 0.97), np.where(here[:, None], [[571.0, 573.5]], [[1.0, 1.0]])
    f = said(1.8 * here, less)["friction_1d"]
    assert f.severity == "check" and "1.8 ft too high" in f.says and "30% less there" in f.says and "river station 2500" in f.says and "1 of 31" in f.says and "same flow" not in f.says
    assert f.places[0].mile == pytest.approx(12500 / 5280, abs=0.01) and said(1.2 * here)["friction_1d"].severity == "note" and "friction_1d" not in said(0.9 * here)
    assert said(1.2 * (np.arange(31) > 20), less)["friction_1d"].severity == "check"
    two = said(1.8 * here, less, fold)["friction_1d"].says
    assert "571.0 ft and at 573.5 ft" in two and "It does" not in two


def test_water_that_starts_from_rest_below_a_dam_is_named_where_a_short_stretch_meets_a_long_one():
    """HEC-RAS 6.6 in a channel with a weir, normal depth 9.1 ft: 12.7 ft right below it with 22 and then 322 ft, 9.9 ft with 200 and then 322 ft, 9.1 ft with the finite difference solver."""
    from openeap.expert import checks

    def ask(*places) -> dict:
        rows = [{"rs": str(9000 - s), "s_ft": float(s), "lost_ft": lost, "rest_ft": friction.from_rest(across, on, v, 5.0), "head_ft": v ** 2 / 64.4, "across_ft": across, "on_ft": on, "deep_ft": deep, "dam": s == 0}
                for s, across, on, v, lost, deep in places]
        c = Case(kind="1d", plan={"method_1d": "finite volume"}, along={"path_s": np.arange(10) * 500.0}, mesh={"path_rs": [str(9000 - 500 * i) for i in range(10)], "from_rest": rows})
        return {f.id: f for f in checks.from_rest(checks.Exam(c, {}))}

    f = ask((0, 22.0, 322.0, 3.9, 3.3, 12.7))["start_from_rest"]
    assert f.severity == "check" and "Right below the dam, at river station 9000" in f.says and "2.8 ft too high" in f.says and "22 ft across" in f.says and "322 ft as well" in f.says and "breach" in f.says
    assert not ask((0, 22.0, 22.0, 5.5, 0.9, 9.1)) and not ask((0, 200.0, 322.0, 5.5, 0.7, 9.9)), "stretches of about one length"
    assert not ask((0, 22.0, 322.0, 3.9, 0.1, 9.1)), "the finite difference solver loses no more than friction takes"
    two = ask((0, 22.0, 322.0, 2.6, 1.3, 9.0), (1500, 34.0, 300.0, 3.6, 1.6, 9.0))["start_from_rest"]
    assert two.severity == "note" and "Right below a structure, at river station 7500" in two.says and "at 1 more place below" in two.says and "breach" not in two.says and two.places[0].mile == pytest.approx(1500 / 5280, abs=0.01)


def test_two_loss_coefficients_that_differ_are_named_because_the_solver_swaps_them():
    """Four runs of a model in Illinois: 0.5 for an expansion raised the water at a contraction, 0.5 for a contraction did nothing there."""
    from openeap.expert import checks
    from openeap.expert.case import _losses

    def ask(narrows, widens, solver="finite volume"):
        c = Case(kind="1d", plan={"method_1d": solver}, along={"path_s": np.arange(4) * 500.0}, mesh={"path_rs": ["1500", "1000", "500", "0"]})
        _losses(c, np.array(list(zip(narrows, widens)), dtype=[("Contr (USF)", "f4"), ("Expan (USF)", "f4")]), range(4))
        return next(checks.losses(checks.Exam(c, {})), None)

    f = ask([0.1, 0.1, 0.0, 0.0], [0.3, 0.5, 0.05, 0.0])
    assert f.severity == "note" and "At 2 of 4 cross sections" in f.says and "0.1 for a contraction and 0.5 for an expansion 0.09 miles below the dam (river station 1000)" in f.says
    assert ask([0.8] * 4, [0.8] * 4) is None and ask([0.0] * 4, [0.0] * 4) is None and ask([0.1] * 4, [0.3] * 4, "finite difference") is None


def test_a_flow_that_jumps_between_the_two_levels_is_one_finding_and_not_two():
    here = np.arange(31) == 25
    less, fold = np.where(here, 0.7, 0.97), np.where(here[:, None], [[571.0, 573.5]], [[1.0, 1.0]])
    alone = said(0.0 * here, swings=True)
    assert "oscillation" in alone and "same flow" not in alone["oscillation"].says and "friction_1d" not in alone
    assert "571.0 ft and at 573.5 ft" in said(0.4 * here, less, fold, swings=True)["oscillation"].says
    both = said(1.8 * here, less, fold, swings=True)
    assert "oscillation" not in both and "It does" in both["friction_1d"].says
