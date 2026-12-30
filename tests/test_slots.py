"""Slots at steep falls of the riverbed (slots.py, bug 360)."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from openeap.hec import ras1d_files, slots
from openeap.hec import their_friction as TF

from test_their_friction import in_the_model, valley


@pytest.mark.parametrize("upper, lower, beds, written", [
    (995.96, 988.01, (990.59, 990.58, 985.12), 993.23), (959.11, 956.40, (958.15, 957.12, 955.07), 958.09), (833.64, 827.90, (828.71, 825.92, 819.59), 832.60), (822.07, 817.13, (820.08, 813.78, 808.07), 822.12),
    (776.82, 772.46, (772.05, 768.70, 764.21), 777.09), (256.17, 241.46, (253.70, 243.70, 229.70), 249.25), (274.41, 263.08, (271.70, 263.70, 253.70), 269.78), (166.96, 157.21, (166.00, 155.39, 144.01), 163.01)])
def test_the_level_that_hec_ras_takes_at_a_steep_fall(upper, lower, beds, written):
    """HEC-RAS 6.6's own results at FEMA's cross sections in Kansas, Iowa and New York (KS02524, IA01365, NY00767)."""
    assert slots.at_section(upper, lower, beds) == pytest.approx(written, abs=0.015)


def test_and_everywhere_else():
    """The higher one of the two cells beside it."""
    assert slots.at_section(110.0, 109.0, (100.0, 99.0, 98.0)) == 110.0
    assert slots.at_section(110.0, 110.2, (100.0, 99.0, 90.0)) == 110.2
    assert slots.at_section(110.0, 109.0, (98.0, 99.0, 100.0)) == 110.0


def creek(beds, after=(), level=8.0):
    """Sections of the test valley 500 ft apart, the lowest one last, and the level of a flood in them."""
    out = [in_the_model(replace(valley(), rs=str(100 - i), z=valley().z + b), 500.0 * i, (250.0, 500.0, 250.0)) for i, b in enumerate(beds)]
    for i in after:
        out[i].theirs = replace(out[i].theirs, after=[["Type RM Length L Ch R = 3 ,1,,,"]])
    return out, [b + level for b in beds]


def as_it_takes_it(out, top):
    """How much lower than the flood itself HEC-RAS has the level at each section but the first and the last."""
    bed = [float(x.theirs.ground()[1].min()) for x in out]
    return [top[i] - slots.at_section(top[i], top[i + 1], tuple(bed[i - 1:i + 2])) for i in range(1, len(out) - 1)]


def test_with_its_slots_a_river_has_the_right_level_everywhere():
    out, top = creek([140.0, 139.0, 124.0, 121.0, 120.5, 120.0])
    assert as_it_takes_it(out, top) == pytest.approx([5.87, 0.0, 0.0, 0.0], abs=0.01)
    slots.cut(out, top)
    assert as_it_takes_it(out, top) == pytest.approx([0.0] * 4)
    assert [x.theirs.slot is None for x in out] == [True, False, True, True, True, True]
    sta, z = out[1].theirs.ground()
    assert z.min() == out[1].theirs.slot[1] < 132.0 and sta[z == z.min()].tolist() == pytest.approx([499.8, 499.9])  # as wide as nothing, left of the channel
    assert out[1].z.min() == 139.0 and out[1].theirs.z.min() == 139.0  # the river's own bed stays what it is for everything else


def test_a_slot_makes_the_bed_above_it_fall_farther():
    """So the section above it can need one that would do without it."""
    out, top = creek([140.0, 139.0, 137.0, 122.0, 120.0])
    slots.cut(out, top)
    deep = [None if x.theirs.slot is None else round(float(x.theirs.z.min()) - x.theirs.slot[1], 1) for x in out]
    assert deep[0] is None and deep[3:] == [None, None] and 7.0 < deep[2] < 10.0 and 0.0 < deep[1] < deep[2]
    assert as_it_takes_it(out, top) == pytest.approx([0.0] * 3)


def test_where_there_is_none():
    """Where the bed falls gently, where nobody knows the flood's level, at cross sections of our own, and right above a bridge, which stands in the ground of that section."""
    for beds, after, top in (([103.0, 102.0, 101.0, 100.0], (), None), ([140.0, 139.0, 124.0, 123.0], (1,), None), ([140.0, 139.0, 124.0, 123.0], (), [None] * 4)):
        out, level = creek(beds, after)
        slots.cut(out, top or level)
        assert all(x.theirs.slot is None for x in out)
    out, top = creek([140.0, 139.0, 124.0, 123.0])
    out[1].theirs = None
    slots.cut(out, top)
    assert all(x.theirs is None or x.theirs.slot is None for x in out)


LEFT, FAR = "Levee=-1,500,20,0,,,,", "Levee=-1,450,20,0,,,,"
BLOCKED = ["#Block Obstruct= 1 ,-1 ", "     600     700      20", "       F"]


@pytest.mark.parametrize("body, banks, at", [([], (500.0, 600.0), 499.8), ([LEFT], (500.0, 600.0), 600.1), ([FAR], (500.0, 600.0), 499.8), ([LEFT, *BLOCKED], (500.0, 600.0), 519.95), ([], (0.0, 600.0), 600.1),
                                             ([], (0.0, 1100.0), 519.95)])
def test_the_place_of_a_slot(body, banks, at):
    """Beside the channel, where the water gets to it: not outside a levee, not in blocked ground. Else at the lowest point of the channel."""
    x = valley(body=body, banks=banks).with_slot(-7.0)
    assert x.slot == (pytest.approx(at), -7.0)
    sta, z = x.ground()
    assert len(x.sta) + 3 <= len(sta) <= len(x.sta) + 4 and (np.diff(sta) >= 0).all() and z.min() == -7.0
    assert np.interp([100.0, 450.0, 530.0, 700.0], sta, z) == pytest.approx(np.interp([100.0, 450.0, 530.0, 700.0], x.sta, x.z))


def test_a_section_with_all_the_points_that_hec_ras_takes():
    """It refuses 501 of them, and one in Iowa had 500."""
    sta = np.linspace(0.0, 1100.0, 500)
    x = replace(valley(), sta=sta, z=np.interp(sta, valley().sta, valley().z)).with_slot(-7.0)
    assert len(x.ground()[0]) <= 500 and x.z == pytest.approx(np.interp(x.sta, valley().sta, valley().z), abs=0.5)


def test_what_a_slot_changes_for_the_water():
    """Next to nothing: the channel carries as much as before."""
    x, with_one = (TF.parts(q, 15.0) for q in (valley(), valley().with_slot(-10.0)))
    assert with_one.area - x.area == pytest.approx([2.0, 0.0, 0.0], abs=0.01)
    assert with_one.volume[1:] == pytest.approx(x.volume[1:]) and 0.9 < with_one.volume[0] / x.volume[0] < 1.0


def test_in_the_file_for_hec_ras():
    """Its tables begin where they did, a tenth of a foot over the bed."""
    out, top = creek([140.0, 139.0, 124.0, 120.0])
    slots.cut(out, top)
    x = out[1]
    x.rs = "2000"
    lines = ras1d_files._their_section(x, SimpleNamespace(htab_ft=0.5), "now", {})
    assert f"#Sta/Elev= {len(x.theirs.sta) + 4} " in lines and any(f"{x.theirs.slot[1]:g}" in y for y in lines)
    assert next(y for y in lines if y.startswith("XS HTab")).startswith("XS HTab Starting El and Incr=139.10")


def test_the_section_says_so_itself():
    """In HEC-RAS's own description of it, below the study's one."""
    x = creek([140.0, 139.0, 124.0, 120.0])[0][1]
    first = lambda: ras1d_files._their_section(x, SimpleNamespace(htab_ft=0.5), "now", {})[1:]  # noqa: E731
    assert first()[0].startswith("XS GIS Cut Line")
    x.theirs = x.theirs.with_slot(130.0)
    assert first()[:4] == ["BEGIN DESCRIPTION:", "OpenEAP: the slot at station 499.8 is no ground. It keeps the level right above a steep fall of the bed.", "That is for the 1D finite volume solver.", "END DESCRIPTION:"]
    x.theirs = replace(x.theirs, body=["BEGIN DESCRIPTION:", "Section A", "END DESCRIPTION:"], own_n=x.theirs.n, n_by=(0.9, 1.0, 1.234))
    assert first()[:4] == ["BEGIN DESCRIPTION:", "Section A", "OpenEAP: Manning's n is 0.90, 1.00 and 1.23 times the study's left of the channel, in it and right of it.",
                           "OpenEAP: the slot at station 499.8 is no ground. It keeps the level right above a steep fall of the bed."]
    assert first()[4:6] == ["Both are for the 1D finite volume solver.", "END DESCRIPTION:"]


def test_the_checks_dont_take_it_for_ground():
    """They read a finished model's cross sections out of HEC-RAS's results."""
    x = valley()
    ground = np.column_stack([x.sta, x.z]).astype("f4")
    assert slots.without(ground) is ground
    a = slots.without(np.column_stack(x.with_slot(-7.0).ground()).astype("f4"))
    assert a[:, 1].min() == 0.0 and np.interp(np.arange(0.0, 1100.0, 7.0), *a.T) == pytest.approx(np.interp(np.arange(0.0, 1100.0, 7.0), x.sta, x.z), abs=1e-3)
    trench = np.array([(0.0, 40.0), (10.0, 10.0), (10.0, 0.0), (14.0, 0.0), (14.0, 10.0), (30.0, 40.0)])
    assert slots.without(trench) is trench  # a real one, 4 ft wide


def test_a_bridge_above_a_section_with_a_slot():
    """HEC-RAS takes the section below a bridge for the inside of it, too. That stays as the study has it, with its own roughness (bug 359)."""
    deck = ["Type RM Length L Ch R = 3 ,1,,,", "Bridge Culvert--1,0,-1,-1, 0 ", "BC Design=,, 0 ,, 0 ,,,,,"]
    q = valley()
    assert ras1d_files._own_inside(deck, q) == deck
    slot, rough = q.with_slot(-5.0), replace(q, n=[(0.0, 0.2), (500.0, 0.05), (600.0, 0.2)], own_n=q.n)
    for x in (slot, rough):
        got = ras1d_files._own_inside(deck, x)
        i = got.index("BR D #Sta/Elev= 8 ")
        assert got[:2] == deck[:2] and got[-1] == deck[-1] and got[-2] == "BR D Banks=500,600"
        assert "-5" not in "".join(got[i + 1:i + 3]) and list(map(float, got[got.index("BR D #Mann= 3 ") + 1].split())) == [0.0, 0.1, 500.0, 0.04, 600.0, 0.1]
    own = [*deck[:2], "BR D #Sta/Elev= 2 ", "       0      10    1100      10", deck[2]]
    assert ras1d_files._own_inside(own, rough) == own  # the study's file has an inside of its own there
    far = [(x + 7641.471, y) for x, y in q.n]  # HEC-RAS refuses a bank that is not one of the stations, to the last digit
    got = ras1d_files._own_inside(deck, replace(q, sta=q.sta + 7641.471, banks=(8141.471, 8241.471), n=[(x, 2 * y) for x, y in far], own_n=far))
    i = got.index("BR D #Sta/Elev= 8 ")
    written = [y[k:k + 8].strip() for y in got[i + 1:i + 3] for k in range(0, len(y), 16)]
    assert got[-2] == "BR D Banks=8141.471,8241.471" and {"8141.471", "8241.471"} <= set(written)
    up, low = creek([140.0, 139.0, 138.0])[0][:2]
    up.rs, up.theirs = up.theirs.rs, replace(up.theirs, after=[deck])
    inside = lambda: "BR D Banks=500,600" in ras1d_files._their_section(up, SimpleNamespace(htab_ft=0.5), "now", {}, below=low)  # noqa: E731
    assert not inside()
    low.theirs = low.theirs.with_slot(130.0)
    assert inside()
    # the section above a bridge is the inside on that side to HEC-RAS, and has another roughness where the solver of a dam failure holds the water too high there (bug 380). That side stands first in the file
    both = ras1d_files._own_inside(ras1d_files._own_inside(deck, rough, "U"), slot)
    assert [y.split("=")[0] for y in both if y.startswith("BR ")] == [f"BR {side} {what}" for side in "UD" for what in ("#Sta/Elev", "#Mann", "Banks")]
    assert both == ras1d_files._own_inside(ras1d_files._own_inside(deck, slot), rough, "U") == ras1d_files._own_inside(both, rough, "U")
    inside_above = lambda: "BR U Banks=500,600" in ras1d_files._their_section(up, SimpleNamespace(htab_ft=0.5), "now", {}, below=low)  # noqa: E731
    assert not inside_above()
    up.theirs = replace(up.theirs, own_n=up.theirs.n)
    assert inside_above() and inside()
