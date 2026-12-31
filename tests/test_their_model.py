"""FEMA's own HEC-RAS geometry read, placed on the river and written again."""

import json
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from openeap.hec import fema_check, ras1d, ras1d_files, ras1d_run, road_tables, their_friction
from openeap.hec import their_model as T
from openeap.hec.hms_model import HecError
from openeap.hec.ras1d import Section
from openeap.hec.ras1d_files import _their_section
from openeap.hec.ras_scene import folder


class Scene:
    htab_ft = 0.5


def xs(rs, y, lengths="100,100,100", more=()):
    cut = "".join(f"{v:16.4f}" for v in (0.0, y, 200.0, y))
    ground = "".join(f"{v:8g}" for v in (1000, 110, 1080, 105, 1100, 100, 1120, 105, 1200, 110))
    return [f"Type RM Length L Ch R = 1 ,{rs:<8},{lengths}", "BEGIN DESCRIPTION:", f"Section {rs}", "END DESCRIPTION:", "XS GIS Cut Line=2", cut, "Node Last Edited Time=x", "#Sta/Elev= 5 ", ground,
            "#Mann= 3 , 0 , 0 ", "".join(f"{v:8g}" for v in (1000, 0.08, 0, 1080, 0.04, 0, 1120, 0.08, 0)), "Bank Sta=1080,1120", *more, "XS HTab Starting El and Incr=1,1, 20 ", "Exp/Cntr=0.3,0.1", ""]


BRIDGE = ["Type RM Length L Ch R = 3 ,250     ,,,", "Bridge Culvert--1,0,-1,-1, 0 ", "    1000    1200", "     112     112", " " * 16, "BR Coef=-1 ", "BC HTab HWMax=3", ""]
SIDE = ["Type RM Length L Ch R = 6 ,190     ,,,", "Lateral Weir Pos= 3 ", "Lateral Weir HW RS Station=200     ,0", "Lateral Weir HW RS Station=150     ,12", "Lateral Weir HW RS Station=100     ,90", ""]


@pytest.fixture()
def model(tmp_path):
    f = tmp_path / "a.g01"
    text = ["Geom Title=x", "", "River Reach=Creek           ,Main            ", *xs("300", 900.0), *BRIDGE, *xs("200", 800.0, more=["#XS Ineff= 1 , 0 ", "    1000    1080     107", "Permanent Ineff=", "       F"]), *SIDE,
            *xs("100", 700.0, "0,0,0"), "Storage Area=none"]
    f.write_bytes("\r\n".join(text).encode())
    return f


def test_read(model):
    (r,) = T.read(model)
    a, b, c = r.sections
    assert (r.river, r.reach, [x.rs for x in r.sections]) == ("Creek", "Main", ["300", "200", "100"])
    assert a.lengths == (100, 100, 100) and a.banks == (1080, 1120) and a.n[1] == (1080, 0.04) and a.z.min() == 100
    assert " " * 16 in a.after[0] and not any("HTab" in y for y in a.after[0])  # the blank low chord stays, the study's table goes
    assert T.beside(b.aside[0]) == {"200", "100"}  # 150 is not in the file any more
    assert not c.after and not any("Storage" in y for y in c.body)


def test_a_bridge_gets_the_table_that_the_model_gives_and_none_of_the_studys(model):
    """A study below a dam in Nevada (NV00147) has the tables of two bridges in its file, made for its own floods. OpenEAP does not use them: the only ones that it gives HEC-RAS are HEC-RAS's own without a wrong level."""
    from openeap.hec.ras1d_files import structures
    from openeap.hec.road_tables import Given

    theirs = ["BC HTab HWMax=3", "BC Use User HTab Curves=-1", "BC User HTab FreeFlow(D)= 2 ", f"{0:16}{99:16}{500:16}{111:16}", "BC User HTab Sub Curve(D)= 1 ", f"{0:16}{101:16}"]
    one = "\r\n".join(BRIDGE)
    model.write_bytes(model.read_bytes().decode().replace(one, one + one.replace(",250 ", ",240 ")).replace("BC HTab HWMax=3", "\r\n".join(theirs)).encode())  # two openings in one road
    a = T.read(model)[0].sections[0]
    s = T._as_ours(0.0, a, np.array([100.0, 900.0]), 500.0)
    s.rs, s.lengths = "20", (100.0,) * 3
    assert structures(s) == ["19", "18"]

    def written(*given):
        s.table = (120.0, 1000.0, *given)
        return ["Type RM" + y for y in "\n".join(_their_section(s, Scene(), "now", {"200": "10"})).split("\nType RM")[1:]]

    plain, own = written(), Given("18", ((0.0, 100.0), (900.0, 113.5)), (((0.0, 105.0), (900.0, 113.75)),))
    assert len(plain) == 2 and not any("Use User" in y for y in plain) and all("BC HTab HWMax=120.0\nBC HTab MaxFlow=1000" in y for y in plain)  # without the switch the study's numbers count for nothing
    first, second = written(own)
    assert first == plain[0] and second.endswith("BC HTab MaxFlow=1000\n" + "\n".join(own.lines()) + "\n") and second.count("BC User HTab") == 2 and "112     112" in second


def test_water_over_a_bank_leads_only_to_sections_that_are_there(model):
    """Studies in Montana (Crane Creek) and Utah (Lake Creek): the water over the bank goes into a side channel that our model does not have, and HEC-RAS refused the data."""
    def written(end, *more):
        t = model.read_bytes().replace(b"Lateral Weir Pos= 3 ", "\r\n".join(["Lateral Weir Pos= 3 ", f"Lateral Weir End={end}", "Lateral Weir TW Multiple XS=-1", *more]).encode())
        (f := model.with_name("b.g01")).write_bytes(t)
        b = T.read(f)[0].sections[1]
        s = T._as_ours(0.0, b, np.array([100.0, 800.0]), 500.0)
        s.rs, s.lengths = "20", (100.0,) * 3
        return [y for y in _their_section(s, Scene(), "now", {"200": "20", "100": "5"}) if y.startswith(("Lateral Weir End", "Lateral Weir TW"))]

    out = "Lateral Weir End=" + ",".join((" " * 16, " " * 16, " " * 8, " " * 16))
    assert written("Creek           ,Split           ,100     ,                ", "Lateral Weir TW RS Station=100     ,0") == [out, "Lateral Weir TW Multiple XS=0"]
    assert written("                ,                ,        ,Pond            ") == [out, "Lateral Weir TW Multiple XS=0"]
    assert written("Creek           ,Main            ,999     ,                ") == [out, "Lateral Weir TW Multiple XS=0"]  # further up or down than our model goes
    same = written("Creek           ,Main            ,100     ,                ", "Lateral Weir TW RS Station=100     ,0", "Lateral Weir TW RS Station=999     ,7")
    assert same == ["Lateral Weir End=River           ,Below dam       ,5       ,                ", "Lateral Weir TW Multiple XS=-1", "Lateral Weir TW RS Station=5,0"]


def test_the_sections_meet_a_weir_along_the_bank_where_they_do_in_the_study(model):
    """The Humboldt River below a dam in Nevada (NV00147): FEMA's file leaves it to HEC-RAS where the sections meet the weir, and with one of them made longer it refused the geometry."""
    def met(*lines, old=()):
        t = model.read_bytes().replace("\r\n".join(SIDE[2:-1]).encode(), "\r\n".join([*lines, *old, "LW Div RC= 0 ,False,,"]).encode())
        (f := model.with_name("b.g01")).write_bytes(t)
        return T.read(f)[0].sections[1].aside[0]

    def crest(to):
        return ["Lateral Weir Distance=2", "Lateral Weir SE= 2 ", f"{0:8g}{100:8g}{to:8g}{100:8g}"]

    drawn = ["Lateral Weir Centerline= 2 ", "".join(f"{v:16.4f}" for v in (203.0, 798.0, 203.0, 704.0))]
    hand = "Lateral Weir HW RS User Defined=-1"
    by_map = met(*crest(94), *drawn)
    assert by_map == [SIDE[0], SIDE[1], *crest(94), hand, "Lateral Weir HW RS Station=200     ,-2.00", "Lateral Weir HW RS Station=100     ,99.00", "LW Div RC= 0 ,False,,"]  # 3 ft across and 4 ft on from the weir's end
    assert T.beside(by_map) == {"200", "100"}
    assert met(*crest(94))[5:8] == [hand, "Lateral Weir HW RS Station=200     ,-2.00", "Lateral Weir HW RS Station=100     ,98.00"]  # without a line on the map: 100 ft from section to section
    assert met(*crest(94), old=["Lateral Weir HW RS Station=300     ,0"]) == met(*crest(94))  # HEC-RAS doesn't look at stations that nobody typed
    typed = [hand, "Lateral Weir HW RS Station=200     ,0", "Lateral Weir HW RS Station=100     ,97.5"]
    assert met(*crest(94), *drawn, *typed) == [SIDE[0], SIDE[1], *crest(94), *drawn, *typed, "LW Div RC= 0 ,False,,"]
    assert met(*crest(150)) == [SIDE[0], SIDE[1], *crest(150), "LW Div RC= 0 ,False,,"]  # longer than the river in the file: HEC-RAS says so itself
    assert met(*crest(94), "Lateral Weir Centerline= 2 ", "".join(f"{v:16.4f}" for v in (203.0, 704.0, 203.0, 798.0)))[6:8] == ["Lateral Weir HW RS Station=200     ,-2.00", "Lateral Weir HW RS Station=100     ,98.00"]  # drawn up the river


def test_obstructions_that_lie_over_each_other_are_set_apart(tmp_path):
    """FEMA's model of Hurricane Creek (Arkansas): HEC-RAS 6.6 does not compute it, because one obstruction ends 0.09 ft past the beginning of the next."""
    def blocks(*rows):
        f = tmp_path / "x.g01"
        f.write_text("\n".join(["River Reach=Creek           ,Main            ", *xs("300", 900.0, more=[f"#Block Obstruct= {len(rows)} ,-1 ", *("".join(f"{v:8g}" for r in rows[i:i + 3] for v in r) for i in range(0, len(rows), 3))])]))
        body = T.read(f)[0].sections[0].body
        at = next(i for i, x in enumerate(body) if x.startswith("#Block"))
        many = int(body[at].split("=")[1].split(",")[0])
        text = "".join(body[at + 1:at + 1 + -(-many // 3)])
        return [tuple(float(text[k + j:k + j + 8]) for j in (0, 8, 16)) for k in range(0, 24 * many, 24)]

    assert blocks((1000, 1026.09, 109), (1026, 1065, 108)) == [(1000, 1026.09, 109), (1026.09, 1065, 108)]
    assert blocks((1000, 1100, 105), (1020, 1040, 109)) == [(1000, 1020, 105), (1020, 1040, 109), (1040, 1100, 105)]  # one inside the other
    assert blocks((1000, 1050, 107), (1040, 1100, 107)) == [(1000, 1100, 107)]
    assert blocks((1000, 1020, 109), (1020, 1040, 108)) == [(1000, 1020, 109), (1020, 1040, 108)]  # side by side: left as they are


def test_an_obstruction_without_a_level(tmp_path):
    """Niver Creek in Colorado: one number is blank in FEMA's file, and OpenEAP could not read any of it. HEC-RAS lets nothing flow there, however high the water stands."""
    def body(*rows):
        (f := tmp_path / "x.g01").write_text("\n".join(["River Reach=Creek           ,Main            ", *xs("300", 900.0, more=[f"#Block Obstruct= {len(rows)} ,-1 ", "".join(rows)])]))
        (x,) = T.read(f)[0].sections
        at = next(i for i, y in enumerate(x.body) if y.startswith("#Block"))
        return x.body[at:at + 2], [q[:3] for q in x.held_off()]

    blank = "    1010    1020        "
    assert body(blank) == (["#Block Obstruct= 1 ,-1 ", blank], [(1010, 1020, math.inf)])
    lines, held = body("    1000 1026.09     109", "    1026    1065     108", "    1070    1080        ")
    assert lines[0] == "#Block Obstruct= 3 ,-1 " and held == [(1000, 1026.09, 109), (1026.09, 1065, 108), (1070, 1080, math.inf)]
    assert lines[1].endswith("1070.0001080.000        ")  # and it stays blank
    assert body(blank, "                " + " " * 8)[1] == [(1010, 1020, math.inf)]  # a piece without a place is none


def test_what_the_checks_know_of_ground_without_flow(tmp_path):
    """A small flood that stays below the rims of FEMA's own model is asked about only where somebody else marked the ground."""
    from types import SimpleNamespace as NS

    (f := tmp_path / "x.g01").write_text("\n".join(["River Reach=Creek           ,Main            ", *xs("300", 900.0, more=[
        "#XS Ineff= 2 ,-1 ", "".join(f"{v:8g}" for v in (1000, 1040, 906.5, 1160, 1200, 907)), "Permanent Ineff=", "       F       T"]), *xs("200", 899.0, more=["Levee=-1,1020,908,-1,1180,909"])]))
    valley = [NS(rs=x.rs, theirs=x) for x in T.read(f)[0].sections]
    rows = T.as_given(NS(valley=[*valley, NS(rs="1", theirs=None)]))
    assert [q[0] for q in rows] == ["300", "200"] and rows[0][6] == [[1000.0, 1040.0, 906.5], [1160.0, 1200.0, T.NEVER]]  # only water above the rim flows over the second: never all of it
    assert [q[1:] for q in rows[1][6]] == [[1020.0, 908.0], [float(valley[1].theirs.sta[-1]), 909.0]] and rows[1][6][1][0] == 1180.0


@pytest.mark.parametrize("names, one", [
    ("10-yr,50-yr,100-yr,500-yr", [2]), ("PF 1", [0]), ("PF 1,PF 2", []), ("Q50,Q100,Q100 floodway", [1]),
    ("1PAC,Floodway,10PAC,4PAC,2PAC,1PAC_Plus,0.2PAC", [0]), ("10-PCT,4-PCT,2-PCT,1-PCT,0.2-PCT", [3]), ("10,4,2,1,0.2,1+", [3]), ("10pct,04pct,02pct,01pct,01plus,0_2pct", [3]),
    ("10-year,25-year,50-year,1pct_min,100-year,1pct_plu,500-year", [4]), ("100yr-,100yr,100yr+", [1]), ("100minus,Q100,Q100plus,1PCTPLUS", [1]), ("1%_Minus,1%_Plus,1pctminus,100YRPLUS,100YRMINUS,1 % min.", []),  # Utah, Oklahoma, Montana, Kentucky
    ("10% ACE,1% ACE,0.1% ACE", [1]), ("Q_0_1pct,Q_1pct", [1]), (".1,.02,.01,.002", [2]), ("Base Flood,Floodway", [0]),
    ("1,2,5,10,25,50", []), ("1,2,3,4", [])])  # years, and numbers of profiles
def test_the_names_of_the_100_year_flood(names, one):
    assert T.hundred(names.split(",")) == one


def test_flows(model, tmp_path):
    r = T.read(model)
    f = tmp_path / "a.f01"
    f.write_text("Profile Names=10-yr,100-yr,100-yr plus,500-yr\nRiver Rch & RM=Creek           ,Main            ,300     \n     100     200     250     300\n"
                 "River Rch & RM=Creek           ,Main            ,100     \n     110     220     260     330\n")
    q = T.discharges(f, r)
    assert [q[id(x.body)] for x in r[0].sections] == [200, 200, 220]
    f.write_text("Profile Names=PF 1\nRiver Rch & RM=Creek           ,Main            ,300     \n     150\n")
    assert T.discharges(f, r)[id(r[0].sections[2].body)] == 150
    f.write_text("Profile Names=PF 1,PF 2\n")
    with pytest.raises(HecError):
        T.discharges(f, r)


@pytest.mark.parametrize("many, at, runs", [  # what HEC-RAS 6.6 did in trial runs: from how many sections in a row, the uppermost first, it took which entry of the file
    (5, [0, 2, 4], [(0, 2), (1, 2), (2, 1)]),  # in the river's order: the one at the section or the next one above
    (44, [0, 2, 8, 10, 12, 13, 14, 15, *range(18, 35), 36, 37, 38, 40, 41, 42, 1, 16, 17, 4, 35, 39, 43, 7, 5, 3, 6, 9, 11], [(0, 2), (1, 3), (34, 30), (35, 4), (36, 4), (37, 1)]),  # FEMA's own file at IA01341
    (44, [0, 1, 2, 3, 4, 6, 5, *range(7, 44)], [(k, 1) for k in range(4)] + [(4, 2), (5, 1)] + [(k, 1) for k in range(7, 44)]),  # two entries changed places
    (44, [0, 40, 17, 23, 34, 2, 30, 16], [(0, 40), (1, 1), (7, 3)]),
    (44, [0, 21, 10, 26, 4, 5, 35, 7, 24, 40], [(0, 11), (2, 14), (8, 15), (9, 4)]),
    (44, [0, 17, 19, 12, 15, 10, 40, 41, 9, 5, 14, 42, 2, 34, 35, 27, 22, 20, 1, 36], [(0, 6), (9, 8), (10, 28), (11, 1), (19, 1)]),
    (44, [0, 25, 38, 12, 14, 11, 13, 39, 6], [(0, 14), (6, 25), (7, 1), (8, 4)]),
    (44, [0, 13, 14, 28, 39, 35, 4, 9, 31, 3, 33, 11, 41, 36, 8, 24, 42, 23, 7, 27, 1, 22, 30, 5, 21, 26, 16, 43, 12, 38, 32, 10, 29, 18, 20, 37, 2, 17, 34, 6], [(0, 13), (1, 1), (2, 3), (26, 26), (27, 1)])])
def test_which_entry_hec_ras_takes_from_a_flow_file_out_of_order(many, at, runs):
    assert T.entry_at(at, many) == [k for k, n in runs for _ in range(n)]


def _reach_of(names):
    return T.TheirReach("Creek", "Main", [T.TheirSection(rs, np.zeros((2, 2)), np.array([0.0, 100.0]), np.array([1.0, 1.0]), (40.0, 60.0), [(0.0, 0.04)], (100.0,) * 3, [rs]) for rs in names], np.zeros((2, 2)))


def test_a_file_of_another_kind_is_named(model, tmp_path):
    """Somebody who brings a river model of their own can pick its unsteady flow file, an empty one or the two files the wrong way round. OpenEAP said that it stopped at a mistake of its own."""
    f, g = tmp_path / "x.f01", tmp_path / "x.g01"
    for wrong in ("Flow Title=storm\nBoundary Location=Creek,Main,300\n", "", model.read_bytes().decode()):
        f.write_text(wrong)
        with pytest.raises(HecError, match="names no profiles, so it is no steady flow file"):
            T.discharges(f, T.read(model))
    for wrong in ("Geom Title=2D\nStorage Area=area,0,0\n", ""):
        g.write_text(wrong)
        with pytest.raises(HecError, match="has no cross sections of a river"):
            T.coordinates(T.read(g), 2965, (-86.0, 40.0), [])


def _flow_file(f, entries):
    f.write_text("Profile Names=PF 1\n" + "".join(f"River Rch & RM=Creek           ,Main            ,{rs:<8}\n{q:8g}\n" for rs, q in entries), encoding="utf-8")
    return f


def test_flows_out_of_order_are_those_that_hec_ras_takes(tmp_path):
    """FEMA's published levels in Iowa came out of HEC-RAS that way. The section keeps what the file names for it, so that the user hears of it."""
    r = _reach_of(["600", "500", "400", "300", "200", "100"])
    q = T.discharges(_flow_file(tmp_path / "a.f01", [("600", 1000), ("300", 3000), ("500", 2000), ("400", 2500)]), [r])
    at = [0, 3, 1, 2]
    assert [q[id(x.body)] for x in r.sections] == [[1000, 3000, 2000, 2500][k] for k in T.entry_at(at, 6)] != [1000, 2000, 2500, 3000, 3000, 3000]
    assert [x.named_cfs for x in r.sections] == [None if q[id(x.body)] == w else w for x, w in zip(r.sections, (1000, 2000, 2500, 3000, 3000, 3000))]
    q = T.discharges(_flow_file(tmp_path / "a.f01", [("600", 1000), ("500", 2000), ("400", 2500), ("300", 3000)]), [r])
    assert [q[id(x.body)] for x in r.sections] == [1000, 2000, 2500, 3000, 3000, 3000] and not any(x.named_cfs for x in r.sections)


def test_a_flow_finds_its_section_under_another_spelling(tmp_path):
    """187 flows of FEMA's have a zero more or less than their section, and in Iowa all 54 of a river lie 0.02 ft beside theirs. They were left out without a word."""
    r = _reach_of(["48901.51", "48574.520", "6442.410", "900", "120.0*", "100"])
    q = T.discharges(_flow_file(tmp_path / "a.f01", [("48901.49", 10), ("48574.5", 20), ("6442.41", 30), ("120", 40)]), [r])
    assert [q[id(x.body)] for x in r.sections] == [10, 20, 30, 30, 40, 40]
    q = T.discharges(_flow_file(tmp_path / "a.f01", [("51000", 10), ("50000", 15), ("7000", 30), ("50", 99)]), [r])  # one above the first section, one between two, one below the last
    assert [q[id(x.body)] for x in r.sections] == [15, 15, 30, 30, 30, 30]
    out_of_order = [("48901.49", 10), ("6442.41", 30), ("48574.5", 20), ("100", 40)]  # HEC-RAS refuses this pair, so the study was not computed with it. FEMA's levels at IA02263 belong to the flows as they are meant
    q = T.discharges(_flow_file(tmp_path / "a.f01", out_of_order), [r])
    assert [q[id(x.body)] for x in r.sections] == [10, 20, 30, 30, 30, 40] and not any(x.named_cfs for x in r.sections)


def test_along_the_river(model):
    r = T.read(model)
    got = T.along(r, np.array([[100.0, 1000.0], [100.0, 850.0], [300.0, 800.5], [300.0, 750.0], [100.0, 720.0], [100.0, 600.0]]))
    assert [x.rs for _, x, _, _ in got] == ["300", "200", "100"]  # the river on the map misses the middle one
    assert [on for *_, on in got] == [True, True, False]
    assert T.along(r, np.array([[100.0, 600.0], [100.0, 1000.0]])) == []  # its sections run up our river: a stream that ours winds along, and not ours


def _reach(name, ys, x0=0.0, x1=200.0, after=()):
    """Sections from bank to bank between x0 and x1, the channel in their middle, one at each y. after: the numbers of those with a bridge below."""
    line = lambda y: np.array([[x0, y], [x1, y]])  # noqa: E731
    lengths = [a - b for a, b in zip(ys, ys[1:])] + [0.0]
    sta, mid = np.array([0.0, (x1 - x0) / 2, x1 - x0]), (x1 - x0) / 2
    return T.TheirReach(name, "1", [T.TheirSection(f"{name}{i}", line(y), sta, np.array([10.0, 0.0, 10.0]), (mid - 10.0, mid + 10.0), [(0.0, 0.05)], (d,) * 3, [], [BRIDGE] if i in after else []) for i, (y, d) in enumerate(zip(ys, lengths))])


def test_only_one_of_two_streams_beside_each_other_is_the_river():
    """In California the way of the flood through a town had a model of its own, and its sections stood among the creek's, one of them right below a bridge: HEC-RAS refused the data."""
    river = np.array([[100.0, 3000.0], [100.0, 0.0]])
    names = lambda *reaches: [(x.rs, bool(x.after), on) for _, x, _, on in T.along(list(reaches), river)]  # noqa: E731
    creek = _reach("creek", [2500.0, 2000.0, 1500.0, 1000.0, 500.0], after=(1,))
    flood_way = _reach("town", [1900.0, 1800.0, 1700.0], -900.0, 150.0)
    whole = [("creek0", False, True), ("creek1", True, True), ("creek2", False, True), ("creek3", False, True), ("creek4", False, False)]
    assert names(creek, flood_way) == names(flood_way, creek) == whole
    # the creek ends in a large river, whose sections reach across it from above its mouth on
    large = _reach("large", [2800.0, 2200.0, 1300.0, 400.0, 100.0], 0.0, 4000.0)
    short = _reach("creek", [2500.0, 2000.0, 1500.0], after=(1,))
    assert [n for n, *_ in names(large, short)] == ["creek0", "creek1", "creek2", "large2", "large3", "large4"]
    assert [on for *_, on in names(large, short)] == [True, True, False, True, True, False]
    # the last section of the one lies below the first of the other: at a mouth the one whose channel is nearer stays, and a bridge does not stand between two streams
    below = _reach("below", [1600.0, 900.0, 300.0], 20.0, 200.0)
    assert names(_reach("creek", [2500.0, 2000.0, 1500.0], after=(1,)), below) == [("creek0", False, True), ("creek1", True, True), ("creek2", False, False), ("below1", False, True), ("below2", False, False)]
    assert names(_reach("creek", [2500.0, 2000.0, 1500.0], -60.0, 220.0, after=(1,)), below) == [("creek0", False, True), ("creek1", False, False), ("below0", False, True), ("below1", False, True), ("below2", False, False)]


def test_ends_go_on(model):
    x = T.read(model)[0].sections[1]
    ground = lambda p: np.where(p[:, 0] < 0, 90.0 - p[:, 0] / 10.0, 108.0)  # noqa: E731
    y = T._outward(x, 115.0, 111.0, ground)
    assert y.body is x.body and y.sta[0] == pytest.approx(1000 - 250) and y.z[0] >= 115
    past = (y.sta < x.sta[0]) | (y.sta > x.sta[-1])
    assert y.z[past].min() == pytest.approx(111.0 + T.SHUT_OVER_FT)  # the study's flood finds no new room
    assert y.n[0][0] == y.sta[0] and (1000, 0.08) in y.n and y.n[-1][0] == 1200


def test_a_section_full_of_points_gets_room_for_its_longer_ends():
    """A study can use all 500 points that HEC-RAS takes. Below IA02944 the left ends of 15 sections of 38 stayed where they were, up to 19 ft under water."""
    sta = np.linspace(0.0, 2000.0, 500).round(2)
    z = 100.0 + np.abs(sta - 1000.0) / 100.0 - 6.0 * (np.abs(sta - 1000.0) < 40.0) + 0.02 * np.sin(sta)
    x = T.TheirSection("1", np.array([[0.0, 0.0], [2000.0, 0.0]]), sta, z, (float(sta[239]), float(sta[260])), [(0.0, 0.08)], (100.0,) * 3, ["#Block Obstruct= 1 ,-1 "])
    y = T._outward(x, 125.0, 0.0, lambda p: 110.0 + np.maximum(-p[:, 0], p[:, 0] - 2000.0) / 20.0 + 2.0 * np.sin(p[:, 0] / 90.0))
    assert y.z[0] >= 125.0 and y.z[-1] >= 125.0 and len(y.sta) <= T.MOST_POINTS - 4
    assert set(x.banks) <= set(y.sta) and {0.0, 2000.0} <= set(y.sta)
    assert np.abs(np.interp(sta, y.sta, y.z) - z).max() < 0.1  # the study's own ground, to an inch


def test_longer_ends_stop_short_of_the_others():
    """Two sections of FEMA's below KS01960 that lean towards each other: made longer they crossed, and the flood had the ground between them twice."""
    def one(line):
        return T.TheirSection("1", np.array(line, float), np.array([0.0, 50.0, 100.0]), np.array([110.0, 100.0, 110.0]), (40.0, 60.0), [(0.0, 0.05)], (100.0,) * 3, [])

    pair = [one([[0, 0], [100, 0]]), one([[0, 80], [100, 40]])]  # they meet 100 ft past their right ends
    ground = lambda p: 110.0 + np.zeros(len(p))  # noqa: E731
    longer = [T._outward(x, 115.0, 0.0, ground, most, turn) for x, most, turn in zip(pair, *T._room(pair, [115.0, 115.0], ground))]
    assert not T.LineString(longer[0].line).intersects(T.LineString(longer[1].line))
    assert T.LineString(T._outward(pair[0], 115.0, 0.0, ground).line).intersects(T.LineString(T._outward(pair[1], 115.0, 0.0, ground).line))
    assert longer[0].line[0][0] < -2900  # the left ends lean apart


def test_a_stopped_end_turns_towards_high_ground():
    """Only stopped, half of FEMA's sections below KS01960 ended inside the flood, by up to 10 ft."""
    def one(line):
        return T.TheirSection("1", np.array(line, float), np.array([0.0, 50.0, 100.0]), np.array([110.0, 100.0, 110.0]), (40.0, 60.0), [(0.0, 0.05)], (100.0,) * 3, [])

    pair = [one([[0, 0], [100, 0]]), one([[0, 80], [100, 40]])]
    hill = lambda p: np.where(p[:, 0] > 400.0, 120.0, 110.0)  # noqa: E731
    most, turns = T._room(pair, [115.0, 115.0], hill)
    longer = [T._outward(x, 115.0, 0.0, hill, m, t) for x, m, t in zip(pair, most, turns)]
    assert not T.LineString(longer[0].line).intersects(T.LineString(longer[1].line))
    assert [x.z[-1] for x in longer] == [120.0, 120.0] and turns[:, 1].any()


def test_lengths_beside_the_channel_fit_the_ground_between_the_sections():
    """FEMA's are made for steady floods, where they set the friction only. With them the model in Kansas held 39% more of a dam failure's flood than the ground between its longer sections has room for, and one in North Dakota with FEMA's
    own sections 57% more."""
    from types import SimpleNamespace as NS

    def one(s, y, wide):
        return Section(s, "9", np.array([[0.0, y], [wide + 100.0, y]]), 50.0, np.array([0.0, 40.0, 60.0, wide + 100.0]), np.array([20.0, 10.0, 10.0, 20.0]), (40.0, 60.0), [(0.0, 0.1)], (500.0, 200.0, 500.0))

    a, b, c, d = (one(200.0 * i, -100.0 * i, 400.0) for i in range(4))
    c.theirs = NS(after=["a bridge"], aside=[], closed=False)
    T._fit([a, b, c, d], [x.at for x in (a, b, c, d)])
    assert a.lengths == b.lengths == (100.0, 200.0, 100.0)
    assert c.lengths == (500.0, 200.0, 500.0)  # a bridge has to fit between its sections
    # beside a bend that brings two sections close together there is less ground still. No less than a fifth of the way counts: with two fifths the sections below ND00039 held 11% more than the ground has room for
    a, b = one(0.0, 0.0, 400.0), one(600.0, -600.0, 400.0)
    b.line = np.array([[0.0, -600.0], [50.0, -600.0], [100.0, -100.0], [500.0, -100.0]])
    b.sta, b.banks = np.array([0.0, 40.0, 60.0, 952.0]), (40.0, 60.0)
    a.lengths = (500.0, 900.0, 500.0)
    T._fit([a, b], [np.array([50.0, 0.0]), np.array([50.0, -600.0])])
    assert a.lengths[1:] == (900.0, 120.0)


def test_a_length_beside_the_channel_that_is_hardly_meant(tmp_path):
    """In Colorado FEMA's file has 4,299 ft of plain beside 323 ft of channel right below a railroad, and FEMA's level above it stands almost 4 ft higher for it."""
    f = tmp_path / "a.g01"
    f.write_bytes("\r\n".join(["Geom Title=x", "", "River Reach=Creek           ,Main            ", *xs("300", 900.0, "300,322.55,174.68"), *xs("200", 800.0, "174.68,322.55,4298.58"), *xs("150", 750.0, "90,20,30"),
                               *xs("100", 700.0, "0,0,0"), "Storage Area=none"]).encode())
    assert T.odd_lengths(T.read(f), np.array([[100.0, 1000.0], [100.0, 600.0]])) == [{"river_mile": round(200 / 5280, 3), "xs": "200", "beside_ft": 4298.58, "channel_ft": 322.55}]


def test_our_own_section_ends_short_of_theirs():
    x = Section(0.0, "9", np.array([[0.0, 0.0], [100.0, 0.0]]), 50.0, np.array([0.0, 40.0, 50.0, 60.0, 100.0]), np.array([20.0, 12.0, 8.0, 12.0, 20.0]), (40.0, 60.0), [(0.0, 0.1), (40.0, 0.04), (60.0, 0.1)],
                ineffective=[(0.0, 20.0, 15.0), (90.0, 100.0, 19.0)])
    at = x.at
    T._shorten(x, [T.LineString([[90.0, -50.0], [90.0, 50.0]])])
    assert x.line[-1].tolist() == [80.0, 0.0] and x.sta[-1] == 80.0 and x.z[-1] == pytest.approx(16.0) and x.ineffective == [(0.0, 20.0, 15.0)]
    T._shorten(x, [T.LineString([[10.0, -50.0], [10.0, 50.0]])])
    assert x.sta[0] == 0.0 and x.sta[-1] == 60.0 and x.mid == 30.0 and x.banks == (20.0, 40.0) and x.n == [(0.0, 0.1), (20.0, 0.04), (40.0, 0.1)] and x.at.tolist() == at.tolist()
    T._shorten(x, [T.LineString([[45.0, -50.0], [45.0, 50.0]])])
    assert x.sta[-1] == 60.0  # inside its channel: it stays as it is


def test_the_place_on_the_study_s_own_stream(model):
    """The map's stream passes a section somewhere else than FEMA's: the way from one section to the next is the one of FEMA's stream."""
    (r,) = T.read(model)
    river = np.array([[50.0, 1000.0], [50.0, 850.0], [180.0, 805.0], [180.0, 790.0], [50.0, 750.0], [50.0, 600.0]])
    r.center = np.array([[100.0, 1000.0], [100.0, 600.0]])
    assert [p.tolist() for _, _, p, _ in T.along([r], river)] == [[100.0, 900.0], [100.0, 800.0], [100.0, 700.0]]


def test_written_again(model):
    r = T.read(model)[0]
    now = {"300": "31", "200": "20", "100": "5"}
    out = []
    for x in r.sections:
        s = Section(0.0, now[x.rs], x.line, 100.0, x.sta - x.sta[0], x.z, (80.0, 120.0), x.n, x.lengths, theirs=x, table=(120.0, 999.0))
        out += _their_section(s, Scene(), "now", now)
    text = "\n".join(out)
    heads = [y.split(",")[1].strip() for y in out if y.startswith("Type RM")]
    assert heads == ["31", "30", "20", "19", "5"]
    assert "Lateral Weir HW RS Station=20,0" in text and "Lateral Weir HW RS Station=5,90" in text
    assert "BC HTab HWMax=120.0" in text and text.count("Permanent Ineff=") == 1 and text.count("Bank Sta=1080,1120") == 3


def test_a_structure_along_the_bank_begins_at_the_study_section_and_not_at_its_double():
    from types import SimpleNamespace as NS

    from openeap.hec import ras1d_files

    row = [NS(rs=rs, theirs=None if of is None else NS(rs=of, again=again)) for rs, of, again in (("900", None, False), ("700", "20", False), ("600", "20", True), ("400", "10", True), ("300", "10", False))]
    assert ras1d_files._now(NS(sections=row)) == {"20": "700", "10": "300"}


def test_channel_cut_into_the_ground():
    from openeap.hec.ground import Ground

    def at(rs, y, bed):
        return T.TheirSection(rs, np.array([[0.0, y], [200.0, y]]), np.array([0, 80, 100, 120, 200.0]), np.array([20, 10, bed, 10, 20.0]), (80, 120), [(0, 0.08), (80, 0.04), (120, 0.08)], (100,) * 3, [])

    r = T.TheirReach("a", "b", [at("3", 900, 0.0), at("2", 500, -4.0)], np.array([[100, 1000.0], [100, 0]]))
    g = Ground(np.full((500, 100), 12.0), 0, 1000, 2, 2965)
    g.z[:, 50] = -9.0  # lower ground stays
    assert T.into_ground(g, [r]) == pytest.approx(400 / 5280)
    assert g.at([[99, 700]])[0] == pytest.approx(-1.4, abs=0.2)
    assert g.at([[101, 700]])[0] == -9.0 and (g.at([[79, 700], [99, 450]]) == 12.0).all()
    assert T.channel_n([r]) == 0.04


def deck(many, *rows):
    line = lambda v: "".join(" " * 8 if q is None else f"{q:8g}" for q in v)  # noqa: E731
    return ["Type RM Length L Ch R = 3 ,250     ,,,", "Bridge Culvert--1,0,-1,-1, 0 ", "Deck Dist Width WeirC Skew NumUp NumDn MinLoCord MaxHiCord MaxSubmerge Is_Ogee",
            f"10,40,2.6,0, {many}, {many}, , , 0.95, 0, 0,0,,", *(line(v) for v in rows), *(line(v) for v in rows)]


def test_a_bridge_of_theirs_keeps_its_open_area(model):
    x = T.read(model)[0].sections[0]
    d = deck(6, (1000, 1080, 1080, 1120, 1120, 1200), (112,) * 6, (None, None, 108, 108, None, None))
    p = T.opening(x, [*d, "Pier Skew, UpSta & Num, DnSta & Num=  ,1100, 2 ,1100, 2 , 0 , 0 , 0 ,,", "       2       2", "      90     108"])
    # under the chord at 108 ft lies a V from 105 to 100 ft and back: 40 ft x (8 - 2.5) ft
    assert p["kind"] == "bridge" and p["chord_ft"] == pytest.approx(108, abs=0.05) and p["height_ft"] == pytest.approx(8, abs=0.05)
    assert p["width_ft"] * p["height_ft"] == pytest.approx(220, rel=0.02) and (p["piers"], p["pier_ft"]) == (1, 2.0) and p["road"][0] == (-90.0, 112.0)
    assert T.opening(x, deck(2, (1000, 1200), (112, 112), (None, None))) is None  # shut to the ground


def test_culverts_of_theirs(model):
    x, d = T.read(model)[0].sections[0], deck(2, (1000, 1200), (112, 112), (None, None))
    one = T.opening(x, [*d, "Culvert=2,8,7,124,0.013,0.5,1,8,1,100.95,1100,99.88,1100,Culvert #1  , 0 ,18"])
    assert (one["kind"], one["count"], one["width_ft"], one["height_ft"], one["bottom_ft"], one["down_ft"]) == ("box", 1, 7, 8, 100.95, 99.88)
    two = T.opening(x, [*d, "Multiple Barrel Culv=1,4,,60,0.024,0.5,1,2,1,101,100.5, 3 ,Culvert #1  , 0 ,5"])
    assert (two["kind"], two["count"], two["width_ft"], two["down_ft"]) == ("metal_pipe", 3, 4, 100.5)


def test_only_open_roads_get_what_they_have(model):
    from openeap.hec.roads import Road, Way

    r = T.read(model)
    r[0].sections[0].after = [[*deck(2, (1000, 1200), (112, 112), (None, None)), "Culvert=2,8,7,124,0.013,0.5,1,8,1,100.95,1100,99.88,1100,Culvert #1  , 0 ,18"]]
    river = np.array([[100.0, 1000.0], [100.0, 600.0]])
    road = Road("a", "Mill Rd", "road", 150.0, (100.0, 850.0), 0.0, 8.0, 110.0, 101.0)
    (w,), told = T.crossings([Way(road, "open", 30.0)], r, river, 1.0)
    assert w.how == "structure" and w.parts["bottom_ft"] == pytest.approx(99.95) and w.by == "FEMA's model" and not told
    (w,), told = T.crossings([Way(road, "wall")], r, river, 1.0)
    assert w.how == "wall" and not told  # the crossing is this road, so it is none where the lidar shows no bank
    (w,), told = T.crossings([Way(replace(road, at=(100.0, 500.0)), "wall")], r, np.array([[100.0, 1000.0], [100.0, 300.0]]), 1.0)
    assert w.how == "wall" and "1 more crossing" in told[0]
    # the map's stream passes this road 300 ft beside the study's: the culvert stands in the study's, where the channel is cut
    r[0].center = np.array([[400.0, 1000.0], [400.0, 600.0]])
    road = replace(road, crest=[(float(v), 850.0) for v in range(500, -1, -10)], mid=40)
    (w,), _ = T.crossings([Way(road, "open", 30.0)], r, river, 1.0)
    assert w.road.at == (400.0, 850.0) and w.road.crest[w.road.mid] == (400.0, 850.0) and road.at == (100.0, 850.0)


def test_the_road_surface_of_theirs_stays_on_their_road(model):
    """411: below a dam in South Carolina the lidar's bank leaves FEMA's road at the stream and goes on over the ground beside it. FEMA's guard rails, laid along that bank in 2D, held the flood 2 ft too high."""
    from openeap.hec import road_ground
    from openeap.hec.roads import Road, Way

    r = T.read(model)
    r[0].sections[0].after = [[*deck(2, (900, 1300), (113, 113), (None, None)), "Culvert=2,8,7,124,0.013,0.5,1,8,1,100.95,1100,99.88,1100,Culvert #1  , 0 ,18"]]
    crest = [(float(x), 850.0) for x in range(200, 60, -10)] + [(60.0, float(y)) for y in range(850, 1060, 10)]  # from left to right, and 40 ft right of the stream it turns up the river
    road = Road("a", "Mill Rd", "road", 150.0, (100.0, 850.0), 0.0, 8.0, 110.0, 101.0, crest=crest, mid=10)
    (w,), _ = T.crossings([Way(road, "open", 30.0)], r, np.array([[100.0, 1000.0], [100.0, 600.0]]), 1.0)
    assert w.parts["on"] == (-200.0, 100.0) and w.parts["road"][0] == (-200.0, 112.0)
    lidar = {-90: 111.0, -5: 101.0, 5: 101.0, 95: 111.0, 105: 110.0, 150: 103.0, 190: 110.0}
    top = road_ground._with_their_top(w, np.array(list(lidar), float), np.array(list(lidar.values())), 1.0)
    assert top.tolist() == [113, 113, 113, 113, 110, 113, 110]  # on the road and over the stream it is theirs, beside the road the lidar's. A deep gap of the lidar is closed there, too
    (w,), _ = T.crossings([Way(replace(road, crest=[], mid=0), "open", 30.0)], r, np.array([[100.0, 1000.0], [100.0, 600.0]]), 1.0)
    assert w.parts["on"] == (-200.0, 200.0)


def test_a_metric_study_in_feet(model, tmp_path):
    text = "\n".join(["River Reach=Creek           ,Main            ", *xs("300", 900.0, "30.48,30.48,30.48", more=["#XS Ineff= 1 , 0 ", "    1000    1080     107", "Permanent Ineff=", "       F"]), *xs("100", 700.0, "0,0,0")])
    g, f = T.in_feet(text, "Profile Names=10-yr,100-yr\nRiver Rch & RM=Creek           ,Main            ,300     \n      10      20\nBoundary=1")
    (tmp_path / "m.g01").write_text(g)
    a = T.read(tmp_path / "m.g01")[0].sections[0]
    assert a.lengths[1] == pytest.approx(100) and a.z.min() == pytest.approx(328.08, abs=0.01) and a.banks[0] == pytest.approx(3543.31) and a.n[1] == (pytest.approx(3543.307), 0.04)
    assert a.line[1, 0] == 200.0 and any("3280.84" in y for y in a.body)  # the map's coordinates stay, the ground without flow moves along
    assert "706.294" in f and "Boundary=1" in f
    with pytest.raises(HecError):
        T.in_feet("\n".join([*xs("300", 900.0), *BRIDGE]), "")


def checked(run, diffs, mark="now", way="1d"):
    """What fema_check.check leaves on disk."""
    f = folder(run) / fema_check.CHECKED
    f.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"way": way, "xs": str(i), "river_mile": 1.0 + i, "fema_ft": 100.0, "model_ft": 100.0 + d, "diff_ft": d} for i, d in enumerate(diffs)]
    f.write_text(json.dumps({"mark": mark, "when": "", "method": way, "stream": "", "source": "", "their_model": False, "sections": len(diffs), "table": rows}))


@pytest.mark.parametrize("diffs, mark, off, status", [((0.1, -0.5, 0.3, 0.1, 0.1), "now", -0.5, "PASS"), ((0.1, 5.0, 0.3, 0.1, 0.1), "now", 5.0, "PASS"), ((0.1, -0.6, 0.3, 0.7, 0.1), "now", 0.7, "WARN"), ((0.1,) * 4, "now", None, "WARN"), ((), "now", None, "WARN"),
                                                    ((0.1,) * 5, "before", None, "WARN")])
def test_only_a_present_match_at_most_sections_counts(tmp_path, monkeypatch, diffs, mark, off, status):
    from types import SimpleNamespace as NS

    from openeap import pipeline
    from openeap.gates import GateReport, load_limits

    run, rep, R = NS(outdir=tmp_path, limits=load_limits(), record=NS(put=lambda *a: None)), GateReport("hydraulics"), NS(meta={"run_by": "OpenEAP"}, scenarios={})
    monkeypatch.setattr(fema_check, "river_mark", lambda r, *_: "now")
    checked(run, diffs, mark)
    got = pipeline._fema_validation(run, rep, R)
    assert (got and got.worst["diff_ft"]) == off and rep.checks[-1].status.value == status
    words = pipeline._validated(rep, R, got)
    assert ("confirms the river in this model" in words) == (status == "PASS") and rep.checks[-1].id == "hydraulics.validated"
    R.scenarios["sunny_day"] = [{"river_mile": 0.1}, {"river_mile": 9.0}]
    assert ("from mile 1.0 to mile 5.0 only" in pipeline._validated(rep, R, got)) == (status == "PASS")


def test_their_roughness_lies_beside_the_stream_and_in_it(tmp_path):
    f = tmp_path / "a.g01"
    f.write_text("\n".join(["Geom Title=x", "River Reach=Creek           ,Main            ", "Reach XY= 2 ", "".join(f"{v:16.4f}" for v in (100.0, 1000.0, 100.0, 0.0)), "", *xs("300", 1000.0), *xs("200", 500.0), *xs("100", 0.0)]))
    r = T.read(f)
    codes, table = T.roughness_into(np.full((120, 40), 42, "uint8"), -100.0, 1100.0, 10.0, r)
    n = {k: v for k, _, v in table}
    row = [n.get(int(k), int(k)) for k in codes[60]]  # across the valley, half way down
    assert row[0] == 42 and row[-1] == 42  # beyond FEMA's sections the land cover stays
    assert sorted({v for v in row if v != 42}) == [0.04, 0.08] and row[20] == 0.04 and row[12] == 0.08 and row[27] == 0.08


def test_a_low_dam_of_theirs_stands_in_the_ground_and_gets_a_crest(model):
    from openeap.hec.ground import Ground

    r = T.read(model)
    x = r[0].sections[0]
    river = np.array([[100.0, 1000.0], [100.0, 600.0]])
    r[0].center = river
    a, b = float(x.sta[0]), float(x.sta[-1])
    row = "".join(f"{v:8g}" for v in (a, 109, (a + b) / 2, 104, b, 109))
    x.after = [["Type RM Length L Ch R = 5 ,250     ,,,", "IW Pilot Flow=0", "#Inline Weir SE= 3 ", row, "IW Dist,WD,Coef,Skew,MaxSub,Min_El,Is_Ogee,SpillHt,DesHd", "1,20,3,0,0.95,, 0 ,,,1,1,"]]
    g = Ground(np.full((600, 400), 95.0), -200, 1200, 2, 2965)
    (w,), told = T.low_dams(g, r, river, 0.0)
    at = g.at([w.road.at])[0]
    assert w.how == "open" and w.keep and w.road.mid and 104 <= at <= 105 and w.road.level == pytest.approx(at, abs=0.6) and "1 low dam across" in told[0]
    assert (g.z == 95.0).mean() > 0.95 and g.z.max() <= 109.0
    x.after[0].append("IW Gate Name Wd,H,Inv,GCoef,Exp_T,Exp_O,Exp_H,Type,WCoef,Is_Ogee,SpillHt,DesHd,#Openings")
    ways, told = T.low_dams(g, r, river, 0.0)
    assert not ways and "with gates" in told[0]


def test_a_bridge_whose_table_jumps_is_computed_with_one_equation(model):
    """At four of FEMA's bridges in Kansas the momentum equation beside the energy equation made HEC-RAS's table jump, by up to 7.2 ft."""
    a, b = T.read(model)[0].sections[:2]
    a = replace(a, after=[[*a.after[0], "BR Coef=-1 , 1 , 0 ,1.25, 0 ,,,0.8,0,2,0,"]])
    k = T._Beside(*(Section(0.0, "9", x.line, 100.0, x.sta, x.z, (80.0, 120.0), x.n, x.lengths, theirs=x, table=(120.0, 1000.0)) for x in (a, b)))
    assert "energy equation alone" in k.more(1.35)
    assert k.up.theirs.after[0][-1] == "BR Coef=-1 , 0 , 0 ,1.25, 0 ,,,0.8,0,2,0," and k.up.theirs.after[0][:-1] == a.after[0][:-1] and k.up.table == (120.0, 1000.0)
    assert "other points" in k.more(1.35) and k.up.table == (120.0 + T.TABLE_OVER_FT, 1350.0)  # the next time there is nothing left to switch off


def test_a_bridge_whose_table_sticks_at_its_deck_is_computed_as_pressure_flow_and_a_weir(model):
    """An old railroad bridge in Ohio (OH00717) has its deck 6 ft above the banks that lead to it. With the energy equation alone for high water HEC-RAS's table had the water at that deck from 23,564 to 143,839 cfs, 6.8 ft too high, and
    with other points in it at the same level again. The flow below it jumped between 23,000 and 95,000 cfs."""
    a, b = T.read(model)[0].sections[:2]
    road = deck(4, (1000, 1080, 1120, 1200), (112, 118, 118, 112), (None, 108, 108, None))
    a = replace(a, after=[[*road, "BR Coef=-1 , 0 , 0 ,, 0 ,,,0.8,-1,,1,"]])

    def node():
        return T._Beside(*(Section(0.0, "9", x.line, 100.0, x.sta, x.z, (80.0, 120.0), x.n, x.lengths, theirs=x, table=(130.0, 1000.0)) for x in (a, b)))

    k = node()
    assert k.crest == 112.0 and "the ground beside that road open" in k.more(1.35, 118.2) and not k.up.theirs.drowned  # FEMA's file has it so in a flood this high
    assert "with pressure flow and a weir at that bridge in high water" in k.more(1.35, 118.2)
    assert k.up.theirs.drowned and k.up.theirs.after[0][-1] == "BR Coef=-1 , 0 , 0 ,, 0 ,,,0.8, 0 ,,1," and k.up.theirs.after[0][:-1] == road and k.up.table == (130.0, 1000.0)
    assert "larger floods too high" in T.told(SimpleNamespace(valley=[k.up, k.down]))[-1]
    assert "other points" in k.more(1.35, 118.2) and k.up.table[1] == 1350.0  # that way is taken
    k = node()
    assert "the ground beside that road open" in k.more(1.35, 111.5) and "other points" in k.more(1.35, 111.5) and not k.up.theirs.drowned  # a level below the road comes from the opening
    k.up.theirs = replace(k.up.theirs, after=[["Type RM Length L Ch R = 2 ,250     ,,,", "BR Coef=-1 , 0 , 0 ,, 0 ,,,0.8,-1,,1,"]])
    assert k.crest == math.inf and "other points" in k.more(1.35, 111.5) and not k.up.theirs.drowned  # nothing is known of its road
    k = node()
    tries, step = road_tables.Tries(SimpleNamespace(valley=[k.up, k.down], nodes=[])), road_tables.Step(23564.0, 143839.0, 118.2, 6.8)
    k = T.bridges(tries.sc)[0]
    assert ["the ground beside" in (x := tries.next([(k, [step], 6.8)])[0][1]) or x for _ in range(2)] == [True, "with pressure flow and a weir at that bridge in high water"]
    assert tries.next([]) == [] and k.up.theirs.drowned


def test_the_tables_of_femas_bridges_hold_the_flood_before_its_level_is_known(model, monkeypatch):
    """Below a dam in Kentucky HEC-RAS lost its solution at one of FEMA's bridges with every way of computing. The table ended 5 ft above the ends of the section, at 49,982 cfs, and up to 172,173 cfs came."""
    from types import SimpleNamespace as NS

    from openeap.hec import road_files, road_tables

    bridge = [*deck(4, (1000, 1090, 1110, 1200), (114, 113, 113, 114), (None, 111, 111, None)), "BR Coef=-1 ", ""]
    line = np.array([[-400.0, 850.0], [100.0, 850.0], [600.0, 850.0]])
    b = _scene(model, [(_way("open"), line)], water=None, change=lambda r: setattr(r[0].sections[0], "after", [bridge]))
    b.scene.outlet_slope, b.scene.outlet_level, b.scene.valley = 0.004, None, b.scene.sections[2:]
    (k,) = T.bridges(b.scene)
    ends = max(k.up.theirs.z[0], k.up.theirs.z[-1])

    def table(q, water=None):
        monkeypatch.setattr(road_tables, "most", lambda sc, plans, places: [q] * len(places))
        T.size(b.scene, [], water)
        return k.up.table

    small, (high, most) = table(1000.0)[0], table(60000.0)
    sta, top = T._over(k.up.theirs.after[0], k.up.theirs)
    assert small >= ends + T.TABLE_OVER_FT and [float(np.interp(q, sta, top)) for q in (1000, 1090, 1110, 1200)] == [114, 113, 113, 114]
    assert most == 60000.0 and high > small + 10 and high >= road_tables.over_road(sta, top, most, road_files.WEIR) + 9.9
    k.up.theirs.after = [[*deck(2, (1095, 1105), (113, 113), (111, 111)), "BR Coef=-1 ", ""]]  # a footbridge: the flood runs past it on both sides, and not 170 ft deep over it
    assert small < table(60000.0)[0] <= high + 1
    k.up.theirs.after = [bridge]
    assert table(60000.0, NS(at=lambda s: np.full(len(s), 118.0))) == (118.0 + T.TABLE_OVER_FT, 60000.0)  # once a first run knows how high the flood rises


def test_the_section_close_behind_the_dam_stays(model):
    """In Kansas FEMA's first section cut it short and it went. The water, which starts from rest behind the dam, then stood 2.5 ft too high."""
    from types import SimpleNamespace as NS

    def ours(s, behind=False):  # leaning, so that the study's first section crosses it to the right of the stream
        sta = np.round(np.array([0.0, 80.0, 100.0, 120.0, 250.0]) * np.sqrt(5.0), 1)
        return Section(s, "9", np.array([[0.0, 1240.0 - s], [250.0, 740.0 - s]]), float(sta[2]), sta, np.array([120.0, 105.0, 100.0, 105.0, 125.0]), (float(sta[1]), float(sta[3])), [(0.0, 0.05)], (22.0,) * 3,
                       behind=behind)

    for behind, stay in ((True, [20.0, 42.0]), (False, [20.0])):
        first, second = ours(20.0), ours(42.0, behind)
        pool = [NS(rs="", at=np.array([100.0, y]), theirs=None) for y in (1090.0, 1040.0)]
        scene = NS(valley=[first, second, ours(600.0)], sections=[*pool, first, second], nodes=[], inflows=[], dam_rs="", river_line=None, outlet_line=None, dam_profile=[(0.0, 130.0), (200.0, 130.0)])
        b = NS(scene=scene, river=np.array([[100.0, 1040.0], [100.0, 440.0]]), ground=NS(at=lambda q: np.full(len(q), 130.0)), banks=[], ways=[], notes=[], crests=[], datum=0.0, channel=None)
        T.splice(b, T.read(model), None, lambda s: 112.0, NS(at=lambda s: np.full(len(s), 118.0)))
        kept = [x for x in scene.sections[2:] if x.theirs is None]
        assert [x.s for x in kept] == stay and scene.sections[2 + len(kept)].s == 140.0
        assert kept[-1].line[-1][0] == pytest.approx(170.0 - kept[-1].s / 2 - 10 / np.sqrt(5.0), abs=0.1) and kept[-1].lengths[1] == pytest.approx(140.0 - kept[-1].s)


def test_the_studys_own_picture_of_the_dam_stays_out():
    """FEMA's model below Semmes Lake in South Carolina holds the dam itself, 100 ft below ours: the flood met a second dam and HEC-RAS went unstable."""
    from types import SimpleNamespace as NS

    weir = lambda *z: ["Type RM Length L Ch R =5,11046,,,", f"#Inline Weir SE= {len(z)} ", "".join(f"{v:8g}" for i, q in enumerate(z) for v in (4200.0 + i, q)), "IW Dist,WD,Coef"]  # noqa: E731
    row = lambda s, bed, *after: (s, NS(sta=np.array([0.0, 50.0, 80.0, 100.0]), z=np.array([bed + 20.0, bed, bed + 1.0, bed - 30.0]), banks=(40.0, 90.0) if s < 0 else (50.0, 80.0), after=list(after)), None, True)  # noqa: E731
    lake = [row(180.0, 215.7, weir(221.7, 221.7)), row(370.0, 198.8), row(661.0, 196.0), row(1162.0, 193.7), row(1466.0, 190.8)]
    assert T._below_their_dam(lake, 191.0, 213.0) == 2 and T._below_their_dam(lake[1:], 197.0, 221.7) == 0  # with our dam at its true level the second section is the stream below it
    assert T._below_their_dam([row(100.0, 191.0, weir(222.0, 221.7, 221.7)), row(300.0, 191.0)], 191.0, 221.7) == 1  # a surveyed lake is as deep as the stream
    assert T._below_their_dam([row(100.0, 191.0, weir(196.0, 197.0, 230.0)), row(300.0, 190.0), row(900.0, 199.0)], 191.0, 221.7) == 0  # a low weir in the stream, and a sill further down
    assert T._below_their_dam([row(100.0, 191.0), row(1700.0, 199.0, weir(221.0, 221.0)), row(1900.0, 180.0)], 191.0, 221.7) == 0  # another dam


def test_a_stream_comes_in_beside_a_bridge_and_not_half_a_mile_above_it(model):
    """HEC-RAS takes no inflow at the sections beside a structure. Below ND00039 the next one that was left stood 0.48 miles further up, and the river carried that stream's flood where it had not joined yet."""
    from types import SimpleNamespace as NS

    from openeap.hec import their_roads

    one = T.read(model)[0].sections[0]

    def row(*places, over=()):
        out = [T._as_ours(s, T.replace(one, rs=str(int(9000 - s)), after=[["a bridge"]] if s in over else [], aside=[], lengths=(b - s,) * 3), np.array([100.0, -s]), 9000.0) for s, b in zip(places[:-1], places[1:])]
        for x, s, b in zip(out, places[:-1], places[1:]):
            x.lengths = (b - s,) * 3
        return out

    beside = lambda q: [T._Beside(a, b) for a, b in zip(q[:-1], q[1:]) if a.theirs.after]  # noqa: E731

    def comes_in(out, mouth, nodes=(), **kind):
        out = their_roads.for_the_streams(out, list(nodes), [mouth], {id(x): np.array([100.0, -x.s]) for x in out}, beside, **kind)
        return out, out[T._joins(out, [*nodes, *beside(out)], mouth)].s

    far = lambda: row(0.0, 1000.0, 3500.0, 3600.0, 3650.0, 6500.0, 8000.0, 8500.0, over=(3600.0,))  # noqa: E731
    long = lambda q, part=lambda x: x: [round(sum(v), 6) for v in zip(*(part(x).lengths for x in q))]  # noqa: E731
    out, at = comes_in(far(), 3300.0)
    assert at == 3400.0 and [x.s for x in out if 3000 < x.s < 4000] == [3400.0, 3500.0, 3600.0, 3650.0] and out[2].theirs.body is out[3].theirs.body  # so FEMA's flow stays with both
    assert [x.theirs.again for x in out[1:5]] == [False, True, False, False] and [x.lengths[1] for x in out[1:4]] == [2400.0, 100.0, 100.0] and np.allclose(out[2].line, out[3].line + [0.0, 100.0])
    out, at = comes_in(far(), 3610.0)  # right at the bridge
    assert at == 3400.0 and len(out) == 8 and [x.s for x in out if x.theirs.after] == [3600.0]
    out, at = comes_in(far(), 3700.0)  # below it
    assert at == 3750.0 and [(x.s, x.theirs.again) for x in out if 3600 < x.s < 4000] == [(3650.0, False), (3750.0, True)] and [x.lengths[1] for x in out[4:6]] == [100.0, 2750.0]
    for q in (out, comes_in(far(), 3300.0)[0]):  # in Indiana the solver had up to 1.8 million cfs in a cell of 10 ft beside a drowned bridge, where the flood had 18,000. And the river gets no longer
        assert min(x.lengths[1] for x in q if any(x.lengths)) >= 50.0 and long(q) == long(q, lambda x: x.theirs) == [8500.0] * 3
    out, at = comes_in(row(0.0, 500.0, 3500.0, 3650.0, 6500.0, 8000.0, 8500.0, over=(3500.0,)), 3400.0)  # above a bridge it takes two more
    assert at == 3300.0 and [(x.s, x.lengths[1]) for x in out if 3000 < x.s < 4000] == [(3300.0, 100.0), (3400.0, 100.0), (3500.0, 150.0), (3650.0, 2850.0)] and long(out) == [8500.0] * 3
    out, at = comes_in(row(0.0, 1000.0, 3000.0, 3500.0, 3600.0, 3610.0, 3700.0, 6500.0, 8000.0, over=(3500.0, 3610.0)), 3605.0)  # between two bridges with no room
    assert at == 3595.0 and [x.s for x in out if 3500 < x.s < 3650] == [3590.0, 3595.0, 3600.0, 3610.0]
    shut = far()
    k = NS(up=shut[3], down=shut[4], rs="1")
    shut[3].theirs = T.replace(shut[3].theirs, after=[])
    shut[4].crest = np.ones((2, 2))  # what of the road's crest has no room in the section right below it
    out, at = comes_in(shut, 3700.0, [k])
    assert at == 3750.0 and k.down is shut[4] and out[5].crest is None and k.down.crest is not None  # the same at a closed road
    near = row(0.0, 1000.0, 3000.0, 3500.0, 3600.0, 3650.0, 6500.0, 8000.0, 8500.0, over=(3600.0,))
    assert len(comes_in(near, 3300.0)[0]) == len(near) and comes_in(near, 3300.0)[1] == 3000.0  # close enough
    assert len(comes_in(far(), 2200.0)[0]) == 7  # its mouth lies far from every section: a double would bring nothing
    # The solver writes down at a section the level of the cell above it, so one that gets its double above itself loses its level. In Tennessee one had it that stands beside no bridge, because the longest stretch is above it
    out, at = comes_in(row(0.0, 1200.0, 2700.0, 3100.0, 3250.0, 6500.0, 8000.0, over=(3100.0,)), 3050.0)
    assert at == 2700.0 and [(x.s, x.theirs.again) for x in out if 1000 < x.s < 3200] == [(1200.0, False), (2700.0, False), (3000.0, True), (3100.0, False)]
    out, at = comes_in(row(0.0, 1200.0, 2980.0, 3100.0, 3250.0, 6500.0, 8000.0, over=(3100.0,)), 3050.0)  # only where there is no room beside the bridge
    assert at == 2880.0 and [(x.s, x.theirs.again) for x in out if 1000 < x.s < 3200] == [(1200.0, False), (2880.0, True), (2980.0, False), (3100.0, False)]
    crowded = row(0.0, 600.0, 1200.0, 1800.0, 2400.0, over=(0.0, 1200.0))  # every section stands beside a bridge, and HEC-RAS would refuse the model for the stream. Seen on made-up rivers only
    assert not ras1d.takes_streams(crowded, beside(crowded))
    out, at = comes_in(crowded, 900.0)
    assert at == 700.0 and [out[i].s for i in ras1d.takes_streams(out, beside(out))] == [700.0] and long(out) == [2400.0] * 3
    out, at = comes_in(far(), 3300.0, wide=False)  # steady flow does not mind two that stand close, and 100 ft further on a narrow section holds the water higher
    assert at == 3490.0 and [x.s for x in out if 3000 < x.s < 4000] == [3490.0, 3500.0, 3600.0, 3650.0]


def test_our_own_sections_go_on_where_the_studys_end_too_early(model, monkeypatch):
    """FEMA's model ended 1.07, 1.49 and 4.0 miles below three dams that need 6 miles. The streams that join further down all came in at its last section."""
    from types import SimpleNamespace as NS

    def ours(s, lean=0.0, top=140.0):
        return Section(s, "9", np.array([[0.0, 1040.0 - s + lean], [200.0, 1040.0 - s - lean]]), 100.0, np.array([0.0, 80.0, 100.0, 120.0, 200.0]), np.array([top, 105.0, 100.0, 105.0, top]), (80.0, 120.0), [(0.0, 0.05)], (77.0,) * 3)

    def built():
        valley = [ours(20.0), ours(330.0), ours(400.0), ours(500.0, lean=200.0, top=110.0), ours(900.0), ours(1500.0), ours(1560.0), ours(2000.0), ours(2500.0), ours(3000.0)]
        valley[-1].lengths = (0.0, 0.0, 0.0)
        at = {x.s: x for x in valley}
        road = lambda name, a, b: NS(rs="", up=at[a], down=at[b], way=NS(how="wall", road=NS(name=name, s=(a + b) / 2, mile=round((a + b) / 10560, 2))))  # noqa: E731
        nodes = [road("Mill Rd", 330.0, 400.0), road("Low Rd", 1500.0, 1560.0)]
        streams = [{"name": n, "mouth": (100.0, 1040.0 - s)} for n, s in (("a", 250.0), ("b", 2100.0), ("c", 4000.0))]
        pool = [NS(rs="", at=np.array([100.0, y]), theirs=None) for y in (1090.0, 1040.0)]
        scene = NS(valley=valley, sections=[*pool, *valley], nodes=nodes, inflows=[NS(name="1", line=None, streams=streams)], dam_rs="", river_line=None, outlet_line=None, dam_profile=[(0.0, 130.0), (200.0, 130.0)])
        ways = [k.way for k in nodes]
        return NS(scene=scene, river=np.array([[100.0, 1040.0], [100.0, -6000.0]]), ground=NS(at=lambda q: np.full(len(q), 130.0)), banks=[NS(s=w.road.s) for w in ways], ways=ways,
                  notes=["2 road banks are blocked, so that water gets past only by running over the road: Mill Rd, Low Rd.", "Something else."], crests=[], datum=0.0, channel=None)

    to, water = NS(transform=lambda x, y: (x, y)), NS(at=lambda s: np.full(len(s), 118.0))
    b = built()
    T.splice(b, T.read(model), to, lambda s: 112.0, water, further=True)
    out = b.scene.sections[2:]
    assert [(round(x.s, 3), x.theirs is not None) for x in out] == [(20.0, False), (140.0, True), (240.0, True), (340.0, True), (900.0, False), (1500.0, False), (1560.0, False), (2000.0, False), (2500.0, False), (3000.0, False)]
    assert [int(x.rs) for x in out] == sorted({int(x.rs) for x in out}, reverse=True) and out[-1].rs == "1"
    assert out[3].lengths == (560.0,) * 3 and out[-1].lengths == (0.0, 0.0, 0.0) and out[1].theirs.after and not out[3].theirs.after
    assert [(k.way.road.name, int(k.down.rs) < int(k.rs) < int(k.up.rs)) for k in b.scene.nodes] == [("Low Rd", True)] and [w.road.name for w in b.ways] == ["Low Rd"] and [q.s for q in b.banks] == [1530.0]
    rs = {x.s: x.rs for x in out}
    assert {t["name"]: q.name for q in b.scene.inflows for t in q.streams} == {"a": out[3].rs, "b": rs[2000.0]}  # both came from one section of ours. The third joins below the end
    assert len(b.scene.river_line) == len(b.scene.sections) and np.array_equal(b.scene.outlet_line, out[-1].line)
    assert T.stretch(NS(valley=out)) == pytest.approx((140 / 5280, 340 / 5280)) and T.stretch(NS(valley=out[4:])) is None
    assert b.notes[:2] == ["Something else.", "1 road bank is blocked, so that water gets past only by running over the road: Low Rd (mile 0.29)."]
    assert "1 more crossing where the list has no road, at mile 0.04. It stands open" in b.notes[2]
    assert "From 0.03 to 0.06 miles below the dam" in b.notes[3] and "goes on with 6 cross sections of OpenEAP's own" in b.notes[3] and "no official source confirms the levels there" in b.notes[3]
    b = built()
    T.splice(b, T.read(model), to, lambda s: 112.0, water)  # as in the comparison with FEMA's levels
    assert [round(x.s, 3) for x in b.scene.sections[2:]] == [20.0, 140.0, 240.0, 340.0] and not b.scene.nodes and not b.ways and b.notes[0] == "Something else." and "miles below the dam on, the model has" in b.notes[1]
    assert [(q.name, t["name"]) for q in b.scene.inflows for t in q.streams] == [(b.scene.sections[4].rs, "a")]
    monkeypatch.setattr(T.their_roads, "JOINS_FT", 10.0)  # HEC-RAS takes no inflow beside FEMA's bridge, and the next section is too far now: the one beside the bridge stands twice
    b = built()
    T.splice(b, T.read(model), to, lambda s: 112.0, water, further=True)
    assert [round(x.s, 3) for x in b.scene.sections[2:8]] == [20.0, 140.0, 230.0, 240.0, 340.0, 900.0]
    assert {t["name"]: q.name for q in b.scene.inflows for t in q.streams}["a"] == b.scene.sections[5].rs  # at 240, one section more away from the bridge now


def test_the_way_from_our_own_last_section_to_the_studys_first_one():
    """In Kansas the map's stream was 291 ft long between the two and the straight way from channel to channel 417 ft."""
    a, b = (Section(s, "9", np.array([[x, y], [x + 100.0, y]]), 50.0, np.array([0.0, 40.0, 60.0, 100.0]), np.array([20.0, 10.0, 10.0, 20.0]), (40.0, 60.0), [(0.0, 0.1)], (1.0, 1.0, 1.0)) for s, x, y in ((0.0, 0.0, 0.0), (291.0, 300.0, 290.0)))
    assert T._way(a, b, 291.0) == pytest.approx(417.3, abs=0.1) and T._way(a, b, 500.0) == 500.0


def test_the_way_from_one_river_of_the_study_into_the_next(model):
    """No file has that length. Below a dam in South Carolina the map's stream cut the corner: 91 ft, where the two channels lie 229 ft apart. OpenEAP's own check then called the length wrong."""
    for more in (dict(further=False, water=None), {}):
        b = _scene(model, change=lambda r: r.append(_reach("river", [640.0, 560.0, 480.0], 0.0, 600.0)), **more)
        new = [x for x in b.scene.sections if x.theirs is not None]
        assert [x.theirs.rs for x in new[2:4]] == ["100", "river0"] and new[2].lengths[1] == pytest.approx(math.hypot(190.0, 60.0), abs=0.1) and new[0].lengths[1] == new[1].lengths[1] == 100.0


def test_a_bridge_keeps_its_one_equation_for_the_next_model_and_for_femas_check(model, tmp_path, monkeypatch):
    """FEMA's levels confirm the model that is computed. In Kansas all 91 sections stay within half a foot with four such bridges, and 74 with one equation at all nine."""
    from types import SimpleNamespace as NS

    from openeap.hec import own_ground

    model.write_bytes(model.read_bytes().replace(b"BR Coef=-1 ", b"BR Coef=-1 , 1 , 0 ,1.25, 0 ,,,0.8,0,2,0,"))
    f = tmp_path / "a.f01"
    f.write_text("\n".join(["Flow Title=x", "Number of Profiles= 1 ", "Profile Names=100YR", "River Rch & RM=Creek,Main            ,300     ", "    1000", ""]))
    run, study = NS(outdir=tmp_path / "out", cache={}, project=NS(models=NS(ras={}))), fema_check.Study("Creek", "", [])
    monkeypatch.setattr(T, "Reach", NS(of=lambda r: NS(line=[(-86.0, 39.9), (-86.0, 40.0)])))
    monkeypatch.setattr(T, "coordinates", lambda *a: 2965)
    monkeypatch.setattr(fema_check.RS, "ras", lambda r: NS(vars=[], values=dict))
    monkeypatch.setattr(own_ground, "mark", lambda r, v: "")
    take = lambda: T.save(run, study, [(model, f)], 2965, (-86.0, 40.0))  # noqa: E731
    take()
    a, b = T.load(run, 2965).reaches[0].sections[:2]
    before, sc = fema_check.river_mark(run), NS(valley=[Section(s, "9", x.line, 100.0, x.sta, x.z, (80.0, 120.0), x.n, x.lengths, theirs=x, table=(120.0, 1000.0)) for s, x in ((5280.0, a), (5600.0, b))])
    T.keep_alone(run, sc)
    assert not a.alone and not T.alone(run) and not T.told(sc)
    T.bridges(sc)[0].more(1.35)
    T.keep_alone(run, sc)
    T.keep_alone(run, sc)
    now = T.load(run, 2965)
    assert T.alone(run) == ["300"] and now.reaches[0].sections[0].alone and any(y.startswith("BR Coef=-1 , 0 , 0 ,1.25") for y in now.reaches[0].sections[0].after[0])
    assert now.flows[id(now.reaches[0].sections[0].body)] == 1000 and "bridge 1.00 miles below the dam" in T.told(sc)[0]
    assert fema_check.river_mark(run) != before  # a comparison made before says nothing about this river any more
    # and so does ground beside the stream that a flood got through with only the water above its rim flowing (345)
    x, before = next(x for x in now.reaches[0].sections if x.still()), fema_check.river_mark(run)
    there = lambda q: NS(valley=[NS(theirs=None), Section(10560.0, "8", q.line, 100.0, q.sta, q.z, (80.0, 120.0), q.n, q.lengths, theirs=q)])  # noqa: E731
    T.keep_calm(run, there(x))
    assert not T.calm(run) and fema_check.river_mark(run) == before
    T.keep_calm(run, there(x.above_rims()))
    m = T.load(run, 2965)
    assert T.calm(run) == [x.rs] and [y.calm for y in m.reaches[0].sections] == [y.rs == x.rs for y in now.reaches[0].sections] and m.reaches[0].sections[0].alone
    assert [m.flows.get(id(y.body)) for y in m.reaches[0].sections] == [1000.0] * 3 and len(m.flows) == 3  # each section keeps its flow
    assert fema_check.river_mark(run) != before
    take()
    assert T.alone(run) == ["300"] and T.calm(run) == [x.rs]  # the same model once more
    model.write_bytes(model.read_bytes() + b"\r\n")
    take()
    assert not T.alone(run) and not T.calm(run)


def test_a_road_is_a_weir_from_its_lowest_point_where_its_table_asks_for_it(model, tmp_path, monkeypatch):
    """A levee road in Kansas (KS01960) has its lowest point at 973.5 ft, and FEMA's file lets HEC-RAS ask for water over it from 977.15 ft on. In the table all of 505 cfs went through the culvert, at 976.7 ft, and that level held for
    every flow up to 7,305 cfs. In steady flow 4,504 cfs stand at 975.6."""
    from types import SimpleNamespace as NS

    road = deck(3, (1000, 1100, 1200), (112, 108, 112), (None, None, None))
    road[3] = road[3].replace("3, 3, , ,", "3, 3, 110.5, ,")
    text = model.read_bytes().decode()
    at = text.index("BR Coef=-1 ")
    model.write_bytes((text[:at] + "\r\n".join(road[2:]) + "\r\n" + text[at:]).encode())
    f = tmp_path / "a.f01"
    f.write_text("\n".join(["Flow Title=x", "Number of Profiles= 1 ", "Profile Names=100YR", "River Rch & RM=Creek,Main            ,300     ", "    1000", ""]))
    run, study = NS(outdir=tmp_path / "out", cache={}, project=NS(models=NS(ras={}))), fema_check.Study("Creek", "", [])
    monkeypatch.setattr(T, "Reach", NS(of=lambda r: NS(line=[(-86.0, 39.9), (-86.0, 40.0)])))
    monkeypatch.setattr(T, "coordinates", lambda *a: 2965)
    T.save(run, study, [(model, f)], 2965, (-86.0, 40.0))
    a, b = T.load(run, 2965).reaches[0].sections[:2]
    sc = NS(valley=[Section(s, "9", x.line, 100.0, x.sta, x.z, (80.0, 120.0), x.n, x.lengths, theirs=x, table=(120.0, 1000.0)) for s, x in ((5280.0, a), (5600.0, b))])
    (k,) = T.bridges(sc)
    assert "other points" in k.more(1.35, 107.0) and "other points" in k.more(1.35) and T.from_its_crest(a, 111.2) is a  # below its lowest point, or above the level that FEMA's file names: that has another cause
    assert k.up.theirs is a and not T.told(sc)
    assert "as soon as it stands above its lowest point" in k.more(1.35, 110.2) and k.up.theirs.over and "10,40,2.6,0, 3, 3, , , 0.95, 0, 0,0,," in k.up.theirs.after[0]
    assert [y for y in k.up.theirs.after[0] if not y.startswith("10,40,")] == [y for y in a.after[0] if not y.startswith("10,40,")]
    assert "other points" in k.more(1.35, 110.2, (120.0, 106.0))  # the next time there is nothing left to take out
    T.keep_alone(run, sc)
    now = T.load(run, 2965).reaches[0].sections[0]
    assert T.over(run) == ["300"] and not T.alone(run) and now.over and now.after == k.up.theirs.after and "The road 1.00 miles below the dam: water runs over it" in T.told(sc)[0]


def test_ground_beside_a_road_of_femas_that_flows_from_the_bed_up(model, tmp_path, monkeypatch):
    """A cart path below a dam in Arkansas (AR00013) has ground without flow beside it whose rim stands 4 ft under FEMA's flood. HEC-RAS's table for that bridge held one level from 5,435 to 31,888 cfs, 2 ft too high at FEMA's flow,
    and without the rim it was right."""
    from types import SimpleNamespace as NS

    from openeap.hec import road_tables

    plain, x, _ = T.read(model)[0].sections
    assert plain.past_rims(500.0) is plain and x.past_rims(107.0) is x and x.above_rims().past_rims(500.0).past is None  # no such ground, a rim that the water does not reach, ground that never flows below its rim
    y = x.past_rims(107.5)
    assert y.past == 107.5 and not y.still() and x.still() and x.past is None and y.body == x.body[:x._still()[0]] + x.body[x._still()[1]:] and y.past_rims(107.5) is y and y.past_rims(200.0) is y
    again, all_up = y.past_rims(107.0), y.above_rims()  # a flood that does not reach the rim, and one that needs only the water above the rims to flow
    assert again.body is x.body and again.past is again.full is None and [q[3] for q in all_up.still()] == ["T"] and all_up.past is None and all_up.calm and all_up.past_rims(500.0) is all_up
    two = x.with_strip(np.array([[0.0, 112.0], [50.0, 113.0]]), 5.0)
    assert [q[3] for q in two.past_rims(200.0).still()] == ["T"] and len(two.still()) == 2
    f = tmp_path / "a.f01"
    f.write_text("\n".join(["Flow Title=x", "Number of Profiles= 1 ", "Profile Names=100YR", "River Rch & RM=Creek,Main            ,300     ", "    1000", "River Rch & RM=Creek,Main            ,200     ", "    1200", ""]))
    run, study = NS(outdir=tmp_path / "out", cache={}, project=NS(models=NS(ras={}))), fema_check.Study("Creek", "", [])
    monkeypatch.setattr(T, "Reach", NS(of=lambda r: NS(line=[(-86.0, 39.9), (-86.0, 40.0)])))
    monkeypatch.setattr(T, "coordinates", lambda *a: 2965)
    T.save(run, study, [(model, f)], 2965, (-86.0, 40.0))
    first = T.load(run, 2965)
    a, b = first.reaches[0].sections[:2]
    sc = NS(valley=[Section(s, "9", q.line, 100.0, q.sta, q.z, (80.0, 120.0), q.n, q.lengths, theirs=q, table=(120.0, 1000.0)) for s, q in ((5280.0, a), (5600.0, b))])
    (k,) = T.bridges(sc)
    was = road_tables._state(k)
    assert "other points" in k.more(1.35, 106.0) and k.beside == (a, b) and k.up.table[1] == 1350.0  # the water of that level does not reach the rim
    road_tables._put(k, was)
    assert "the ground beside that road open to the flow" in k.more(1.35, 111.2) and k.up.theirs is a and k.down.theirs.past == 111.2 and k.up.table == (120.0, 1000.0)
    now = road_tables._state(k)
    tries = road_tables.Tries(sc)
    assert tries.next([], np.array([[112.0, 107.2], [111.0, 106.0]])) == [] and k.down.theirs is now[0][1]  # this flood stands over the rim at its highest water
    step = road_tables.Step(100.0, 900.0, 111.2, 2.0)
    assert "other points" in tries.next([(k, [step], 2.0)], np.array([[112.0, 107.2]]))[0][1] and len(tries.had["9"][1]) == 1
    k.up.table = now[1]
    ((back, how, none),) = tries.next([(k, [step], 2.0)], np.array([[112.0, 106.0], [111.0, 106.9]]))  # and a smaller one does not
    assert back.up is k.up and "this flood does not reach" in how and none is None and k.down.theirs.body is b.body and tries.had["9"][1] == [] and tries.water == {"9": (112.0, 106.9)}
    assert "other points" in tries.next([(k, [step], 2.0)], np.array([[112.0, 107.2]]))[0][1] and k.down.theirs.past is None  # not taken out again, though this run is a little higher
    k.beside, k.up.table = now[0], (*now[1], road_tables.Given("8", ((0.0, 100.0), (900.0, 113.5)), ()))
    later = road_tables.Tries(sc)
    later.given.add("9")
    ((back, how, none),) = later.next([], np.array([[112.0, 106.0]]))
    assert "this flood does not reach" in how and k.up.table == now[1] and not later.given  # a table that the model gives goes with the ground that it was worked out for, and there can be another one
    k.beside, k.up.table = now
    assert not road_tables._same(was, now) and road_tables._same(now, road_tables._state(k)) and "other points" in k.more(1.35, 111.2) and k.down.theirs.past == 111.2
    T.keep_alone(run, sc)
    then = T.load(run, 2965)
    c = then.reaches[0].sections[1]
    assert T.past(run) == [["200", 111.2]] and not c.still() and c.past == 111.2 and [then.flows[id(q.body)] for q in then.reaches[0].sections[:2]] == [first.flows[id(q.body)] for q in (a, b)]
    assert [y[:47] for y in T.told(sc)] == ["The road 1.00 miles below the dam: the ground r"]
    k.down.theirs = b.past_rims(115.0)  # a later flood that needed more
    T.keep_alone(run, sc)
    assert T.past(run) == [["200", 115.0]]
    T.save(run, study, [(model, f)], 2965, (-86.0, 40.0))
    assert T.past(run) == [["200", 115.0]]  # the same model once more
    model.write_bytes(model.read_bytes().replace(b"Creek", b"Brook"))
    f.write_text(f.read_text().replace("Creek", "Brook"))
    T.save(run, study, [(model, f)], 2965, (-86.0, 40.0))
    assert not T.past(run)


def test_a_bridge_deep_under_water_gets_the_table_that_agrees_with_steady_flow(model, tmp_path, monkeypatch):
    """At a bridge below a dam in North Dakota (ND00039) HEC-RAS's table had FEMA's 8,000 cfs 1.3 ft higher than its own steady flow, with the same water below it. FEMA's file has the energy equation for high water. With pressure flow and a weir the table was right there, and
    without the losses of a stream that narrows and widens at every larger flow as well."""
    from types import SimpleNamespace as NS

    model.write_bytes(model.read_bytes().replace(b"BR Coef=-1 ", b"BR Coef=-1 , 0 , 0 ,, 0 ,,,0.8,-1,,0,"))
    f = tmp_path / "a.f01"
    f.write_text("\n".join(["Flow Title=x", "Number of Profiles= 1 ", "Profile Names=100YR", "River Rch & RM=Creek,Main            ,300     ", "    1000", ""]))
    run, study = NS(outdir=tmp_path / "out", cache={}, project=NS(models=NS(ras={}))), fema_check.Study("Creek", "", [])
    monkeypatch.setattr(T, "Reach", NS(of=lambda r: NS(line=[(-86.0, 39.9), (-86.0, 40.0)])))
    monkeypatch.setattr(T, "coordinates", lambda *a: 2965)
    T.save(run, study, [(model, f)], 2965, (-86.0, 40.0))

    def valley_of(m):
        a, b = m.reaches[0].sections[:2]
        a.known, b.known = (105.0, 1000.0), (104.9, 1000.0)
        return NS(valley=[Section(s, "9", q.line, 100.0, q.sta, q.z, (80.0, 120.0), q.n, q.lengths, theirs=q, table=(120.0, 1000.0)) for s, q in ((5280.0, a), (5600.0, b))])

    def flood(sc, off, steady=105.0):
        """What the tries do while each table is so many feet off by (drowned, flat), other points included. steady: the level in steady flow, None where that is not known for this step."""
        (k,), tries, said = T.bridges(sc), road_tables.Tries(sc), []
        while len(said) < 9:
            x = k.up.theirs
            far = off.get((x.drowned, x.flat), 0.0)
            bad = [(k, [road_tables.Step(1000.0, 1000.0, 105.0 + far, far, steady)], 0.0 if x.settled else far)] if far else []
            if not (new := tries.next(bad)):
                return said, k
            said.append(new[0][1].split(" that bridge")[0][:46])
        raise AssertionError(said)

    high, no_loss, points = "with pressure flow and a weir at", "without a loss where the water narrows above", "with other points in that table"
    sc = valley_of(T.load(run, 2965))
    said, k = flood(sc, {(False, False): 1.3})
    a, b = k.beside
    assert said == [high] and a.drowned and not a.flat and not a.settled and any(y.startswith("BR Coef=-1 , 0 , 0 ,, 0 ,,,0.8, 0 ,,0,") for y in a.after[0]) and T.under_water(a) is a
    T.keep_alone(run, sc)
    assert T.drowned(run) == {"pressure_and_weir.json": ["300"]} and "The bridge 1.00 miles below the dam: high water there is computed as pressure flow" in T.told(sc)[-1] and "counts no loss" not in T.told(sc)[-1]
    sc = valley_of(m := T.load(run, 2965))
    assert [x.drowned for x in m.reaches[0].sections] == [True, False, False] and m.flows[id(m.reaches[0].sections[0].body)] == 1000
    assert flood(valley_of(T.load(run, 2965)), {(True, False): 0.9}, steady=None)[0] == [no_loss]  # once the bridge is known to be deep under water, a step that steady flow says nothing about goes on from there
    said, k = flood(sc, {(True, False): 0.9})  # the next flood is a larger one
    a, b = k.beside
    assert said == [no_loss] and a.flat and b.flat and not a.settled
    text = ras1d_files._their_section(k.down, NS(htab_ft=0.5), "now", {"300": "9", "200": "8", "100": "7"})
    assert "Exp/Cntr=0,0" in text and sum(y.startswith("Exp/Cntr=") for y in text) == 1 and any(y.startswith("OpenEAP: the study's losses for water that narrows and widens are 0 here") for y in text)
    assert "Exp/Cntr=0,0" not in ras1d_files._their_section(T.replace(k.down, theirs=T.replace(b, flat=False)), NS(htab_ft=0.5), "now", {"300": "9", "200": "8", "100": "7"})
    T.keep_alone(run, sc)
    m = T.load(run, 2965)
    assert T.drowned(run)["no_losses_beside.json"] == ["300", "200"] and [x.flat for x in m.reaches[0].sections] == [True, True, False] and "counts no loss" in T.told(sc)[-1]
    # nothing helps: the best one stays, and the next flood leaves it at that
    for name in T.drowned(run):
        (tmp_path / "out/hec/ras" / T.FOLDER / name).unlink()
    sc = valley_of(T.load(run, 2965))
    said, k = flood(sc, (off := {(False, False): 1.9, (True, False): 1.1, (True, True): 1.6}))
    assert said == [high, no_loss, points, points, road_tables.BACK[:46]] and k.up.theirs.drowned and not k.up.theirs.flat and k.up.theirs.settled and k.up.table == (120.0, 1000.0)
    assert flood(sc, off)[0] == []
    T.keep_alone(run, sc)
    assert T.load(run, 2965).reaches[0].sections[0].settled and T.drowned(run) == {"pressure_and_weir.json": ["300"]}
    # nothing brings anything (SC01803): the bridge stays as FEMA's file has it. The other ways had left FEMA's flood where it was and put smaller ones up to 1.2 ft lower
    for last in (0.85, 0.76):  # the last way that was tried can be the best one by less than a tenth of a foot
        for name in T.drowned(run):
            (tmp_path / "out/hec/ras" / T.FOLDER / name).unlink()
        (tmp_path / "out/hec/ras" / T.FOLDER / T.SETTLED).unlink()
        sc = valley_of(T.load(run, 2965))
        said, k = flood(sc, {(False, False): 0.84, (True, False): 0.8, (True, True): last})
        assert said[:3] == [high, no_loss, points] and said[-1] == road_tables.BACK[:46] and not k.up.theirs.drowned and not k.up.theirs.flat and k.up.theirs.settled and k.up.table == (120.0, 1000.0)
        T.keep_alone(run, sc)
        assert T.load(run, 2965).reaches[0].sections[0].settled and T.drowned(run) == {} and not T.told(sc)


def test_ground_of_femas_that_carries_only_the_water_above_its_rim(model, monkeypatch):
    """In Lexington, Kentucky an old weir stands 50 ft above a road with culverts. When a dam failure's flood passed the rim of the ground beside the culverts, all of that ground began to carry flow at once, and HEC-RAS lost the flood
    with every way of computing. With only the water above the rim flowing there it got through. The highest water was within 0.6 ft of a run without the weir."""
    from types import SimpleNamespace as NS

    plain, x, _ = T.read(model)[0].sections
    assert plain.above_rims() is plain and x.still() == [(1000.0, 1080.0, 107.0, "F")]
    y = x.above_rims()
    assert y.still() == [(1000.0, 1080.0, 107.0, "T")] and y.calm and not x.calm and y.above_rims() is y
    rest = lambda q: q.body[:q._still()[0]] + q.body[q._still()[1]:]  # noqa: E731
    assert rest(y) == rest(x) and len(rest(x)) == len(x.body) - 4
    two = x.with_strip(np.array([[0.0, 112.0], [50.0, 113.0]]), 5.0)
    assert [q[3] for q in two.still()] == ["F", "T"] and [q[:3] for q in two.above_rims().still()] == [q[:3] for q in two.still()] and {q[3] for q in two.above_rims().still()} == {"T"}
    b, asked, had = _scene(model), [], []
    b.epsg, b.scene.valley = 2965, b.scene.sections[2:]
    for name, back in (("load", NS(reaches=[], study=None, flows={7: 900.0})), ("projection", None)):
        monkeypatch.setattr(T, name, lambda *a, back=back, **k: back)
    splice = T.splice
    monkeypatch.setattr(T, "stood", lambda run: "what steady flow gave")
    monkeypatch.setattr(T, "splice", lambda *a, calm, **k: asked.append([calm(at.s), calm(at.s + 5.0)]) or had.append(k["flows"]) or k["stood"] == "what steady flow gave" or pytest.fail(k["stood"]))
    monkeypatch.setattr(fema_check, "place", lambda *a: [])
    monkeypatch.setattr(fema_check, "whole_river", lambda *a: None)
    monkeypatch.setattr(T.roads, "summary", lambda *a: [])
    monkeypatch.setattr(T, "fits", lambda run: True)
    monkeypatch.setattr("openeap.hec.level.whose", lambda run: "fema")
    run = NS(cache={})
    at = next(q for q in b.scene.valley if q.theirs is not None and q.theirs.still())
    level = np.array([100.0, 106.0, 108.0, 106.0, 108.0])
    T.into(run, b)
    assert run.cache[ras1d.SWITCHES] == 1 and ras1d_run._passed(level, at) == 3 and T.told(b.scene) == []
    T.into(run, b, calm=[(at.s - 1.0, at.s + 1.0)])
    run.cache[ras1d.CALM] = True  # HEC-RAS lost the flood with every way of computing
    T.into(run, b)
    assert asked == [[False, False], [True, False], [True, True]] and had == [{7: 900.0}] * 3  # the study's flow, for the friction
    monkeypatch.setattr(T, "splice", splice)
    calm, there = _scene(model, calm=lambda s: s == at.s), lambda q: next(x for x in q.scene.sections[2:] if x.theirs is not None and x.s == at.s)
    assert there(calm).theirs.calm and ras1d_run._passed(level, there(calm)) == 0 and sum(q.theirs.calm for q in calm.scene.sections[2:] if q.theirs is not None) == 1
    calm.scene.valley = calm.scene.sections[2:]
    assert T.told(calm.scene)[0].startswith(f"At 1 of FEMA's cross sections, mile {at.s / 5280:.2f}, ground beside the stream carries only the water above its rim.")


def _scene(b_model, roads=(), water=118.0, further=True, change=lambda r: None, level=112.0, flow=None, used=False, ground=None, **more):
    """OpenEAP's own model of a straight river, 1,040 ft from the dam to the study's lower end, with the study's three sections in it. roads: (roads.Way, its crest)."""
    from types import SimpleNamespace as NS

    def ours(s):
        return Section(s, "9", np.array([[0.0, 1040.0 - s], [200.0, 1040.0 - s]]), 100.0, np.array([0.0, 80.0, 100.0, 120.0, 200.0]), np.array([140.0, 105.0, 100.0, 105.0, 140.0]), (80.0, 120.0), [(0.0, 0.05)], (77.0,) * 3)

    valley = [ours(20.0), ours(330.0), ours(600.0)]
    valley[-1].lengths = (0.0, 0.0, 0.0)
    pool = [NS(rs="", at=np.array([100.0, y]), theirs=None) for y in (1090.0, 1040.0)]
    scene = NS(valley=valley, sections=[*pool, *valley], nodes=[], inflows=[], dam_rs="", river_line=np.array([[100.0, 1040.0], [100.0, 440.0]]), outlet_line=None, outlet_slope=0.01, outlet_level=None, dam_profile=[(0.0, 130.0), (200.0, 130.0)])
    # a valley, and across it the road at the top of the second picture's 850 or 750 ft
    ground = ground or (lambda q: np.where(np.abs(np.asarray(q)[:, 1] % 100 - 50) < 15, 113.0 + 0.01 * np.abs(np.asarray(q)[:, 0] - 100), 112.0 + 0.05 * np.abs(np.asarray(q)[:, 0] - 100)))
    b = NS(scene=scene, river=np.array([[100.0, 1040.0], [100.0, 440.0]]), ground=NS(at=ground, step=5.0), banks=[], ways=[w for w, _ in roads], notes=[], datum=1.0,
           crests=[(w, line, len(line) // 2) for w, line in roads], channel=None)
    r = T.read(b_model)
    change(r)
    T.splice(b, r, NS(transform=lambda x, y: (x, y)), lambda s: level, None if water is None else NS(at=lambda s: np.full(len(s), water)), further=further, flow=flow, used=used, **more)
    return b


def test_a_side_stream_gets_its_wide_place_in_the_solver_of_a_dam_failure_only(model, monkeypatch):
    """The floods and the comparison in their solver have the second section 100 ft away, steady flow 10 ft."""
    asked, whole = [], T.their_roads.for_the_streams
    monkeypatch.setattr(T.their_roads, "for_the_streams", lambda out, nodes, mouths, at, beside, wide=True: asked.append(wide) or whole(out, nodes, mouths, at, beside, wide))
    for kind in ({"further": True}, {"further": False, "used": True}, {"further": False}):
        _scene(model, **kind)
    assert asked == [True, True, False]


def test_the_comparison_has_the_lengths_of_the_dam_failure_when_it_is_about_the_project(model):
    """The search for FEMA's model asks whether a file is the one behind FEMA's levels, so it runs with FEMA's own lengths. The project's own comparison is about the model that its floods run through."""
    flows = {}

    def wrong(r):
        r[0].sections[0].after.clear()
        r[0].sections[0].lengths = (400.0, 100.0, 400.0)
        flows.update({id(x.body): 900.0 for x in r[0].sections})

    first = lambda **k: next(x for x in _scene(model, change=wrong, flows=flows, **k).scene.sections if x.theirs is not None)  # noqa: E731
    study, fitted = [first(water=w, further=False) for w in (None, 101.0)], [first(water=None, further=False, used=True), first(water=101.0, further=False, used=True), first(water=101.0)]
    assert [x.lengths for x in study] == [(400.0, 100.0, 400.0)] * 2 and [x.lengths for x in fitted] == [(100.0, 100.0, 100.0)] * 3
    assert [[v for _, v in x.theirs.n] for x in study] == [[0.08, 0.04, 0.08]] * 2  # and with the lengths the roughness that keeps what the water loses
    assert all(x.theirs.n[0][1] == x.theirs.n[2][1] > 0.1 and 0.04 < x.theirs.n[1][1] < 0.06 and [v for _, v in x.n] == [v for _, v in x.theirs.n] for x in fitted)  # see test_their_friction.py
    stood = first(water=101.0, stood=[["300", 145.0, 112.9, 900.0], ["200", 240.0, 112.5, 900.0], ["100", 340.0, 112.0, 900.0]])
    assert stood.theirs.n[1][1] > 1.3 * fitted[0].theirs.n[1][1] and stood.theirs.carried and not study[0].theirs.carried  # FEMA's own model lets the flood fall farther there than the energy equation from the study's file
    told = lambda **k: next(y for y in _scene(model, change=wrong, **k).notes if "FEMA's own HEC-RAS model" in y)  # noqa: E731
    assert "times that model's in the channel and" in told(water=101.0) and "times that model's" not in told(water=101.0, further=False)
    # somebody's own model, calibrated in unsteady flow
    x = first(water=101.0, fit=False)
    assert x.lengths == (400.0, 100.0, 400.0) and [v for _, v in x.theirs.n] == [0.08, 0.04, 0.08]
    said = [y for y in _scene(model, change=wrong, water=101.0, fit=False, given=True).notes if "cross sections, bridges and roughness of" in y]
    assert "of the HEC-RAS model that you gave: 3 sections" in said[0] and "FEMA" not in said[0] and "times that model's" not in said[0]


def test_the_studys_flow_reaches_the_friction(model, monkeypatch):
    """346: FEMA's flow belongs to the lines of a section in the file, and a section whose ground is made calm has other lines."""
    asked, flows = [], {}
    monkeypatch.setattr(T.their_friction, "kept", lambda row, was, level, flow, published, stood: asked.append(([flow(x) for x in row if x.theirs is not None], published, [stood(x) for x in row if x.theirs is not None])))
    for calm in (False, True):
        flows.clear()
        _scene(model, change=lambda r: flows.update({id(r[0].sections[1].body): 900.0}), flows=flows, calm=lambda s, calm=calm: calm, published=[150.0], stood=[["200", 250.0, 112.5, 890.0]])
    assert asked == [([None, 900.0, None], [150.0], [None, (112.5, 890.0), None])] * 2


def test_what_steady_flow_does_in_femas_model_is_found_by_its_place():
    rows = [["300", 140.0, 113.4, 900.0], ["200", 240.0, 112.4, 890.0]]
    assert T._near(rows, 150.0) == (113.4, 900.0) and T._near(rows, 190.1) is None and T._near([], 140.0) is None
    assert T.covered([["300", 141.0, 0, 0], ["300.5", 151.0, 0, 0]], rows) and not T.covered([["300", 141.0, 0, 0], ["100", 340.0, 0, 0]], rows)


def test_femas_own_losses_for_unsteady_flow_do_not_count_twice(model):
    """352: FEMA's file below a dam in Nevada (NV00147) has them at 31 sections. What the water loses there is in the roughness already that the solver of the dam failure gets."""
    x = T._as_ours(140.0, T.read(model)[0].sections[1], np.array([100.0, 900.0]), 141.0)
    x.rs, x.theirs = "300", T.replace(x.theirs, body=[*(y for y in x.theirs.body if "Exp/Cntr" not in y), "Exp/Cntr(USF)=0.3,0.1", "Exp/Cntr=0.5,0.3"], after=[], aside=[])
    losses = lambda: [y for y in _their_section(x, Scene(), "now", {}) if y.startswith("Exp/Cntr")]
    assert losses() == ["Exp/Cntr(USF)=0.3,0.1", "Exp/Cntr=0.5,0.3"]
    x.theirs = T.replace(x.theirs, carried=True)
    assert losses() == ["Exp/Cntr=0.5,0.3"]


def test_femas_sections_reach_as_high_as_the_flood_before_hec_ras_has_computed_it(model):
    """Below a dam in Kentucky the first look at the flood ran through sections as short as FEMA drew them. The water climbed 13 ft above their ends as between two walls, and HEC-RAS lost its solution with every way of computing."""
    drawn, small, large = (_scene(model, water=None, flow=f) for f in (None, lambda s: 200.0, lambda s: 40000.0))
    theirs = lambda b: [x for x in b.scene.sections if x.theirs is not None]  # noqa: E731
    width, ends = (lambda b: [float(x.sta[-1]) for x in theirs(b)]), (lambda b: [float(min(x.z[0], x.z[-1])) for x in theirs(b)])
    assert width(small) == width(drawn)  # a flood that fits between their ends changes nothing
    assert min(np.array(width(large)) - width(drawn)) > 50.0
    level = ras1d.low_water(theirs(large), lambda s: 40000.0, large.scene.outlet_slope, 150.0, sea=large.scene.outlet_level)
    assert (np.array(ends(large)) > level).all() and not (np.array(ends(drawn)) > level).any()
    there = _scene(model, water=118.0, flow=lambda s: 4e6)  # once HEC-RAS has shown how high the flood stands, that counts
    assert width(there) == width(_scene(model, water=118.0))


def _way(how="wall", s=190.0, name="Mill Rd", parts=None, kind="road", dam=None):
    from openeap.hec.roads import Road, Way

    road = Road(name.lower(), name, kind, s, (100.0, 1040.0 - s), -np.pi / 2, 8.0, 113.0, 101.0)
    return Way(road, how, 30.0, stream=30.0, parts=parts or {}, said="blocked" if how == "wall" else how, by="you", dam=dam)


def test_a_closed_road_stands_on_femas_sections_and_not_its_bridge(model, monkeypatch):
    """With FEMA's model in the project its bridges stood open in the 1D model, whatever the list of roads said, and the results had no word on those roads. In Kansas it was five roads that the user had blocked."""
    from openeap.hec import road_files, road_ground, their_roads

    monkeypatch.setattr(road_ground, "as_met", lambda gr, line, x, z, above, below: z)
    monkeypatch.setattr(their_roads, "_feet", lambda *a: {-1: 60.0, 1: 60.0})
    line = np.array([[-400.0, 850.0], [100.0, 850.0], [600.0, 850.0]])
    bridge = [*deck(4, (1000, 1090, 1110, 1200), (114, 113, 113, 114), (None, 111, 111, None)), "BR Coef=-1 ", ""]
    change = lambda r: setattr(r[0].sections[0], "after", [bridge])  # noqa: E731
    b = _scene(model, [(_way(), line)], change=change)
    (k,), x = b.scene.nodes, b.scene.sections[3]
    assert k.up is x and not x.theirs.after and x.theirs.closed and k.down is b.scene.sections[4] and int(x.rs) > int(k.rs) > int(k.down.rs)
    assert (k.dist, k.wide_ft, k.room_ft) == (10.0, 40.0, 89.0) and k.way.top == pytest.approx(112.0, abs=0.1) and [w.how for w in b.ways] == ["wall"]
    lo = float(x.theirs.sta[0])  # the section is longer than in the file, and the crest of the lidar goes on over it
    assert lo < 950 and np.interp([1080 - lo, 1100 - lo, 1120 - lo], *k.top_up) == pytest.approx([113.2, 113, 113.2], abs=0.1) and k.top_up[1][0] == pytest.approx(x.z[0] + 0.2, abs=0.05)
    assert np.interp([1000 - lo, 1200 - lo], *k.top_up) == pytest.approx([117.2, 117.2], abs=0.1)  # the hillside beside it stands higher there, and the water has to get over that
    text = _their_section(x, Scene(), "now", {}, road=road_files.node(k))
    heads = [y.split("=")[1].split(",")[:2] for y in text if y.startswith("Type RM")]
    assert [(int(a), int(c)) for a, c in heads] == [(1, int(x.rs)), (3, int(k.rs))]
    i = next(i for i, y in enumerate(text) if y.startswith("Deck Dist"))
    assert text[i + 1].startswith("10,40,") and float(text[i + 2][:8]) == pytest.approx(lo, abs=0.1)
    assert any("FEMA's model has an opening under 1 of these roads" in n and "Mill Rd (mile" in n for n in b.notes) and any("is blocked" in n for n in b.notes)
    # where the lidar shows no bank FEMA's road surface serves
    (k,) = _scene(model, [(_way(), line[:1])], change=change).scene.nodes
    assert k.way.top == pytest.approx(112.0) and np.interp(1000 - lo, *k.top_up) == pytest.approx(114)
    # an open one keeps what FEMA has, and the results know it
    b = _scene(model, [(_way("open"), line)], change=change)
    (w,) = b.ways
    assert not b.scene.nodes and b.scene.sections[3].theirs.after and w.how == "structure" and w.by == "FEMA's model" and w.parts["kind"] == "bridge" and w.top == 112.0 and w.parts["chord_ft"] == pytest.approx(110.0, abs=0.1)
    # the comparison with FEMA's levels has FEMA's bridge, whatever the list says
    b = _scene(model, [(_way(), line)], change=change, further=False)
    assert not b.scene.nodes and b.scene.sections[3].theirs.after and not b.ways


def _over(line, x, low, up=(3.0, 6.0, 12.0, 24.0), rims=()):
    """What HEC-RAS lets over a road with this line in front of a section, as a share of what the road alone would let over it: (level less crest) ^ 1.5 for every foot. low: its own levels, foot for foot."""
    u = np.arange(0.5, x.sta[-1], 1.0)
    ground = np.interp(u, x.sta, x.z)
    for a, b, level in rims:
        ground = np.where((u >= a) & (u <= b), np.maximum(ground, level), ground)
    crest = np.maximum(np.interp(u, *line), ground)
    return np.mean([(np.clip(low.min() + h - crest, 0, None) ** 1.5).sum() / (np.clip(low.min() + h - low, 0, None) ** 1.5).sum() for h in up])


def test_a_closed_road_keeps_its_room_on_a_section_that_stands_elsewhere():
    """In Kentucky the low part of a road lay beside the channel of FEMA's section above it, 570 ft up the valley and around a bend, and with half of its length. The hill in that section took half of the rest, and the flood stood
    feet too high."""
    from types import SimpleNamespace as NS

    from openeap.hec.their_roads import _laid

    x = NS(sta=np.array([0.0, 500.0, 600.0, 640.0, 740.0, 1000.0]), z=np.array([160.0, 112.0, 100.0, 100.0, 112.0, 160.0]), mid=620.0)
    sta = np.arange(0.0, 1001.0, 5.0)
    z = 110.0 + 0.08 * np.maximum(np.abs(sta - 300.0) - 120.0, 0.0)  # its low part is 240 ft wide and lies 320 ft to the left
    foot = np.interp(np.arange(0.5, 1000.0, 1.0), sta, z)
    top = _laid(sta, sta - 300.0, z, x)
    assert _over((sta, z), x, foot) < 0.35 and _over(top, x, foot) > 0.75
    lowest = top[0][top[1] < 110.05]
    assert lowest.min() == pytest.approx(500.0, abs=5.0) and lowest.max() == pytest.approx(740.0, abs=5.0)  # over the lowest ground, which is 240 ft wide there
    u = np.arange(0.5, 1000.0, 1.0)
    assert np.sort(np.interp(u, *top)) == pytest.approx(np.sort(foot), abs=0.2)  # as long at each height as it is
    left, right = top[1][top[0] < 620.0], top[1][top[0] > 620.0]
    assert (np.diff(left) <= 1e-9).all() and (np.diff(right) >= -1e-9).all()  # and it rises to both sides
    # one that stands right already stays where the map has it, a longer one brings its lowest part, and a shorter one goes on level
    over = z[np.clip(np.arange(len(z)) - 64, 0, None)]
    stays = _laid(sta, sta - 620.0, over, x)
    assert stays[1] == pytest.approx(np.interp(stays[0], sta, over)) and len(stays[0]) == 201
    far = _laid(sta - 700.0, sta - 300.0, z, x)  # the low part lies past the section's left end
    assert _over(far, x, foot) > 0.75
    short = _laid(np.array([250.0, 350.0]), np.array([-50.0, 50.0]), np.array([112.0, 110.0]), x)
    assert short[1].min() == pytest.approx(110.0, abs=0.1) and short[1].max() == pytest.approx(112.0, abs=0.1)
    # where the section stands across the road the map would have it too short on it, and at a bend of the section too long
    flat, low = NS(sta=np.array([0.0, 1.0, 999.0, 1000.0]), z=np.array([160.0, 100.0, 100.0, 160.0]), mid=500.0), lambda line: float((np.interp(u, *line) < 110.05).sum())
    for turned in (0.5, 1.0, 1.02, 2.0):
        by = _laid(500.0 + turned * (sta - 300.0), sta - 300.0, z, flat)
        assert low(by) == pytest.approx(240.0, abs=6.0) and (len(by[0]) > 202) == (turned in (0.5, 2.0))
    # over an opening the road stays the road at the stream
    kept = _laid(sta, sta - 700.0, z, x, wide=30.0)
    there = np.abs(kept[0] - 620.0) < 15.0
    assert kept[1][there] == pytest.approx(np.interp(kept[0][there] + 80.0, sta, z), abs=0.05) and kept[1][there].min() > 130.0 and _over(kept, x, foot) > 0.5


def test_a_closed_road_longer_than_femas_sections_keeps_its_whole_crest(model, monkeypatch):
    """The valley at a road can be wider than at FEMA's sections above and below it. At a road in Kentucky (KY00052) a third of its low part had no room over the section above. HEC-RAS takes the smaller flow of the road's two lines, so both get
    the rest over a strip past their section's end."""
    from openeap.hec import road_files, road_ground, their_roads

    monkeypatch.setattr(road_ground, "as_met", lambda gr, line, x, z, above, below: z)
    monkeypatch.setattr(their_roads, "_feet", lambda *a: {-1: 30.0, 1: 30.0})
    line = np.array([[600.0, 850.0], [100.0, 850.0], [-400.0, 850.0]])

    def wide(q):  # at the road, and only there, the valley is 1,000 ft wide. FEMA's sections stand 50 ft above it and below it
        off, far = np.abs(np.asarray(q)[:, 0] - 100), np.abs(np.asarray(q)[:, 1] - 850)
        return np.select([far < 15, far < 45], [113.0 + 0.004 * off, 105.0 + 0.004 * off], 112.0 + 0.05 * off)

    def take(rows, n, per_row):  # the next n numbers of a file with 8 characters each
        return [float(y[8 * i:8 * i + 8]) for y in [next(rows) for _ in range(-(-n // per_row))] for i in range(len(y.rstrip()) // 8)]

    drop = lambda r: r[0].sections[0].after.clear()  # noqa: E731
    (k,) = _scene(model, [(_way(), line)], change=drop, ground=wide).scene.nodes
    deck = iter(road_files.node(k))
    next(y for y in deck if y.startswith("Deck Dist"))
    counts = [int(v) for v in next(deck).split(",")[4:6]]
    lines = [[take(deck, n, 10) for _ in range(3)] for n in counts]  # stations, top, underside
    crest = 113.0 + 0.004 * np.abs(np.arange(-499.5, 500.0, 1.0))
    room = lambda z, level: (np.maximum(level - z, 0.0) ** 1.5).sum()  # noqa: E731
    for x, (sta, top, _) in zip((k.up, k.down), lines):
        text = iter(_their_section(x, Scene(), "now", dict.fromkeys(("300", "200", "100"), "1")))
        n = int(next(y for y in text if y.startswith("#Sta/Elev")).split("=")[1])
        ground = np.array(take(text, 2 * n, 10)).reshape(-1, 2).T
        assert x.sta[-1] == 320.0 and ground[0][-1] == pytest.approx(sta[0] + 1120.0, abs=1.5) and ground[1][-1] > 170.0  # FEMA's section itself stays as wide as it is
        at = np.arange(ground[0][0] + 0.5, ground[0][-1])
        over = np.maximum(np.interp(at, sta, top), np.interp(at, *ground))
        assert all(room(over, level) == pytest.approx(room(crest, level), rel=0.02) for level in (114.0, 115.0, 117.0))
        assert "    1260    2060   113.4" in list(text) or x is k.down  # and no water runs along the valley under the road there
    # so does one whose section has all the points that HEC-RAS takes already
    def full(r):
        drop(r)
        x = r[0].sections[0]
        sta = np.unique(np.r_[np.linspace(1000.0, 1200.0, 487).round(2), 1080.0, 1120.0])
        x.sta, x.z = sta, np.interp(sta, [1000.0, 1010.0, 1080.0, 1100.0, 1120.0, 1190.0, 1200.0], [190.0, 110.0, 105.0, 100.0, 105.0, 110.0, 190.0])

    (f,) = _scene(model, [(_way(), line)], change=full, ground=wide).scene.nodes
    assert len(f.up.theirs.sta) > 480 and f.rest[0][-1][0] > 750.0 and len(f.up.theirs.with_strip(f.rest[0], 1.0).sta) <= f.up.theirs.room()
    # one that has room there needs none
    (k,) = _scene(model, [(_way(), line)], change=drop).scene.nodes
    assert k.up.crest is None and k.down.crest is None and k.rest == (None, None)


def test_the_low_part_of_a_closed_road_has_its_room_only_once(model, monkeypatch):
    """At a highway in Kentucky (KY00209) the lowest 35 ft of an underpass stood a few tenths of a foot too high over FEMA's section, HEC-RAS had them once more over a strip past the section's end, and 19,700 cfs ran over the road. In 2D
    it was 13,500."""
    from openeap.hec import road_ground, their_roads

    monkeypatch.setattr(road_ground, "as_met", lambda gr, line, x, z, above, below: z)
    monkeypatch.setattr(their_roads, "_feet", lambda *a: {-1: 30.0, 1: 30.0})

    def ground(q):  # a road 130 ft high with a low place of 40 ft on its right side
        x, far = np.asarray(q)[:, 0], np.abs(np.asarray(q)[:, 1] - 850)
        return np.select([far < 15, far < 45], [np.where(np.abs(x - 160) < 20, 112.0, 130.0), np.full(len(x), 105.0)], 112.0)

    def change(bench):
        def on(r):
            x = r[0].sections[0]
            x.after.clear()
            x.sta, x.z = np.array([1000.0, 1080.0, 1100.0, 1120.0, 1135.0, 1185.0, 1200.0]), np.array([114.0, 105.0, 100.0, 105.0, bench, bench, 114.0])
        return on

    line = np.array([[-400.0, 850.0], [100.0, 850.0], [600.0, 850.0]])
    (k,) = _scene(model, [(_way(), line)], change=change(111.9), ground=ground).scene.nodes
    low = np.interp(k.up.mid + np.arange(47.0, 74.0), *k.top_up)
    assert low == pytest.approx(np.full(27, 112.1), abs=0.02) and np.interp(k.up.mid + np.array([-20.0, 0.0, 20.0]), *k.top_up).min() > 129.0  # it stands where the map has it
    assert k.rest == (None, None) and k.up.crest is None and k.top_up[0][-1] == k.up.sta[-1]
    monkeypatch.setattr(their_roads, "NEAR_FT", 0.0)
    (k,) = _scene(model, [(_way(), line)], change=change(111.9), ground=ground).scene.nodes
    assert k.rest[0] is not None and k.rest[0][0].tolist() == [0.0, 112.0] and k.rest[0][-1][0] > 25.0


def test_ground_beside_a_closed_road_flows_once_the_water_runs_over_the_road(model, monkeypatch):
    """FEMA has the ground beside a bridge still up to the height of the road there. The lidar's road can have a low place beside it, and HEC-RAS lets no water over a road in front of still ground: at a highway in Kentucky the design flood
    stood 25 ft over such a place."""
    from openeap.hec import road_ground, their_roads

    monkeypatch.setattr(road_ground, "as_met", lambda gr, line, x, z, above, below: z)
    monkeypatch.setattr(their_roads, "_feet", lambda *a: {-1: 60.0, 1: 60.0})
    line = np.array([[-400.0, 850.0], [100.0, 850.0], [600.0, 850.0]])

    def change(r):
        r[0].sections[0].after = [[*deck(4, (1000, 1090, 1110, 1200), (114, 113, 113, 114), (None, 111, 111, None)), "BR Coef=-1 ", ""]]
        for x in r[0].sections[:2]:
            i, _ = x._still()
            x.body[i:i] = T._still_lines([(1000.0, 1080.0, 119.0, "F"), (1120.0, 1140.0, 104.0, "T"), (1140.0, 1200.0, T.math.inf, "T")])

    b = _scene(model, [(_way(), line)], change=change)
    (k,) = b.scene.nodes
    for x, top in ((k.up, k.top_up), (k.down, k.top_down)):
        lo = x.theirs.sta[0]
        first, second, third = x.theirs.still()
        assert first[2] == pytest.approx(np.interp(1080.0 - lo, *top), abs=0.05) and first[2] < 114.5 and first[3] == "F"
        assert second[2:] == (104.0, "T") and third[2] == pytest.approx(np.interp(1140.0 - lo, *top), abs=0.05) and third[3] == "T"
    # an open road and one that holds nothing back leave FEMA's ground as it is
    for how, at in (("open", line), ("wall", line[:1])):
        b = _scene(model, [(_way(how), at)], change=(change if how == "open" else lambda r: (change(r), setattr(r[0].sections[0], "after", [[*deck(4, (1000, 1090, 1110, 1200), (99, 99, 99, 99), (None, 98, 98, None)), "BR Coef=-1 ", ""]]))))
        assert not b.scene.nodes and [q[2] for q in b.scene.sections[3].theirs.still()] == [119.0, 104.0, T.math.inf]


@pytest.mark.parametrize("still", ["F", "T"])
def test_a_closed_road_stands_where_the_ground_beside_the_stream_is_made_calm(model, monkeypatch, still):
    """Below a dam in Ohio (OH00717) the flow jumped at a road that was closed, OpenEAP made the ground beside it calm for the next run, and stopped with an error of its own: it looked for the road's section by the lines that it had in
    FEMA's file. still: whether all of that ground flows once the water is over its rim, or only the water above."""
    from openeap.hec import road_ground, their_roads

    monkeypatch.setattr(road_ground, "as_met", lambda gr, line, x, z, above, below: z)
    monkeypatch.setattr(their_roads, "_feet", lambda *a: {-1: 60.0, 1: 60.0})
    line = np.array([[-400.0, 850.0], [100.0, 850.0], [600.0, 850.0]])

    def change(r, top=113):
        x = r[0].sections[0]
        x.after = [[*deck(4, (1000, 1090, 1110, 1200), (top + 1, top, top, top + 1), (None, 111, 111, None)), "BR Coef=-1 ", ""]]
        i, _ = x._still()
        x.body[i:i] = T._still_lines([(1000.0, 1080.0, 107.0, still)])

    b = _scene(model, [(_way(), line)], change=change, calm=lambda s: True)
    (k,), x = b.scene.nodes, b.scene.sections[3]
    assert k.up is x and x.theirs.closed and not x.theirs.after and x.theirs.calm == (still == "F") and [q[3] for q in x.theirs.still()] == ["T"]
    # a road that holds nothing back: what FEMA has there stays
    b = _scene(model, [(_way(), line[:1])], change=lambda r: change(r, 99), calm=lambda s: True)
    x = b.scene.sections[3]
    assert not b.scene.nodes and x.theirs.after and not x.theirs.closed and x.theirs.calm == (still == "F")


@pytest.mark.parametrize("how", ["wall", "open"])
def test_a_road_is_read_where_it_stands_in_the_model(model, monkeypatch, how):
    """403: on the map a road can lie up to 200 ft above or below FEMA's crossing. Its results were then read at two sections that are both on the same side of it: a road in South Carolina under 3 ft of water was called dry."""
    from types import SimpleNamespace as NS

    from openeap.hec import road_ground, their_roads
    from openeap.hec.ras1d_run import Places1D

    monkeypatch.setattr(road_ground, "as_met", lambda gr, line, x, z, above, below: z)
    monkeypatch.setattr(their_roads, "_feet", lambda *a: {-1: 60.0, 1: 60.0})
    line = np.array([[-400.0, 850.0], [100.0, 850.0], [600.0, 850.0]])
    bridge = [*deck(4, (1000, 1090, 1110, 1200), (114, 113, 113, 114), (None, 111, 111, None)), "BR Coef=-1 ", ""]
    change = lambda r: setattr(r[0].sections[0], "after", [bridge])  # noqa: E731
    first = _scene(model, [(_way(how), line)], change=change).scene.sections
    a, z = first[3].s, first[4].s
    for s in (190.0, a - 60.0, a, a + 0.5, z - 0.5, z, z + 80.0):
        b = _scene(model, [(_way(how, s=s), line)], change=change)
        v, (w,) = b.scene.sections[2:], b.ways  # without the two in the lake
        up, down = Places1D.beside(NS(s=np.array([x.s for x in v])), w.s)
        assert v[up] is b.scene.sections[3] and v[down] is b.scene.sections[4], s
        assert w.road.s == s  # the tables and the map name the road where the map has it


def test_a_road_that_femas_model_does_not_have(model, monkeypatch):
    from openeap.hec import road_ground, their_roads

    monkeypatch.setattr(road_ground, "as_met", lambda gr, line, x, z, above, below: z)
    monkeypatch.setattr(their_roads, "_feet", lambda *a: {-1: 60.0, 1: 60.0})
    line = np.array([[-400.0, 750.0], [100.0, 750.0], [600.0, 750.0]])

    def change(r):
        r[0].sections[0].after, r[0].sections[1].aside = [], []

    b = _scene(model, [(_way(s=290.0), line)], change=change)
    (k,) = b.scene.nodes
    assert k.up is b.scene.sections[4] and k.up.theirs.rs == "200" and k.dist + k.wide_ft + 1.0 <= k.up.lengths[1] and k.dist > 20 and k.way.top == pytest.approx(112.0, abs=0.1) and not any("opening under" in n for n in b.notes)
    b = _scene(model, [(_way("open", s=290.0), line)], change=change)
    assert not b.scene.nodes and [w.said for w in b.ways] == ["open: FEMA's model has no road bank there"] and not any("Size from" in n for n in b.notes)
    b = _scene(model, [(_way(s=290.0), line)], change=lambda r: (change(r), setattr(r[0].sections[1], "lengths", (7.0, 7.0, 7.0))))  # no room for a road
    assert not b.scene.nodes and not b.ways and any(n.startswith("Not in this 1D model as you said") and "Mill Rd" in n for n in b.notes)


def test_two_roads_between_the_same_two_sections_of_femas(model, monkeypatch):
    """Two blocked roads beside each other, say a street and a railroad, can lie between the two sections at one bridge of FEMA's. Both came into that stretch under one river station."""
    from openeap.hec import road_ground, their_roads

    monkeypatch.setattr(road_ground, "as_met", lambda gr, line, x, z, above, below: z)
    monkeypatch.setattr(their_roads, "_feet", lambda *a: {-1: 60.0, 1: 60.0})
    line = lambda s: np.array([[x, 1040.0 - s] for x in (-400.0, 100.0, 600.0)])  # noqa: E731
    for first, second in ((150.0, 185.0), (195.0, 230.0)):  # the bridge is the one nearer to the middle of the two sections
        b = _scene(model, [(_way(s=s, name=name), line(190.0)) for s, name in sorted([(first, "One"), (second, "Two")])])
        (k,) = b.scene.nodes
        assert k.way.road.name == ("Two" if first < 160 else "One") and k.up.theirs.closed and not k.up.theirs.after
        assert any(n.startswith("Not in this 1D model as you said") and ("One" if first < 160 else "Two") in n for n in b.notes)


def test_another_dam_can_not_fail_on_femas_sections(model):
    from types import SimpleNamespace as NS

    line = np.array([[-400.0, 750.0], [100.0, 750.0], [600.0, 750.0]])
    dam = lambda fails: _way("structure", s=290.0, name="Upper Lake Dam", parts={"kind": "dam", "curve": [(100.0, 0.0), (110.0, 50.0)]}, kind="dam", dam=fails)  # noqa: E731
    with pytest.raises(HecError, match="Upper Lake Dam, .* is to fail in the flood too.*Choose 2D"):
        _scene(model, [(dam(NS()), line)])
    b = _scene(model, [(dam(None), line)])  # one that holds stands there once, as FEMA has it. In Arkansas FEMA's weir stood 300 ft from the lidar's
    assert not b.scene.nodes and not b.ways and any("this model has this dam only as FEMA's model does" in n for n in b.notes)


def test_the_parts_of_several_openings_reach_the_longer_ends(model):
    """332: under a road with several openings each has its part of the sections, from end to end. So those sections stayed as short as in the study: below a dam in Ohio the flood of its failure stood 10 ft above their ends."""
    road = [*deck(2, (1000, 1200), (112, 112), (None, None)), "BC Mult= 3 ,1000,1120,1000,1110", "BC Mult= 1 ,1120,1200,1110,3000.5", "BC HTab HWMax=3", ""]
    change = lambda r: setattr(r[0].sections[0], "after", [road])  # noqa: E731
    x, y = (q.theirs for q in _scene(model, change=change).scene.sections[3:5])
    assert min(x.z[0], x.z[-1], y.z[0], y.z[-1]) > 118.0 and x.sta[0] < 990 and y.sta[-1] > 1210
    (first, last), rest = [[float(v) for v in q[8:].split(",")] for q in x.after[0] if q.startswith("BC Mult=")], [q for q in x.after[0] if not q.startswith("BC Mult=")]
    assert first == pytest.approx([3, x.sta[0], 1120, y.sta[0], 1110], abs=0.01) and last == pytest.approx([1, 1120, x.sta[-1], 1110, 3000.5], abs=0.01) and rest == [q for q in road if not q.startswith("BC Mult=")]
    assert _scene(model, change=change, water=None).scene.sections[3].theirs.after == [road]  # as in the study


def test_two_sections_between_two_structures(model):
    """HEC-RAS: "Bridge/Culvert must have two cross sections upstream for unsteady flow computations". FEMA's flood is a steady one, and its model of a creek in Arkansas has a single section between a weir and a bridge."""
    def change(r):
        r[0].sections[0].after = [["Type RM Length L Ch R = 5 ,250     ,,,", "#Inline Weir SE= 2 ", "    1000     103    1200     103", "IW Dist,WD,Coef,Skew,MaxSub,Min_El,Is_Ogee,SpillHt,DesHd", "10,5,2.6,0,0.98,, 0 ,,,,,", ""]]
        r[0].sections[1].after, r[0].sections[1].aside = [BRIDGE], []

    for further in (True, False):
        v = _scene(model, change=change, further=further).scene.sections[2:]
        assert [x.theirs.rs if x.theirs else "" for x in v] == ["", "300", "200", "200", "100"] and [len(x.theirs.after) if x.theirs else 0 for x in v] == [0, 1, 0, 1, 0]
        assert v[1].lengths[1] == 100.0 and v[2].lengths == (10.0,) * 3 and v[3].lengths[1] == 100.0 and np.hypot(*(v[2].line[0] - v[3].line[0])) == pytest.approx(10.0)
        assert [int(x.rs) for x in v] == sorted({int(x.rs) for x in v}, reverse=True) and v[2].s == pytest.approx(230.0) and np.array_equal(v[2].z, v[3].z)


def test_a_second_section_stands_close_behind_a_low_dam_of_the_study(model, monkeypatch):
    """Right below a weir the solver of a dam failure lets the water start from rest, and counts what that takes as far as half of the way to the next section, HEC-RAS 6.2 twice (bug 423, test_their_friction.py has the levels)."""
    from openeap.hec import road_ground, their_roads

    weir = ["Type RM Length L Ch R = 5 ,250     ,,,", "#Inline Weir SE= 2 ", "    1000     103    1200     103", "IW Dist,WD,Coef,Skew,MaxSub,Min_El,Is_Ogee,SpillHt,DesHd", "10,5,2.6,0,0.98,, 0 ,,,,,", ""]

    def there(after=weir, aside=(), across=100.0, on=100.0, roads=(), under=(), **more):
        def change(r):
            a, b, _ = r[0].sections
            a.after, a.lengths, b.after, b.aside, b.lengths = [after], (across,) * 3, list(under), list(aside), (on + 20.0, on, on - 20.0)
        b = _scene(model, roads=roads, change=change, stood=[["300", 145.0, 113.0, 900.0], ["200", 245.0, 112.0, 900.0], ["100", 345.0, 111.0, 900.0]], **more)
        return b.scene, [x for x in b.scene.sections[2:] if x.theirs is not None]

    stands, kept = [], T.their_friction.kept
    monkeypatch.setattr(T.their_friction, "kept", lambda row, was, level, flow, published, stood: (stands.append([stood(x) for x in row if x.theirs is not None]), kept(row, was, level, flow, published, stood)))
    scene, (above, below, double, last) = there()
    assert [round(z, 2) for z, _ in stands[0]] == [113.0, 112.0, 111.75, 111.0]  # FEMA's own flood at the second one is between those of its neighbors
    assert [x.theirs.rs for x in (above, below, double, last)] == ["300", "200", "200", "100"] and [x.theirs.again for x in (above, below, double, last)] == [False, False, True, False]
    assert [x.s for x in (above, below, double, last)] == [140.0, 240.0, 265.0, 340.0] and (below.lengths[1], double.lengths[1]) == (25.0, 75.0) and double.line[0][1] == pytest.approx(775.0)
    assert np.array_equal(double.z, below.z) and not double.theirs.after and len(above.theirs.after) == 1 and [int(x.rs) for x in (above, below, double, last)] == [201, 101, 76, 1]
    assert scene.river_line[-3:].tolist() == [[100.0, 800.0], [100.0, 775.0], [100.0, 700.0]] and double.theirs.known == pytest.approx((111.75, 900.0))
    assert ras1d_files._now(scene)["200"] == "101" and below.theirs.carried and double.theirs.carried  # both have the roughness for that solver
    assert sum(below.theirs.lengths) + sum(double.theirs.lengths) == pytest.approx(300.0) and below.theirs.lengths == (30.0, 25.0, 20.0)
    single = lambda **k: [x.theirs.rs for x in there(**k)[1]] == ["300", "200", "100"]  # noqa: E731
    assert not single(further=False, used=True)  # the comparison with FEMA's levels, too
    assert single(further=False) and single(fit=False) and single(after=BRIDGE) and single(aside=[SIDE])  # FEMA's file as it stands, somebody's own model, a bridge, a structure along the bank with the study's own list of sections
    assert single(on=70.0) and not single(on=80.0) and single(across=200.0, on=140.0) and not single(across=200.0, on=160.0)  # the next section is near anyhow
    monkeypatch.setattr(road_ground, "as_met", lambda gr, line, x, z, above, below: z)
    monkeypatch.setattr(their_roads, "_feet", lambda *a: {-1: 60.0, 1: 60.0})
    for s, under in ((290.0, ()), (355.0, [BRIDGE])):  # a closed road stands between the two: the second section stands above it, see two_between. Also where the map has FEMA's bridge a little further down the river
        scene, theirs = there(roads=[(_way(s=s), np.array([[-400.0, 750.0], [100.0, 750.0], [600.0, 750.0]]))], under=under)
        assert scene.nodes[0].up is theirs[2] and scene.nodes[0].down is theirs[3] and [x.s for x in theirs] == [140.0, 230.0, 240.0, 340.0], s


def test_a_weir_that_holds_nothing_back_is_left_out(model):
    """A weir in FEMA's model of a creek in Arkansas is as high as the bed of the section below it. HEC-RAS sent the flood of the dam failure backwards over it, up to a level 4 ft higher, and lost the solution."""
    weir = lambda top, *more: ["Type RM Length L Ch R = 5 ,250     ,,,", "#Inline Weir SE= 2 ", f"    1000{top:8g}    1200{top:8g}", "IW Dist,WD,Coef,Skew,MaxSub,Min_El,Is_Ogee,SpillHt,DesHd", "10,5,2.6,0,0.98,, 0 ,,,,,", *more, ""]  # noqa: E731

    def there(block, further):
        def change(r):
            r[0].sections[0].after, r[0].sections[1].after, r[0].sections[1].aside = [block], [BRIDGE], []
        b = _scene(model, change=change, further=further)
        return [(x.theirs.rs, len(x.theirs.after)) for x in b.scene.sections[3:]], [n for n in b.notes if "holds nothing back" in n]

    for further in (True, False):  # also where FEMA's levels are compared, so that they tell whether it matters
        rows, notes = there(weir(100.2), further)
        assert rows == [("300", 0), ("200", 1), ("100", 0)] and len(notes) == 1  # and the section below it need not stand twice any more
        assert "A weir of that model at mile 0.03, no higher than the river's bed below it, is left out" in notes[0]
    for block in (weir(100.4), weir(100.2, "IW Gate Name Wd,H,Inv,GCoef,Exp_T,Exp_O,Exp_H,Type,WCoef,Is_Ogee,SpillHt,DesHd")):
        assert there(block, True) == ([("300", 1), ("200", 0), ("200", 1), ("100", 0)], [])


def test_ground_beside_a_weir_does_not_become_its_crest_all_at_once(model):
    """Beside a low dam in the Great Miami River in Ohio (OH00515) stands a field 1,630 ft wide that FEMA's file keeps without flow up to 856.0 ft. When the energy of FEMA's own flood came to that level in the solver of the dam failure,
    the flow over the 220 ft of the low dam jumped from 23,000 to 156,000 cfs in one step, and HEC-RAS lost the solution."""
    from types import SimpleNamespace

    weir = ["Type RM Length L Ch R = 5 ,150     ,,,", "#Inline Weir SE= 2 ", "    1080     103    1120     103", "IW Dist,WD,Coef,Skew,MaxSub,Min_El,Is_Ogee,SpillHt,DesHd", "10,5,2.6,0,0.98,, 0 ,,,,,", ""]

    def there(flood=(106.0, 500.0), block=weir, falls=None, **more):
        b = _scene(model, change=lambda r: setattr(r[0].sections[1], "after", [block] if block else []), stood=[("200", s, *flood) for s in np.arange(200.0, 1100.0, 20.0)] if flood else [], **more)
        x = next(x for x in b.scene.sections[3:] if x.theirs is not None and x.theirs.rs == "200" and bool(x.theirs.after) == bool(block))
        text = _their_section(x, SimpleNamespace(htab_ft=0.5), "now", {q.theirs.rs: q.rs for q in b.scene.sections[3:] if q.theirs is not None}, weir=bool(falls))
        b.scene.valley = b.scene.sections[2:]
        return x.theirs, text[text.index("Permanent Ineff=") + 1].split(), "\n".join(T.told(b.scene)), "part of the weir below" in " ".join(text)

    q, flows, told, said = there()
    assert q.banked and not q.calm and flows == ["T"] and [z[2:] for z in q.still()] == [(107.0, "T")] and said and "FEMA's own flood stays below that rim" in told and "The weir 0." in told
    fast = float(their_friction.parts(q, 106.9).area.sum()) * 6.0  # its velocity head is 0.56 ft
    for flood, more in (((107.5, 500.0), {}), ((106.9, fast), {}), ((106.0, 500.0), {"block": BRIDGE}), ((106.0, 500.0), {"further": False})):  # over the rim, with its energy over it, above a bridge, and the finder's look at FEMA's file as it is
        q, flows, told, said = there(flood, **more)
        assert not q.banked and flows == ["F"] and not said and "a part of the weir" not in told, (flood, more)
    assert there((106.9, 500.0))[1] == ["T"] and there((106.0, 500.0), further=False, used=True)[1] == ["T"]  # the comparison with FEMA's levels has it, too
    assert there(None)[1] == ["T"]  # nothing says where the study's flood stands
    q, flows, _, said = there(block=None, falls=True)  # a weir of OpenEAP's own at a steep fall
    assert flows == ["T"] and said and not q.banked and there((107.5, 500.0), block=None, falls=True)[1] == ["F"] and there(block=None)[1] == ["F"]
    two = replace(T.read(model)[0].sections[1], known=(106.0, 500.0), body=["#XS Ineff= 2 , 0 ", "    1000    1080     107    1130       0     105", "Permanent Ineff=", "       F       F", "Bank Sta=1080,1120"])
    assert [z[2:] for z in T.beside_a_weir(two).still()] == [(107.0, "T"), (105.0, "F")]  # what the study's own flood covers stays as it is
    bare = two.past_rims(105.5)  # beside a road whose table got stuck at that rim: what is left there was computed that way
    assert bare.full and [z[2:] for z in bare.still()] == [(107.0, "F")] and T.beside_a_weir(bare) is bare


def test_ground_without_flow_that_has_no_level_never_carries_any(model):
    """Below the low dam in the Great Miami River (OH00515) FEMA's file keeps a field of 1,450 ft without flow and names no level for it. HEC-RAS keeps it out at every level, in its tables and in steady flow. All of this was held against
    HEC-RAS's own files at 4,736 sections of 73 dams."""
    from types import SimpleNamespace as NS

    x = T.read(model)[0].sections[1]

    def field(*numbers, head="#XS Ineff= 2 , 0 ", flags="       F       F"):
        return replace(x, body=[head, *(["".join(f"{v:>8}" for v in numbers)] if numbers else []), "Permanent Ineff=", flags, "Bank Sta=1080,1120"])

    low = field(0, 1080, "", "", 0, "")
    assert low.still() == [(1000.0, 1080.0, np.inf, "T")]
    area = lambda q, level: tuple(their_friction.parts(q, level).area.round(3))  # noqa: E731
    assert area(low, 130.0)[0] == 0 < area(field(0, 1080, 120, "", 0, ""), 130.0)[0] and area(low, 130.0)[1:] == area(x, 130.0)[1:]
    # a piece counts by the station that it needs, the left one's right end and the right one's left end. Else HEC-RAS has none there
    for numbers in ((0, "", "", "", 0, ""), (0, "", 107, "", 0, ""), (1010, "", "", "", 1150, ""), ("",) * 6, (0, "NaN", "NaN", "", 0, "")):
        assert field(*numbers).still() == []
    assert field(0, "NaN", "NaN", head="#XS Ineff= 1 ,-1 ").still() == []
    alone, strip = field(), np.array([[0.0, 112.0], [50.0, 113.0]])  # the heading with nothing under it
    assert alone.still() == [] and alone.with_strip(strip, 1.0).body == ["#XS Ineff= 1 ,-1 ", "    1200    1252     112", "Permanent Ineff=", "       T", "Bank Sta=1080,1120"]
    # whoever writes these lines anew leaves the level out again: HEC-RAS reads it the same way in this form
    both = field(0, 1080, "", 1130, 0, 107)
    lines = ["#XS Ineff= 2 ,-1 ", "    1000    1080            1130    1200     107", "Permanent Ineff=", "       F       T", "Bank Sta=1080,1120"]
    assert both.above_rims().body == lines and both.above_rims().still() == [(1000.0, 1080.0, np.inf, "T"), (1130.0, 1200.0, 107.0, "T")] and low.above_rims() is low
    assert both.past_rims(110.0).still() == [(1000.0, 1080.0, np.inf, "T")] and low.past_rims(110.0) is low
    assert T.beside_a_weir(replace(both, known=(104.0, 500.0))).body == lines and T.beside_a_weir(replace(low, known=(104.0, 500.0))).body == low.body
    assert ras1d.switching(NS(theirs=both)) == [107.0]
    # a road's crest over such ground never counts. Here 50 ft of it count above the road, and 40 ft below it, where the section is narrower
    up, down = field(0, 1150, "", "", 0, ""), replace(field(0, 1080, "", "", 0, ""), sta=np.array([1000.0, 1120.0]), z=np.array([100.0, 100.0]))
    up, down = (T._as_ours(1.0, q, np.array([100.0, 800.0]), 0.0) for q in (up, down))
    top = np.array([0.0, 200.0]), np.array([112.0, 112.0])
    assert ras1d.rest_of_crest(NS(up=up, down=down, top_up=top, top_down=(top[0] * 0.6, top[1]))).tolist() == [[0.0, 112.0], [10.0, 112.0]]


def test_the_crest_that_has_no_room_in_femas_lower_section(model):
    """HEC-RAS counts the flow over a road by each of its two lines, as far as its section reaches, and takes the smaller one. So the section below a closed road gets a strip past its end, with FEMA's own ground without flow beside it."""
    x = T.read(model)[0].sections[1]
    assert x.still() == [(1000.0, 1080.0, 107.0, "F")]
    two = replace(x, body=["#XS Ineff= 2 , 0 ", "    1000    1085     107    1115       0     108", "Permanent Ineff=", "       F       T", "Bank Sta=1080,1120"])
    assert two.still() == [(1000.0, 1085.0, 107.0, "F"), (1115.0, 1200.0, 108.0, "T")] and replace(x, body=["#XS Ineff= 2 , 0 ", " " * 24 + "    1115             108", "Bank Sta=1080,1120"]).still() == [(1115.0, 1200.0, 108.0, "F")]
    y = two.with_strip(np.array([[0.0, 112.0], [50.0, 113.0]]), 1.0)
    assert list(y.sta[-4:]) == [1200.5, 1201.0, 1251.0, 1252.0] and list(y.z[-3:]) == [111.0, 112.0, 173.0]
    assert y.still() == [*two.still(), (1200.0, 1252.0, 112.0, "T")] and y.body[-1] == "Bank Sta=1080,1120" and sum(q.startswith("#XS Ineff") for q in y.body) == 1
    assert replace(x, body=["Bank Sta=1080,1120"]).with_strip(np.array([[0.0, 112.0], [50.0, 113.0]]), 1.0).still() == [(1200.0, 1252.0, 112.0, "T")]
    # some of FEMA's sections have all the points that HEC-RAS takes. The ones that change the ground least make room for the strip
    sta = np.unique(np.r_[np.linspace(1000.0, 1200.0, 498).round(2), 1080.0, 1120.0])
    full = replace(two, sta=sta, z=np.interp(sta, x.sta, x.z) + 0.02 * np.sin(sta))
    y = full.with_strip(np.array([[0.0, 112.0], [50.0, 113.0]]), 1.0)
    assert len(full.sta) >= 498 and len(y.sta) <= full.room() and list(y.sta[-4:]) == [1200.5, 1201.0, 1251.0, 1252.0] and {1000.0, 1080.0, 1120.0, 1200.0} <= set(y.sta)
    assert np.interp(sta, y.sta, y.z) == pytest.approx(full.z, abs=0.05) and y.still() == [*two.still(), (1200.0, 1252.0, 112.0, "T")]
