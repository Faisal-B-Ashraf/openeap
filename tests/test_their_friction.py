"""FEMA's friction in the solver that a dam failure runs on (their_friction.py, bugs 346 and 351)."""

from types import SimpleNamespace

import numpy as np
import pytest

from openeap.hec import their_friction as TF
from openeap.hec import their_model as T
from openeap.hec import their_roads


BRIDGE, WEIR = "Type RM Length L Ch R = 3 ,400     ,,,", "Type RM Length L Ch R = 5 ,400     ,,,"


def valley(n=((0.0, 0.10), (500.0, 0.04), (600.0, 0.10)), body=(), lengths=(250.0, 500.0, 250.0), banks=(500.0, 600.0)):
    """The straight test valley that went through HEC-RAS 6.6: a channel 10 ft deep between two plains of 500 ft."""
    sta, z = np.array([0.0, 0.1, 500.0, 520.0, 580.0, 600.0, 1099.9, 1100.0]), np.array([40.0, 10.5, 10.0, 0.0, 0.0, 10.0, 10.5, 40.0])
    return T.TheirSection("1", np.array([[0.0, 0.0], [1100.0, 0.0]]), sta, z, banks, list(n), lengths, list(body))


@pytest.mark.parametrize("beside, steady, volume", [(250.0, 11.647, 11.126), (1000.0, 12.029, 12.423)])
def test_the_two_solvers_of_hec_ras_count_the_way_differently(beside, steady, volume):
    """12,000 cfs in that valley, which falls 2 ft from section to section, 500 ft apart along the channel. steady, volume: how deep HEC-RAS had the water in steady flow and in the finite volume solver. In both it loses 2 ft a section."""
    far, q = (beside, 500.0, beside), 12000.0
    p = TF.parts(valley(), steady)
    assert TF.fall(p, p, (q, q), far) == pytest.approx(2.0, rel=0.01)
    p = TF.parts(valley(), volume)
    assert (q / p.volume.sum()) ** 2 * TF.way(p, np.array(far)) == pytest.approx(2.0, rel=0.01)


SIDES = [(4965.7, 737.76), (4975.7, 737.19), (4985.8, 731.08), (4995.8, 721.77), (4997.0, 721.77), (4999.8, 721.27), (5000.3, 721.27), (5003.0, 721.77), (5005.8, 723.03), (5015.9, 732.15), (5025.9, 737.41)]
FLAT = [(4924.6, 761.08), (4930.2, 759.36), (4939.0, 759.66), (4947.0, 759.35), (4952.6, 754.24), (4961.4, 754.5), (4969.3, 754.56), (4974.9, 750.68), (4983.7, 751.29), (4991.7, 751.27), (4997.0, 748.63), (4999.8, 748.13), (5000.3, 748.13),
        (5003.0, 748.63), (5006.1, 748.75), (5014.0, 748.63), (5019.6, 749.84), (5036.4, 749.56), (5042.0, 752.52), (5050.8, 752.47), (5058.8, 754.03), (5064.4, 760.74), (5073.2, 761.13)]


@pytest.mark.parametrize("points, n, one, table", [
    (SIDES, (0.0671, 0.0224, 0.0671), True, [(725.22, 43.4, 18.7, 2066), (730.17, 150.0, 33.3, 10066), (734.57, 295.4, 49.6, 23056)]),
    (FLAT, (0.0952, 0.033, 0.0952), False, [(753.62, 271.6, 88.7, 11945), (759.78, 946.3, 142.5, 64728)])])
def test_a_channel_with_more_than_one_roughness(points, n, one, table):
    """HEC-RAS 6.6's own tables for the channels of two sections in Oklahoma (OK22064, OK02087): (level, area, wetted length, conveyance in steady flow). With a side steeper than 1:5 the whole channel gets one n, Horton's. OpenEAP took the mean by what each
    piece carries everywhere, and 5 of 13 sections were within half a foot instead of 12 (bug 354)."""
    lo, hi = points[0][0], points[-1][0]
    sta, z = (np.array(v) for v in zip((lo, 900.0), *points, (hi, 900.0)))  # between upright walls
    x = T.TheirSection("1", np.array([[0.0, 0.0], [1.0, 0.0]]), sta, z, (lo, hi), [(lo, n[0]), (4997.0, n[1]), (5003.0, n[2])], (500.0,) * 3, [])
    assert TF.one_n(x) is one
    for level, area, _, conveys in table:
        p = TF.parts(x, level)
        assert p.area.tolist() == pytest.approx([0.0, area, 0.0], rel=0.002) and p.steady[1] == pytest.approx(conveys, rel=0.002)
        assert bool(p.steady[1] == p.volume[1]) is one and (one or 0.95 * conveys < p.volume[1] < 0.98 * conveys)  # one hydraulic radius for all of it in the finite volume solver


def in_the_model(x, s, lengths):
    y = T._as_ours(s, x, np.array([550.0, 0.0]), s + 1.0)
    y.lengths = lengths
    return y


def in_the_solver(out, q, low, above_weir=None, rest=1.0):
    """The level that HEC-RAS's finite volume solver has at each section, by its own equation as 454 sections of its results have it. From the cell above a section to the one below it the level falls by the friction and the change of the speed at that
    section, over half of the way above and half of the way below. It can rise, too, where the water slows down. The level at a section is the higher one of the two cells. low: at the last section; rest: how often it counts the start from rest below a
    weir, HEC-RAS 6.6 once and 6.2 twice."""
    w, cell, far = [low + float(x.theirs.z.min() - out[-1].theirs.z.min()) for x in out], [low] * len(out), [np.array(x.lengths) for x in out]  # as deep everywhere, to begin with
    weir = [x.theirs.after == [[WEIR]] for x in out]  # above one the water stands at above_weir. It has a cell of its own right below it, half as long as the way there, and starts from rest in that (36 weirs in HEC-RAS's results)
    for _ in range(16):  # the speed at the section above is that of the round before
        for i in reversed(range(len(out) - 1)):
            if weir[i]:
                w[i] = cell[i] = above_weir
                continue

            def falls(z):
                if (p := TF.parts(out[i].theirs, z)) is None:
                    return np.inf
                v, head = q / p.area.sum(), 0.0
                if i and weir[i - 1]:
                    return TF.way(p, far[i - 1] / 4 + far[i] / 2) * ((q / p.volume.sum()) ** 2 + rest * v * v / 32.2 * p.area.sum() / (p.area * far[i - 1]).sum())
                if i:
                    a = TF.parts(out[i - 1].theirs, w[i - 1]).area
                    head = v * (v - q / a.sum()) / 32.2 / (((a + p.area) * far[i - 1]).sum() / (a + p.area).sum())
                return TF.way(p, (far[i - 1] + far[i]) / 2 if i else far[i] / 2) * ((q / p.volume.sum()) ** 2 + head)
            lo, hi = cell[i + 1], cell[i + 1] + 15.0
            if (up := falls(lo)) <= 0:
                cell[i], w[i] = lo + up, lo
                continue
            for _ in range(30):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if mid - cell[i + 1] < falls(mid) else (lo, mid)
            w[i] = cell[i] = hi
    return w


def lower(x, by, wider=0.0):
    """That section by so much deeper, with plains so much wider."""
    sta = x.sta.copy()
    sta[-2:] += wider
    return T.replace(x, sta=sta, z=x.z - by)


def test_femas_flood_stands_as_high_in_the_solver_of_the_dam_failure():
    """FEMA's own flood stood up to 1.9 ft away from FEMA's levels in it, on FEMA's own sections with FEMA's own roughness: that solver counts the friction half a way farther up, over the harmonic mean of the lengths (bugs 346 and 351)."""
    ways, q = [(500.0,) * 3, (150.0,) * 3, (900.0, 900.0, 1500.0), (300.0,) * 3, (0.0,) * 3], 12000.0
    fitted = [(250.0, 500.0, 250.0), (100.0, 150.0, 150.0), (500.0, 900.0, 700.0), (300.0,) * 3, (0.0,) * 3]
    at = np.r_[0.0, np.cumsum([w[1] for w in ways[:-1]])]
    out = [in_the_model(lower(valley(), 0.002 * s, wide), s, w) for s, w, wide in zip(at, fitted, (0.0, 0.0, 400.0, 0.0, 0.0))]
    study = TF.own([x.theirs for x in out], [np.array(w) for w in ways], [q] * 5, [14.0 - 0.002 * s for s in at])
    for i in range(4):  # steady flow: the level falls by what the energy equation says
        a, b = (TF.parts(out[k].theirs, study[k]) for k in (i, i + 1))
        assert study[i] - study[i + 1] == pytest.approx(TF.fall(a, b, (q, q), ways[i]), abs=0.01)
    before = in_the_solver(out, q, study[-1])
    assert max(abs(a - b) for a, b in zip(before, study)) > 0.6
    TF.kept(out, ways, lambda s: 14.0 - 0.002 * s, lambda x: q)
    assert in_the_solver(out, q, study[-1]) == pytest.approx(study, abs=0.03)
    # each part of a section for itself, then one number for all: for the first section half of the way below, for the third half of both ways
    left, channel, right = (v for _, v in out[2].theirs.n)
    assert left / 0.10 == pytest.approx(np.sqrt((900 / 300) / (900 / 525)) * channel / 0.04, rel=0.01) and right / 0.10 == pytest.approx(np.sqrt((1500 / 425) / (900 / 525)) * channel / 0.04, rel=0.01)
    assert out[2].n == out[2].theirs.n and out[2].theirs.banks == (500.0, 600.0) and [v for _, v in out[4].theirs.n] == [0.10, 0.04, 0.10]
    assert out[1].theirs.n_by[1] < 0.8 < 1.3 < channel / 0.04  # a short way below a long one, and the other way round


def test_a_flood_three_times_as_large_comes_closer_too():
    """The study says nothing about it, but the solver of a dam failure has to lose the height that FEMA's model would lose."""
    ways, fitted = [(500.0,) * 3, (900.0,) * 3, (400.0,) * 3, (0.0,) * 3], [(250.0, 500.0, 250.0), (400.0, 900.0, 500.0), (400.0,) * 3, (0.0,) * 3]
    at = np.r_[0.0, np.cumsum([w[1] for w in ways[:-1]])]
    out = [in_the_model(lower(valley(), 0.002 * s), s, w) for s, w in zip(at, fitted)]
    study = TF.own([x.theirs for x in out], [np.array(w) for w in ways], [36000.0] * 4, [20.5 - 0.002 * s for s in at])
    before = in_the_solver(out, 36000.0, study[-1])
    TF.kept(out, ways, lambda s: 14.0 - 0.002 * s, lambda x: 12000.0)
    after = in_the_solver(out, 36000.0, study[-1])
    miss = lambda w: max(abs(a - b) for a, b in zip(w, study))
    assert miss(before) > 0.7 and miss(after) < 0.2


def test_the_flood_in_femas_own_model():
    """Worked out from the study's file: from the lowest section up, over a bridge as far as FEMA's levels rise there, and the critical level where steady flow finds no higher one."""
    way, q = np.array((500.0, 500.0, 500.0)), [12000.0] * 4
    x = [lower(valley(), 2.0 * i) for i in range(4)]
    x[1] = T.replace(x[1], after=[[BRIDGE]])
    got = TF.own(x, [way] * 4, q, [12.5, 9.9, 8.0, 5.6])
    assert got[3] == 5.6 and got[1] == pytest.approx(got[2] + 1.9) and got[2] - 5.6 == pytest.approx(TF.fall(TF.parts(x[2], got[2]), TF.parts(x[3], 5.6), (12000.0,) * 2, way), abs=0.01)
    assert TF.own(x, [way] * 4, q, [12.5, None, 8.0, 5.6])[:2] == [12.5, None]
    # a drop of 12 ft, and the flood in the channel alone: above it the water stands as high as the least energy asks for
    steep = [valley(), lower(valley(), 12.0)]
    top, low, high = (TF.own(steep, [way] * 2, [3000.0] * 2, [about, -7.0])[0] for about in (4.0, 1.0, 9.0))  # from a level close to it, one far too low and one far too high
    energy = lambda w: w + TF.parts(steep[0], w).speed_head(3000.0)[0]
    assert energy(top) <= min(energy(top - 0.2), energy(top + 0.2)) and 3.8 < top < 4.4  # in a channel with upright walls 3.8 ft
    assert low == pytest.approx(top, abs=0.06) and high == pytest.approx(top, abs=0.06)


def test_a_structure_holds_back_what_the_next_published_level_says():
    """Two published levels with a bridge between them: the energy equation gives the way up to the bridge and on from there, and the bridge takes the rest. FEMA's level at an open section, rounded as it is, starts nothing anew."""
    way, q = np.array((500.0, 500.0, 500.0)), [12000.0] * 5
    x = [lower(valley(), 2.0 * i) for i in range(5)]
    x[2] = T.replace(x[2], after=[[BRIDGE]])
    falls = lambda got, i: TF.fall(TF.parts(x[i], got[i]), TF.parts(x[i + 1], got[i + 1]), (12000.0,) * 2, way)  # noqa: E731
    known = [12.4, 10.4, 8.5, 5.6, 3.6]
    got = TF.own(x, [way] * 5, q, known, {0, 4})
    assert got[4] == 3.6 and got[0] == pytest.approx(12.4, abs=0.03) and all(got[i] - got[i + 1] == pytest.approx(falls(got, i), abs=0.01) for i in (0, 1, 3))
    assert got[2] - got[3] != pytest.approx(8.5 - 5.6, abs=0.05)  # the levels in between are only drawn from one published one to the next
    assert TF.own(x, [way] * 5, q, [12.4, 10.4, 8.5, 5.9, 3.6], {0, 3, 4}) == pytest.approx(got, abs=0.03)
    assert TF.own(x, [way] * 5, q, known)[2] - got[3] == pytest.approx(8.5 - 5.6)  # without any above it the bridge holds back what the levels beside it say
    open_, known = [T.replace(y, after=[]) for y in x], [11.2, 9.1, 7.9, 5.1, 3.6]
    assert TF.own(open_, [way] * 5, q, known, {0, 2, 4}) == TF.own(open_, [way] * 5, q, known)  # 7.9 is 0.3 ft too high: the way up from there starts from what the way below has given


def test_sections_beside_a_structure():
    """The curves of a bridge say how much height the water loses under it, so the section right above it gets no more than FEMA's roughness, and less where the bridge holds nothing back. The one right below it counts half of the way under the bridge, too. Our own sections have no friction of FEMA's."""
    study, fitted, short = (500.0, 500.0, 500.0), (250.0, 500.0, 250.0), (60.0, 60.0, 60.0)
    a, b, c, d, ours = (in_the_model(lower(valley(), 0.004 * s), s, w) for s, w in ((0.0, fitted), (500.0, short), (560.0, fitted), (1060.0, fitted), (1560.0, study)))
    b.theirs = T.replace(b.theirs, after=[[BRIDGE]])
    ours.theirs, was = None, ours.n
    TF.kept([a, b, c, d, ours], [study, short, study, study, study], lambda s: 12.0 - 0.004 * s, lambda x: 12000.0)
    assert b.theirs.n_by[1] < 0.9 and [v for _, v in d.theirs.n] == [0.10, 0.04, 0.10] and ours.n is was  # d: what comes below it is ours
    assert c.theirs.n_by[1] > 1.2 and a.theirs.n_by[1] > 1.2  # both have only a part of the way below
    shut = [in_the_model(lower(valley(), 0.004 * s), s, w) for s, w in ((0.0, study), (500.0, study))]
    shut[0].theirs.closed = True
    TF.kept(shut, [study, study], lambda s: 12.0 - 0.004 * s, lambda x: 12000.0)
    assert [v for _, v in shut[0].theirs.n] == [0.10, 0.04, 0.10]


def test_the_water_starts_from_rest_right_below_a_weir():
    """HEC-RAS's solver gives an inline weir cells of its own, and lets the water start from rest in the one below it. The roughness there was chosen as below a bridge, for water that comes with the speed it has above. In Ohio (OH00515) the river
    stood 1.8 ft too high below a low dam then, and the dam under water made HEC-RAS lose the solution (bug 366)."""
    ways, q = [(500.0,) * 3, (250.0,) * 3, (850.0,) * 3, (300.0,) * 3, (0.0,) * 3], 12000.0
    at, level = np.r_[0.0, np.cumsum([w[1] for w in ways[:-1]])], lambda s: 10.7 if s < 749.0 else 12.0 - 0.004 * s
    def both(kind):
        out = [in_the_model(lower(valley(), 0.004 * s), s, w) for s, w in zip(at, ways)]
        out[1].theirs = T.replace(out[1].theirs, after=[[kind]])
        study = TF.own([x.theirs for x in out], [np.array(w) for w in ways], [q] * 5, [level(x.s) for x in out])
        TF.kept(out, ways, level, lambda x: q)
        return out, study
    out, study = both(WEIR)
    assert in_the_solver(out, q, study[-1], study[1])[1:] == pytest.approx(study[1:], abs=0.03)
    bridge, _ = both(BRIDGE)
    assert out[2].theirs.n_by[1] < 1.03 < 1.13 < bridge[2].theirs.n_by[1] and out[3].theirs.n_by[1] == pytest.approx(bridge[3].theirs.n_by[1], abs=0.02)
    bridge[1].theirs = T.replace(bridge[1].theirs, after=[[WEIR]])
    assert in_the_solver(bridge, q, study[-1], study[1])[2] - study[2] > 0.15


def test_a_second_section_close_behind_a_weir_keeps_the_start_from_rest_short():
    """The way over which the solver counts the start from rest goes on to half of the way to the next section. In HEC-RAS 6.2 it counts twice what 6.6 has: below a low dam in Ohio (OH00515, 254 ft across, 807 ft to the next section) 2.8 ft for
    1.7 ft, and with 6.2 only 109 of 129 sections of that river had FEMA's level within half a foot (bug 423)."""
    ways, q = [(500.0,) * 3, (250.0,) * 3, (850.0,) * 3, (300.0,) * 3, (0.0,) * 3], 12000.0
    places, level = np.r_[0.0, np.cumsum([w[1] for w in ways[:-1]])], lambda s: 10.7 if s < 749.0 else 12.0 - 0.004 * s

    def off(rest, double):
        """How far the levels below the weir are from FEMA's."""
        out = [in_the_model(lower(valley(lengths=w), 0.004 * s), s, w) for s, w in zip(places, ways)]
        out[1].theirs = T.replace(out[1].theirs, after=[[WEIR]])
        was = list(ways)
        if double:
            at = {id(x): np.array([530.0, -x.s]) for x in out}
            out, was = their_roads.close_behind(out, was, at)
            assert at[id(out[3])].tolist() == [530.0, -812.5]  # on the stream
            assert [x.s for x in out] == [0.0, 500.0, 750.0, 812.5, 1600.0, 1900.0] and [x.lengths[1] for x in out] == [500.0, 250.0, 62.5, 787.5, 300.0, 0.0] == [w[1] for w in was]
        study = TF.own([x.theirs for x in out], [np.array(w) for w in was], [q] * len(out), [level(x.s) for x in out])
        TF.kept(out, was, level, lambda x: q)
        return [a - b for a, b in zip(in_the_solver(out, q, study[-1], study[1], rest)[2:], study[2:])]

    assert max(map(abs, off(1.0, True))) < 0.03 and max(map(abs, off(1.0, False))) < 0.03  # HEC-RAS 6.6
    far, near = off(2.0, False), off(2.0, True)  # 6.2
    assert far[0] > 0.3 and 0.0 < near[0] < far[0] / 3 and max(map(abs, near[1:])) < 0.03, (far, near)


def test_the_roughness_stays_within_bounds():
    """A section 10 ft above the next one and 1,500 ft below another: FEMA's steady flow counts 10 ft of friction there, the solver of a dam failure half of both ways, 755 ft. Not even the lowest n that is allowed makes up for that.
    What is left over is shared with the section below it, so that both miss the study by as little as can be. The two above make up for it."""
    ways, q = [(600.0,) * 3, (1500.0,) * 3, (10.0,) * 3, (900.0,) * 3, (0.0,) * 3], 12000.0
    at = np.r_[0.0, np.cumsum([w[1] for w in ways[:-1]])]
    out = [in_the_model(lower(valley(), 0.002 * s), s, w) for s, w in zip(at, ways)]
    study = TF.own([x.theirs for x in out], [np.array(w) for w in ways], [q] * 5, [12.0 - 0.002 * s for s in at])
    off = lambda: np.array(in_the_solver(out, q, study[-1])) - study
    assert off()[2] > 0.8
    TF.kept(out, ways, lambda s: 12.0 - 0.002 * s, lambda x: q)
    by, left = [x.theirs.n_by[1] for x in out], off()
    assert by[2] == pytest.approx(np.sqrt(TF.BOUNDS[0]), rel=0.001) and max(by) < np.sqrt(TF.BOUNDS[1])
    assert left[2] == pytest.approx(0.12, abs=0.02) and left[3] == pytest.approx(-0.12, abs=0.02) and abs(left[:2]).max() < 0.02
    gave = T.as_given(SimpleNamespace(valley=out))  # what the checks take for this model's own roughness, with what the dam failure's solver needs
    assert [q[5] for q in gave] == pytest.approx([x.theirs.n[1][1] for x in out], abs=2e-4) and gave[2][5] < 0.5 * gave[3][5]


def test_a_narrow_place_is_weighed_together_with_the_sections_above_it():
    """Below a dam in Iowa (IA03515) the water speeds up from 4 to 8.5 ft/s at one narrow section and slows down again. No roughness gives the study's level right above it. Chosen section by section the narrow one got the least n that it may
    have, and three sections above it, with the most that they may have, stood 0.6 to 1 ft too low. The whole stretch at once left them within 0.3 ft (bug 363)."""
    def narrow(x, by):
        return T.replace(x, sta=550.0 + (x.sta - 550.0) * by, banks=(550.0 - 50 * by, 550.0 + 50 * by), n=[(550.0 + (a - 550.0) * by, n) for a, n in x.n])

    ways, q = [(300.0,) * 3] * 6 + [(0.0,) * 3], 12000.0
    out = [in_the_model(narrow(lower(valley(), 0.6 * i), 0.35 if i == 4 else 1.0), 300.0 * i, w) for i, w in enumerate(ways)]
    study = TF.own([x.theirs for x in out], [np.array(w) for w in ways], [q] * 7, [12.0 - 0.6 * i for i in range(7)])
    assert TF.parts(out[4].theirs, study[4]).area.sum() < 0.35 * TF.parts(out[3].theirs, study[3]).area.sum()
    TF.kept(out, ways, lambda s: 12.0 - 0.002 * s, lambda x: q)
    off = np.array(in_the_solver(out, q, study[-1])) - study
    assert abs(off[[0, 1, 5, 6]]).max() < 0.02 and 0.7 < off[4] < 0.9 and -0.95 < off[3] < -0.8 and -0.3 < off[2] < -0.1  # section by section the two above the narrow one were 1.5 and 0.7 ft too low
    assert np.sum(off**2) < 1.6 and abs(out[4].theirs.n_by[1] - 1.25) < 0.1  # 2.7 then, with 0.8 times the roughness there


@pytest.mark.parametrize("falls_ft, gets_past", [(0.2, True), (12.0, False)])
def test_what_is_left_over_gets_past_a_structure_that_the_water_covers(falls_ft, gets_past):
    """Water that stands too high right below a bridge stands too high above it, too, if the bridge holds little back. Above a weir with a fall of 12 ft nobody feels it."""
    q, ways = 12000.0, [(500.0,) * 3, (60.0,) * 3, (1500.0,) * 3, (0.0,) * 3]

    def above(fall_ft):
        """The change of n at the section above the bridge's. fall_ft: how far the study's flood falls below the bridge."""
        tops = {0.0: 13.0 + falls_ft, 500.0: 12.0 + falls_ft, 560.0: 12.0, 2060.0: 12.0 - fall_ft}
        out = [in_the_model(lower(valley(), by), s, w) for s, by, w in zip(tops, (-falls_ft - 1.0, -falls_ft, 0.0, fall_ft), ways)]
        out[1].theirs = T.replace(out[1].theirs, after=[[BRIDGE]])
        TF.kept(out, ways, lambda s: None, lambda x: q, stood=lambda x: (tops[x.s], q))
        return out[0].theirs.n_by[1], out[2].theirs.n_by[1]

    (right, low), (too_high, at_the_bound) = above(1.5), above(0.02)
    assert low > at_the_bound == pytest.approx(np.sqrt(TF.BOUNDS[0]), rel=0.001)
    assert (too_high < 0.97 * right) == gets_past and (gets_past or too_high == pytest.approx(right))


@pytest.mark.parametrize("kind, falls_ft, less", [(BRIDGE, 0.4, True), (BRIDGE, 3.0, False), (WEIR, 0.4, False)])
def test_a_road_deep_under_water_does_not_hold_the_river_up(kind, falls_ft, less):
    """380: above a bridge or culvert the solver takes the higher one of two levels, the table's and the one that its own equation gives for a river without a road. That one counts the friction of the section above the road half a way farther up,
    so where the road holds nothing back it wins: 6 ft of water over a road below a dam in South Carolina (SC02468) stood 0.6 ft too high above it. A weir has cells of its own. A quarter of a foot too high is left alone."""
    from openeap.hec import stretch

    q, ways, tops = 12000.0, [(500.0,) * 3, (500.0,) * 3, (60.0,) * 3, (500.0,) * 3, (0.0,) * 3], {0.0: 15.0 + falls_ft, 500.0: 13.0 + falls_ft, 1000.0: 11.0 + falls_ft, 1060.0: 11.0, 1560.0: 9.0}
    out = [in_the_model(lower(valley(), 11.1 - z), s, w) for (s, z), w in zip(tops.items(), ways)]
    out[2].theirs = T.replace(out[2].theirs, after=[[kind]])
    before = in_the_solver(out, q, 9.0)[2] if kind == BRIDGE else None
    TF.kept(out, ways, lambda s: None, lambda x: q, stood=lambda x: (tops[x.s], q))
    assert (out[2].theirs.own_n is not None) == less and (out[2].theirs.n_by[1] < 0.75) == less and [v for _, v in out[2].n] == [v for _, v in out[2].theirs.n]
    if less:
        assert before > 11.4 + 0.5 and in_the_solver(out, q, 9.0)[:3] == pytest.approx([15.4, 13.4, 11.4 + stretch.LEFT_FT], abs=0.05)


def test_the_study_in_steady_flow_goes_before_its_equation(monkeypatch):
    """In Nebraska (NE01690) eight weirs along the river take water out of it, and FEMA's flow file knows nothing of that: 6,284 cfs to the end, where HEC-RAS has 3,725. So what HEC-RAS's steady flow gives in FEMA's own model counts first."""
    ways = [(500.0,) * 3] * 3 + [(0.0,) * 3]
    row = lambda: [in_the_model(lower(valley(), 1.0 * i), 500.0 * i, w) for i, w in enumerate(ways)]
    steady = {500.0 * i: (9.5 - 0.8 * i, 4000.0) for i in range(4)}
    monkeypatch.setattr(TF, "own", lambda *a: pytest.fail("everything is known"))
    a = row()
    TF.kept(a, ways, lambda s: 12.0 - 0.002 * s, lambda x: 12000.0, stood=lambda x: steady[x.s])
    assert in_the_solver(a, 4000.0, steady[1500.0][0]) == pytest.approx([z for z, _ in steady.values()], abs=0.03)
    monkeypatch.undo()
    b = row()
    TF.kept(b, ways, lambda s: 12.0 - 0.002 * s, lambda x: 12000.0, stood=lambda x: steady[x.s] if x.s > 400.0 else None)  # known at some only
    assert [v for _, v in b[2].theirs.n] == pytest.approx([v for _, v in a[2].theirs.n], rel=0.02) and b[0].theirs.n_by[1] != pytest.approx(a[0].theirs.n_by[1], rel=0.02) and all(x.theirs.carried for x in [*a, *b])


def test_without_a_level_of_femas_the_plains_keep_their_flow():
    study, fitted = (500.0, 500.0, 1000.0), (250.0, 500.0, 250.0)
    for level in (lambda s: None, lambda s: 12.0 - 0.002 * s):  # nor with levels, where the file has no flow for any of its sections
        out = [in_the_model(valley([(0.0, 0.05)]), s, w) for s, w in ((0.0, fitted), (500.0, (0.0, 0.0, 0.0)))]
        TF.kept(out, [study, (0.0, 0.0, 0.0)], level)
        assert out[0].theirs.n == [(0.0, 0.1), (500.0, 0.0707), (600.0, 0.1118)]  # one value for the whole section gets its banks. Above it is nothing, so half of the way below counts; the right one is at the bound
    # HEC-RAS takes 20 changes of n: where a section has as many, one number for all of it does the rest
    many = [(0.0, 0.10), (500.0, 0.04), *((610.0 + 20 * i, 0.10 + 0.001 * (i % 2)) for i in range(18))]
    out = [in_the_model(valley(many), s, w) for s, w in ((0.0, fitted), (500.0, (0.0, 0.0, 0.0)))]
    TF.kept(out, [(500.0,) * 3, (0.0, 0.0, 0.0)], lambda s: 12.0, lambda x: 12000.0)
    assert len(out[0].theirs.n) == 20 and out[0].theirs.n[0][1] / 0.10 == pytest.approx(out[0].theirs.n[1][1] / 0.04, rel=0.002) and out[0].theirs.n[1][1] > 0.044


def test_levees_and_blocked_ground():
    """53 of FEMA's sections below 7 dams have a levee and 178 below 16 dams blocked ground. Below a dam in New York (NY00095) HEC-RAS lost 1.4 ft at a section with a levee, where the equation without it said 0.02."""
    whole = TF.parts(valley(), 13.0).area
    held = lambda *lines: TF.parts(valley(body=lines), 13.0).area
    ground = lambda a, b: float(np.trapezoid(13.0 - np.interp(np.linspace(a, b, 99), [0.0, 500.0, 600.0, 1100.0], [10.5, 10.0, 10.0, 10.5]), np.linspace(a, b, 99)))
    assert held("Levee=-1,400,13.5,,,,,") == pytest.approx([ground(400.0, 500.0), whole[1], whole[2]], rel=0.01)  # only the ground beside the river
    assert held("Levee=,,,-1,700,14,,") == pytest.approx([whole[0], whole[1], ground(600.0, 700.0)], rel=0.01)
    assert held("Levee=-1,400,12.5,-1,700,,,") == pytest.approx(whole)  # the water is over both of them. The second has no height: its top is the ground there
    assert TF.parts(valley(body=["Levee=-1,400,13.5,-1,700,14,,"]), 13.4).area[[0, 2]] == pytest.approx([ground(400.0, 500.0) + 40.0, ground(600.0, 700.0) + 40.0], rel=0.01)
    assert held("#Block Obstruct= 1 ,-1 ", f"{100:8g}{300:8g}{12:8g}") == pytest.approx([whole[0] - (ground(100.0, 300.0) - 200.0), whole[1], whole[2]], rel=0.01)  # a foot of water flows over it


def test_ground_without_flow_and_the_losses_of_the_study():
    """F: the ground carries flow with all of its depth once the water stands over the rim. T: only the water above the rim flows."""
    def plain(kind, rim):
        return ["#XS Ineff= 1 , 0 ", f"{0:8g}{500:8g}{rim:8g}", "Permanent Ineff=", f"{kind:>8}"]

    whole = TF.parts(valley(), 13.0)
    assert TF.parts(valley(body=plain("F", 12.0)), 13.0).area == pytest.approx(whole.area)
    low = TF.parts(valley(body=plain("T", 12.0)), 13.0)
    assert low.area[0] == pytest.approx(500.0, rel=0.01) and low.steady[0] < 0.25 * whole.steady[0] and low.area[1:] == pytest.approx(whole.area[1:])
    dry = TF.parts(valley(body=plain("F", 13.5)), 13.0)
    assert dry.area[0] == dry.steady[0] == dry.volume[0] == 0.0 and TF.parts(valley(), -1.0) is None
    assert TF.way(dry, np.array([1.0, 500.0, 250.0])) == pytest.approx(dry.area.sum() / (dry.area[1] / 500.0 + dry.area[2] / 250.0))
    # a channel alone, and below it the same channel with plains: the water slows down there, and steady flow takes three tenths of what it loses in speed
    p, q = TF.parts(valley(), 9.9), TF.parts(valley(), 13.0)
    up, down = p.speed_head(12000.0)[0], q.speed_head(12000.0)[0]
    assert up > down and TF.fall(p, q, (12000.0,) * 2, (500.0,) * 3, (0.3, 0.1)) - TF.fall(p, q, (12000.0,) * 2, (500.0,) * 3, (0.0, 0.1)) == pytest.approx(0.3 * (up - down))
    assert p.speed_head(12000.0)[0] == pytest.approx(p.speed_head(12000.0)[1]) and q.speed_head(12000.0)[0] > 1.5 * q.speed_head(12000.0)[1]
    assert TF._losses(valley(body=["Exp/Cntr=0.5,0.3"])) == (0.5, 0.3) and TF._losses(valley(body=["Exp/Cntr(USF)=0,0"])) == (0.3, 0.1) == TF._losses(valley(body=["Exp/Cntr="]))


def test_the_water_below_a_structure_is_planned_as_it_is_written():
    """The river slows down right below a structure and stands 0.3 ft higher at the section than the study has it. The structure goes by the level that is written there, the higher one of the two cells, so no roughness of that section helps.
    The best that the stretch can do is to have the section below it 0.2 ft too low, and that is what it plans (stretch.py)."""
    from openeap.hec import stretch

    many = len(stretch.E)

    def section(top, loses, v=2.0):
        """300 square feet at every level. loses: ft that the study's roughness takes from the water there."""
        q = 300.0 * v
        return stretch.Open(top, q, np.full((many, 3), 100.0), np.full((many, 3), q / (loses / 100.0) ** 0.5 / 3), np.full(3, 100.0), 0.2, 5.0)

    area = far = np.full(3, 100.0)
    times, off = stretch.friction([stretch.Road(1.0), section(9.7, 0.05), section(10.0, 1.0)], [12.0, 9.7, 10.0, 9.0], [(area, 6.83), (area, 2.0), (area, 2.0), None], [far, far, far])
    assert off == pytest.approx([0.1, 0.1, -0.2, 0.0], abs=0.03) and times[2] == pytest.approx(0.8, abs=0.03)


def test_the_sections_above_a_road_go_by_the_level_that_the_solver_has_there():
    """Above a highway's culvert in South Carolina (SC01285) no roughness brings the water down to the table's level: it speeds up on a way of 46 ft, and the solver counts that over the 185 ft from there half way through the culvert. The sections
    above it were made for FEMA's level, with 2.2 times FEMA's roughness, and the water stood 1 ft too high for half a mile (380)."""
    from openeap.hec import stretch

    many, far, top = len(stretch.E), np.full(3, 100.0), [10.2, 10.0, 9.85, 9.7]

    def section(top, loses, area=300.0):
        """600 cfs through so many square feet at every level. loses: ft that the study's roughness takes from the water there."""
        return stretch.Open(top, 600.0, np.full((many, 3), area / 3), np.full((many, 3), 600.0 / (loses / 100.0) ** 0.5 / 3), far, 0.2, 5.0)

    def fit(above, way=100.0):
        """above: the section above the road, as if there were no road; way: from the next section up to it."""
        rows = [section(10.2, 0.2), stretch.Road(1.0, open=above), section(9.85, 0.15)]
        return stretch.friction(rows, top, [(far, 2.0), (far, 2.0), (far, 2.0), None], [np.full(3, way), far, far])

    for above in (section(10.0, 0.1), None):  # the table has the higher level there, and nothing hangs on that section
        times, off = fit(above)
        assert sorted(times) == [0, 2] and off == pytest.approx([0.0] * 4, abs=0.03) and times[0] == pytest.approx(1.0, abs=0.1)
    times, off = fit(section(10.0, 0.5))  # 0.35 ft too high, a quarter of a foot of it is left alone
    assert off == pytest.approx([0.1, 0.25, 0.0, 0.0], abs=0.03) and times[1] == pytest.approx(0.75, abs=0.03) and times[0] < 0.7
    times, off = fit(section(10.0, 0.48))  # not worth another roughness
    assert off == pytest.approx([0.05, 0.21, -0.12, 0.0], abs=0.03) and 1 not in times
    times, off = fit(section(10.0, 0.1, area=100.0), way=46.0)  # from 2 to 6 ft/s: 1.6 ft. All of its friction is 0.1 ft: not worth a change
    assert off == pytest.approx([1.27, 1.42, -0.15, 0.0], abs=0.05) and 1 not in times and times[0] < 0.4  # the water right below the road is a little too low, so that it is less too high above it
