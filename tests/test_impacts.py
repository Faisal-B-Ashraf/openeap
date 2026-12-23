"""Impacted and cut-off properties: which buildings a limit reaches, which homes lose their way out, and how they
are grouped and outlined. A made-up village on a river running south, all in local feet."""

import numpy as np
import pytest
import shapely
from shapely.geometry import box, mapping, shape

from openeap.eap import impacts as IP
from openeap.research.downstream import Frame

LON, LAT = -77.0, 39.0
FR = Frame(LON, LAT)


def geo(g):
    return shapely.transform(g, lambda a: FR.lonlat(a))


def house(x, y, w=40.0, **kw):
    return {"geometry": mapping(geo(box(x - w / 2, y - w / 2, x + w / 2, y + w / 2))), "id": f"{x:g},{y:g}", "addr": None,
            "city": None, "occ": "Residential", "pop": 3, **kw}


def road(name, *pts, mtfcc="S1400"):
    return {"name": name, "mtfcc": mtfcc, "coords": [list(p) for p in FR.lonlat(pts)]}


AREA = mapping(geo(box(-6000, -9000, 6000, 3000)))
RIVER = [tuple(p) for p in FR.lonlat([(0, 0), (0, -8000)])]
SDF = geo(box(-500, -8000, 500, 0))
SUNNY = geo(box(-200, -8000, 200, 0))
ROADS = [
    road("Main St", (-6000, -2000), (6000, -2000)),  # crosses the flood; both ends leave the area
    road("Glen Rd", (500, -5000), (1500, -5000), (1500, -4000)),  # its only junction is with River Rd, in the flood
    road("River Rd", (400, -2000), (400, -5000), (500, -5000)),
]


def judge(feet, roads=ROADS, limits=None, **kw):
    kw.setdefault("parcels", None)
    return IP.assess(feet, limits or {"sdf": SDF, "sunny_day": SUNNY}, roads, AREA, line=RIVER, dam=(LON, LAT), **kw)


def one(imp, x, y):
    lon, lat = FR.lonlat([(x, y)])[0]
    hits = [b for b in imp.structures if abs(b["longitude"] - lon) < 1e-5 and abs(b["latitude"] - lat) < 1e-5]
    return hits[0] if hits else None


def test_a_building_is_impacted_when_its_footprint_touches_the_limit_or_stands_on_an_island():
    island = shapely.difference(SDF, geo(box(300, -3500, 450, -3300)))  # dry ground inside the flood
    imp = judge([house(0, -1000), house(510, -1000), house(560, -1000), house(375, -3400)],
                limits={"sdf": island, "sunny_day": SUNNY})
    assert one(imp, 0, -1000)["cases"] == ["sdf", "sunny_day"]
    assert one(imp, 510, -1000)["cases"] == ["sdf"]  # 10 ft of the house is over the line
    assert one(imp, 560, -1000) is None  # dry, and no road within reach to lose
    ringed = one(imp, 375, -3400)
    assert ringed["status"] == "impacted" and ringed["surrounded"]


def test_a_dry_home_is_cut_off_when_its_road_is_under_water_or_leads_only_into_the_flood():
    imp = judge([house(1500, -4100), house(900, -5060), house(3000, -2060), house(-3000, -1940), house(560, -2060)])
    glen = one(imp, 1500, -4100)  # a quarter mile from the flood, on a dry street whose only way out is under water
    assert glen["status"] == "access" and glen["why"] == "cut off" and glen["cases"] == ["sdf"]
    assert one(imp, 900, -5060)["why"] == "cut off"
    assert one(imp, 3000, -2060) is None and one(imp, -3000, -1940) is None  # Main St still leaves both ways
    assert one(imp, 560, -2060) is None  # beside the water, but Main St is open 150 ft away
    assert imp.roads_cut["sdf"]["type"] == "MultiLineString" and "sdf" in imp.roads_closed
    assert imp.count("access") == 2 and "2 more stay dry but lose road access" in imp.summary()


def test_the_sunny_day_flood_alone_leaves_glen_rd_open():
    imp = judge([house(1500, -4100)], limits={"sunny_day": SUNNY})
    assert not imp.structures and not imp.roads_cut


def test_a_bridge_the_engineer_checked_stays_open_and_a_home_can_be_set_by_hand():
    bridge = dict(zip(("longitude", "latitude"), FR.lonlat([(0, -2000)])[0]))
    # Hill Ln hangs off the far side of a short bridge: closed until the bridge is known to be above the water
    roads = [road("Hill Ln", (-6000, -2000), (700, -2000), (700, -2600))]
    assert one(judge([house(760, -2500)], roads), 760, -2500)["why"] == "cut off"
    assert not judge([house(760, -2500)], roads, checks=[{**bridge, "finding": "bridge_open"}]).structures
    home = dict(zip(("longitude", "latitude"), FR.lonlat([(760, -2500)])[0]))
    assert not judge([house(760, -2500)], roads, checks=[{**home, "finding": "not_cut_off"}]).structures
    dry = dict(zip(("longitude", "latitude"), FR.lonlat([(3000, -2060)])[0]))
    b = one(judge([house(3000, -2060)], checks=[{**dry, "finding": "cut_off"}]), 3000, -2060)
    assert b["status"] == "access" and b["why"] == "checked by the engineer"


def test_a_freeway_overhead_is_not_a_way_out_but_its_ramp_is():
    freeway = road("I-99", (1200, -9000), (1200, 3000), mtfcc="S1100")  # passes over Glen Rd
    home = [house(1500, -4100)]
    assert one(judge(home, ROADS + [freeway]), 1500, -4100)["why"] == "cut off"
    ramp = road("", (1200, -4500), (1500, -4500), mtfcc="S1630")
    assert not judge(home, ROADS + [freeway, ramp]).structures


def test_a_small_gap_in_the_road_data_is_listed_to_check_until_the_engineer_settles_it():
    home = [house(1560, -4600)]
    lane = road("Glen Rd", (1500, -3971), (1500, -2000))  # goes on 29 ft past the end of Glen Rd, to Main St
    imp = judge(home, ROADS + [lane])
    assert not imp.structures and not imp.roads_cut
    (r,) = imp.to_check("gap")
    assert "29 ft gap in Glen Rd" in r["why"]
    at = dict(zip(("longitude", "latitude"), FR.lonlat([(1500, -3985)])[0]))
    assert at["latitude"] == pytest.approx(float(r["why"].split(" at ")[1].split(",")[0]), abs=1e-4)
    joined = judge(home, ROADS + [lane], checks=[{**at, "finding": "road_joins"}])
    assert not joined.structures and not joined.review
    ends = judge(home, ROADS + [lane], checks=[{**at, "finding": "road_ends"}])
    assert one(ends, 1560, -4600)["why"] == "cut off" and not ends.review
    # 80 ft is a real break, and a freeway beside the home is no way out
    assert one(judge(home, ROADS + [road("Glen Rd", (1500, -3920), (1500, -2000))]), 1560, -4600)["why"] == "cut off"
    assert one(judge(home, ROADS + [road("I-99", (1530, -9000), (1530, 3000), mtfcc="S1100")]), 1560, -4600)["why"] == "cut off"
    ramp = [road("", (1500, -3971), (1500, -2000), mtfcc="S1630"), road("I-99", (1540, -9000), (1540, 3000), mtfcc="S1100")]
    (r,) = judge(home, ROADS + ramp).to_check("gap")
    assert "between Glen Rd and a ramp" in r["why"]  # not the highway beside it
    # a street the data leave on its own joins across its gap, here under water
    wet = [road("Glen Rd", (440, -5000), (1500, -5000), (1500, -4000)), road("Mill Ln", (410, -5000), (410, 3000))]
    assert one(judge(home, wet), 1560, -4600)["why"] == "cut off"
    # an end that misses the side of a road by a foot is a junction
    slip = judge(home, ROADS + [road("Side St", (1501, -4500), (6000, -4500))])
    assert not slip.structures and not slip.review


def test_a_long_driveway_is_listed_to_check_not_counted():
    imp = judge([house(900, -3000)])  # 500 ft from River Rd, which is under water; no road within 150 ft
    assert not imp.structures and len(imp.review) == 1
    assert imp.review[0]["why"] == "nearest road is under water" and imp.review[0]["road"] == "River Rd"


def test_buildings_are_grouped_by_parcel_and_outlined_inside_the_lot():
    lots = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": mapping(geo(box(400, -1200, 640, -1000))), "properties": {"PRINT_KEY": "1.-1-1", "ADDR": "1 Main St"}},
        {"type": "Feature", "geometry": mapping(geo(box(400, -1400, 640, -1200))), "properties": {"PRINT_KEY": "1.-1-2", "ADDR": "3 Main St"}}]}
    # a house and a garage on lot 1 (only the house is wet), a wet house on lot 2 just across the lot line
    imp = judge([house(500, -1160), house(600, -1160, 24), house(500, -1245)], parcels=lots)
    assert [p["parcels"] for p in imp.properties] == [["1.-1-1"], ["1.-1-2"]]
    a, b = imp.properties
    assert a["no"] == 1 and a["address"] == "1 Main St" and a["buildings"] == 2 and a["impacted"] == 1
    ga, gb = shape(a["geometry"]), shape(b["geometry"])
    assert ga.contains(shape(house(500, -1160)["geometry"])) and ga.contains(shape(house(600, -1160, 24)["geometry"]))
    assert not ga.intersects(gb)  # neighbours' outlines never cross
    lot = shapely.transform(shape(lots["features"][0]["geometry"]), lambda x: FR.xy(x))
    assert lot.buffer(0.5).contains(shapely.transform(ga, lambda x: FR.xy(x)))


def test_without_parcels_the_address_makes_the_property_and_outlines_keep_apart():
    feet = [house(450, -1000, addr="5 Mill Rd", city="Testville"), house(450, -1090, addr="5 MILL RD", city="Testville"),
            house(450, -1150, addr="7 Mill Rd", city="Testville"), house(450, -3000)]
    imp = judge(feet)
    assert [p["buildings"] for p in imp.properties] == [2, 1, 1]
    assert IP.where(imp.properties[0]) == "5 Mill Rd, Testville"
    assert IP.where(imp.properties[2]) == "(no address in the data) near River Rd"
    assert not shape(imp.properties[0]["geometry"]).intersects(shape(imp.properties[1]["geometry"]))
    assert [p["no"] for p in imp.properties] == [1, 2, 3]
    assert [p["river_mile"] for p in imp.properties] == sorted(p["river_mile"] for p in imp.properties)


def test_a_property_with_any_impacted_building_is_impacted_with_its_worst_case():
    feet = [house(150, -1000, addr="9 Mill Rd"), house(480, -1000, addr="9 Mill Rd"), house(800, -1000, addr="9 Mill Rd")]
    p, = judge(feet).properties
    assert p["status"] == "impacted" and p["cases"] == ["sdf", "sunny_day"] and (p["impacted"], p["buildings"]) == (2, 3)
    assert p["people"] == 6  # only those in the impacted buildings


def test_ground_the_research_did_not_look_at_is_reported():
    imp = judge([house(0, -1000)], zone=mapping(geo(box(-600, -7000, 600, 100))))
    assert imp.uncovered_ac == pytest.approx(1000 * 1000 / 43560, abs=0.2)


def test_a_bridge_deck_in_the_building_data_is_not_a_house():
    def deck(**kw):
        return {**house(0, 0), "geometry": mapping(geo(box(-90, -2020, 90, -1980))), "id": "deck", "occ": "Unclassified", "pop": None, **kw}

    imp = judge([deck(), house(150, -1000)])  # Main St runs along it, over the river
    assert len(imp.structures) == 1 and one(imp, 0, -2000) is None and len(imp.decks) == 1
    assert np.allclose(FR.xy([imp.decks[0]])[0], (0, -2000), atol=1)
    assert judge([deck(occ="Residential")]).decks  # long and narrow, under the road: a bridge whatever the data call it
    short = {**deck(occ="Residential"), "geometry": mapping(geo(box(-30, -2020, 30, -1980)))}
    for real in (short, deck(pop=2), deck(addr="1 Main St")):  # somebody may live there: it stays
        assert one(judge([real]), 0, -2000)["status"] == "impacted"
    mill = {**deck(), "geometry": mapping(geo(box(-90, -2500, 90, -2460)))}  # over the river, but no road runs along it
    assert one(judge([mill]), 0, -2480)["status"] == "impacted"
    assert not judge([deck()], roads=[road("Side St", (0, -1000), (0, -3000))]).decks  # a road across it, not along it


def test_no_road_data_means_no_access_answer():
    imp = IP.assess([house(0, -1000), house(1500, -4100)], {"sdf": SDF}, [], None, None, RIVER, (LON, LAT))
    assert not imp.has_roads and imp.count("impacted") == 1 and "road access" not in imp.summary()
    assert np.allclose(shape(imp.properties[0]["geometry"]).centroid.coords[0], FR.lonlat([(0, -1000)])[0], atol=1e-5)


# ---- the edge of the flood is approximate

def test_a_junction_the_flood_edge_only_clips_is_listed_to_check_not_marked_cut_off():
    # Hill Rd runs beside the flood and leaves the area; Oak Ln meets it 10 ft inside the drawn edge
    roads = [road("Hill Rd", (490, 3000), (490, -9000)), road("Oak Ln", (490, -3000), (1800, -3000))]
    imp = judge([house(1700, -3060)], roads, limits={"sdf": SDF})
    assert not imp.structures and not imp.roads_cut and "sdf" in imp.roads_closed
    assert [(r["kind"], r["road"]) for r in imp.review] == [("edge", "Oak Ln")] and imp.to_check("edge") == imp.review
    # the same junction 60 ft inside the edge: under water even if the edge is 25 ft out
    roads = [road("Hill Rd", (440, 3000), (440, -9000)), road("Oak Ln", (440, -3000), (1800, -3000))]
    imp = judge([house(1700, -3060)], roads, limits={"sdf": SDF})
    assert one(imp, 1700, -3060)["why"] == "cut off" and not imp.review and "sdf" in imp.roads_cut
    # but not if the limit is drawn with a margin past the water
    imp = judge([house(1700, -3060)], roads, limits={"sdf": SDF}, edge_ft=200.0)
    assert not imp.structures and len(imp.to_check("edge")) == 1


def test_a_narrow_backwater_still_closes_the_road_across_it():
    # 30 ft of water up a side stream, across the only road out: pulling the edge back must not dry it out
    flood = shapely.union(SDF, geo(box(400, -4015, 3000, -3985)))
    roads = [road("Side Rd", (2000, -3000), (2000, -5000)), road("Top Rd", (2000, -5000), (6000, -5000))]
    imp = judge([house(2060, -3300), house(2060, -4600)], roads, limits={"sdf": flood})
    assert one(imp, 2060, -3300)["why"] == "cut off" and one(imp, 2060, -4600) is None and not imp.review


def test_a_home_on_high_ground_in_the_margin_is_dry_and_its_access_is_still_tested():
    high = dict(above=True)
    roads = ROADS + [road("Bench Rd", (450, -6000), (6000, -6000))]  # starts in the 200 ft margin, leads out dry
    imp = judge([house(450, -6060, **high), house(450, -3000, **high), house(450, -1000)], roads, limits={"sdf": SDF},
                edge_ft=200.0)
    assert one(imp, 450, -6060) is None  # high and with a dry way out
    assert one(imp, 450, -1000)["status"] == "impacted"
    # River Rd in front of it is in the margin too, and only joins Main St there: open once the margin is off
    assert one(imp, 450, -3000) is None
    low = [road("River Rd", (250, -2900), (250, -5000))]  # under the water itself
    imp = judge([house(380, -3000, **high)], low + [ROADS[0]], limits={"sdf": SDF}, edge_ft=200.0)
    assert one(imp, 380, -3000)["status"] == "access"  # dry, never impacted


def test_the_number_goes_beside_a_piece_of_outline_not_between_two():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from openeap.eap import sheets as SH

    imp = judge([house(450, -1000, addr="5 Mill Rd"), house(450, -1450, 60, addr="5 Mill Rd")])
    p, = imp.properties
    lon, lat = FR.lonlat([(450, -1225)])[0]
    sheet = SH.Sheet(1, "detail", 0.0, 0.5, (float(lon), float(lat)), 100, "landscape")
    fr = SH.Frame(*sheet.center)
    fig, ax = plt.subplots()
    lay = SH.Layers(line=RIVER, floods={}, flood_labels={}, locations=[], impacts=imp)
    tags = SH._draw_impacts(ax, sheet, lay, fr, shapely.union_all([geo(box(-2000, -3000, 2000, 0))]), set())
    plt.close(fig)
    assert [n for n, _, _ in tags] == [1, 1]  # 390 ft apart, 3.9 in on paper: numbered at both
    for _, (x0, y0, x1, y1), _ in tags:
        assert max(x1 - x0, y1 - y0) < 110  # one building with its margin, not the pair
    sheet.scale = 1000  # 0.39 in apart: one number, at the larger piece
    fig, ax = plt.subplots()
    tags = SH._draw_impacts(ax, sheet, lay, fr, shapely.union_all([geo(box(-2000, -3000, 2000, 0))]), set())
    plt.close(fig)
    assert len(tags) == 1 and tags[0][1][1] < 0  # the south one


def test_a_street_on_high_ground_in_the_corridor_is_not_closed():
    # Bench Rd serves a home 200 ft inside the drawn edge and leaves east; lidar says its ground is above the water
    roads = ROADS + [road("Bench Rd", (250, -6000), (6000, -6000))]
    home = [house(250, -6060, above=True)]
    shut = judge(home, roads, limits={"sdf": SDF})
    assert one(shut, 250, -6060)["why"] == "under water"
    dry = [p.tolist() for p in [FR.lonlat([(250, -6000), (510, -6000)])]]
    assert not judge(home, roads, limits={"sdf": SDF}, high_roads=dry).structures
    # with a dip in it, the way out is still under water
    dip = [p.tolist() for p in [FR.lonlat([(250, -6000), (350, -6000)]), FR.lonlat([(420, -6000), (510, -6000)])]]
    assert one(judge(home, roads, limits={"sdf": SDF}, high_roads=dip), 250, -6060)["why"] == "cut off"


def test_the_ground_along_the_roads_in_the_corridor_decides():
    from openeap.research import access as AC
    from openeap.research import downstream as DS

    secs = [{"station_ft": s, "river_mile": s / 5280, "wse_ft": 100.0, "left_ft": 500.0, "right_ft": 500.0} for s in (0.0, 8000.0)]
    cor = DS.Corridor({"sections": secs, "polygon": mapping(SDF)}, RIVER, LON, LAT)

    def ground(pts):  # a valley: 90 ft at the river, 1 ft up for every 25 ft away; no lidar beyond 450 ft west
        x = FR.xy(pts)[:, 0]
        return [None if v < -450 else 90.0 + abs(v) / 25.0 for v in x]

    got = AC.high_stretches([{"coords": r["coords"]} for r in ROADS[:1]], cor, ground, FR)
    xs = sorted(tuple(sorted(np.round(FR.xy(c)[:, 0]))) for c in got)
    assert len(xs) == 2  # above 101 ft: from 275 ft out on both banks, but not where the ground is unknown
    (a, b), (c, d) = [(q[0], q[-1]) for q in xs]
    assert a == pytest.approx(-460, abs=45) and b == pytest.approx(-275, abs=45)
    assert c == pytest.approx(275, abs=45) and d == pytest.approx(500, abs=2)


def test_the_buildings_are_fetched_again_where_the_hec_ras_flood_goes_further(monkeypatch, tmp_path):
    from types import SimpleNamespace as NS

    from openeap import progress
    from openeap.eap import mapset
    from openeap.research import access as AC
    from openeap.research import collect as RC
    from openeap.research.evidence import EvidenceLog

    ev = EvidenceLog(path=str(tmp_path / "evidence.json"))
    for key in ("downstream.road_network", "downstream.footprints"):
        ev.add(key=key, value={"file": "old"}, origin="derived", source="x", url="", method="")
    said, asked = [], []
    bar = progress.Progress([progress.Step("map_buildings", "Buildings", 300.0, "web")], said.append)
    run = NS(offline=False, project=NS(dam=NS(longitude=LON, latitude=LAT)), say=bar, evidence=lambda: ev)
    layers = NS(screening=False, impacts=IP.Impacts(uncovered_ac=203.0))
    monkeypatch.setattr(AC, "ras_limits", lambda p: [SDF])

    def fetch(project, log, http, line=None, samples=None):
        asked.append(1)
        assert not log.get("downstream.footprints")
        samples["1,1"] = 5.0
        for key in ("downstream.road_network", "downstream.footprints"):
            log.add(key=key, value={"file": "new"}, origin="derived", source="x", url="", method="")

    monkeypatch.setattr(RC, "homes_and_access", fetch)
    assert mapset.fetch_buildings_again(run, layers) and ev.first("downstream.footprints")["file"] == "new"
    assert "203 acres" in " ".join(said) and bar.steps[0].state == "now"
    ev.first("downstream.footprints")["zone"] = mapping(geo(box(-600, -7000, 600, 100)))
    assert mapset.flood_outside_ac(run) == pytest.approx(1000 * 1000 / 43560, abs=0.2)
    assert (tmp_path / RC.SAMPLES_FILE).exists() and (tmp_path / "evidence.json").exists()

    def down(*a, **k):
        raise OSError("no answer")

    monkeypatch.setattr(RC, "homes_and_access", down)
    assert not mapset.fetch_buildings_again(run, layers) and ev.first("downstream.footprints")["file"] == "new"  # what there was stays
    monkeypatch.setattr(RC, "homes_and_access", fetch)
    for r, x in ((NS(**{**vars(run), "offline": True}), layers), (run, NS(screening=True, impacts=layers.impacts)),
                 (run, NS(screening=False, impacts=IP.Impacts(uncovered_ac=0.4)))):
        assert not mapset.fetch_buildings_again(r, x)
    assert len(asked) == 1
