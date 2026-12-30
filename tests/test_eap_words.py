"""The sentences of the EAP that depend on the dam."""
from types import SimpleNamespace

import pytest

from openeap.data.nid import stream_name, to_dam_fields
from openeap.eap import words
from openeap.intake import project_from_nid


@pytest.mark.parametrize("code,name", [
    ("TR-BURDINE CREEK", "Tributary of Burdine Creek"), ("Tr-Burdine Creek", "Tributary of Burdine Creek"), ("SPRING CREEK-TR", "Tributary of Spring Creek"), ("TR TO BIG SANDY CR", "Tributary of Big Sandy Creek"),
    ("TR- PEARL RIVER", "Tributary of Pearl River"), ("ROCK CREEK, TRIB TO", "Tributary of Rock Creek"), ("UNNAMED TRIBUTARY TO ROCK CREEK", "Tributary of Rock Creek"), ("TR-S FK SOLOMON RIVER", "Tributary of South Fork Solomon River"),
    ("MILL CREEK-OS", "Mill Creek (reservoir beside the stream)"), ("TR", "Unnamed tributary"), ("OHIO R", "Ohio River"), ("Rock Creek", "Rock Creek"), ("TRIBBLE CREEK", "Tribble Creek"), ("MCDONALD CREEK", "McDonald Creek"),
    ("OFFSTREAM", None), ("UNKNOWN", None), ("UNNAMED STREAM", None), ("", None), (None, None),
])
def test_the_stream_of_the_inventory_in_words(code, name):
    assert stream_name(code) == name == stream_name(name)  # read once more, it stays as it is
    assert to_dam_fields({"riverName": code}).get("river") == name


@pytest.mark.parametrize("record, name", [({"name": "Lake Needwood", "otherNames": "Upper Rock Creek Site 5"}, "Lake Needwood"), ({"name": "", "otherNames": "KSNONAME 1695; Cherryvale City Lake Dam"}, "Cherryvale City Lake Dam"),
                                          ({"name": "NONE", "otherNames": None}, None), ({"otherNames": "KSNONAME 1695"}, None), ({"name": "Unnamed Dam", "otherNames": "N/A"}, None), ({"name": "Unknown Lake Dam"}, "Unknown Lake Dam")])
def test_a_dam_without_a_name_in_the_inventory(record, name):
    """4,330 of 91,457 dams have none there. The draft then said "an emergency at , notifying"."""
    assert to_dam_fields(record).get("name") == name
    data = project_from_nid({"nidId": "KS01905", **record})[0]
    assert data["project"]["name"] == f"{name or 'KS01905'} EAP"


def test_a_plan_does_not_speak_of_a_creek_that_fails():
    """Colorado: "The maps in this plan show the failure of Fish Creek alone." 804 of 4,714 names in the inventory say neither dam nor lake."""
    name = lambda x: project_from_nid({"nidId": "CO01020", "name": x})[0]["dam"]["name"]  # noqa: E731
    assert [name(x) for x in ("Fish Creek", "WASHAKIE", "Lakeview")] == ["Fish Creek Dam", "WASHAKIE DAM", "Lakeview Dam"]
    same = ["Lake Needwood", "Upper Rock Creek Site 5", "Beede South Dam", "DAM NO. 3", "Fish Creek Saddle Dike", "Rock Creek #2", "Crystal Springs Reservoir"]
    assert [name(x) for x in same] == same


def test_several_owners_are_told_apart():
    """9 of 229 dams have several owners in one field of the national inventory."""
    owner = lambda x: to_dam_fields({"ownerNames": x}).get("owner")  # noqa: E731
    assert owner("CATTARAUGUS COUNTY;Cattaraugus County") == owner("Cattaraugus County;CATTARAUGUS COUNTY") == "Cattaraugus County"
    assert owner("J G RIDEOUTTE;SOUBHI HADDAD; SPRINGWOOD LAKE  OWNERS ;") == "J G RIDEOUTTE; SOUBHI HADDAD; SPRINGWOOD LAKE OWNERS"
    assert owner("Allied Resorts, LLC") == "Allied Resorts, LLC" and owner(None) is None and owner("") is None


def test_where_the_dam_stands_reads_as_a_sentence():
    assert [words.on_stream(x) for x in ("Tr-Burdine Creek", "Rock Creek", "TR", "MILL CREEK-OS", None)] == \
        ["on a tributary of Burdine Creek", "on Rock Creek", "on an unnamed tributary", "beside Mill Creek", "on a stream without a name on record"]


def dam(*crests, normal=30.0, crest=40.0):
    return SimpleNamespace(crest=crest, normal_pool_elev_ft=normal, outlets=[SimpleNamespace(name=f"Outlet {k}", crest_elev_ft=c) for k, c in enumerate(crests)])


def test_the_first_emergency_level_does_not_begin_with_every_rain():
    """The first version took the lowest crest of all outlets: the principal spillway, which flows whenever the pool stands over its normal level."""
    row, text, value = words.reservoir_levels(dam(30.0, 36.0, 38.0))
    assert row[1:] == ["Flow in the emergency spillway (pool above 36.0 ft)", "Pool within 1 ft of the dam crest (39.0 ft) and rising", "Water flowing over the dam crest (40.0 ft)"] and value == "36.0;39.0;40.0"
    row, text, value = words.reservoir_levels(dam(30.0, 5.0))  # only the spillway at the normal pool, and a low outlet
    assert row[1] == "Unusually high flow in the spillway (pool above 34.5 ft)" and "halfway between the normal pool and Level 2" in text and value == "34.5;39.0;40.0"
    assert words.reservoir_levels(dam(39.5))[0][1].startswith("Unusually high flow")  # a crest above Level 2 comes too late
    guessed = dam(35.2)  # OpenEAP put it where spillways usually stand, and nobody acts on that
    vars(guessed.outlets[0]).update(length_ft=60.8, source="back-calculated; the NID gives no spillway width, so it is taken as 60.8 ft long with its crest at the usual height of such spillways (35.2 ft)")
    assert words.reservoir_levels(guessed)[2] == "34.5;39.0;40.0"
    guessed.outlets[0].crest_elev_ft = 36.0  # the engineer's own
    assert words.reservoir_levels(guessed)[2] == "36.0;39.0;40.0"
    row, text, value = words.reservoir_levels(dam(39.2, normal=39.2))  # a lagoon in Mississippi: on any day less than a foot is left below the top
    assert value == "39.4;39.6;40.0" and row[2] == "Pool within 0.4 ft of the dam crest (39.6 ft) and rising" and "Level 2: at 39.6 ft, 0.4 ft below the top of the dam, halfway between it and the normal pool" in text
    assert words.reservoir_levels(dam(normal=38.0))[2] == "38.5;39.0;40.0" and "halfway between it" not in words.reservoir_levels(dam(normal=38.0))[1] and words.reservoir_levels(dam(normal=40.0))[2] == ";39.0;40.0"
    assert words.reservoir_levels(dam(normal=None))[0][1] == "Unusually high pool" and words.reservoir_levels(dam(normal=None))[2] == ";39.0;40.0"


def test_a_wall_shows_other_signs_of_trouble_than_a_bank_of_earth():
    earth, wall, crib = ({r[0]: r[1:] for r in words.signs_of_trouble(k)} for k in ("rockfill", "buttress", "timber_crib"))
    assert "Sinkholes" in earth and "slope slide" in earth["Cracking / movement"][1]
    assert "joint" in wall["Cracking / movement"][0] and "block" in wall["Cracking / movement"][2] and "Earth banks beside the dam, if any" in wall
    assert "timbers" in crib["Broken timbers / movement"][0] and all(len(r) == 3 and all(r) for x in (earth, wall, crib) for r in x.values())


def test_the_plan_says_down_to_where_the_failure_matters():
    at = lambda rm, sdf, sunny: {"river_mile": rm, "cases": {"sdf": {"arrival_hr": sdf}, "sunny_day": {"arrival_hr": sunny}}}  # noqa: E731
    says = words.how_far({"sections": [at(0.0, 0.1, 0.1), at(1.0, 0.4, 0.5), at(2.0, None, 1.0), at(3.0, None, 2.0)]})
    assert "In the design flood, the dam's failure raises the water by 1 ft or more down to river mile 1. Further down the storm itself causes the flood" in says
    assert says.endswith("The sunny-day failure raises the stream by 1 ft or more along the whole length of the maps, to river mile 3.")
    assert words.how_far({"sections": []}) is None and words.how_far({}) is None
    says = words.how_far({"sections": [at(0.0, 0.1, 0.1), at(1.0, None, None), at(2.0, None, None)]})  # a wall in Connecticut: half as much water again in a flood that fills the valley anyway
    assert "by 1 ft or more only right below the dam. Further down the storm itself" in says
    assert says.endswith("raises the stream by 1 ft or more only right below the dam. Further down, the sunny-day limit on these maps is mostly the stream's everyday water, and the failure adds less than 1 ft to it.")
    says = words.how_far({"sections": [at(0.0, None, None), at(1.0, None, None)]})  # a small pool: the failure raises nothing by a foot
    assert says == ("In the design flood, the dam's failure raises the water by less than 1 ft everywhere. The storm itself causes the flood on these maps. "
                    "The sunny-day failure raises the stream by less than 1 ft everywhere, so its limit on these maps is mostly the stream's everyday water.")


def test_the_line_of_the_dam_is_told_without_the_words_of_the_program():
    f = lambda key, value, note="", units="": SimpleNamespace(key=key, value=value, note=note, units=units, source="USGS 3DEP lidar (bare earth)", url="", retrieved="2026-12-26T00:00:00")  # noqa: E731
    line = {"middle": [-72.8, 41.6], "crest_ft": 69.4, "water_ft": 69.0, "drop_ft": 18.8, "pool_share": 0.88, "clear": True, "sure": True, "off_ft": 104, "used": "given"}
    rows = words.source_rows([f("dam.line", line, "104 ft from the point given for the dam", "lon, lat; ft NAVD88"), f("dam.line", {**line, "water_ft": None}, "10 ft from the point given for the dam"),
                              f("dam.lidar_crest_check", "resolved on the crest that the lidar shows"), f("dam.lidar_crest_check", "not resolved: the top is no high point (also searched along the dam axis and the flow line)")])
    assert [r[1] for r in rows] == ["top at 69.4 ft NAVD88, the lake at 69 ft; 104 ft from the point given for the dam", "top at 69.4 ft NAVD88; 10 ft from the point given for the dam",
                                    "yes, on the crest that the lidar shows", "no: the top is no high point (also searched along the dam axis and the flow line)"]


def test_how_the_parcel_service_answered_is_told_in_words():
    f = lambda value: SimpleNamespace(key="downstream.parcels_status", value=value, note="", units="", source="PA DEP", url="", retrieved="2026-12-26T00:00:00")  # noqa: E731
    rows = words.source_rows([f({"covered": True, "count": 1204, "layer": "x"}), f({"covered": False, "count": 0}), f({"covered": None})])
    assert not words.source_rows([SimpleNamespace(key=k) for k in words.GONE])  # an older project still has them
    assert [r[:2] for r in rows] == [["Downstream: tax parcels on the state's map", x] for x in ("1,204 along the river", "none along this river", "the service did not answer")]


def test_the_sources_are_named_as_people_name_them():
    assert [words.fact_name(k) for k in ("dam.height_ft", "dam.line", "watershed.land_cover_pct", "downstream.road_crossings", "hydrology.curve_number", "project.datum_offset_ft", "dam.toe_surface_navd88_ft", "nid.eapLastRevDate")] == \
        ["Dam height (streambed to crest)", "Dam: line of the crest", "Watershed: land cover", "Downstream: road crossings", "SCS runoff curve number", "Level of the project's zero (NAVD88)", "Dam: ground or water at its foot in the lidar", "NID: last revision of the EAP"]
    assert words.fact_value([{"name": "Big Lake Dam"}]) == "1 entry"
    said = [words.fact_value(*x) for x in (([], ""), (["Burdine Creek", "Saluda River"], ""), ([[1, 2]] * 15, "items"), ({"Open water": 2.7, "Crops": 45.0}, "%"), (9867074, ""), (2400.0, "ft"), ("34.9", ""),
                                             ({"q_cfs": 51010, "base_cfs": 306, "peaks_cfs": {"usbr_1982": 51010}, "side_flows": [{}]}, ""), (80.9, "%"), (1965, ""), ("2024-04-30T12:00:00.000Z", ""))]
    assert said == ["none", "Burdine Creek, Saluda River", "15 entries", "Crops 45%, Open water 2.7%", "9867074", "2,400 ft", "34.9", "peak at the dam 51,010 cfs, spillway's flow 306 cfs", "80.9%", "1965", "2024-04-30"]


def test_shapes_and_days_in_the_table_of_sources():
    """On a PC in Maryland the draft of the evening of December 28 said "Retrieved 2026-12-29" and "type FeatureCollection"."""
    import time

    assert words.fact_value({"type": "FeatureCollection", "features": [{}] * 3}) == "3 on the map" and words.fact_value({"file": "roads.geojson", "count": 6583, "high": "roads_high.geojson"}) == "6,583 on the map"
    assert words.local_day("2026-12-28") == "2026-12-28" and words.local_day("a while ago") == "a while ag"
    if hasattr(time, "tzset"):
        with pytest.MonkeyPatch.context() as m:
            m.setenv("TZ", "America/New_York")
            time.tzset()
            assert words.local_day("2026-12-29T01:59:00+00:00") == "2026-12-28" == words.local_day("2026-12-29T01:59:00Z")
        time.tzset()


def test_a_fact_with_several_units_does_not_put_them_all_behind_one_number():
    flood = {"q_cfs": 51010, "volume_acft": 250.0, "manning_n": 0.08, "half_width_ft": 4000, "sections": [{}]}
    assert words.fact_value(flood, "ft NAVD88, cfs") == "peak at the dam 51,010 cfs, water behind the dam 250 ac-ft, Manning's n 0.08, width to each side 4,000 ft"
    assert words.fact_value({"crest_ft": 993.9, "drop_ft": 30.4, "crest_share": 1, "drop_share": 0.9}, "lon, lat; ft NAVD88") == "crest 993.9 ft, drop 30.4 ft"


def test_what_was_changed_on_the_variable_lists_has_a_name():
    named = [words.fact_name(k) for k in ("cascade_dams.SC00693.include", "cascade_dams.SC00693.max_storage_acft", "dam.outlets.0.length_ft", "dam.outlets.1.coefficient", "breach.selected_method", "hydrology.areal_reduction")]
    assert named == ["Dam SC00693: does it fail too", "Dam SC00693: max storage", "Outlet 1: length", "Outlet 2: weir coefficient", "Breach formula", "Areal reduction factor of the storm"]


def test_the_peaks_come_from_hec_ras_where_it_has_run():
    R = SimpleNamespace(scenarios={"sdf": [{"river_mile": 1.0, "peak_flow_cfs": 9.0}, {"river_mile": 0.0, "peak_flow_cfs": 20.0}], "sunny_day": []})
    assert words.peaks_at_dam(R) == {"sdf": 20.0} and words.peaks_at_dam(None) == {}
