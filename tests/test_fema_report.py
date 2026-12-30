"""FEMA's 100-year flows out of the text of a county's report (tools/fema_check/report.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "fema_check"))
import report  # noqa: E402

HEADINGS = """              Table 2 - Summary of Discharges
Flooding Source and Location            Miles)      percent percent percent        percent

Long Creek
  Just downstream of a road
     by the mill                         46.75       4,268    6,635      7,618     10,080
  Just downstream of Middle Road         42.19       4,007    6,239      7,168     9,495

Long Creek Tributary A
  At Mouth                               0.20        225       380       450        615
"""
COLUMNS = """                 Table 9: Summary of Discharges (Continued)
Flooding Source             Location            Miles)    Chance      Chance     Chance         Chance   Chance
                  At confluence with Stony
Long Creek                                      77.3      5,849      9,330       12,210       15,648    28,137
                  Brook
Long Creek        At Main Street                57.5      5,416         *        11,302       14,490    26,052
Broad Canal
                  At the lock                    9.0        250         *          425         1,084     1,290
Creek
"""


def test_streams_as_headings():
    assert report.flows(HEADINGS, "LONG CREEK") == [(46.75, 7618.0), (42.19, 7168.0)]


def test_streams_in_a_column():
    assert report.flows(COLUMNS, "Long Creek") == [(77.3, 15648.0), (57.5, 14490.0)]
    assert report.flows(COLUMNS, "Broad Canal Creek") == [(9.0, 1084.0)]


def test_the_list_of_contents_and_other_streams_give_nothing():
    assert report.flows("Table 2 - Summary of Discharges .........\n" * 6 + HEADINGS, "Long Creek") == []
    assert report.flows(HEADINGS, "Short Creek") == []


def test_a_flow_that_jumps_up_and_back_is_left_out():
    """South Tyger River below SC00734: one section of FEMA's database had 70,251 cfs between two with 6,006 and 7,106. A flow that grows, or falls for good, stays."""
    from openeap.hec import fema_check as F

    def steps(*q):
        return [round(c) for _, c in F.flows([F.Placed(F.StudySection(str(i), 100.0 - i, flow=x), 1000.0 * i) for i, x in enumerate(q)])]

    assert steps(7316, 6006, 6006, 70251, 7106) == [7316, 6006, 7106]
    assert steps(7242, 7242, 2100, 7242) == [7242, 7242] and steps(1090, 420, 761) == [1090, 420, 761]
    assert steps(1000, 2000, 4000) == [1000, 2000, 4000] and steps(6284, 5000, 3413) == [6284, 5000, 3413]


def test_a_place_whose_name_ends_in_a_number():
    """Cane Creek in South Carolina: "At County Road 179" was read as 179 square miles, and the 2% flood as the 1% flood."""
    text = "Table 9: Summary of Discharges\nCane Creek        At mouth                 30.1      3,100         *         5,200        6,900      9,000\n                  At Main Street           21.0      2,700         *         4,300        5,600      7,300\n                  At County Road 179       14.5      2,210         *         3,420        4,190      5,670\n"
    assert [r["cfs"] for r in report.rows(text)] == [6900.0, 5600.0, 4190.0] and report.rows(text)[-1]["sqmi"] == 14.5


def test_only_todays_one_percent_flood_counts(monkeypatch, tmp_path):
    from openeap.hec import fema_study as S

    assert all(S.hundred_year(x) for x in ("1 Percent Chance", "1 Percent Annual Chance", "1-percent-annual-chance"))
    assert not any(S.hundred_year(x) for x in ("1 Percent Chance Future Conditions", "1 Percent Minus Chance", "1 Percent Plus Chance", "1% +", "0.1 Percent Chance", "10 Percent Chance", None))
    row = {"XS_LN_ID": "7", "AREA_UNIT": "Square Feet", "XS_AREA": 100.0, "VELOCITY": 2.0, "WSEL": 50.0, "EVENT_TYP": "1 Percent Chance"}
    tables = {"S_XS": [({"XS_LN_ID": "7", "XS_LTR": "A", "WSEL_REG": 50.0, "STREAM_STN": 5.0, "WTR_NM": "Long Creek"}, [(-1.0, 0.5), (1.0, 0.5)])],
              "L_XS_ELEV": [row, {**row, "XS_AREA": 900.0, "WSEL": 51.0, "EVENT_TYP": "1 Percent Chance Future Conditions"}, {**row, "XS_AREA": 700.0, "WSEL": 80.0}]}  # the last: another stream's section with the same number
    monkeypatch.setattr(S, "table", lambda county, name, shapes=False: tables.get(name, []))
    [x] = S.study([[0.0, 0.0], [0.0, 1.0]], tmp_path).sections
    assert (x.area, x.velocity) == (100.0, 2.0) and not x.approximate
    for kind, rough in (("NOT LETTERED, NOT MAPPED", True), ("LETTERED, MAPPED", False), ("NOT LETTERED, MAPPED", False)):
        tables["S_XS"][0][0]["XS_LN_TYP"] = kind
        assert S.study([[0.0, 0.0], [0.0, 1.0]], tmp_path).sections[0].approximate == rough
