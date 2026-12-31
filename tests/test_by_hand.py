"""Somebody opens the HEC-RAS model that OpenEAP wrote and changes it there."""

import re

import h5py
import pytest
from openeap.expert import cards, doctor
from openeap.gates import Status
from openeap.eap import words
from openeap.hec import as_built, by_hand, hms_model, ras_model, ras_read, ras_taken, session
from openeap.hec.road_tables import Given
from openeap.pipeline import stage_hydraulics, stage_hydrology
from openeap.plain import read_rows
from test_doctor import ran
from test_hec_models import PROG, dam, fake, researched  # noqa: F401 - the fixtures


def edit(f, *pairs):
    s = f.read_bytes().decode("latin-1")
    for old, new in pairs:
        s, n = re.subn(old, new, s, count=1)
        assert n == 1, old
    f.write_bytes(s.encode("latin-1"))


def computed(hdf, when="26DEC2026 09:00:00 to 26DEC2026 09:05:00"):
    """As after pressing Compute in HEC-RAS."""
    with h5py.File(hdf, "a") as f:
        f.require_group("Results/Unsteady/Summary").attrs["Run Time Window"] = when


@pytest.fixture
def model(dam, fake):  # noqa: F811
    """The folder of a model that has run."""
    ran(dam)
    return ras_model.model_folder(dam(), "2d")


def test_a_file_that_hec_ras_saved_in_its_own_way_is_the_same(model):
    assert not by_hand.changed(model)
    f = model / "openeap.g01"
    s = f.read_bytes().decode("latin-1")
    s = re.sub(r"Program Version=.*", "Program Version=6.70", s)  # another version, other times of writing, numbers and spaces in another way, and a line of its own
    s = re.sub(r"(Edited Time|PointsPerimeterTime)=.*", r"\1=Jan/02/2027 10:11:12", s)
    s = re.sub(r"Conn Weir Coef=2\.6\b", "Conn Weir Coef= 2.60 ", s)
    s = re.sub(r"(Connection Up SA=.*)", r"\1" + "\r\nConn Something New= 5 , 5 ", s, count=1)
    f.write_bytes(s.encode("latin-1"))
    edit(model / "openeap.prj", (r"Current Plan=p\d\d", "Current Plan=p03"))
    assert not by_hand.changed(model)


def test_what_was_changed_is_told_number_by_number(model):
    edit(model / "openeap.g01", (r"Conn Weir Coef=[\d.]+", "Conn Weir Coef=3.3"))
    edit(model / "openeap.p02", (r"Computation Interval=\w+", "Computation Interval=1MIN"), (r"(Breach Geom=[^,]*,)[^,]*", r"\g<1>400"), (r"Mapping Interval=\w+\r\n", ""))
    edit(model / "openeap.u02", (r"(Initial Storage Elev=[^,]*,)[\d.]+", r"\g<1>300"), (r"Interval=5MIN", "Interval=1HOUR"))
    c = by_hand.changed(model)
    said = "\n".join(c.lines)
    assert c.files == ["openeap.g01", "openeap.p02", "openeap.u02"] and c.plans == [] and c.when is not None
    for words in ("g01: the weir coefficient of Dam (3.3 instead of", "p02: the computation interval (1MIN instead of", "the breach at Dam (bottom width 400 instead of", "how often maps are written (is gone)",
                  "u02: the level at the start of Reservoir (300 instead of", "the time between two values of Reservoir (1HOUR instead of 5MIN)"):
        assert words in said, (words, said)
    computed(model / "openeap.p02.hdf")
    assert by_hand.changed(model).plans == [2]


def test_the_table_of_a_bridge_in_the_model():
    """The model can give HEC-RAS the table of a bridge (road_tables.without_wrong). HEC-RAS writes its numbers in its own way, and without the switch it works out one of its own again."""
    own = Given("500", ((0.0, 5053.5), (281.85083, 5054.7), (112740.328125, 5082.24853515625)), (((0.0, 5054.0), (300.0, 5054.25)), ((0.0, 5060.0), (90000.0, 5060.125))))
    a = "\n".join(["Type RM Length L Ch R = 3 ,500    ,,,", "BC HTab HWMax=5090", "BC HTab MaxFlow=112740.3", *own.lines(), "Type RM Length L Ch R = 1 ,400    ,500,500,500", "Bank Sta=50,100"])
    b = a.replace("   112740.328125     5082.248535", "        112740.3        5082.249").replace("BC User HTab FreeFlow(D)= 3 ", "BC User HTab FreeFlow(D)=3").replace("            5054             300", "          5054.0           300.0")
    assert b != a and by_hand.differences(a, b) == []
    assert by_hand._in_words("x.g01", by_hand.differences(a, a.replace("Curves=-1", "Curves=0"))) == ["x.g01: the choice of the table of the bridge at 500 (0 instead of -1)"]
    assert by_hand._in_words("x.g01", by_hand.differences(a, a.replace("5082.248535", "5090.248535"))) == ["x.g01: the table of the bridge at 500 (5090.249 instead of 5082.249)"]
    # As long as the table stands there, HEC-RAS does not work out the bridge, whatever somebody changes in it
    higher = a.replace("BC HTab HWMax=5090", "BC HTab HWMax=5095")
    assert [x.split(",")[0] for x in by_hand._in_words("x.g01", by_hand.differences(a, higher))][1:] == ["x.g01: the table of the bridge at 500 (still the one in the file"]
    assert len(by_hand.differences(a, higher.replace("Curves=-1", "Curves=0"))) == 2 and len(by_hand.differences(a, a.replace("Bank Sta=50,100", "Bank Sta=50,90"))) == 1


def test_places_with_the_same_change_are_counted_and_new_ones_are_named():
    a = "\n".join(f"Type RM Length L Ch R = 1 ,{rs}    ,500,500,500\n#Mann= 3 , 0 , 0 \n       0      .1       0      50    .035       0     100      .1       0\nBank Sta=50,100" for rs in (300, 200, 100))
    b = re.sub(r"\.035", ".350", a).replace("Bank Sta=50,100", "Bank Sta=50,100\n#Block Obstruct= 1 , 0 \n      10      60     999", 1)
    lines = by_hand._in_words("x.g01", by_hand.differences(a, b + "\nType RM Length L Ch R = 1 ,50    ,500,500,500\nBank Sta=1,2"))
    assert "x.g01: Manning's n of cross section 300 (0.35 instead of 0.035), and the same at 2 more places" in lines
    assert "x.g01: the blocked parts of cross section 300 (is new)" in lines and "x.g01: cross section 50 (is new)" in lines
    many = by_hand._in_words("x.u01", by_hand.differences("Boundary Location=a,b,1\nFlow Hydrograph= 5 \n" + "".join(f"{v:8.1f}" for v in range(1, 6)), "Boundary Location=a,b,1\nFlow Hydrograph= 5 \n"
                                                           + "".join(f"{2 * v:8.1f}" for v in range(1, 6))))
    assert many == ["x.u01: the flow of a, b, 1 (5 of 6 values, all 2 times what they were)"]


def test_which_run_counts_is_asked_and_the_changed_model_is_kept(dam, fake):  # noqa: F811
    run = ran(dam)
    model = ras_model.model_folder(run, "2d")
    assert not [f for f in doctor.state(run)["findings"] if f.id == "changed_by_hand"]
    edit(model / "openeap.p02", (r"(Breach Geom=[^,]*,)[^,]*", r"\g<1>400"))
    computed(model / "openeap.p02.hdf")
    found = doctor.state(run)["findings"]  # nothing has run in OpenEAP since, and it looks again all the same
    f = next(f for f in found if f.id == "changed_by_hand")
    assert "computed it there" in f.says and "do not have that change" in f.says and "bottom width 400" in f.evidence[0] and "old_results" not in {g.id for g in found}
    gate = {c.id: c for c in stage_hydraulics(run).checks}
    assert f.severity == "wrong" and gate["expert.changed_by_hand"].status == Status.FAIL
    said, need = cards.answer(dam.path, run, f, f.question.options[0])
    assert need == "ras" and said
    run = ran(dam)
    aside, = model.parent.glob("model_changed_*")
    assert ",400," in (aside / "openeap.p02").read_text() and (aside / "openeap.p02.hdf").exists() and ",400," not in (model / "openeap.p02").read_text()
    assert not by_hand.changed(model) and "changed_by_hand" not in {g.id for g in doctor.state(run)["findings"]}


def test_a_run_of_openeap_that_was_cut_off_is_no_change_by_hand(dam, fake):  # noqa: F811
    run = ran(dam)
    model = ras_model.model_folder(run, "2d")
    doctor.change(dam.path, run, next(iter(doctor.look(run)), None) or doctor.Finding("step_long", "check", "x"), {"ras": {"sunny_day_formation_hr": 2.0}})
    ras_model.write_model(dam.hms_run(dam()), http=object())  # another breach stands in the files now, and no result belongs to them
    assert not by_hand.changed(model) and not list(model.parent.glob("model_changed_*"))


def test_a_model_that_hec_ras_still_has_open_is_not_written_over(dam, fake, monkeypatch):  # noqa: F811
    run = ran(dam)
    model = ras_model.model_folder(run, "2d")
    edit(model / "openeap.p02", (r"(Breach Geom=[^,]*,)[^,]*", r"\g<1>400"))
    before = (model / "openeap.p02").read_bytes()

    def rename(self, to):
        raise PermissionError(13, "The process cannot access the file because it is being used by another process")

    monkeypatch.setattr(type(model), "rename", rename)
    with pytest.raises(ras_model.HecError, match="Close HEC-RAS"):
        ras_model.run_model(dam.hms_run(dam()), lambda s: None, PROG, http=object())
    assert (model / "openeap.p02").read_bytes() == before


# ------------------------------------------------------------------ the plan rests on the changed run


def raised(hdf, ft):
    """The highest water of every cell or section a bit higher: what a rougher valley does."""
    with h5py.File(hdf, "a") as f:
        base = f.get("Results/Unsteady/Output/Output Blocks/Base Output/Summary Output") or {}
        for g in (*(base.get("2D Flow Areas") or {}).values(), *([base["Cross Sections"]] if "Cross Sections" in base else [])):
            top = g["Maximum Water Surface"][()]
            top[0] += ft
            g["Maximum Water Surface"][...] = top
        for g in (f.get("Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/Cross Sections"),):
            if g is not None:
                g["Water Surface"][...] = g["Water Surface"][()] + ft


def levels(run):
    return {(r["scenario"], r["river_mile"]): float(r["peak_wse_ft"]) for r in read_rows(ras_model.results(run) / "profiles.csv")}


@pytest.mark.parametrize("method", ["1d", "2d"])
def test_the_plan_can_rest_on_the_changed_run(dam, fake, method, monkeypatch):  # noqa: F811
    session.edit(dam.path, dam.hms_run(dam()), "ras", {"method": method})
    run = ran(dam)
    m, before = ras_model.model_folder(run, method), levels(run)
    review = {c.id: c for c in stage_hydraulics(run).checks}["hydraulics.model_review"]
    edit(m / "openeap.g01", (r"Conn Weir Coef=[\d.]+", "Conn Weir Coef=3.3") if method == "2d" else (r"Exp/Cntr=0.3,0.1", "Exp/Cntr=0.5,0.3"))
    computed(m / "openeap.p02.hdf")
    f = next(f for f in doctor.state(run)["findings"] if f.id == "changed_by_hand")
    left = "plans 1, 3" if method == "1d" else "plan 1"  # the geometry is every flood's, but in 2D the sunny-day flood has a finer mesh of its own
    assert len(f.question.options) == 2 and any(f"press Compute in HEC-RAS for {left}" in x for x in f.evidence)
    with pytest.raises(ras_model.HecError, match=f"did not compute {left} since"):
        ras_taken.take(run)
    assert levels(run) == before
    for i in (1, 2, 3):
        raised(m / f"openeap.p0{i}.hdf", 2.0)
        computed(m / f"openeap.p0{i}.hdf", f"26DEC2026 10:0{i}:00 to 26DEC2026 10:0{i}:30")
    run = dam.hms_run(dam())
    f = next(f for f in doctor.state(run)["findings"] if f.id == "changed_by_hand")
    o = f.question.options[1]
    assert o.label == "Take the run as it was changed" and any("Largest flow at the dam in the changed run" in x for x in f.evidence)

    def cut_off(path, rows, real=ras_read._csv):
        if path.name == "profiles.csv":
            raise KeyboardInterrupt  # somebody closes the page, or switches the computer off
        real(path, rows)

    with monkeypatch.context() as x:
        x.setattr(ras_read, "_csv", cut_off)
        with pytest.raises(KeyboardInterrupt):
            ras_taken.take(run)
    assert levels(run) == before and ras_model.current(run)[0]
    said, need = cards.answer(dam.path, run, f, o)
    assert need == "" and "as somebody changed it in HEC-RAS" in said[0]
    run = dam.hms_run(dam())
    after = levels(run)
    assert set(after) == set(before) and all(after[k] == pytest.approx(before[k] + 2.0, abs=0.02) for k in before)
    now = {c.id: c for c in stage_hydraulics(run).checks}
    assert "changed_by_hand" not in {g.id for g in doctor.state(run)["findings"]} and now["hydraulics.model_review"].value != review.value
    assert "Changed: openeap.g01" in now["hydraulics.model_review"].message and any(r[0].startswith("Changed in HEC-RAS") for r in words.model_rows(run))
    assert doctor.log(run)[-1]["after"]  # what it did to the flood stands in the log
    edit(m / "openeap.p02", (r"Computation Interval=\w+", "Computation Interval=1MIN"))  # and once more
    f = next(f for f in doctor.state(run)["findings"] if f.id == "changed_by_hand")
    assert "they come from the changed run that was taken on" in f.says
    assert [x for x in f.evidence if x.startswith("Changed")] == [x for x in f.evidence if "computation interval" in x] and len(by_hand.changed(m, ever=True).lines) == 2
    ras_model.run_model(run, lambda s: None, PROG, http=object())  # OpenEAP's own again
    assert levels(dam.hms_run(dam())) == before and list(m.parent.glob(f"{m.name}_changed_*")) and "by_hand" not in ras_model.last(run)


def test_a_run_that_openeap_can_not_place_is_not_taken(dam, fake):  # noqa: F811
    session.edit(dam.path, dam.hms_run(dam()), "ras", {"method": "1d"})
    run = ran(dam)
    m, before = ras_model.model_folder(run, "1d"), levels(run)
    edit(m / "openeap.g01", (r"(?s)(Type RM Length L Ch R = 1 ,\S+ *,.*?)(?=Type RM Length)(.*?)(?=Type RM Length)", r"\1"))  # a section less
    for i in (1, 2, 3):
        with h5py.File(m / f"openeap.p0{i}.hdf", "a") as f:
            a = f["Geometry/Cross Sections/Attributes"][()]
            del f["Geometry/Cross Sections/Attributes"]
            a["RS"][3] = b"7"
            f["Geometry/Cross Sections/Attributes"] = a
        computed(m / f"openeap.p0{i}.hdf")
    with pytest.raises(ras_model.HecError, match="can't take this run"):
        ras_taken.take(run)
    assert levels(run) == before and "by_hand" not in ras_model.last(run)


def test_what_a_model_was_made_from_can_not_start_a_program(tmp_path, model):
    import os
    import pickle

    b, plans = by_hand.made_from(model)
    assert len(plans) == 3 and b.ground.z.shape and b.cover is None and b.scene.cells is not None
    for bad in (pickle.dumps(os.system), pickle.dumps(eval), b"no pickle", b""):
        with pytest.raises(ValueError, match="can't be read"):
            as_built.unpack(bad, model)

    class Runs:
        def __reduce__(self):
            return os.system, (f"touch {tmp_path / 'ran'}",)

    with pytest.raises(ValueError):
        as_built.unpack(pickle.dumps(Runs()), model)
    assert not (tmp_path / "ran").exists()


# ------------------------------------------------------------------ HEC-HMS


@pytest.fixture
def storm(dam):  # noqa: F811
    """A run of OpenEAP with the files of its HEC-HMS project."""
    run = dam()
    stage_hydrology(run)
    out = hms_model.folder(run)
    hms_model.write_project(hms_model.plan(run), out, "4.13")
    run = dam.hms_run(dam())
    edit(out / "openeap.run", (r"(Run: Design flood\r?\n)", r"\1     Last Execution Date: 26 December 2026\n     Last Execution Time: 09:00:00\n"))
    by_hand.keep(out / "openeap.hms")
    run.model_folder = out
    return run


def test_a_file_that_hec_hms_saved_in_its_own_way_is_the_same(storm):
    m = storm.model_folder
    assert not by_hand.changed(m)
    edit(m / "Design_flood.control", (r"Start Date: 1 January 2030", "Start Date: 31 December 2029"), (r"Start Time: 00:00", "Start Time: 24:00"))  # so it does with midnight
    edit(m / "Design_flood.basin", (r"Curve Number: 75\b", "Curve Number: 75.0"), (r"(Area: .*)", r"\1\n     Canvas X: 12.0\n     Description: seen"))
    edit(m / "openeap.run", (r"Last Execution Time: 09:00:00", "Last Execution Time: 10:00:00"))
    c = by_hand.changed(m)
    assert not c and c.plans == [1]
    edit(m / "Design_flood.control", (r"Start Time: 24:00", "Start Time: 12:00"))
    assert by_hand.changed(m).lines == ["Design_flood.control: Start Time of Control Design flood (31 December 2029, 12:00 instead of 01 January 2030, 00:00)"]


def test_a_changed_hec_hms_model_is_asked_about_and_kept(dam, storm):  # noqa: F811
    m = storm.model_folder
    assert "hms_changed_by_hand" not in {f.id for f in doctor.state(storm)["findings"]}
    edit(m / "Design_flood.basin", (r"Curve Number: 75\b", "Curve Number: 88"), (r"Lag: [\d.]+", "Lag: 30"))
    f = next(f for f in doctor.state(storm)["findings"] if f.id == "hms_changed_by_hand")
    assert "HEC-HMS model" in f.says and "did not compute it again" in f.says and any("Curve Number of Subbasin" in x and "(88 instead of 75)" in x for x in f.evidence) and f.severity == "check"
    assert next(c for c in dam_storm(dam).checks if c.id == "expert.hms_changed_by_hand").status == Status.WARN
    said, need = cards.answer(dam.path, storm, f, f.question.options[0])
    assert said and need == "all" and hms_model.current(storm)[0] is None
    aside = by_hand.aside(m)
    assert "Curve Number: 88" in (aside / "Design_flood.basin").read_text() and not list(m.iterdir())


def dam_storm(dam):  # noqa: F811
    run = dam()
    stage_hydrology(run)
    return run.reports["hydrology"]
