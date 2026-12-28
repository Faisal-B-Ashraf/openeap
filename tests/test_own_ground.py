"""A terrain file of the user's own: held against the stream in the lidar before anything runs, taken the way the list says, and filled up from the lidar where it ends."""

import numpy as np
import pytest
import rasterio
import yaml
from rasterio.transform import from_origin
from shapely.geometry import box
from test_hec_models import dam, dem  # noqa: F401
from test_research import researched  # noqa: F401

from openeap.hec import ground, own_ground, ras_model, ras_scene, ras_settings, session
from openeap.hec.hms_model import HecError
from openeap.hec.ras_scene import Reach


def fetch(area, epsg, step, http, say=lambda s: None, workers=4):
    """The lidar of the test dam on whole feet, as the real one comes."""
    x0, y0, x1, y1 = area.bounds
    x0, y1 = np.floor(x0 / 10.0) * 10.0, np.ceil(y1 / 10.0) * 10.0
    return dem(box(x0, y1 - 10.0 * np.ceil((y1 - y0) / 10.0), x0 + 10.0 * np.ceil((x1 - x0) / 10.0), y1), epsg, step, http)


@pytest.fixture
def own(dam, monkeypatch):  # noqa: F811
    """Writes a terrain file of the test dam's valley and names it in the project: own(change of the levels, feet to the east and to the north, down to which river mile)."""
    monkeypatch.setattr(ground, "fetch", fetch)
    run = dam.hms_run(dam())
    reach, sheet = Reach.of(run), session.sheet(run, "ras")
    epsg = int(sheet.get("epsg"))
    to = ras_scene.projection(epsg)
    ends = np.array([to.transform(*x[k]) for x in reach.sections for k in ("left_edge", "right_edge")])
    whole = box(*ends.min(axis=0) - 4000.0, *ends.max(axis=0) + 4000.0)
    line = np.array([to.transform(*p) for p in reach.line])

    def write(change=lambda z: z, move=(0.0, 0.0), until=None, nodata=ground.NODATA, crs=True, name="survey.tif", bed=None):
        g = dem(whole, epsg, 10.0, None)
        z = np.asarray(change(g.z.copy()), "float32")
        if bed is not None:  # the stream's bed under its water, so deep at so many feet down the river
            c, r = ((line[:, 0] - g.x0) / g.step).astype(int), ((g.y1 - line[:, 1]) / g.step).astype(int)
            s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
            for at in np.arange(0.0, s[-1], 5.0):
                j, i = int(np.interp(at, s, c)), int(np.interp(at, s, r))
                z[i - 5:i + 6, j - 5:j + 6] = g.z[i - 5:i + 6, j - 5:j + 6] - bed(at)
        if until is not None:  # nothing further from the dam than this
            at = np.array(to.transform(*reach.dam_lonlat))
            y = g.y1 - (np.arange(z.shape[0]) + 0.5) * g.step
            x = g.x0 + (np.arange(z.shape[1]) + 0.5) * g.step
            z[np.hypot(x[None] - at[0], y[:, None] - at[1]) > until] = np.nan
        z = np.where(np.isnan(z), nodata if nodata is not None else 0.0, z)
        with rasterio.open(dam.path.parent / name, "w", driver="GTiff", height=z.shape[0], width=z.shape[1], count=1, dtype="float32", nodata=nodata, crs=f"EPSG:{epsg}" if crs else None,
                           transform=from_origin(g.x0 + move[0], g.y1 + move[1], g.step, g.step)) as f:
            f.write(z.astype("float32"), 1)
        return answer(terrain_file=name)

    def answer(**values):
        y = yaml.safe_load(dam.path.read_text())
        y["models"]["ras"].update(values, terrain_ft=10)
        dam.path.write_text(yaml.safe_dump(y, sort_keys=False))
        r = dam()
        session.prepare(r)
        return r

    write.answer, write.line = answer, line
    return write


def terrain(run, http=None):
    """The terrain that the model is built on, and what the user is told about it."""
    v, reach = session.sheet(run, "ras").values(), Reach.of(run)
    epsg = int(v["epsg"])
    to = ras_scene.projection(epsg)
    g, *_ = ras_scene.dam_in_ground(run, reach, ras_scene.valley_of(run, reach, v, to), to, epsg, 0.0, float(v["toe_ft"]), v, http or object(), lambda s: None, notes := [])
    return g, notes


def apart(g, lidar):
    """How far the one lies above the other: in the middle of all places, and at the highest of thirty."""
    assert g.z.shape == lidar.z.shape
    return np.nanmedian(g.z - lidar.z), np.nanpercentile(g.z - lidar.z, 97)


def test_a_file_that_agrees_with_the_lidar_is_taken_without_a_question(own):
    lidar, _ = terrain(own.answer())
    run = own()
    s = ras_settings.ras(run)
    assert "terrain_use" not in s.values() and not s.refused and "the levels of the lidar" in s.var("terrain_file").why
    g, notes = terrain(run)
    assert apart(g, lidar) == pytest.approx((0.0, 0.0), abs=0.1) and not any("terrain file" in x for x in notes)


def test_meters_are_turned_into_feet_and_the_user_can_say_no(own):
    lidar, _ = terrain(own.answer())
    run = own(lambda z: z * 0.3048)
    v = ras_settings.ras(run).var("terrain_use")
    assert v.value == "meters" and not v.ask and "0.305 of the lidar's" in v.why
    g, _ = terrain(run)
    assert apart(g, lidar) == pytest.approx((0.0, 0.0), abs=0.1)
    assert np.nanmedian(terrain(own.answer(terrain_use="as_is"))[0].z) == pytest.approx(0.3048 * np.nanmedian(lidar.z), rel=0.02)


def test_levels_on_another_datum_are_asked_about_and_moved(own):
    lidar, _ = terrain(own.answer())
    run = own(lambda z: z + 3.3)
    s = ras_settings.ras(run)
    v = s.var("terrain_use")
    assert v in s.open and list(v.choices) == ["-3.3", "lidar", "as_is"] and v.suggested == "-3.3" and "3.3 ft above the lidar's" in v.why and "NGVD 29" in v.why
    run = own.answer(terrain_use="-3.3")
    assert not ras_settings.ras(run).open and apart(terrain(run)[0], lidar) == pytest.approx((0.0, 0.0), abs=0.1)
    assert apart(terrain(own.answer(terrain_use="as_is"))[0], lidar) == pytest.approx((3.3, 3.3), abs=0.1)


def test_the_datum_of_the_dams_papers_is_named(own):
    run = own(lambda z: z + 3.3)
    run.project.datum_offset_ft = -3.3
    assert "the one of the dam's papers" in ras_settings.ras(run).var("terrain_use").why
    run.project.datum_offset_ft = 0.8
    assert "NGVD 29 or one of the project's own" in ras_settings.ras(run).var("terrain_use").why


def test_a_survey_of_the_bed_under_the_water_is_no_other_datum(own):
    s = ras_settings.ras(own(bed=lambda at: 2.5 + 1.5 * np.sin(at / 700.0)))
    assert "terrain_use" not in s.values() and "under its water" in s.var("terrain_file").why


def test_a_valley_beside_the_river_is_asked_about_and_can_be_left_out(own, monkeypatch):
    d = np.diff(own.line[[0, -1]], axis=0)[0]
    across = 300.0 * np.array([-d[1], d[0]]) / np.hypot(*d)
    s = ras_settings.ras(own(move=tuple(across)))
    v = s.var("terrain_use")
    assert v in s.open and list(v.choices) == ["lidar", "as_is"] and "map projection" in v.why
    run = own.answer(terrain_use="lidar")
    fetched, get = [], ground.fetch
    monkeypatch.setattr(ground, "fetch", lambda *a, **k: (fetched.append(1), get(*a, **k))[1])
    terrain(run)
    assert fetched and own_ground.mark(run, ras_settings.ras(run).values()) is None


def test_a_file_that_shows_other_ground_is_asked_about(own):
    v = ras_settings.ras(own(lambda z: 120.0 + 90.0 * np.random.default_rng(2).random(z.shape))).var("terrain_use")
    assert list(v.choices) == ["lidar", "as_is"] and "off the lidar's" in v.why


def test_the_lidar_goes_on_where_the_file_ends(own, monkeypatch):
    lidar, _ = terrain(own.answer())
    run = own(lambda z: z + 0.4, until=5000.0)
    s = ras_settings.ras(run)
    assert "terrain_use" not in s.values() and "There the national lidar goes on" in s.var("terrain_file").why
    g, notes = terrain(run)
    said = next(x for x in notes if "terrain file survey.tif has the ground of" in x)
    assert not np.isnan(g.z).any() and "0.4 ft apart" in said and apart(g, lidar) == pytest.approx((0.0, 0.4), abs=0.1)
    monkeypatch.setattr(ground, "fetch", lambda *a, **k: (_ for _ in ()).throw(ConnectionError("no answer")))
    for f in (ras_model.folder(run) / "ground").glob("lidar_*.tif"):
        f.unlink()
    with pytest.raises(HecError, match=r"has no ground at the river from mile [01]\.\d on, and the national lidar.*no answer"):
        terrain(run)


def test_no_data_that_is_written_as_zero_or_as_a_huge_number_is_no_ground():
    z = np.array([[100.0, 0.0, 3.4e38, -9999.0, np.nan, 0.5]])
    assert np.isnan(own_ground.clean(z, 90.0)).tolist() == [[False, True, True, True, True, False]]
    assert np.isnan(own_ground.clean(z, 5.0)).tolist() == [[False, False, True, True, True, False]]  # near the sea 0 is a level


def test_a_creek_that_is_narrower_than_the_look_is_seen_all_the_same(tmp_path):
    z = np.full((60, 60), 500.0, "float32")
    z[31] = 488.0  # 10 ft wide, where the look has cells of 30 ft
    with rasterio.open(tmp_path / "ditch.tif", "w", driver="GTiff", height=60, width=60, count=1, dtype="float32", crs="EPSG:26917", transform=from_origin(0.0, 600.0, 10.0, 10.0)) as f:
        f.write(z, 1)
    of = lambda **kw: ground.from_file(tmp_path / "ditch.tif", box(0.0, 0.0, 600.0, 600.0), 26917, 30.0, **kw).z  # noqa: E731
    assert (of(lowest=True)[10] == 488.0).all() and (of(lowest=True)[[8, 9, 11, 12]] == 500.0).all() and of()[10].min() > 488.0


@pytest.mark.parametrize("what, says", [("gone", "is not there"), ("text", "can't be read as a terrain"), ("bare", "does not say which map projection")])
def test_a_file_that_is_no_terrain_is_refused_with_the_reason(own, what, says):
    run = own(crs=what != "bare")
    f = run.project.path("survey.tif")
    if what == "gone":
        f.unlink()
    elif what == "text":
        f.write_text("x y z")
    s = ras_settings.ras(run)
    assert says in s.refused["terrain_file"] and s.get("terrain_file") == "none"
    with pytest.raises(ValueError, match=says):
        own_ground.usable(run, "survey.tif")


def test_results_are_out_of_date_when_the_file_has_changed(own):
    run = own()
    before = ras_model.fingerprint(ras_model.inputs(run))
    assert ras_model.fingerprint(ras_model.inputs(own())) == before
    assert ras_model.fingerprint(ras_model.inputs(own(lambda z: z + 0.2))) != before
    assert "terrain" not in ras_model.inputs(own.answer(terrain_file="none"))
