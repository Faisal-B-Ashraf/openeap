"""A made-up valley with a made-up dam, for the HEC-RAS files: straight, V-shaped, falling 0.4 percent."""

from datetime import datetime

import numpy as np
from shapely.geometry import box

from openeap.hec import ras_mesh
from openeap.hec.ground import Ground
from openeap.hec.ras_files import Breach, Inflow, Plan, Scene

EPSG = 2248
X0, Y0 = 1_270_000.0, 540_000.0  # dam at the middle of the crest; the valley runs east
LENGTH, HALF = 12_000.0, 1_500.0
BED, CREST = 300.0, 340.0


def ground(step: float = 10.0) -> Ground:
    x = np.arange(-2500.0, LENGTH + 500.0, step) + step / 2
    y = np.arange(HALF + 500.0, -HALF - 500.0, -step) - step / 2
    X, Y = np.meshgrid(x, y)
    z = BED - 0.004 * X + 0.05 * np.abs(Y)
    return Ground(z.astype("float32"), X0 - 2500.0, Y0 + HALF + 500.0, step, EPSG)


def storage(e: float) -> float:
    return 0.6 * max(e - BED, 0.0) ** 2  # 960 ac-ft at the crest


def scene(cell: float = 100.0) -> Scene:
    area = box(X0 + 120.0, Y0 - HALF, X0 + LENGTH, Y0 + HALF)
    P, cells, problems = ras_mesh.build(area, cell)
    assert not problems
    ev = [(e, storage(e)) for e in np.arange(BED, CREST + 12.1, 2.0)]
    line = np.array([[X0, Y0 + 350.0], [X0, Y0], [X0, Y0 - 350.0]])
    # a 100 ft spillway at 334 ft on the north end, then 600 ft of dam
    prof = [(0, 334), (100, 334), (100, CREST), (700, CREST)]
    out = np.array([[X0 + LENGTH + 20, Y0 - HALF + 50], [X0 + LENGTH + 20, Y0 + HALF - 50]])
    side = Inflow("Side 1", np.array([[X0 + 5800, Y0 + HALF + 20], [X0 + 6200, Y0 + HALF + 20]]), 0.02)
    pool = np.array([[X0 - 40, Y0 - 300], [X0 - 40, Y0 + 300], [X0 - 1500, Y0 + 300], [X0 - 1500, Y0 - 300]])
    return Scene("Made-up valley", P, cells, cell, 0.06, pool, ev, line, prof, 20.0, 2.6, out, 0.004, [side])


def plans() -> list[Plan]:
    t0 = datetime(2030, 1, 1)
    b = Breach(400.0, 60.0, BED, 1.0, 1.0, True, 0.5, 2.6, 329.9, 0.5, 315.0)
    side = {"Side 1": (15, np.full(25, 200.0))}
    return [Plan("sunny_day", "Sunny-day breach", t0, 6.0, 330.0, (15, np.full(25, 20.0)), side, b),
            Plan("sdf_no_breach", "Dam intact", t0, 6.0, 330.0, (15, np.concatenate([np.linspace(20, 3000, 9), np.linspace(3000, 20, 16)])), side)]
