"""Write a HEC-RAS 6 project as text: geometry (.g01), unsteady flows (.u##), plans (.p##), project and map files.

The model is one 2D flow area below the dam, a storage area for the reservoir, and the dam between them as an SA/2D
connection that can breach. HEC-RAS builds the mesh itself from the cell centers and the perimeter written here. The
record layouts follow the text files HEC-RAS 6 writes (HEC-RAS User's Manual, unsteady flow and 2D flow area data).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

AREA = "Valley"
POOL = "Reservoir"
DAM = "Dam"
OUTLET = "Outlet"
NAME = "openeap"
INTERVALS = [(1, "1MIN"), (2, "2MIN"), (3, "3MIN"), (4, "4MIN"), (5, "5MIN"), (6, "6MIN"), (10, "10MIN"), (12, "12MIN"), (15, "15MIN"),
             (20, "20MIN"), (30, "30MIN"), (60, "1HOUR"), (120, "2HOUR"), (180, "3HOUR"), (240, "4HOUR"), (360, "6HOUR"),
             (720, "12HOUR"), (1440, "1DAY")]


@dataclass
class Inflow:
    """Water that enters the 2D area through a line on its edge."""
    name: str
    line: np.ndarray
    slope: float = 0.01  # energy slope HEC-RAS uses to spread the flow along the line
    streams: list[dict] = field(default_factory=list)  # the side streams that enter here


@dataclass
class Scene:
    """The geometry every plan shares. Feet, on the project's map projection; elevations on the terrain's datum."""
    title: str
    perimeter: np.ndarray  # corners in order, first one not repeated
    cells: np.ndarray  # cell centers
    cell_ft: float
    manning: float
    pool_polygon: np.ndarray
    elev_volume: list[tuple[float, float]]  # ft, ac-ft
    dam_line: np.ndarray
    dam_profile: list[tuple[float, float]]  # station, elevation along the dam line, spillway notches included
    dam_width_ft: float
    dam_coef: float
    outlet_line: np.ndarray
    outlet_slope: float
    inflows: list[Inflow] = field(default_factory=list)
    volume_tol: float = 0.01
    area_fraction: float = 0.01
    profile_tol: float = 0.01
    face_area_tol: float = 0.01
    conveyance_ratio: float = 0.02
    laminar_depth: float = 0.2


@dataclass
class Breach:
    center_sta: float
    bottom_width_ft: float
    bottom_elev: float
    left_slope: float
    right_slope: float
    piping: bool
    formation_hr: float
    weir_coef: float
    trigger_elev: float
    piping_coef: float = 0.5
    piping_elev: float = 0.0
    progression: str = "linear"  # linear | sine


WARMUP_STEP_S = 10.0


@dataclass
class OneD:
    """What only a 1D plan has."""
    dam_at: tuple[str, str, str]  # river, reach and river station of the dam
    solver: str = "fd"  # fd: finite difference | fv: finite volume
    mixed: bool = True  # finite difference: damp the acceleration terms where the flow comes near critical depth
    froude_limit: float = 1.0
    froude_power: int = 4
    ws_tol: float = 0.02
    iterations: int = 20
    warmup_hr: float = 0.0  # the river settles this long at its first flows before the clock starts


@dataclass
class Plan:
    sid: str  # scenario id
    title: str
    start: datetime
    hours: float
    pool_start_elev: float
    pool_inflow: tuple[int, np.ndarray]  # (minutes, cfs)
    side_inflows: dict[str, tuple[int, np.ndarray]] = field(default_factory=dict)
    breach: Optional[Breach] = None
    interval: str = "5SEC"
    mapping_interval: str = "5MIN"
    output_interval: str = "1MIN"
    equation: int = 1  # 0 diffusion wave, 1 SWE-ELM, 2 SWE-EM
    courant: Optional[tuple[float, float]] = None  # (max, min) for a time step that adjusts itself
    theta: float = 1.0
    ws_tol: float = 0.01
    volume_tol: float = 0.01
    max_iterations: int = 20
    eddy_viscosity: Optional[float] = None
    submergence_exponent: float = 1.0
    link_iterations: int = 0  # repeats of a step until the breach flow and the water on both sides of it agree
    link_flow_tol_pct: float = 2.0
    warmup_hr: float = 0.0
    cores: int = 0
    one: Optional[OneD] = None  # a 1D model
    start_flow_cfs: float = 0.0  # 1D: what the river below the dam carries when the run starts


# ------------------------------------------------------------------ fixed-width numbers


def fit(x: float, w: int = 8) -> str:
    """x right-aligned in w characters, with as many decimals as fit."""
    for d in range(min(w, 6), -1, -1):
        s = f"{x:.{d}f}"
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        if s in ("-0", ""):
            s = "0"
        if len(s) <= w and (d > 0 or len(s) <= w):
            return s.rjust(w)
    return f"{x:.{max(w - 6, 0)}e}"[:w].rjust(w)


def table(v: Iterable[float], per: int = 10, w: int = 8) -> list[str]:
    s = [fit(float(x), w) for x in v]
    return ["".join(s[i:i + per]) for i in range(0, len(s), per)]


def pairs(p: Iterable[Sequence[float]], per: int, w: int) -> list[str]:
    return table([c for a in p for c in a[:2]], 2 * per, w)


def _name(s: str, w: int = 16) -> str:
    return s[:w].ljust(w)


def ras_interval(minutes: int) -> str:
    for m, s in INTERVALS:
        if m == minutes:
            return s
    raise ValueError(f"HEC-RAS has no {minutes}-minute interval")


def _location(connection: str = "", area: str = "", bc: str = "") -> str:
    return (f"Boundary Location={'':16},{'':16},{'':8},{'':8},{_name(connection)},{_name(area)},{'':16},{_name(bc, 32)}")


# ------------------------------------------------------------------ files


def geometry(sc: Scene, version: str, cover: bool = False) -> str:
    P = np.vstack([sc.perimeter, sc.perimeter[:1]])
    Q = np.vstack([sc.pool_polygon, sc.pool_polygon[:1]])
    allp = np.vstack([P, Q, sc.dam_line])
    x0, y0, x1, y1 = allp[:, 0].min(), allp[:, 1].min(), allp[:, 0].max(), allp[:, 1].max()
    cx, cy = P[:-1].mean(axis=0)
    qx, qy = Q[:-1].mean(axis=0)
    now = datetime.now()
    out = [f"Geom Title={sc.title[:80]}", f"Program Version={version}", f"Viewing Rectangle= {x0:.2f} , {x1:.2f} , {y1:.2f} , {y0:.2f} ", ""]
    out += [f"Storage Area={_name(AREA)},{cx:.4f},{cy:.4f}", f"Storage Area Surface Line= {len(P)} "]
    out += [fit(x, 16) + fit(y, 16) + " " * 16 for x, y in P]
    out += ["Storage Area Type= 0 ", "Storage Area Area=", "Storage Area Min Elev=", "Storage Area Is2D=-1",
            f"Storage Area Point Generation Data=,,{sc.cell_ft:g},{sc.cell_ft:g}", f"Storage Area 2D Points= {len(sc.cells)} "]
    out += pairs(sc.cells, 2, 16)
    out += [f"Storage Area 2D PointsPerimeterTime={now:%d%b%Y %H:%M:%S}", f"Storage Area Mannings={sc.manning:g}",
            f"2D Cell Volume Filter Tolerance={sc.volume_tol:g}", f"2D Cell Minimum Area Fraction={sc.area_fraction:g}",
            f"2D Face Profile Filter Tolerance={sc.profile_tol:g}", f"2D Face Area Elevation Profile Filter Tolerance={sc.face_area_tol:g}",
            f"2D Face Area Elevation Conveyance Ratio={sc.conveyance_ratio:g}", f"2D Face Area Laminar Depth={sc.laminar_depth:g}",
            *(["2D Multiple Face Mann n=-1"] if cover else []), ""]  # n changes along a face: a narrow stream keeps its own
    out += [f"Storage Area={_name(POOL)},{qx:.4f},{qy:.4f}", f"Storage Area Surface Line= {len(Q)} "]
    out += [fit(x, 16) + fit(y, 16) + " " * 16 for x, y in Q]
    out += ["Storage Area Type= 1 ", "Storage Area Area=", "Storage Area Min Elev=", f"Storage Area Vol Elev= {len(sc.elev_volume)} "]
    out += pairs(sc.elev_volume, 5, 8)
    out += ["Storage Area Is2D=0", "Storage Area Point Generation Data=,,,", "Storage Area 2D Points= 0 ",
            "Storage Area 2D PointsPerimeterTime=", "Storage Area Mannings=0.06", ""]
    m = sc.dam_line[len(sc.dam_line) // 2]
    out += [f"Connection={_name(DAM)},{m[0]:.4f},{m[1]:.4f}", "Connection Desc=", f"Connection Line={len(sc.dam_line)}"]
    out += pairs(sc.dam_line, 2, 16)
    out += [f"Connection Last Edited Time={now:%b/%d/%Y %H:%M:%S}", "Conn Near Repeats=1", f"Connection Up SA={_name(POOL)}",
            f"Connection Dn SA={_name(AREA)}", "Conn Routing Type= 1 ", "Conn Use RC Family=False", "Conn OverFlow Method 2D=False",
            f"Conn Weir WD={sc.dam_width_ft:g}", f"Conn Weir Coef={sc.dam_coef:g}", "Conn Weir Is Ogee= 0 ",
            "Conn Simple Spill Pos Coef=0.05", "Conn Simple Spill Neg Coef=0.05", f"Conn Weir SE= {len(sc.dam_profile)} "]
    out += pairs(sc.dam_profile, 5, 8)
    out += ["Conn Outlet Rating Curve= 0 ,False,,", ""]
    for nm, line in [(OUTLET, sc.outlet_line)] + [(i.name, i.line) for i in sc.inflows]:
        a, b, c = line[0], line[len(line) // 2] if len(line) > 2 else line.mean(axis=0), line[-1]
        out += [f"BC Line Name={_name(nm, 32)}", f"BC Line Storage Area={_name(AREA)}", f"BC Line Start Position= {a[0]:.4f} , {a[1]:.4f} ",
                f"BC Line Middle Position= {b[0]:.4f} , {b[1]:.4f} ", f"BC Line End Position= {c[0]:.4f} , {c[1]:.4f} ",
                f"BC Line Arc= {len(line)} ", *pairs(line, 2, 16), f"BC Line Text Position= {b[0]:.4f} , {b[1]:.4f} "]
    out += ["LCMann Time=Dec/30/1899 00:00:00", "LCMann Region Time=Dec/30/1899 00:00:00", "LCMann Table=0",
            "Chan Stop Cuts=-1 ", "", "", "", "Use User Specified Reach Order=0", "GIS Ratio Cuts To Invert=-1", "GIS Limit At Bridges=0",
            "Composite Channel Slope=5"]
    return "\n".join(out) + "\n"


def flow(sc: Scene, pl: Plan, version: str) -> str:
    out = [f"Flow Title={pl.title[:80]}", f"Program Version={version}", "Use Restart= 0 ",
           f"Initial Storage Elev={_name(POOL)},{pl.pool_start_elev:.2f}"]
    dss = ["DSS Path=", "Use DSS=False", "Use Fixed Start Time=False", "Fixed Start Date/Time=,", "Is Critical Boundary=False",
           "Critical Boundary Flow="]
    dt, q = pl.pool_inflow
    out += [_location(area=POOL), f"Interval={ras_interval(dt)}", f"Lateral Inflow Hydrograph= {len(q)} ", *table(q), *dss]
    slope = {i.name: i.slope for i in sc.inflows}
    for nm, (dt, q) in pl.side_inflows.items():
        out += [_location(area=AREA, bc=nm), f"Interval={ras_interval(dt)}", f"Flow Hydrograph= {len(q)} ", *table(q),
                "Stage Hydrograph TW Check=0", f"Flow Hydrograph Slope= {slope[nm]:g} ", *dss]
    out += [_location(area=AREA, bc=OUTLET), f"Friction Slope={sc.outlet_slope:g},0"]
    return "\n".join(out) + "\n"


def plan(pl: Plan, number: int, version: str) -> str:
    end = pl.start + timedelta(hours=pl.hours)
    when = lambda t: f"{t:%d%b%Y},{t:%H%M}".upper()  # noqa: E731
    short = pl.title[:24].ljust(64)
    # said outright: HEC-RAS otherwise takes its older formulation, which its SWE-EM equations refuse
    turbulence = [f"UNET D2 Turbulence Formulation={'Conservative' if pl.eddy_viscosity else 'None'}"] + (
        [f"UNET D2 Eddy Viscosity={pl.eddy_viscosity:g}", f"UNET D2 Transverse Eddy Viscosity={pl.eddy_viscosity / 3:g}"] if pl.eddy_viscosity else ["UNET D2 Eddy Viscosity="])
    d2 = [f"UNET D2 Theta= {pl.theta:g} ", f"UNET D2 Theta Warmup= {pl.theta:g} ", f"UNET D2 Z Tol= {pl.ws_tol:g} ",
          f"UNET D2 Volume Tol= {pl.volume_tol:g} ", f"UNET D2 Max Iterations= {pl.max_iterations} ", f"UNET D2 Equation= {pl.equation} ",
          f"UNET D2 TotalICTime={pl.warmup_hr:g}" if pl.warmup_hr else "UNET D2 TotalICTime=", "UNET D2 RampUpFraction=0.5",
          "UNET D2 TimeSlices= 1 ", *turbulence,
          "UNET D2 BCVolumeCheck=0", "UNET D2 Latitude="]
    one = pl.one
    warm = bool(one and one.warmup_hr)
    settle = f"{round(one.warmup_hr * 3600 / WARMUP_STEP_S)}" if warm else "20"
    th, zt, its = (pl.theta, one.ws_tol, one.iterations) if one else (1.0, 0.02, 20)
    if one:
        froude = [f"UNET Froude Reduction={one.mixed}", f"UNET Froude Limit= {one.froude_limit:g} ", f"UNET Froude Power= {one.froude_power:g} ",
                  f"UNET 1D Methodology={'Finite Volume' if one.solver == 'fv' else 'Finite Difference'}"]
        area = [f"UNET D1 Cores= {pl.cores} "]
    else:
        froude = ["UNET Froude Reduction=False", "UNET Froude Limit= 1 ", "UNET Froude Power= 10 "]
        area = ["UNET D1 Cores= 0 ", "UNET D2 Coriolis=0", f"UNET D2 Cores= {pl.cores} ", *d2, f"UNET D2 Name={_name(AREA)}", *d2,
                f"UNET D1D2 MaxIter= {pl.link_iterations} ",
                *(["UNET D1D2 ZTol=0.05", f"UNET D1D2 QTol={pl.link_flow_tol_pct:g}", "UNET D1D2 MinQTol=100"] if pl.link_iterations else
                  ["UNET D1D2 ZTol=0.01", "UNET D1D2 QTol=0.1", "UNET D1D2 MinQTol=1"])]
    out = [f"Plan Title={pl.title[:80]}", f"Program Version={version}", f"Short Identifier={short}",
           f"Simulation Date={when(pl.start)},{when(end)}", "Geom File=g01", f"Flow File=u{number:02d}", "Subcritical Flow", "K Sum by GR= 0 ",
           "Std Step Tol= 0.01 ", "Critical Tol= 0.01 ", "Num of Std Step Trials= 20 ", "Max Error Tol= 0.3 ", "Flow Tol Ratio= 0.001 ",
           "Split Flow NTrial= 30 ", "Split Flow Tol= 0.02 ", "Split Flow Ratio= 0.02 ", "Log Output Level= 0 ", "Friction Slope Method= 1 ",
           "Unsteady Friction Slope Method= 2 ", "Unsteady Bridges Friction Slope Method= 1 ", "Parabolic Critical Depth",
           "Global Vel Dist= 0 , 0 , 0 ", "Global Log Level= 0 ", "CheckData=True", "Encroach Param=-1 ,0,0, 0 ",
           f"Computation Interval={pl.interval}"]
    if pl.courant:
        out += ["Computation Time Step Use Courant=-1", "Computation Time Step Use Time Series=0",
                f"Computation Time Step Max Courant={pl.courant[0]:g}", f"Computation Time Step Min Courant={pl.courant[1]:g}",
                "Computation Time Step Count To Double=5", "Computation Time Step Max Doubling=3", "Computation Time Step Max Halving=4",
                "Computation Time Step Residence Courant=0"]
    out += [f"Output Interval={pl.output_interval}", f"Instantaneous Interval={pl.mapping_interval}", f"Mapping Interval={pl.mapping_interval}",
            "Run HTab= 1 ", "Run UNet= 1 ", "Run Sediment= 0 ", "Run PostProcess= 1 ", "Run WQNet= 0 ", "Run RASMapper= 0 ", f"UNET Theta= {th:g} ",
            f"UNET Theta Warmup= {th:g} ", f"UNET ZTol= {zt:g} ", f"UNET ZSATol= {zt:g} ", "UNET QTol=", f"UNET MxIter= {its} ", "UNET Max Iter WO Improvement= 0 ",
            f"UNET MaxInSteps= {settle} ", f"UNET DtIC= {WARMUP_STEP_S / 3600 if warm else 0:.8g} ", "UNET DtMin= 0 ", "UNET MaxCRTS= 20 ", "UNET WFStab= 2 ", "UNET SFStab= 1 ",
            f"UNET WFX= {pl.submergence_exponent:g} ", "UNET SFX= 1 ", "UNET DSS MLevel= 4 ", "UNET Pardiso=0", "UNET DZMax Abort= 100 ", "UNET Use Existing IB Tables=-1 ",
            *froude, "UNET Time Slicing=0,0, 5 ",
            "UNET Junction Losses=0", *area,
            "DSS File=dss", "Write IC File= 0 ", "Write IC File at Fixed DateTime=0", "IC Time=,,", "Write IC File Reoccurance=",
            "Write IC File at Sim End=0", "Echo Input=False", "Echo Parameters=False", "Echo Output=False", "Write Detailed= 0 ",
            "HDF Write Warmup=0", "HDF Write Time Slices=0", f"HDF Flush={0 if one else 1}", "HDF Face Node Velocities=0", "HDF Compression= 1 ",
            "HDF Chunk Size= 1 ", "HDF Spatial Parts= 1 ", "HDF Use Max Rows=0", "HDF Fixed Rows= 1 ", *([] if one else ["HDF Additional Output Variable=Face Flow"])]
    if pl.breach:
        b = pl.breach
        steps = [(0, 0), (1, 1)] if b.progression == "linear" else [(x, 0.5 * (1 - np.cos(np.pi * x))) for x in np.linspace(0, 1, 21)]
        unset = "3.402823E+38"  # HEC-RAS's own "not set" value
        where = f"{_name(one.dam_at[0])},{_name(one.dam_at[1])},{_name(one.dam_at[2], 8)},True," if one else f"{'':16},{'':16},{'':8},True,{_name(DAM)}"
        out += [f"Breach Loc={where}", "Breach Method= 0 ",
                f"Breach Geom={b.center_sta:g},{b.bottom_width_ft:g},{b.bottom_elev:g},{b.left_slope:g},{b.right_slope:g},{b.piping},"
                f"{b.piping_coef:g},{b.piping_elev:g},{b.formation_hr:g},{b.weir_coef:g}",
                f"Breach Start=True,{b.trigger_elev:g},,,False,,,0", f"Breach Progression= {len(steps)} ", *pairs(steps, 5, 8),
                "Simplified Physical Breach Downcutting= 2 ", *pairs([(0, 0), (1, 1)], 5, 8), "Simplified Physical Breach Widening= 2 ",
                *pairs([(0, 0), (1, 1)], 5, 8), f"Starting Notch Depth= {unset} ", f"Initial Piping Diameter= {unset} ",
                "Mass Wasting Options= 0 ", f"Mass Wasting Width= {unset} ", f"Mass Wasting Duration= {unset} ",
                f"Mass Wasting Final Bottom Elevation= {unset} ", "Breach Use User Defined Growth Ratio=0", "Breach User Defined Growth Ratio=1"]
    out += ["Calibration Method= 0 ", "Calibration Iterations= 20 ", "Calibration Max Change=0.05", "Calibration Tolerance=0.2",
            "Calibration Maximum=1.5", "Calibration Minimum=0.5", "Calibration Optimization Method= 1 ", "Calibration Window=,,,"]
    return "\n".join(out) + "\n"


def project(title: str, plans: int) -> str:
    out = [f"Proj Title={title[:80]}", "Current Plan=p01", "Default Exp/Contr=0.3,0.1", "English Units", "Geom File=g01"]
    out += [f"Unsteady File=u{i:02d}" for i in range(1, plans + 1)] + [f"Plan File=p{i:02d}" for i in range(1, plans + 1)]
    out += ["Y Axis Title=Elevation", "X Axis Title(PF)=Main Channel Distance", "X Axis Title(XS)=Station", "BEGIN DESCRIPTION:",
            "Written by OpenEAP. Every variable in this model is on the HEC-RAS list in OpenEAP, with the reason for its value.",
            "END DESCRIPTION:", "DSS Start Date=", "DSS Start Time=", "DSS End Date=", "DSS End Time=", "DSS File=dss", "DSS File=dss",
            "DSS Export Filename=", "DSS Export Rating Curves= 0 ", "DSS Export Rating Curve Sorted= 0 "]
    return "\n".join(out) + "\n"


def mapper(title: str, cover: bool = False) -> str:
    from xml.sax.saxutils import quoteattr

    layers = """  <MapLayers Checked="True" Expanded="True">
    <Layer Name="LandCover" Type="LandCoverLayer" Filename=".\\LandCover\\LandCover.hdf" SelectedParameterForSurfaceFillLabel="ManningsN" />
  </MapLayers>
""" if cover else ""

    return f"""<RASMapper>
  <Version>2.0.0</Version>
  <RASProjectionFilename Filename=".\\Terrain\\Projection.prj" />
  <Geometries Checked="True" Expanded="True">
    <Layer Name={quoteattr(title[:60])} Type="RASGeometry" Checked="True" Filename=".\\{NAME}.g01.hdf">
      <Layer Type="RASStorageArea" Checked="True" />
      <Layer Type="RASD2FlowArea" Checked="True" />
    </Layer>
  </Geometries>
{layers}  <Terrains Checked="True" Expanded="True">
    <Layer Name="Terrain" Type="TerrainLayer" Checked="True" Filename=".\\Terrain\\Terrain.hdf">
      <ResampleMethod>near</ResampleMethod>
      <Surface On="True" />
    </Layer>
  </Terrains>
</RASMapper>
"""


def put(path: Path, text: str) -> None:
    path.write_bytes(text.replace("\n", "\r\n").encode("ascii", "replace"))


def write_plan(sc, pl: Plan, number: int, prj: Path, version: str, flows: bool = False) -> None:
    """One plan again after a change; flows: its flow file too. sc: a Scene, or a ras1d.Scene1D."""
    from . import ras1d_files

    put(prj.with_suffix(f".p{number:02d}"), plan(pl, number, version))
    if flows:
        put(prj.with_suffix(f".u{number:02d}"), flow(sc, pl, version) if isinstance(sc, Scene) else ras1d_files.flow(sc, pl, version))


def write(sc, plans: list[Plan], out: Path, version: str = "6.20", cover: bool = False) -> Path:
    """All text files of the project, with the line ends HEC-RAS expects. Returns the .prj file."""
    from . import ras1d_files

    out.mkdir(parents=True, exist_ok=True)
    prj = out / f"{NAME}.prj"
    put(prj.with_suffix(".g01"), geometry(sc, version, cover) if isinstance(sc, Scene) else ras1d_files.geometry(sc, version))
    for i, pl in enumerate(plans, 1):
        write_plan(sc, pl, i, prj, version, flows=True)
    put(prj, project(sc.title, len(plans)))
    put(prj.with_suffix(".rasmap"), mapper(sc.title, cover))
    return prj
