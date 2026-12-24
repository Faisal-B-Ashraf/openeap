"""Project definition (what the engineer provides) and the calculation record
(what OpenEAP computes). Both are plain YAML/JSON on disk so every number in the
draft EAP can be traced back to an input or a computed value."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Optional

import click
from pydantic import BaseModel, Field, field_validator, model_validator

from .plain import read_yaml, to_yaml, write_text


class HazardClass(str, Enum):
    HIGH = "High"
    SIGNIFICANT = "Significant"
    LOW = "Low"
    UNDETERMINED = "Undetermined"


class Outlet(BaseModel):
    """A weir-type outlet used in reservoir routing. Elevations are on the project datum."""

    name: str
    kind: Literal["weir"] = "weir"
    crest_elev_ft: float
    length_ft: float
    coefficient: float = 3.0
    source: str = "user"


class Dam(BaseModel):
    nid_id: Optional[str] = None
    name: str
    latitude: float
    longitude: float
    place: Optional[Literal["lidar", "given"]] = None  # the answer where the lidar shows the dam away from the point given for it
    state: Optional[str] = None
    county: Optional[str] = None
    river: Optional[str] = None
    owner: Optional[str] = None
    year_completed: Optional[int] = None
    dam_type: Literal["earthen", "rockfill", "concrete_gravity", "concrete_arch", "other"] = "earthen"
    construction: Literal["engineered", "non_engineered"] = "engineered"
    hazard_class: HazardClass
    height_ft: float = Field(gt=0, description="Dam height, streambed to crest")
    crest_length_ft: float = Field(gt=0)
    crest_width_ft: Optional[float] = None
    crest_coefficient: float = Field(2.6, gt=0, description="weir coefficient for flow over the top of the dam")
    streambed_elev_ft: float = 0.0
    crest_elev_ft: Optional[float] = None
    normal_pool_elev_ft: Optional[float] = None
    normal_storage_acft: float = Field(ge=0)
    max_storage_acft: float = Field(gt=0, description="Storage at top of dam")
    surface_area_acres: float = Field(gt=0, description="Surface area at normal pool")
    drainage_area_sqmi: float = Field(gt=0)
    nid_max_discharge_cfs: Optional[float] = None
    outlets: list[Outlet] = Field(default_factory=list)
    stage_storage: Optional[list[tuple[float, float]]] = Field(
        default=None, description="[(elev_ft, storage_acft), ...] if known; otherwise a power-law fit is used"
    )

    @property
    def crest(self) -> float:
        return self.crest_elev_ft if self.crest_elev_ft is not None else self.streambed_elev_ft + self.height_ft


class Hydrology(BaseModel):
    hazard_profile: str = "fema_p94"
    storm_method: Literal["atlas14_balanced", "scs_type_ii", "scs_type_iii"] = "atlas14_balanced"
    curve_number: float = Field(75, ge=30, le=100)
    lag_hr: Optional[float] = Field(None, description="SCS lag; if omitted, estimated with the SCS lag equation")
    hydraulic_length_ft: Optional[float] = None
    watershed_slope_pct: Optional[float] = None
    timestep_min: Optional[float] = Field(None, gt=0, description="time step of the storm model; if omitted, 5 minutes, or less where the watershed answers faster")
    atlas14_csv: Optional[str] = None
    pmp_24hr_in: Optional[float] = Field(None, description="24-hr PMP depth for the drainage area (HMR-51/52 or state study)")
    pmp_source: Optional[str] = None
    starting_pool: Literal["normal", "spillway_crest"] = "normal"
    storm_duration_hr: float = Field(24.0, gt=0, description="frequency storm duration (a PMP-based storm is 24 hr)")
    storm_depth_in: Optional[float] = Field(None, gt=0, description="frequency storm depth in place of the Atlas 14 depth")
    storm_peak_pct: float = Field(50.0, ge=10, le=90, description="where in the storm the heaviest rain falls (balanced storm)")
    areal_reduction: float = Field(1.0, gt=0, le=1, description="factor on the storm depth for the size of the watershed")
    flow_ratio: Optional[float] = Field(None, gt=0, description="factor on the flood hydrograph in place of the rule's (0.5 = half PMF)")
    initial_abstraction_ratio: float = Field(0.2, ge=0, le=0.5, description="initial abstraction / potential retention")
    impervious_pct: float = Field(0.0, ge=0, le=100, description="paved area not already counted in the curve number")
    peak_rate_factor: int = Field(484, ge=100, le=600, description="SCS unit hydrograph peak rate factor")
    baseflow_cfs: float = Field(0.0, ge=0)

    @model_validator(mode="after")
    def _own_step(self):
        """HEC asks for at least five points on the rising limb of the unit hydrograph, which rises over the lag and half a step."""
        if self.timestep_min is None:
            lag = self.lag_hr
            if lag is None and self.hydraulic_length_ft and self.watershed_slope_pct:
                from .hydrology import scs_lag_hr

                lag = scs_lag_hr(self.hydraulic_length_ft, self.curve_number, self.watershed_slope_pct)
            self.timestep_min = next((float(m) for m in (5, 4, 3, 2) if lag is None or m <= 60 * lag / 4.5), 1.0)
        return self


class BreachConfig(BaseModel):
    failure_modes: list[Literal["overtopping", "piping"]] = Field(default_factory=lambda: ["overtopping", "piping"])
    selected_method: Optional[str] = Field(None, description="Set after PE sign-off, e.g. 'froehlich_2008'")
    piping_pool_elev_ft: Optional[float] = Field(None, description="Pool at failure for the sunny-day (piping) case")
    bottom_elev_ft: Optional[float] = Field(None, description="Bottom of the breach, project datum. Without it the breach goes down to the streambed at the dam")


class DownstreamStructure(BaseModel):
    name: str
    kind: str = "structure"
    latitude: float
    longitude: float
    river_mile: Optional[float] = None
    count: Optional[int] = Field(default=None, description="buildings in a group")
    population: Optional[int] = Field(default=None, description="estimated people (FEMA USA Structures POP_MEDIAN)")
    note: Optional[str] = None


class Contact(BaseModel):
    role: str
    organization: str
    name: Optional[str] = None
    phone: Optional[str] = None
    alt_phone: Optional[str] = None
    levels: list[int] = Field(default_factory=lambda: [1, 2, 3])
    notifies: list[str] = Field(default_factory=list, description="roles this contact notifies")


class ProjectMeta(BaseModel):
    name: str
    prepared_by: str = "TBD"
    pe_of_record: Optional[str] = None
    demo: bool = False
    notes: list[str] = Field(default_factory=list)


class SheetOverride(BaseModel):
    from_rm: float = Field(description="river mile where the fixed scale starts")
    to_rm: float = Field(description="river mile where it ends")
    scale: int = Field(description="feet per inch on an 11 x 17 sheet, e.g. 400")


class AccessCheck(BaseModel):
    """What a person found at one place, for the cut-off access check (eap/impacts.py)."""
    latitude: float
    longitude: float
    finding: Literal["bridge_open", "road_joins", "road_ends", "cut_off", "not_cut_off"] = Field(
        description="bridge_open: the road here stays above the water; road_joins / road_ends: the gap in the road data here "
                    "is really joined, or a real dead end; cut_off / not_cut_off: the building here")
    note: Optional[str] = None


class CascadeDam(BaseModel):
    """The engineer's yes or no on another dam failing with this one (openeap/cascade.py). Research supplies the
    dam's record from the NID; a value entered here replaces it, and a dam research missed is entered in full."""
    name: Optional[str] = None
    include: Optional[bool] = Field(None, description="true: it fails too in the breach flood; false: it holds")
    note: Optional[str] = Field(None, description="why, for the record")
    position: Optional[Literal["downstream", "upstream"]] = None
    river_mile: Optional[float] = Field(None, description="miles below the dam (downstream dams)")
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    dam_type: Optional[str] = Field(None, description="NID words: Earth, Rockfill, Gravity, Arch, Masonry, ...")
    height_ft: Optional[float] = Field(None, gt=0)
    crest_length_ft: Optional[float] = Field(None, gt=0)
    normal_storage_acft: Optional[float] = Field(None, ge=0)
    max_storage_acft: Optional[float] = Field(None, gt=0)
    surface_area_acres: Optional[float] = Field(None, gt=0)
    max_discharge_cfs: Optional[float] = Field(None, ge=0, description="spillway capacity with the pool at the top of dam")
    breach_width_ft: Optional[float] = Field(None, gt=0, description="average breach width, in place of the estimate "
                                                                     "(e.g. the monoliths that would go)")
    breach_time_hr: Optional[float] = Field(None, gt=0, description="breach formation time, in place of the estimate")


class Models(BaseModel):
    """What the engineer changed on the HEC-HMS and HEC-RAS variable lists (openeap/hec/settings.py). A variable that is not
    here keeps OpenEAP's suggestion, which follows the project as it changes."""
    hms: dict[str, Any] = Field(default_factory=dict, description="HEC-HMS variables, by name (loss_method: green_ampt)")
    ras: dict[str, Any] = Field(default_factory=dict, description="HEC-RAS variables, by name (cell_ft: 50)")
    before: dict[str, Any] = Field(default_factory=dict, description="OpenEAP's value of a project input changed on the lists")


class Decision(BaseModel):
    """Something the troubleshooter asked about, and the engineer keeps as it is (openeap/expert/doctor.py)."""
    reason: str
    on: Optional[str] = Field(None, description="the date")
    about: str = Field("", description="what was found then")
    numbers: dict[str, float] = Field(default_factory=dict, description="the numbers it was about: when they move, OpenEAP asks again")


class Mapping(BaseModel):
    """Inundation map sheets (eap/sheets.py) and the limits they show (config/map_scenarios.yaml)."""
    rule: str = Field("auto", description="map scenario rule: auto (by state), nysdec, mde, ferc or federal")
    scenarios: Optional[list[str]] = Field(None, description="limits to map, overriding the rule (e.g. [sdf, sunny_day])")
    print_optional: bool = Field(False, description="also print the rule's optional limits (e.g. SDF dam intact)")
    imagery: Literal["auto", "naip", "none"] = "auto"
    min_cover_ft: float = Field(5280.0, description="river each detail sheet holds at least, unless crowded")
    label_limit: int = Field(18, description="labeled places per sheet before it zooms in")
    home_limit: int = Field(120, description="numbered properties per sheet before it zooms in")
    max_detail_scale: int = Field(2000, description="largest detail-sheet scale, feet per inch")
    gap_ft: float = Field(25.0, ge=0, description="flood line: dry gaps narrower than this are closed and wet strips narrower than this "
                          "left out (never at a building; 0: neither)")
    patch_ac: float = Field(0.25, ge=0, description="flood line: separate wet patches smaller than this are left out, unless at a building or street")
    island_ac: Optional[float] = Field(None, ge=0, description="flood line: the largest dry island that is filled (none: all, as buildings on "
                                       "them count as surrounded)")
    overrides: list[SheetOverride] = Field(default_factory=list)
    access_checks: list[AccessCheck] = Field(default_factory=list, description="field checks of road access: bridges "
                                             "that stay above the water, and homes the road test gets wrong")
    parcels_file: Optional[str] = Field(None, description="county tax parcel file (shapefile .zip/.shp, GeoPackage or GeoJSON)")


class Project(BaseModel):
    project: ProjectMeta
    dam: Dam
    hydrology: Hydrology = Field(default_factory=Hydrology)
    breach: BreachConfig = Field(default_factory=BreachConfig)
    downstream: list[DownstreamStructure] = Field(default_factory=list)
    downstream_dams_reviewed: Optional[list[str]] = None
    cascade_dams: dict[str, CascadeDam] = Field(default_factory=dict, description="NID ID -> does it fail too")
    contacts: list[Contact] = Field(default_factory=list)
    ras_results_dir: Optional[str] = None
    models: Models = Field(default_factory=Models)
    decisions: dict[str, Decision] = Field(default_factory=dict, description="what the troubleshooter found and the engineer keeps, with the reason")
    mapping: Mapping = Field(default_factory=Mapping)
    research_dir: str = "research"
    reach_mi: float = Field(15.0, gt=0, le=100, description="miles of river below the dam that research, HEC-RAS and the maps look at")
    datum_offset_ft: Optional[float] = Field(None, description="NAVD88 elevation = project elevation + offset")
    input_sources: dict[str, str] = Field(
        default_factory=dict,
        description="where each input came from, e.g. {'dam.height_ft': 'nid: NID MD00046 (2026-12-21)'}; written by `openeap setup`",
    )
    root: Optional[str] = Field(default=None, exclude=True)

    @field_validator("contacts")
    @classmethod
    def _roles_unique(cls, v: list[Contact]) -> list[Contact]:
        roles = [c.role for c in v]
        if len(roles) != len(set(roles)):
            raise ValueError("contact roles must be unique")
        return v

    def path(self, rel: Optional[str]) -> Optional[Path]:
        if rel is None:
            return None
        p = Path(rel)
        if not p.is_absolute() and self.root:
            p = Path(self.root) / p
        return p

    @property
    def breach_bottom(self) -> float:
        """How far down the breach goes: to the streambed at the dam unless the project says otherwise."""
        return self.dam.streambed_elev_ft if self.breach.bottom_elev_ft is None else self.breach.bottom_elev_ft

    @classmethod
    def load(cls, path: str | Path) -> "Project":
        path = Path(path)
        data = read_yaml(path)
        proj = cls.model_validate(data)
        proj.root = str(path.parent.resolve())
        return proj

    def save(self, path: str | Path) -> None:
        write_text(path, to_yaml(self.model_dump(mode="json", exclude_none=True), allow_unicode=True))


class ProjectFile(click.Path):
    """A project on the command line: its project.yaml, or the folder that is in."""

    def convert(self, value, param, ctx):
        return super().convert(str(Path(value) / "project.yaml") if Path(value).is_dir() else value, param, ctx)


class CalcRecord(BaseModel):
    """Every computed value, with the method and reference that produced it."""

    created: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    values: dict[str, dict[str, Any]] = Field(default_factory=dict)

    def put(self, key: str, value: Any, units: str = "", method: str = "", reference: str = "") -> Any:
        self.values[key] = {"value": value, "units": units, "method": method, "reference": reference}
        return value

    def get(self, key: str, default: Any = None) -> Any:
        v = self.values.get(key)
        return v["value"] if v else default

    def numbers(self) -> list[float]:
        out: list[float] = []

        def walk(x: Any) -> None:
            if isinstance(x, bool):
                return
            if isinstance(x, (int, float)):
                out.append(float(x))
            elif isinstance(x, dict):
                for y in x.values():
                    walk(y)
            elif isinstance(x, (list, tuple)):
                for y in x:
                    walk(y)

        for v in self.values.values():
            walk(v["value"])
        return out

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.model_dump(), indent=2, default=float))

    @classmethod
    def load(cls, path: str | Path) -> "CalcRecord":
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))
