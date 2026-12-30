"""Project definition (what the engineer provides) and the calculation record
(what OpenEAP computes). Both are plain YAML/JSON on disk so every number in the
draft EAP can be traced back to an input or a computed value."""

from __future__ import annotations

import difflib
import json
import re
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Optional

import click
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError, field_validator, model_validator

from .plain import Unreadable, number, read_typed, slip_of_place, to_yaml, write_text


class Part(BaseModel):
    """A part of the project file. A phone number or a name that is all digits is a text there, with or without quotes around it."""
    model_config = ConfigDict(coerce_numbers_to_str=True)


class HazardClass(str, Enum):
    HIGH = "High"
    SIGNIFICANT = "Significant"
    LOW = "Low"
    UNDETERMINED = "Undetermined"


class Outlet(Part):
    """A way out of the reservoir. The models take each one as an open weir; elevations are on the project datum. A pipe that runs full, and gates, let out something else than a weir of their length. For those
    the flow with the water at the top of the dam is given, and the length is that of a weir that lets the same out there."""

    name: str
    kind: Literal["weir"] = "weir"
    crest_elev_ft: float
    length_ft: float = Field(None, description="can be left out where the flow at the top of the dam is given")
    coefficient: float = 3.0
    flow_at_top_cfs: Optional[float] = Field(None, gt=0, description="what a pipe or gates let out with the water at the top of the dam")
    source: str = "user"

    @model_validator(mode="after")
    def _some_size(self):
        if self.length_ft is None and self.flow_at_top_cfs is None:
            raise ValueError(f"{self.name} needs its length, or for a pipe or gates the flow that it lets out with the water at the top of the dam")
        return self


def weir_length(flow_cfs: float, coefficient: float, head_ft: float) -> float:
    """The length of the weir that lets out this flow under this head. 0 without a head."""
    return round(flow_cfs / (coefficient * head_ft ** 1.5), 3) if head_ft > 0 and coefficient > 0 else 0.0


def _no_slip(self):
    if says := slip_of_place(self.latitude, self.longitude):
        raise ValueError(says)
    return self


class Dam(Part):
    nid_id: Optional[str] = None
    name: str
    latitude: float
    longitude: float
    _placed = model_validator(mode="after")(_no_slip)
    place: Optional[Literal["lidar", "given"]] = None  # the answer where the lidar shows the dam away from the point given for it
    state: Optional[str] = None
    county: Optional[str] = None
    river: Optional[str] = None
    owner: Optional[str] = None
    year_completed: Optional[int] = None
    dam_type: Literal["earthen", "rockfill", "concrete_gravity", "concrete_arch", "masonry", "buttress", "timber_crib", "other"] = "earthen"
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
    surface_area_acres: Optional[float] = Field(None, gt=0, description="Surface area at normal pool; where nobody knows it, the volumes alone make the storage curve")
    drainage_area_sqmi: float = Field(gt=0)
    nid_max_discharge_cfs: Optional[float] = None
    outlets: list[Outlet] = Field(default_factory=list)
    stage_storage: Optional[list[tuple[float, float]]] = Field(
        default=None, description="[(elev_ft, storage_acft), ...] if known; otherwise a power-law fit is used"
    )

    @property
    def crest(self) -> float:
        return self.crest_elev_ft if self.crest_elev_ft is not None else self.streambed_elev_ft + self.height_ft

    @model_validator(mode="after")
    def _lengths_by_flow(self):
        for o in self.outlets:
            if o.flow_at_top_cfs is not None:
                o.length_ft = weir_length(o.flow_at_top_cfs, o.coefficient, self.crest - o.crest_elev_ft)
        return self


class Hydrology(Part):
    hazard_profile: str = "fema_p94"
    storm_method: Literal["atlas14_balanced", "scs_type_i", "scs_type_ia", "scs_type_ii", "scs_type_iii"] = "atlas14_balanced"
    curve_number: float = Field(75, ge=30, le=100)
    lag_hr: Optional[float] = Field(None, description="SCS lag; if omitted, estimated with the SCS lag equation")
    hydraulic_length_ft: Optional[float] = None
    watershed_slope_pct: Optional[float] = None
    timestep_min: Optional[float] = Field(None, gt=0, description="time step of the storm model; if omitted, 5 minutes, or less where the watershed answers faster")
    atlas14_csv: Optional[str] = None
    pmp_24hr_in: Optional[float] = Field(None, description="24-hr PMP depth for the drainage area (HMR-51/52 or state study)")
    pmp_source: Optional[str] = None
    sdf_peak_cfs: Optional[float] = Field(None, gt=0, description="peak of the design flood into the reservoir, from a study; OpenEAP brings its own flood to it")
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


class BreachConfig(Part):
    failure_modes: list[Literal["overtopping", "piping"]] = Field(default_factory=lambda: ["overtopping", "piping"])
    selected_method: Optional[str] = Field(None, description="Set after PE sign-off, e.g. 'froehlich_2008'")
    piping_pool_elev_ft: Optional[float] = Field(None, description="Pool at failure for the sunny-day (piping) case, where it is neither the normal pool nor the spillway's crest")
    sunny_day_from: Optional[Literal["normal pool", "spillway crest"]] = Field(None, description="The level from which the sunny-day failure starts. Without it: the normal pool")
    bottom_elev_ft: Optional[float] = Field(None, description="Bottom of the breach, project datum. Without it the breach goes down to the streambed at the dam")


class DownstreamStructure(Part):
    name: str
    kind: str = "structure"
    latitude: float
    longitude: float
    _placed = model_validator(mode="after")(_no_slip)
    river_mile: Optional[float] = None
    count: Optional[int] = Field(default=None, description="buildings in a group")
    population: Optional[int] = Field(default=None, description="estimated people (FEMA USA Structures POP_MEDIAN)")
    note: Optional[str] = None


class Contact(Part):
    role: str
    organization: str
    name: Optional[str] = None
    phone: Optional[str] = None
    alt_phone: Optional[str] = None
    levels: list[int] = Field(default_factory=lambda: [1, 2, 3])
    notifies: list[str] = Field(default_factory=list, description="roles this contact notifies")


class ProjectMeta(Part):
    name: str
    prepared_by: str = "TBD"
    pe_of_record: Optional[str] = None
    demo: bool = False
    notes: list[str] = Field(default_factory=list)


class SheetOverride(Part):
    from_rm: float = Field(description="river mile where the fixed scale starts")
    to_rm: float = Field(description="river mile where it ends")
    scale: int = Field(description="feet per inch on an 11 x 17 sheet, e.g. 400")


class AccessCheck(Part):
    """What a person found at one place, for the cut-off access check (eap/impacts.py)."""
    latitude: float
    longitude: float
    finding: Literal["bridge_open", "road_joins", "road_ends", "cut_off", "not_cut_off"] = Field(
        description="bridge_open: the road here stays above the water; road_joins / road_ends: the gap in the road data here "
                    "is really joined, or a real dead end; cut_off / not_cut_off: the building here")
    note: Optional[str] = None


class CascadeDam(Part):
    """The engineer's yes or no on another dam failing with this one (openeap/cascade.py). Research supplies the
    dam's record from the NID; a value entered here replaces it, and a dam research missed is entered in full."""
    name: Optional[str] = None
    include: Optional[bool] = Field(None, description="true: it fails too in the breach flood; false: it holds")
    note: Optional[str] = Field(None, description="why, for the record")
    position: Optional[Literal["downstream", "upstream"]] = None
    river_mile: Optional[float] = Field(None, description="miles below the dam (downstream dams)")
    distance_mi: Optional[float] = Field(None, ge=0, description="miles above the dam (upstream dams)")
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


class Models(Part):
    """What the engineer changed on the HEC-HMS and HEC-RAS variable lists (openeap/hec/settings.py). A variable that is not
    here keeps OpenEAP's suggestion, which follows the project as it changes."""
    hms: dict[str, Any] = Field(default_factory=dict, description="HEC-HMS variables, by name (loss_method: green_ampt)")
    ras: dict[str, Any] = Field(default_factory=dict, description="HEC-RAS variables, by name (cell_ft: 50)")
    before: dict[str, Any] = Field(default_factory=dict, description="OpenEAP's value of a project input changed on the lists")

    def number(self, program: str, key: str, none: Any = None) -> Any:
        """A number that the engineer gave, for what is worked out before the lists are made. Typed by hand it may be no number: then it counts as not given here, and the list says so (Sheet.refused)."""
        try:
            return number(getattr(self, program).get(key))
        except ValueError:
            return none


class Decision(Part):
    """Something the troubleshooter asked about, and the engineer keeps as it is (openeap/expert/doctor.py)."""
    reason: str
    on: Optional[str] = Field(None, description="the date")
    about: str = Field("", description="what was found then")
    numbers: dict[str, float] = Field(default_factory=dict, description="the numbers it was about: when they move, OpenEAP asks again")


class Mapping(Part):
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


class Project(Part):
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
    end_rise_ft: Optional[float] = Field(None, ge=0.1, le=10, description="the study may end where the dam's failure raises the design flood by no more than this (FEMA P-946: 2 ft, or 1 ft near towns and where "
                                         "people cannot be warned in time). Empty: OpenEAP chooses between the two")
    datum_offset_ft: Optional[float] = Field(None, description="NAVD88 elevation = project elevation + offset")
    input_sources: dict[str, str] = Field(
        default_factory=dict,
        description="where each input came from, e.g. {'dam.height_ft': 'nid: NID MD00046 (2026-12-21)'}; written by `openeap setup`",
    )
    root: Optional[str] = Field(default=None, exclude=True)
    _unknown: list[str] = PrivateAttr(default_factory=list)

    @model_validator(mode="after")
    def _storm_of_the_place(self):
        """In Oregon and Washington there is no NOAA Atlas 14 to make the usual storm of. Until the engineer chooses, the storm has the NRCS pattern of the place."""
        from .data.atlas14 import missing
        from .hydrology import storm_without_atlas14

        h = self.hydrology
        if "storm_method" not in h.model_fields_set and not h.atlas14_csv and missing(self.dam.state):
            h.storm_method = storm_without_atlas14(self.dam.latitude, self.dam.longitude)
        return self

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
        """Raises ProjectError, with the place and the reason in words, where the file can't be used."""
        path = Path(path)
        data = read_project(path)
        try:
            proj = cls.model_validate(data)
        except ValidationError as e:
            raise ProjectError(f"{path.name} is not complete, or has values that can't be used: {'; '.join(in_words(e))}. Mend it in the file, or go through Guided setup.") from None
        proj.root = str(path.parent.resolve())
        proj._unknown = unknown_names(proj, data)
        return proj

    @property
    def unknown(self) -> list[str]:
        """The names in the file that OpenEAP doesn't know: unknown_names."""
        return self._unknown

    def save(self, path: str | Path) -> None:
        write_text(path, to_yaml(self.model_dump(mode="json", exclude_none=True), allow_unicode=True))


class ProjectError(Unreadable):
    """The project file can't be used. The text says where the mistake is and what to do, for whoever typed in it."""


def read_project(path: str | Path) -> dict[str, Any]:
    """What stands in a project file, complete or not. ProjectError where it can't be read."""
    path = Path(path)
    try:
        data = read_typed(path) or {}
    except Unreadable as e:
        raise ProjectError(str(e)) from None
    if not isinstance(data, dict):
        raise ProjectError(f"{path.name} holds no project: it begins with `{str(data)[:60]}`, and a project begins with `project:` or `dam:`.")
    return data


def in_words(e: ValidationError) -> list[str]:
    """What is wrong with each value, by its name in the file, and where a name that is missing stands there misspelled."""
    out = []
    for x in e.errors():
        name, given = ".".join(map(str, x["loc"])) or "the project", x.get("input")
        if x["type"] == "missing":
            near = difflib.get_close_matches(str(x["loc"][-1]), [str(k) for k in given], 1, 0.75) if isinstance(given, dict) else []
            out.append(f"{name} is missing" + (f" (there is {near[0]}: is that it?)" if near else ""))
        elif x["type"].startswith(("float_", "int_")):
            out.append(f"{name} has to be a number, not {given!r}" + (" (an hour and a half is 1.5)" if re.fullmatch(r"\d+:\d+(:\d+)?", str(given)) else ""))
        elif x["type"] == "string_type" and not isinstance(given, (dict, list)):
            out.append(f"{name} has to be a text, not {given!r}. Put quotes around it")
        elif x["type"] in ("literal_error", "enum"):
            out.append(f"{name} is {given!r} and has to be {x['ctx']['expected']}")
        else:
            out.append(f"{name}: {x['msg'][:1].lower()}{x['msg'][1:]}, not {given!r}" if isinstance(given, (str, int, float)) else f"{name}: {x['msg']}")
    return out


def unknown_names(model: Any, data: Any, at: str = "") -> list[str]:
    """The names in a project file that OpenEAP doesn't know, each with its value and the name that was probably meant. Nothing uses these values, and nobody notices: a misspelled name looks like a right one."""
    out = []
    if isinstance(model, Part) and isinstance(data, dict):
        known = type(model).model_fields
        for k, x in data.items():
            if k in known:
                out += unknown_names(getattr(model, k), x, f"{at}{k}.")
            elif k not in ("mtfcc", "bridges"):  # the class of a road and its bridges on record, which OpenEAP up to 0.13 wrote there itself
                near = difflib.get_close_matches(str(k), known, 1, 0.6)
                out.append(f"{at}{k}" + (f": {x}" if isinstance(x, (str, int, float)) else "") + (f" (did you mean {at}{near[0]}?)" if near else ""))
    elif isinstance(model, (list, dict)) and type(model) is type(data):
        for k in range(min(len(model), len(data))) if isinstance(model, list) else [k for k in data if k in model]:
            out += unknown_names(model[k], data[k], f"{at}{k}.")
    return out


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
        write_text(path, json.dumps(self.model_dump(), indent=2, default=float))

    @classmethod
    def load(cls, path: str | Path) -> "CalcRecord":
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))
