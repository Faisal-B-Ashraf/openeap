"""Every variable OpenEAP puts in the HEC-HMS and HEC-RAS models, with a suggested value and the reason for it.

The engineer sees the whole list before a model runs and can change any line. Two kinds of variable:

  project inputs   already in project.yaml (curve number, lag, breach method). A change here changes the project.
  model variables  only the HEC programs need them (cell size, computation interval). A change is kept under
                   `models.hms` or `models.ras`; without one OpenEAP's suggestion applies and follows the project.

The web page, the terminal (`openeap models`) and the model writers (hms_model.py, ras_model.py) all read this list.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Callable, Iterable, Optional

from .. import states
from ..data.atlas14 import ELSEWHERE, missing
from ..hydrology import LAG_CN, lag_cn
from ..plain import figures, number
from ..research import gaps

HMS_STEPS = [1, 2, 3, 4, 5, 6, 10, 12, 15, 20, 30, 60]


@dataclass
class Var:
    key: str  # name in models.hms / models.ras, or the project path for a project input
    program: str  # "hms" | "ras"
    group: str
    label: str
    suggested: Any
    why: str
    units: str = ""
    kind: str = "number"  # number | choice | yesno | text | note (shown, changed elsewhere)
    choices: dict = field(default_factory=dict)  # value -> what it means
    low: Optional[float] = None
    high: Optional[float] = None
    is_input: bool = False  # a project input: `key` is its path in project.yaml
    advanced: bool = False
    plain: bool = False  # a code, shown without a thousands separator
    ask: bool = False  # a question only the user answers: the program does not run on the suggestion alone
    value: Any = None
    changed: bool = False
    source: str = ""
    check: Optional[Callable[[str], Any]] = None  # of a text: raises ValueError with what is wrong with it
    link: str = ""  # a web page that shows the thing itself
    unsaid: bool = False  # OpenEAP suggests no answer: `suggested` is only what it takes until the user has said it
    zero: str = ""  # what 0 stands for where it is no size
    beyond: str = ""  # why it can't be more than `high`, and what helps

    @property
    def shown(self) -> str:
        return show(self, self.value)

    @property
    def shown_suggestion(self) -> str:
        return show(self, self.suggested)

    @property
    def besides(self) -> str:
        """Of a value that the user changed: what OpenEAP would take."""
        if self.unsaid:
            return f"Your answer. Until somebody answers, OpenEAP takes {self.shown_suggestion}."
        return f"You changed it. {'0 leaves it to OpenEAP' if self.zero and self.suggested == 0 else f'OpenEAP suggests {said(self, self.suggested)}'}."


def bare(v: Var, x: Any) -> str:
    """The value without its units, or what it stands for."""
    return v.zero if v.zero and x == 0 else show(v, x)


def said(v: Var, x: Any) -> str:
    """The value with its units, as a sentence has it."""
    return bare(v, x) if v.zero and x == 0 else f"{show(v, x)} {v.units}".strip()


def show(v: Var, x: Any) -> str:
    if v.kind == "choice":
        return str(v.choices.get(x, x))
    if v.kind == "yesno":
        return "yes" if x else "no"
    if isinstance(x, bool) or x is None:
        return "" if x is None else str(x)
    if isinstance(x, (int, float)):
        if v.plain:
            return str(x)
        if v.units.startswith("ft") and abs(x) >= 1:
            x = round(x, 2)
        return f"{x:,.0f}" if abs(x) >= 1000 and float(x).is_integer() else f"{x:g}" if abs(x) < 1e5 else f"{x:,.1f}"
    return str(x)


def _equal(typed: str, choice: Any) -> bool:
    """5.0 is the choice 5, and so is 5,0 where people write it like that."""
    try:
        return float(typed.replace(",", ".")) == float(choice)
    except (TypeError, ValueError):
        return False


def coerce(v: Var, raw: Any) -> Any:
    """The typed value, or ValueError with what is wrong."""
    if v.kind == "note":
        raise ValueError(f"{v.label} is changed under Guided setup")
    if v.kind == "choice":
        t = str(raw).strip().lower()
        for k, text in v.choices.items():
            if t in (str(k).lower(), str(text).lower()) or _equal(t, k):
                return k
        raise ValueError(f"{v.label}: choose one of " + "; ".join(str(x) for x in v.choices.values()))
    if v.kind == "yesno":
        t = str(raw).strip().lower()
        if t in ("yes", "y", "true", "1", "on"):
            return True
        if t in ("no", "n", "false", "0", "off"):
            return False
        raise ValueError(f"{v.label}: answer yes or no")
    if v.kind == "text":
        t = str(raw).strip()
        if not t:
            raise ValueError(f"{v.label}: enter a value")
        if v.check is not None:
            v.check(t)
        return t
    try:
        x = number(raw)
    except ValueError as e:
        raise ValueError(f"{v.label}: {e}") from None
    if (v.low is not None and x < v.low) or (v.high is not None and x > v.high):
        lo, hi = v.low, v.high
        lim = f"between {lo:g} and {hi:g}" if lo is not None and hi is not None else f"at least {lo:g}" if lo is not None else f"at most {hi:g}"
        raise ValueError(f"{v.label}: {x:g} is out of range, it must be {lim}{' ' + v.units if v.units else ''}{'. ' + v.beyond if v.beyond and hi is not None and x > hi else ''}")
    return int(x) if x.is_integer() and isinstance(v.suggested, int) and not isinstance(v.suggested, bool) else x


# ------------------------------------------------------------------ reading and changing project.yaml data


def _walk(data: Any, path: str) -> Any:
    for part in path.split("."):
        if isinstance(data, list):
            data = data[int(part)] if int(part) < len(data) else None
        else:
            data = (data or {}).get(part)
        if data is None:
            return None
    return data


def _put(data: dict, path: str, value: Any) -> None:
    parts = path.split(".")
    for part in parts[:-1]:
        if isinstance(data, list):
            data = data[int(part)]
        else:
            if not isinstance(data.get(part), (dict, list)):
                data[part] = {}
            data = data[part]
    if value is None and isinstance(data, dict):
        data.pop(parts[-1], None)
    elif isinstance(data, list):
        data[int(parts[-1])] = value
    else:
        data[parts[-1]] = value


def _models(data: dict) -> dict:
    if not isinstance(data.get("models"), dict):
        data["models"] = {}
    return data["models"]


def change(data: dict, v: Var, raw: Any) -> Any:
    """Set one variable in the project.yaml data (in place). Setting it back to the suggestion removes the change."""
    x = coerce(v, raw)
    if same(x, v.suggested) and not v.ask:
        reset(data, v)
        return x
    m = _models(data)
    if v.is_input:
        src = data.setdefault("input_sources", {})
        before = m.setdefault("before", {})
        now = _walk(data, v.key)
        # a value the project leaves to OpenEAP (the lag, the PMP) is worked out from the project as it is, so after the change it would be the user's own
        before.setdefault(v.key, {"value": now, "source": src.get(v.key), **({"suggested": v.suggested} if now is None else {})})
        _put(data, v.key, x)
        src[v.key] = f"user: changed on the {'HEC-HMS' if v.program == 'hms' else 'HEC-RAS'} variable list ({date.today().isoformat()})"
    else:
        if not isinstance(m.get(v.program), dict):
            m[v.program] = {}
        m[v.program][v.key] = x
    return x


def reset(data: dict, v: Var) -> None:
    """Back to OpenEAP's suggestion."""
    m = _models(data)
    if v.is_input:
        old = (m.get("before") or {}).pop(v.key, None)
        if old is not None:
            _put(data, v.key, old.get("value"))
            if old.get("source"):
                data.setdefault("input_sources", {})[v.key] = old["source"]
            else:
                (data.get("input_sources") or {}).pop(v.key, None)
    else:
        (m.get(v.program) or {}).pop(v.key, None)
    for k in ("hms", "ras", "before"):
        if k in m and not m[k]:
            del m[k]
    if not m:
        del data["models"]


def same(a: Any, b: Any) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))
    return a == b


# ------------------------------------------------------------------ building the list


class Sheet:
    """The variable list of one model, in order, with the values in use."""

    def __init__(self, run, program: str):
        self.run, self.program = run, program
        self.vars: list[Var] = []
        self.refused: dict[str, str] = {}  # values in project.yaml that the list can't take, and why
        self._own = getattr(run.project.models, program)
        self._before = run.project.models.before
        self._data = run.project.model_dump(mode="json")
        self.group = ""

    def add(self, key: str, label: str, suggested: Any, why: str, **kw) -> Any:
        """A model variable; returns the value in use."""
        v = Var(key, self.program, self.group, label, suggested, why, **kw)
        v.value = suggested
        if key in self._own and v.kind != "note":
            try:
                v.value = coerce(v, self._own[key])
            except ValueError as e:  # an old value that no longer fits, or one typed into the file by hand
                v.value, self.refused[key] = suggested, str(e)
            v.changed = not same(v.value, suggested)
        self.vars.append(v)
        return v.value

    def input(self, path: str, label: str, why: str, computed: Any = None, **kw) -> Any:
        """A project input. computed: what OpenEAP uses while project.yaml has no value."""
        now = _walk(self._data, path)
        old = self._before.get(path)
        first = (old.get("suggested") if old.get("value") is None else old["value"]) if isinstance(old, dict) else now
        v = Var(path, self.program, self.group, label, computed if first is None else first, why, is_input=True, **kw)
        v.value = computed if now is None else now
        v.changed = old is not None and not same(v.value, v.suggested)
        v.source = self.run.project.input_sources.get(path, "")
        self.vars.append(v)
        return v.value

    def get(self, key: str) -> Any:
        return self.var(key).value

    def var(self, key: str) -> Var:
        for v in self.vars:
            if v.key == key:
                return v
        raise KeyError(key)

    def own(self, key: str) -> Any:
        """What stands in project.yaml for a variable, whether the list can take it or not."""
        return self._own.get(key)

    @property
    def astray(self) -> dict[str, Any]:
        """The values in project.yaml under names that this list doesn't have."""
        return {k: x for k, x in self._own.items() if k not in {v.key for v in self.vars}}

    @property
    def open(self) -> list[Var]:
        """The questions the user has not answered yet."""
        return [v for v in self.vars if v.ask and v.key not in self._own]

    def unanswered(self) -> str:
        """What the user has to choose before a run, or ''."""
        return " ".join(f"{v.label.rstrip('?.')}{'?' if '?' in v.label else '.'} Choose first, on the HEC models page or with `openeap models`: "
                        + (f"{' or '.join(map(str, v.choices))}. " if v.choices else "") + (f"OpenEAP suggests {v.suggested}. " if v.suggested in v.choices else "") + v.why for v in self.open)

    @property
    def groups(self) -> list[str]:
        return list(dict.fromkeys(v.group for v in self.vars))

    @property
    def changed(self) -> list[Var]:
        return [v for v in self.vars if v.changed]

    def values(self) -> dict[str, Any]:
        return {v.key: v.value for v in self.vars}


STORMS = {"atlas14_balanced": "Atlas 14 balanced storm", "scs_type_i": "SCS Type I", "scs_type_ia": "SCS Type IA", "scs_type_ii": "SCS Type II", "scs_type_iii": "SCS Type III"}
PACIFIC = ("AK", "CA", "HI", "OR", "WA")  # where the NRCS uses types I and IA (TR-55, Figure B-2)
LOSS = {"scs": "SCS curve number", "initial_constant": "Initial and constant", "green_ampt": "Green and Ampt"}
TRANSFORM = {"scs": "SCS unit hydrograph", "clark": "Clark unit hydrograph", "snyder": "Snyder unit hydrograph"}
PRF = {484: "484, standard", 284: "284, Delmarva", **{k: str(k) for k in range(100, 650, 50)}}
# Infiltration by hydrologic soil group, in/hr: midpoints of the ranges in the HEC-HMS Technical Reference Manual
CONSTANT_RATE = {"A": 0.375, "B": 0.225, "C": 0.10, "D": 0.025}


def _storms(state: Optional[str], now: str, table: bool) -> dict[str, str]:
    """The storm types to choose from at a place, and the one that is chosen. table: there is a NOAA Atlas 14 table to make a storm of."""
    leave = {"scs_type_i", "scs_type_ia"} if states.code(state) not in PACIFIC else set()
    leave |= set() if table else {"atlas14_balanced"}
    return {k: x for k, x in STORMS.items() if k == now or k not in leave}


def _soils(run) -> dict[str, float]:
    ev = run.evidence()
    facts = ev.get("watershed.soil_group_pct") if ev is not None else []
    return dict(facts[-1].value) if facts and isinstance(facts[-1].value, dict) else {}


def hms(run) -> Sheet:
    """The HEC-HMS list. Needs the hydrology stage to have run (lag, storm, side streams)."""
    from ..hydrology import load_profiles, sdf_requirement

    p = run.project
    d, h, rec = p.dam, p.hydrology, run.record
    req = sdf_requirement(d.hazard_class, h.hazard_profile, d)
    s = Sheet(run, "hms")

    s.group = "Design flood and storm"
    profs = {"fema_p94": "FEMA P-94, federal default", "new_york_existing": "New York, existing dams", "new_york": "New York, new dams"}
    profs = {k: profs.get(k, k) for k in load_profiles() if k != "state_template" or h.hazard_profile == k}
    s.input("hydrology.hazard_profile", "Design flood rule", f"Sets the design flood from the hazard class: {req.label} for this dam. "
            f"{req.reference}", kind="choice", choices=profs)
    where = None if h.atlas14_csv else missing(d.state)
    method = s.input("hydrology.storm_method", "Storm type", (
                     f"NOAA Atlas 14, which OpenEAP makes its usual storm of, does not cover {states.name(d.state)}. The NRCS uses type IA from the Cascades to the "
                     "ocean and type II east of them (TR-55). Ask the state's dam safety office which one it wants." if where else
                     "Atlas 14 gives today's rainfall at the dam for every duration, and the balanced storm holds all of them at once (the HEC-HMS Frequency "
                     "Storm idea). The SCS types are older 24-hour shapes; some states still ask for them.")
                     + (" With a PMP depth this sets the shape only." if req.kind != "ari" else ""),
                     kind="choice", choices=_storms(d.state, h.storm_method, where is None))
    if req.kind == "ari":
        ddf = run.ddf()
        dur = h.storm_duration_hr if method == "atlas14_balanced" else 24.0
        if method == "atlas14_balanced":
            s.input("hydrology.storm_duration_hr", "Storm duration", "24 hours is the usual design duration. Go longer than the time "
                    "the watershed takes to respond (its lag).", units="hr", kind="choice", choices={6.0: "6", 12.0: "12", 24.0: "24", 48.0: "48", 72.0: "72"})
        s.input("hydrology.storm_depth_in", f"Storm depth ({req.value:g}-year)", f"{ELSEWHERE[where]}." if where else "NOAA Atlas 14 at the dam.", units="in", low=0.1, high=60,
                computed=round(ddf.depth(int(req.value), dur), 2) if ddf is not None else None)
    elif h.pmp_24hr_in or rec.get("pmp.p24_in"):  # there is none where a study gives the flood's peak and no map the PMP
        s.input("hydrology.pmp_24hr_in", "PMP depth, 24 hours", f"{rec.get('pmp.p24_in') and _pmp_source(run) or 'HMR-51 at the dam'}.",
                units="in", low=1, high=60, computed=rec.get("pmp.p24_in"))
    if method == "atlas14_balanced":
        s.input("hydrology.storm_peak_pct", "Heaviest rain at", "The middle of the storm, the HEC-HMS default. Later gives a higher "
                "peak on wet ground.", units="% of the storm", low=10, high=90)
    s.input("hydrology.areal_reduction", "Areal reduction factor", "1 keeps the full point depth over the whole watershed, the safe "
            "side." + (" The PMP is already read for this watershed's size." if req.kind != "ari" else
                       " Rain averaged over more than about 10 sq mi is a little less (TP-40)."), low=0.3, high=1.0)
    study = rec.get("sdf.study_ratio") if h.sdf_peak_cfs else None
    s.input("hydrology.flow_ratio", "Ratio applied to the flood", (
            f"Brings OpenEAP's flood to the study's peak of {h.sdf_peak_cfs:,.0f} cfs. The side streams {'get the whole storm' if req.kind != 'ari' and not (h.pmp_24hr_in or rec.get('pmp.p24_in')) else f'keep the {req.flow_ratio:g} of the design flood rule ({req.label})'}." if study else
            f"From the design flood rule ({req.label}).") + " It multiplies the flow, not the rain.", low=0.005 if study else 0.05, high=100.0 if study else 3.0, computed=study or req.flow_ratio)

    s.group = "Watershed above the dam"
    s.input("dam.drainage_area_sqmi", "Drainage area", "Watershed that drains to the dam.", units="sq mi", low=0.001, high=100000)
    loss = s.add("loss_method", "Loss method", "scs", "Works from land cover and soil maps, so it needs no calibration. OpenEAP checks "
                 "HEC-HMS against its own SCS calculation.", kind="choice", choices=LOSS)
    if loss == "scs":
        cn = s.input("hydrology.curve_number", "Curve number", "Average of the land cover (NLCD) and soils (SSURGO) over the watershed "
                     "(TR-55 Table 2-2), average moisture.", low=30, high=100)
        s.input("hydrology.initial_abstraction_ratio", "Initial abstraction", "0.2 of the potential retention S, the NRCS standard "
                f"(NEH 630 Ch. 10): {h.initial_abstraction_ratio * (1000 / cn - 10):.2f} in here.", units="of S", low=0, high=0.5)
    elif loss == "initial_constant":
        soils = _soils(run)
        tot = sum(soils.get(k, 0) for k in CONSTANT_RATE)
        rate = round(sum(CONSTANT_RATE[k] * soils.get(k, 0) for k in CONSTANT_RATE) / tot, 3) if tot else 0.05
        s.add("initial_loss_in", "Initial loss", 0.0, "0 is wet ground at the start of the storm, usual for a design flood.", units="in", low=0, high=10)
        s.add("constant_rate_inhr", "Constant loss rate", rate, ("Soil groups " + ", ".join(f"{k} {v:.0f}%" for k, v in soils.items()) if tot else
              "Soils are not known here; 0.05 in/hr is typical of tight soils (group C/D)") + ". Rates by soil group: HEC-HMS Technical "
              "Reference Manual.", units="in/hr", low=0, high=5)
    else:
        s.add("ga_initial_content", "Initial water content", 0.27, "Loam at field capacity (Rawls and others, 1982). Set your soil's "
              "texture.", low=0, high=0.6)
        s.add("ga_saturated_content", "Saturated water content", 0.463, "Porosity of loam (Rawls and others, 1983).", low=0.1, high=0.7)
        s.add("ga_suction_in", "Wetting front suction", 3.5, "Loam (Rawls and others, 1983).", units="in", low=0.1, high=30)
        s.add("ga_conductivity_inhr", "Hydraulic conductivity", 0.13, "Loam (Rawls and others, 1983).", units="in/hr", low=0.001, high=20)
    s.input("hydrology.impervious_pct", "Impervious area", "0, because the curve number already counts paved ground." if loss == "scs"
            else "Paved ground that sheds all its rain. Enter the share for this watershed.", units="%", low=0, high=100)
    tr = s.add("transform_method", "Transform method", "scs", "One number (the lag) sets the whole shape, and OpenEAP gets it from "
               "the terrain.", kind="choice", choices=TRANSFORM)
    lag = rec.get("sdf.lag_hr") or h.lag_hr or 1.0
    if tr == "scs":
        s.input("hydrology.lag_hr", "Lag time", "NRCS lag equation (NEH 630 Ch. 15) from the longest flow path, the land slope and "
                "the curve number" + (f". It holds for curve numbers from {LAG_CN[0]:g} to {LAG_CN[1]:g}, so {lag_cn(h.curve_number):g} counts in it." if lag_cn(h.curve_number) != h.curve_number else "."),
                units="hr", low=0.05, high=200, computed=lag)
        s.input("hydrology.peak_rate_factor", "Peak rate factor", "484 is the NRCS standard. Flat, swampy land is lower (284 on the "
                "Delmarva Peninsula), steep land up to 600.", kind="choice", choices=PRF)
    elif tr == "clark":
        tc = s.add("clark_tc_hr", "Time of concentration", round(lag / 0.6, 2), "Lag / 0.6 (NEH 630 Ch. 15).", units="hr", low=0.05, high=300)
        s.add("clark_r_hr", "Storage coefficient", round(tc, 2), "Equal to the time of concentration, R/(Tc + R) = 0.5. Calibrate it where "
              "a gage allows.", units="hr", low=0.05, high=500)
    else:
        s.add("snyder_tp_hr", "Snyder lag", round(lag, 2), "The NRCS lag.", units="hr", low=0.05, high=200)
        s.add("snyder_cp", "Snyder peaking coefficient", 0.6, "Middle of the usual 0.4 to 0.8.", low=0.1, high=0.99)
    s.input("hydrology.baseflow_cfs", "Base flow", "0: small beside the design flood.", units="cfs", low=0, high=1e6)

    s.group = "Reservoir"
    s.input("hydrology.starting_pool", "Pool at the start of the storm", "Normal pool is the usual start for the design flood.",
            kind="choice", choices={"normal": "Normal pool", "spillway_crest": "Lowest spillway crest"})
    s.input("dam.normal_pool_elev_ft", "Normal pool elevation", "Where the reservoir usually stands.", units="ft", computed=d.normal_pool_elev_ft)
    s.input("dam.crest_elev_ft", "Top of dam elevation", "Water above this runs over the dam.", units="ft", computed=round(d.crest, 2))
    s.input("dam.crest_length_ft", "Top of dam length", "Length that would overtop.", units="ft", low=1)
    s.input("dam.crest_coefficient", "Top of dam weir coefficient", "2.6: a wide, rough crest passes less than a sharp weir (the "
            "HEC-RAS manual gives 2.6 to 3.1 for a broad crest).", low=1.5, high=4.0)
    for i, o in enumerate(d.outlets):
        s.input(f"dam.outlets.{i}.crest_elev_ft", f"{o.name}: crest elevation", f"Source: {o.source}.", units="ft")
        if o.flow_at_top_cfs is not None:  # a pipe or gates: the length of the weir that stands for them follows
            s.input(f"dam.outlets.{i}.flow_at_top_cfs", f"{o.name}: flow with the water at the top of the dam", f"A pipe or gates. The model has a weir {figures(o.length_ft)} ft long that lets out as much there. Source: {o.source}.",
                    units="cfs", low=0.1)
            continue
        s.input(f"dam.outlets.{i}.length_ft", f"{o.name}: length", f"Source: {o.source}.", units="ft", low=0)
        s.input(f"dam.outlets.{i}.coefficient", f"{o.name}: weir coefficient", "3.0 suits a broad earth or concrete spillway; an ogee "
                "crest is higher, near 3.9.", low=1.5, high=4.5)
    n = len(d.stage_storage or [])
    s.add("storage_curve", "Storage curve", f"{n} points from the storage table" if n else "curve through the NID volumes", run.reservoir().fit_note
          + ". Upload a better table under Guided setup.", kind="note")
    s.add("table_step_ft", "Step of the storage and outflow table", 0.5, "Fine enough that straight lines between rows follow the "
          "curve.", units="ft", low=0.05, high=5, advanced=True)

    rows = [r for r in (rec.get("side_streams") or []) if r.get("peak_cfs")]
    if rows:
        s.group = "Side streams below the dam"
        for r in rows:
            nm, k = f"{r['name']} (river mile {r['river_mile']:g})", f"side_{r['comid']}"
            s.add(f"{k}_cn", f"{nm}: curve number", r.get("suggested_cn") or r["curve_number"],
                  "Land cover and soils over its basin.", low=30, high=100)
            s.add(f"{k}_lag_hr", f"{nm}: lag time", r.get("suggested_lag_hr") or r["lag_hr"],
                  f"NRCS lag equation. Its basin is {r['drainage_area_sqmi']:g} sq mi.", units="hr", low=0.05, high=200)

    if gaps.why(run.evidence(), "downstream.side_streams"):
        s.group = "Side streams below the dam"
        s.add("without_side_streams", "The side streams below the dam are not known, because their look-up failed. Go on without their water?", None, "Better look them up again first, with \"Refresh research\" in the "
              "guided setup or `openeap research`. The flood at the dam itself stays the same, but further down the storm floods lack the water of every stream that joins, and come out too low.", kind="choice",
              choices={"go_on": "Go on without it"}, ask=True)

    s.group = "Run"
    s.input("hydrology.timestep_min", "Time step", "HEC asks for five to ten points on the rising limb of the unit hydrograph, so a fifth of the lag or less. HEC-HMS "
            f"itself warns only above about 0.29 of the lag ({lag:g} hr here).", units="min", kind="choice", choices={float(x): str(x) for x in HMS_STEPS})
    lags = [lag] + [r["lag_hr"] for r in rows]
    storm = float(h.storm_duration_hr) if req.kind == "ari" and method == "atlas14_balanced" else 24.0
    dur = 12 * int(-(-max(48.0, storm + 6 * max(lags) + 12) // 12))
    s.add("duration_hr", "Length of the run", float(dur), "The storm plus time for the flood to drain.", units="hr", low=6, high=1000)
    s.add("start_date", "Start date", "01 January 2030", "Any date: the storm is a design storm, not a real one. HEC-RAS uses the same clock.",
          kind="text", advanced=True)
    return s


def _pmp_source(run) -> str:
    v = run.record.values.get("pmp.p24_in") or {}
    return str(v.get("method") or "")


def sheets(run) -> Iterable[Sheet]:
    from .ras_settings import ras

    return hms(run), ras(run)
