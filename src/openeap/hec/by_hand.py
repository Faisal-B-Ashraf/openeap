"""What somebody changed by hand in the HEC-RAS or HEC-HMS model that OpenEAP wrote.

The EAP takes the floods that OpenEAP had computed. Whoever opens the model in HEC's program, changes a number there and presses Compute has neither the change nor the new flood in the EAP, and the next run
of OpenEAP would write its own model over it. So a copy of the model's files is kept as they were when OpenEAP had read the results. It is held against the files that stand there now, number by number,
because HEC's programs write a file anew in their own way as soon as somebody saves it.
"""

from __future__ import annotations

import hashlib
import io
import json
import pickle
import re
import time
import zipfile
from collections import Counter
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterator, Optional

from ..plain import read_kept
from . import as_built, kept_runs, ras_cover, ras_files

KEPT, HERE, MADE, TAKEN = "as_computed.zip", "results.json", "made_from.pkl", "taken/"
# geometry, flows, plans; and what HEC-HMS has for them. The project files only name them, and change whenever somebody looks at another plan. Tables and storms that HEC-HMS keeps in its .dss files are not seen
OWN = re.compile(r"\.([gup]\d\d|basin|met|control|gage|pdata|run)$", re.I)
HMS = re.compile(r"\.(basin|met|control|gage|pdata|run)$", re.I)
HMS_KEY = re.compile(r"^(\s*)([^:]+):(?:\s+(.*))?$")
HMS_QUIET = re.compile(r"Last (Modified|Execution)|Version|(From )?Canvas|(Default )?Description|Filepath|(Log |DSS )?File$|DSS|Is Save|Time.Series|Unit System|Label|Color|Latitude|Longitude|Created|Reference|Computation Point", re.I)
CURVES = "BC Use User HTab Curves"
KEY = re.compile(r"^([A-Za-z#][^=]*?) *=(.*)$")
FLAG = re.compile(r"^[A-Za-z#](?!\s+[TF]\b)[^=]*$")
SAME = 1e-5  # numbers this close are the same number, written in another way
WIDE = ("Reach XY", "XS GIS Cut Line", "Storage Area Surface Line", "Storage Area 2D Points", "Connection Line", "BC Line Arc", "BreakLine Polyline",  # map points have 16 characters each, all else has 8
        "BC User HTab FreeFlow(D)", "BC User HTab Sub Curve(D)")  # and so do the curves of a bridge

# what begins a new part of a file, and what that part is called
BLOCKS = {"Type RM Length L Ch R": "", "Storage Area": "", "Connection": "", "BC Line Name": "the boundary line ", "River Reach": "the river ", "Junct Name": "the junction ", "Boundary Location": "",
          "Breach Loc": "the breach at ", "BreakLine Name": "the breakline "}
NODES = {"1": "cross section", "2": "the culvert at", "3": "the bridge at", "4": "the culvert at", "5": "the inline structure at", "6": "the lateral structure at"}

# lines that say nothing about the flood: times of writing, what is shown, how many processor cores, what else is written down
QUIET = re.compile(r"Program Version|Viewing Rectangle|.*Edited Time|.*PointsPerimeterTime|LCMann (Region )?Time|(Geom|Plan|Flow) Title|Short Identifier|Run (HTab|UNet|Sediment|PostProcess|WQNet|RASMapper)|UNET (D\d )?Cores|"
                   r"UNET D\d Cores|Log Output Level|Global |CheckData|DSS|Use DSS|Write |HDF |Echo |Rch Text|Reverse River|BC Line Text|GIS |Use User Specified|Chan Stop Cuts|Node (Name|Desc)|.*DESCRIPTION.*|"
                   r"Connection Desc|Encroach|Stage Flow|Calibration|Post|IC Time|Rating|Observed|Color|Picture", re.I)

NAMES = {
    # geometry
    "Type RM Length L Ch R": "the distance to the next one", "#Sta/Elev": "the ground", "#Mann": "Manning's n", "Bank Sta": "the banks", "Exp/Cntr": "the loss where the valley narrows or widens",
    "#XS Ineff": "the areas that carry no flow", "Permanent Ineff": "the areas that carry no flow", "#Block Obstruct": "the blocked parts", "Levee": "the levees", "XS HTab Starting El and Incr": "the levels of its table",
    "XS GIS Cut Line": "where it stands on the map", "IW Pilot Flow": "the pilot flow", "#Inline Weir SE": "the line of its top", "IW Dist,WD,Coef,Skew,MaxSub,Min_El,Is_Ogee,SpillHt,DesHd": "the weir's width or coefficient",
    "Storage Area Vol Elev": "the storage curve", "Storage Area 2D Points": "the cells of the mesh", "Storage Area Surface Line": "its outline", "Storage Area Mannings": "Manning's n",
    "Storage Area Point Generation Data": "the size of its cells", "Conn Weir Coef": "the weir coefficient", "Conn Weir SE": "the line of its top", "Conn Weir WD": "the width of its top", "Connection Line": "where it stands on the map",
    "Connection Culv": "a culvert", "LCMann Table": "Manning's n by land cover", "Conn HTab HWMax": "the highest level of its table", "Storage Area Is2D": "whether it is a 2D area", "Conn OverFlow Method 2D": "how the flow over it is computed",
    "BC Use User HTab Curves": "the choice of the table", "BC User HTab FreeFlow(D)": "the table", "BC User HTab Sub Curve(D)": "the table",
    # flows
    "Flow Hydrograph": "the flow", "Lateral Inflow Hydrograph": "the flow", "Uniform Lateral Inflow Hydrograph": "the flow", "Stage Hydrograph": "the water level", "Friction Slope": "the slope at the end of the model",
    "Interval": "the time between two values", "Flow Hydrograph Slope": "the slope at its cells", "Flow Hydrograph QMult": "the factor on the flow", "Rating Curve": "the rating curve",
    # plan
    "Simulation Date": "the time that the run covers", "Geom File": "which geometry it takes", "Flow File": "which flows it takes", "Computation Interval": "the computation interval", "Output Interval": "how often hydrographs are written",
    "Instantaneous Interval": "how often profiles are written", "Mapping Interval": "how often maps are written", "UNET Theta": "theta", "UNET Theta Warmup": "theta while the model warms up",
    "UNET ZTol": "the tolerance of the water level", "UNET ZSATol": "the tolerance of the reservoir's level", "UNET MxIter": "the most iterations", "UNET DtIC": "the time it warms up", "UNET SFStab": "the stability factor of structures",
    "UNET WFStab": "the stability factor of weirs", "UNET 1D Methodology": "the method in 1D", "UNET D2 Equation": "the equations in 2D", "UNET D2 TolWS": "the tolerance of the water level", "UNET D2 MaxIter": "the most iterations",
    "UNET D2 Theta": "theta", "Friction Slope Method": "the friction slope method", "Unsteady Friction Slope Method": "the friction slope method",
    "Breach Method": "the breach method", "Breach Geom": "the size and time", "Breach Start": "the start", "Breach Progression": "the growth", "Breach Loc": "the yes or no",
}
# what each number of a line is, where that is worth saying
PARTS = {
    "Breach Geom": ("place along the dam", "bottom width", "bottom", "left slope", "right slope", "overtopping or piping", "piping coefficient", "piping level", "hours to form", "weir coefficient"),
    "Breach Start": ("starts at a level", "level"), "Exp/Cntr": ("widens", "narrows"), "Type RM Length L Ch R": ("left", "channel", "right"), "IW Dist,WD,Coef,Skew,MaxSub,Min_El,Is_Ogee,SpillHt,DesHd": ("distance", "width of the top", "weir coefficient"),
}
FIRST = {"Initial Storage Elev": "the level at the start", "Initial Flow Loc": "the flow at the start", "Initial RRR Elev": "the level at the start"}  # their value belongs to the place that the line itself names
NAMES.update(FIRST)
ADDED = re.compile(r"#Block Obstruct|#XS Ineff|Levee|Breach|Initial |Flow Hydrograph QMult|Lateral|Pump|Gate|IW |#Inline")  # something that OpenEAP had not written there and that changes the flood


@dataclass
class Changed:
    """What is not as OpenEAP left it."""
    lines: list[str] = field(default_factory=list)  # in words
    plans: list[int] = field(default_factory=list)  # whose results somebody has computed since. Without a line above, that was with the same numbers
    stale: list[int] = field(default_factory=list)  # HEC-RAS plans that the change touches and that nobody has computed since
    files: list[str] = field(default_factory=list)
    when: Optional[datetime] = None  # the last of these changes

    def __bool__(self) -> bool:
        return bool(self.lines)


# ------------------------------------------------------------------ the copy


def _own(model: Path) -> list[Path]:
    return sorted(f for f in model.glob("*.*") if OWN.search(f.name) and f.is_file())


def _results(model: Path) -> list[Path]:
    """What says when the model was last computed: HEC-RAS's results, HEC-HMS's list of runs."""
    return sorted(f for f in (*model.glob("*.p??.hdf"), *model.glob("*.run")) if f.is_file())


def _window(f: Path) -> str:
    """When this was computed, as HEC's program wrote it down. RAS Mapper can touch a result file without computing anything."""
    import h5py

    with suppress(OSError, KeyError, ValueError):
        if f.suffix == ".run":
            return " ".join(re.findall(r"Last Execution \w+: *(.*?)\s*$", f.read_text(encoding="latin-1"), re.M))
        with h5py.File(f, "r") as h:
            w = h["Results/Unsteady/Summary"].attrs.get("Run Time Window", b"")
            return w.decode(errors="replace") if isinstance(w, bytes) else str(w)
    return ""


def _cover(model: Path) -> str:
    """The land cover layer with its table of Manning's n."""
    h = hashlib.sha256()
    with suppress(OSError, KeyError, ValueError):
        for x in ras_cover.content(model / ras_cover.FOLDER):
            h.update(x)
        return h.hexdigest()[:16]
    return ""


def _now(model: Path) -> dict[str, bytes]:
    """The files as they are, and when the results beside them were computed."""
    here = {"on": round(time.time(), 1), "cover": _cover(model), "results": {f.name: _window(f) for f in _results(model)}}
    return {**{f.name: f.read_bytes() for f in _own(model)}, HERE: json.dumps(here).encode()}


def _write(model: Path, files: dict[str, bytes]) -> None:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    with suppress(OSError):  # no room, or a folder that a program keeps open: then nothing is known about later changes
        (model / KEPT).write_bytes(out.getvalue())


def _read(model: Path) -> dict[str, bytes]:
    try:
        with zipfile.ZipFile(Path(model) / KEPT) as z:
            return {n: z.read(n) for n in z.namelist()}
    except (OSError, KeyError, ValueError, zipfile.BadZipFile):
        return {}


def keep(prj: Path, built=None, plans: Optional[list] = None) -> None:
    """The model as it is now is OpenEAP's own, and its results are those that the EAP takes. built, plans: what a HEC-RAS model was made from, so that its results can be read again (made_from)."""
    model, made = Path(prj).parent, {}
    with suppress(pickle.PicklingError, AttributeError, TypeError):  # then a run that somebody changes can't be taken, and nothing else is missing
        made = {MADE: as_built.pack(built, plans)} if built is not None else {}
    _write(model, {**_now(model), **made})


def take(model: Path) -> None:
    """The EAP has taken the model as somebody changed it. From here on only what changes again is asked about."""
    model = Path(model)
    _write(model, {**{n: x for n, x in _read(model).items() if not n.startswith(TAKEN)}, **{TAKEN + n: x for n, x in _now(model).items()}})


def made_from(model: Path) -> tuple:
    """(built, plans) as `keep` got them. Raises ValueError where they are not known."""
    data = _read(model).get(MADE)
    if data is None:
        raise ValueError("what this model was made from is not known")
    return as_built.unpack(data, Path(model))


def mark(model: Path) -> list:
    """Changes whenever a file of the model or a result has been written again. Costs next to nothing."""
    with suppress(OSError):
        return [[f.name, f.stat().st_size, f.stat().st_mtime_ns] for f in dict.fromkeys((*_own(Path(model)), *_results(Path(model))))]
    return []


# ------------------------------------------------------------------ what a file says


def _values(row: str, width: int) -> list[str]:
    if "," in row:
        return [x.strip() for x in row.split(",")]
    return [x for i in range(0, len(row.rstrip()), width) if (x := row[i:i + width].strip())]


def _place(key: str, value: str) -> str:
    """What a part of the file is called."""
    v = [x.strip() for x in value.split(",")]
    if key == "Type RM Length L Ch R":
        return f"{NODES.get(v[0], 'the place')} {v[1] if len(v) > 1 else ''}".strip()
    if key == "Boundary Location":
        return ", ".join(x for x in v if x) or "a boundary"
    if key in ("Storage Area", "Connection"):
        return v[0]
    return BLOCKS[key] + ", ".join(x for x in (v if key == "Breach Loc" else v[:2]) if x and x not in ("True", "False"))


def _parts(text: str) -> Iterator[tuple[tuple, list[str]]]:
    """((the part of the file, the line's name, which one of several with that name there), its values)."""
    at, seen, times = "", Counter(), Counter()
    key, values, width = None, [], 8
    for row in text.splitlines():
        m = KEY.match(row)
        name = m[1].strip() if m else row.strip() if FLAG.match(row) else None
        if name is None:
            if key is not None and row.strip():
                values += _values(row, width)
            continue
        if key is not None:
            yield key, values
        value = m[2] if m else ""
        if name in BLOCKS:
            at = _place(name, value)
            times[at] += 1
            at += f" ({times[at]})" if times[at] > 1 else ""
            value = ",".join(value.split(",")[2:]) if name == "Type RM Length L Ch R" else value if name == "Breach Loc" else ""
        if name in FIRST:
            who, _, value = value.rpartition(",")
            here = ", ".join(x.strip() for x in who.split(",") if x.strip())
            key = (here, name, 0)
        else:
            key = (at, name, seen[at, name])
            seen[at, name] += 1
        width = 16 if name in WIDE else 8
        values = _values(value, 10 ** 6)
    if key is not None:
        yield key, values


def _moment(day: str, hour: str) -> str:
    """HEC-HMS writes midnight as 00:00 of one day or as 24:00 of the day before, as it likes."""
    with suppress(ValueError):
        h, m = map(int, hour.split(":"))
        return f"{datetime.strptime(day.strip(), '%d %B %Y') + timedelta(hours=h, minutes=m):%d %B %Y, %H:%M}"
    return f"{day}, {hour}"


def _hms_parts(text: str) -> Iterator[tuple[tuple, list[str]]]:
    """The same for a file of HEC-HMS: a part begins at the margin, its lines are indented, and one with several values of a kind names each."""
    at, seen, days = "", Counter(), {}
    for row in text.splitlines():
        m = HMS_KEY.match(row)
        if m is None or not m[2].strip():
            continue
        name, value = m[2].strip(), (m[3] or "").strip()
        if not m[1]:
            at = "" if name == "End" else f"{name} {value}".strip()
            if at:
                yield (at, name, 0), []
            continue
        if name in ("Start Date", "End Date"):
            days[name[:-5]] = value  # its time is in the next line
            continue
        if name in ("Start Time", "End Time"):
            day, _, hour = value.rpartition(", ")
            value = _moment(day or days.get(name[:-5], ""), hour)
        yield (at, name, seen[at, name]), [value]
        seen[at, name] += 1


def _same(a: str, b: str) -> bool:
    if a == b:
        return True
    try:
        x, y = float(a or 0), float(b or 0)
    except ValueError:
        return a.lower() == b.lower()
    return abs(x - y) <= SAME * max(abs(x), abs(y), 1e-6)


def _alike(a: list[str], b: list[str]) -> bool:
    while a and a[-1] in ("", "0"):
        a = a[:-1]
    while b and b[-1] in ("", "0"):
        b = b[:-1]
    return len(a) == len(b) and all(map(_same, a, b))


def _short(x: str) -> str:
    with suppress(ValueError):
        return f"{float(x):.7g}" if x else "nothing"
    return x


def _from_to(a: list[str], b: list[str], parts: tuple = ()) -> str:
    if len(a) != len(b):
        return f"{len(b):,} values instead of {len(a):,}" if max(len(a), len(b)) > 4 else f"{', '.join(b) or 'nothing'} instead of {', '.join(a) or 'nothing'}"
    off = [i for i in range(len(a)) if not _same(a[i], b[i])]
    if len(off) <= 3 or parts:
        return ", ".join(f"{parts[i] + ' ' if i < len(parts) else ''}{_short(b[i])} instead of {_short(a[i])}" for i in off)
    ratio = {round(float(b[i]) / float(a[i]), 3) for i in off if re.fullmatch(r"[-+.\deE]+", a[i]) and re.fullmatch(r"[-+.\deE]+", b[i]) and float(a[i])}
    return f"{len(off):,} of {len(a):,} values, all {ratio.pop():g} times what they were" if len(ratio) == 1 else f"{len(off):,} of {len(a):,} values"


def differences(was: str, now: str, hms: bool = False) -> list[tuple[str, str, str]]:
    """(place, what, from what to what) of everything in which one file differs from the other and that can change a flood."""
    if hms:
        a, b = dict(_hms_parts(was)), dict(_hms_parts(now))
        out = [(at, "", "is gone") for at in dict.fromkeys(k[0] for k in a) if at not in {k[0] for k in b}] + [(at, "", "is new") for at in dict.fromkeys(k[0] for k in b) if at not in {k[0] for k in a}]
        here = {k[0] for k in a} & {k[0] for k in b}
        return out + [(k[0], k[1], _from_to(a.get(k, [""]), b.get(k, [""]))) for k in dict.fromkeys((*a, *b)) if k[0] in here and not HMS_QUIET.match(k[1]) and not _alike(a.get(k, [""]), b.get(k, [""]))]
    a, b = dict(_parts(was)), dict(_parts(now))
    here, there = {k[0] for k in a}, {k[0] for k in b}
    out = [(at, "", "is gone") for at in dict.fromkeys(k[0] for k in a) if at not in there]
    out += [(at, "", "is new") for at in dict.fromkeys(k[0] for k in b) if at not in here]
    for k, v in a.items():
        at, name, _ = k
        if at not in there or QUIET.match(name):
            continue
        if k in b:
            if not _alike(v, b[k]):
                out.append((at, NAMES.get(name, f'"{name}"'), _from_to(v, b[k], PARTS.get(name, ()))))
        elif name in NAMES and any(x not in ("", "0") for x in v):
            out.append((at, NAMES.get(name, f'"{name}"'), "is gone"))
    out += [(k[0], NAMES.get(k[1], f'"{k[1]}"'), "is new") for k, v in b.items() if k not in a and k[0] in here and ADDED.match(k[1]) and any(x not in ("", "0") for x in v)]
    given = {k[0] for k, v in b.items() if k[1] == CURVES and v[:1] not in ([], [""], ["0"])}  # with its table in the file HEC-RAS does not work out that structure again (road_tables.without_wrong)
    return out + [(at, "the table", "still the one in the file, so HEC-RAS did not see the other changes there. Switch HTAB Curves off in its Bridge and Culvert editor")
                  for at in dict.fromkeys(at for at, what, _ in out if at in given and what not in (NAMES[CURVES], "the table"))]


def _in_words(file: str, found: list[tuple[str, str, str]]) -> list[str]:
    """One line for each kind of change in a file, however many cross sections have it."""
    kinds: dict[tuple[str, bool], list[tuple[str, str]]] = {}
    for at, what, how in found:
        kinds.setdefault((what, how in ("is gone", "is new")), []).append((at, how))
    out = []
    for (what, _), places in kinds.items():
        at, how = places[0]
        more = len({p for p, _ in places}) - 1
        where = f"{what} of {at}" if what and at else what or at
        out.append(f"{file}: {where} ({how})" + (f", and the same at {more} more place{'s' if more > 1 else ''}" if more else ""))
    return out


# ------------------------------------------------------------------ then and now


def _stale(model: Path, out: Changed) -> list[int]:
    """The plans that take one of the changed files, or the changed land cover, and still have the results of before."""
    got = []
    for f in sorted(model.glob("*.p[0-9][0-9]")):
        text = f.read_bytes().decode("latin-1")
        takes = [f, *(f.with_suffix(f".{x}") for x in re.findall(r"^(?:Geom|Flow) File=(\w+)", text, re.M))]
        cover = ras_cover.FOLDER in out.files and any(x.is_file() and ras_files.BY_COVER in x.read_bytes().decode("latin-1") for x in takes[1:])
        if (cover or any(x.name in out.files for x in takes)) and int(f.suffix[2:]) not in out.plans:
            got.append(int(f.suffix[2:]))
    return got


def changed(model: Path, ever: bool = False) -> Changed:
    """What was changed in the model of this folder since OpenEAP read its results, or since the EAP took what somebody had changed. ever: every difference from OpenEAP's own model, also what was taken.
    Empty where nothing was changed, or where nothing is known."""
    model, out, all_ = Path(model), Changed(), _read(model)
    taken = {n.removeprefix(TAKEN): x for n, x in all_.items() if n.startswith(TAKEN)}
    base = taken if taken and not ever else {n: x for n, x in all_.items() if not n.startswith(TAKEN)}
    try:
        then = json.loads(base.pop(HERE))
    except (KeyError, ValueError):
        return out
    base.pop(MADE, None)
    was = {n: x.decode("latin-1") for n, x in base.items()}
    late = []
    for name, text in was.items():
        f = model / name
        if not f.is_file():
            continue  # HEC-RAS says so itself when it is missed
        now = f.read_bytes().decode("latin-1")
        found = _in_words(name, differences(text, now, bool(HMS.search(name)))) if now != text else []
        if found:
            out.lines += found
            out.files.append(name)
            late.append(f.stat().st_mtime)
    if then.get("cover") and (c := _cover(model)) and c != then["cover"]:
        out.lines.append(f"{ras_cover.FOLDER}: the map of the land cover, or its Manning's n")
        out.files.append(ras_cover.FOLDER)
        late += [f.stat().st_mtime for f in (model / ras_cover.FOLDER).glob("*.hdf")]
    for name, window in then["results"].items():
        f = model / name
        if f.is_file() and (w := _window(f)) != window and w:
            out.plans.append(int(name[-6:-4]) if name.endswith(".hdf") else 1)
            late.append(f.stat().st_mtime)
    if out.lines and late:
        out.when = datetime.fromtimestamp(max(late))
        out.stale = _stale(model, out)
    return out


def aside(model: Path) -> Optional[Path]:
    """Before OpenEAP writes its model again: a model that somebody changed goes into a folder of its own, whole, so that HEC-RAS can still open it. Returns that folder. The floods that OpenEAP has finished
    stay with OpenEAP's model. What OpenEAP writes from here on is no change by hand, also where its run is cut off."""
    model = Path(model)
    c = changed(model, ever=True)
    if not c:
        with suppress(OSError):
            (model / KEPT).unlink(missing_ok=True)
        return None
    to = model.with_name(f"{model.name}_changed_{c.when or datetime.now():%Y-%m-%d_%H%M}")
    n = 2
    while to.exists():
        to, n = to.with_name(f"{to.name.split('__')[0]}__{n}"), n + 1
    try:
        model.rename(to)
    except OSError as e:
        from .hms_model import HecError

        hms = any(model.glob("*.hms"))
        raise HecError(f"Somebody changed the {'HEC-HMS' if hms else 'HEC-RAS'} model since OpenEAP's last run, and OpenEAP can't put it aside before it writes its own: a program has the folder or a file in it "
                       f"open. Close {'HEC-HMS' if hms else 'HEC-RAS and its RAS Mapper'}, then run again. ({e})") from None
    model.mkdir()
    with suppress(OSError):
        (to / KEPT).unlink()
        if (to / kept_runs.FOLDER).is_dir():
            (to / kept_runs.FOLDER).rename(model / kept_runs.FOLDER)
    f = model / kept_runs.FOLDER / kept_runs.HERE
    if read_kept(f, None) is not None:
        f.unlink()  # the results beside the plans are no longer there
    return to


__all__ = ["Changed", "aside", "changed", "differences", "keep", "made_from", "mark", "take"]
