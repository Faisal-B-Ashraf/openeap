"""The small sums of a dam-break study, worked out by formula and never by an AI model: computation interval, Courant number, distance between cross sections, weir and
gate flow, normal depth, breach size, lag, runoff and so on. The numbers are read from a question in plain words; each answer comes with its formula and where it is from.

    for r in worked("What interval for 100 ft cells at 20 ft/s?"): print(r.text)
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable, Optional

G = 32.174
ACRE = 43560.0

# ------------------------------------------------------------------ numbers and units in a sentence

NUM = r"(?<![\w.])(-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|-?\.\d+)(?!-?[dD]\b)"  # not the 2 of 2D
# pattern after the number -> (what it measures, factor to feet, seconds, cfs, acre-feet, square miles, ...)
UNITS: list[tuple[str, str, float]] = [
    (r"(?:ft3/s|ft\^3/s|cubic feet per second|cfs)\b", "flow", 1.0), (r"(?:m3/s|m\^3/s|cubic met(?:er|re)s per second|cms|cumecs)\b", "flow", 35.3147), (r"(?:mgd)\b", "flow", 1.54723),
    (r"(?:gpm|gallons per minute)\b", "flow", 0.00222801), (r"(?:ft/s|fps|feet per second|ft per second|ft per sec|feet/s|feet/sec|ft/sec)\b", "speed", 1.0),
    (r"(?:m/s|met(?:er|re)s per second)\b", "speed", 3.28084), (r"(?:mph|miles per hour)\b", "speed", 1.46667),
    (r"(?:ft/ft|foot per foot|feet per foot|m/m)", "slope", 1.0), (r"(?:ft/mi|ft/mile|feet per mile|ft per mile)\b", "slope", 1 / 5280.0), (r"(?:%|percent\b|pct\b)", "percent", 1.0),
    (r"(?:acre[- ]?f(?:ee|oo)?t|acre[- ]?ft|ac[- ]?ft|acft|af)\b", "volume", 1.0), (r"(?:cubic feet|cu\.? ?ft|ft3|ft\^3)\b", "volume", 1 / ACRE), (r"(?:cubic met(?:er|re)s|m3|m\^3)\b", "volume", 1 / 1233.48),
    (r"(?:million gallons|MG)\b", "volume", 3.06888), (r"(?:square miles?|sq\.? ?mi(?:les?)?\.?|mi2|mi\^2|sqmi)(?!\w)", "area", 1.0), (r"(?:acres?|ac)\b", "area", 1 / 640.0),
    (r"(?:square kilomet(?:er|re)s|km2|km\^2)\b", "area", 0.386102), (r"(?:square feet|sq\.? ?ft\.?|ft2|ft\^2)(?!\w)", "opening", 1.0),
    (r"(?:miles?|mi)\b", "length", 5280.0), (r"(?:kilomet(?:er|re)s?|km)\b", "length", 3280.84), (r"(?:feet|foot|ft\.?|')(?![\w/^])", "length", 1.0), (r"(?:yards?|yd)\b", "length", 3.0),
    (r"(?:inch(?:es)?|in\.?|\")(?=[\s,.;:?!)]|$)(?!\s+(?:the|a|an|my|this|our|hec|\d))", "inches", 1.0), (r"(?:met(?:er|re)s?|m)\b(?![/^])", "length", 3.28084), (r"(?:mm|millimet(?:er|re)s?)\b", "inches", 1 / 25.4),
    (r"(?:seconds?|secs?|s)\b", "time", 1.0), (r"(?:minutes?|mins?)\b", "time", 60.0), (r"(?:hours?|hrs?|h)\b", "time", 3600.0), (r"(?:days?)\b", "time", 86400.0), (r"(?:years?|yrs?|yr)\b", "years", 1.0),
]
SHOW = {"length": "ft", "speed": "ft/s", "flow": "cfs", "slope": "ft/ft", "percent": "%", "volume": "acre-ft", "area": "sq mi", "opening": "sq ft", "inches": "in", "time": "s", "years": "years", "plain": ""}


@dataclass(frozen=True)
class Quantity:
    value: float  # in the unit of SHOW
    kind: str
    at: int  # where in the text
    end: int
    said: str
    parts: tuple[int, ...] = ()  # of an opening of 5 x 8 ft: its two sides in the list


def quantities(text: str) -> list[Quantity]:
    """Every number of a sentence with what its unit says it measures. "10 x 12 ft" and "10 to 12 ft" give the unit to both, and "10 x 12 ft" is an opening of 120 sq ft too."""
    text = tidy(text)
    out: list[Quantity] = []
    found = list(re.finditer(NUM, text))
    for i, m in enumerate(found):
        rest, kind, factor, end = text[m.end():], "plain", 1.0, m.end()
        gap = re.match(r"[\s-]*", rest)
        for pat, k, f in UNITS:
            u = re.match(pat, rest[gap.end():], flags=re.I if len(pat) > 12 else 0) or re.match(pat, rest[gap.end():], flags=re.I)
            if u:
                kind, factor, end = k, f, m.end() + gap.end() + u.end()
                break
        if kind == "plain" and i + 1 < len(found) and re.fullmatch(r"\s*(?:x|by|to|and|or|-)\s*", text[m.end():found[i + 1].start()], flags=re.I):
            out.append(Quantity(float(m.group(1).replace(",", "")), "like next", m.start(), m.end(), m.group(0)))
            continue
        v = float(m.group(1).replace(",", ""))
        out.append(Quantity(v * factor, kind, m.start(), end, text[m.start():end].strip()))
        for j in range(len(out) - 2, -1, -1):
            if out[j].kind != "like next":
                break
            out[j] = Quantity(out[j].value * factor, kind, out[j].at, out[j].end, out[j].said)
    out = [q if q.kind != "like next" else Quantity(q.value, "plain", q.at, q.end, q.said) for q in out]
    for i, (a, b) in enumerate(zip(out[:-1], out[1:])):  # a gate of 5 x 8 ft is an opening of 40 square feet
        if a.kind == b.kind == "length" and re.fullmatch(r"\s*(?:x|by)\s*", text[a.end:b.at], flags=re.I):
            out.append(Quantity(a.value * b.value, "opening", a.at, b.end, text[a.at:b.end], (i, i + 1)))
    return out


def tidy(text: str) -> str:
    """5x8 or 5×8 with room around the sign, so that both numbers are seen."""
    return re.sub(r"(?<=\d)[ ]?[x×][ ]?(?=\d)", " x ", text)


# ------------------------------------------------------------------ the sums


@dataclass(frozen=True)
class Need:
    key: str
    label: str
    kind: str  # what it measures, see SHOW
    words: str  # what stands beside it in a sentence
    usual: Optional[float] = None  # taken when nobody says; the answer tells so
    also: tuple[tuple[str, float], ...] = ()  # other kinds that serve too: (kind, factor)
    low: float = 0.0
    high: float = math.inf


@dataclass(frozen=True)
class Sum:
    id: str
    title: str
    asks: str  # the question has this in it
    needs: tuple[Need, ...]
    does: Callable[..., list[tuple[str, float, str]]]
    how: str
    source: str
    fits: Optional[Callable[..., bool]] = None  # whether the values can belong together, None for one that the sentence does not give


@dataclass
class Worked:
    id: str
    title: str
    text: str  # the whole sum in words
    results: list[tuple[str, float, str]]
    given: dict[str, float]
    assumed: list[str] = field(default_factory=list)
    source: str = ""


def fmt(x: float) -> str:
    """A number as an engineer writes it: three figures, no exponents."""
    if x == 0 or not math.isfinite(x):
        return "0" if x == 0 else str(x)
    d = max(0, 2 - math.floor(math.log10(abs(x))))
    t = f"{round(x, d):,.{d}f}"
    return t.rstrip("0").rstrip(".") if "." in t else (f"{float(f'{x:.4g}'):,.0f}" if abs(x) >= 1000 else t)


def shown(x: float, kind: str) -> str:
    """A quantity with its unit, long times in minutes or hours and long ways in miles."""
    if kind == "time" and x >= 120:
        return f"{fmt(x / 3600)} hr" if x >= 7200 else f"{fmt(x / 60)} min"
    if kind == "length" and x >= 10560:
        return f"{fmt(x / 5280)} miles"
    return f"{fmt(x)}{'' if kind == 'percent' else ' '}{SHOW[kind]}".rstrip()


def _breach(volume, height, over) -> list[tuple[str, float, str]]:
    from ..breach import BreachInputs, froehlich_1995, froehlich_2008, macdonald_1984, peak_flow_regressions, von_thun_1990

    x = BreachInputs("overtopping" if over else "piping", height, height, volume, 1e6)
    out = []
    for name, f in (("Froehlich 2008", froehlich_2008), ("Froehlich 1995", froehlich_1995), ("MacDonald 1984", macdonald_1984), ("Von Thun 1990", von_thun_1990)):
        e = f(x)
        if e.bavg_ft:
            out.append((f"average breach width, by {name}", e.bavg_ft, "ft"))
        if e.tf_hr:
            out.append((f"time to form, by {name}", e.tf_hr, "hr"))
    names = {"froehlich_1995a": "Froehlich 1995", "macdonald_1984": "MacDonald 1984", "usbr_1982": "USBR 1982"}
    out += [(f"peak flow, by {names.get(k, k)}", v["qp_cfs"], "cfs") for k, v in peak_flow_regressions(x).items() if "qp_cfs" in v]
    return out


WALL = r"\b(?:concrete|masonry|stone|gravity|buttress|arch|rcc|timber|crib)\b"  # a dam that does not wash away


def _wall(height, length, kind) -> list[tuple[str, float, str]]:
    from ..breach import rigid

    e = rigid(kind, height, length)
    return [("average breach width", e.bavg_ft, "ft"), ("time to form", e.tf_hr, "hr"), ("largest flow through it", 3.1 * e.bavg_ft * height**1.5, "cfs")]


def _normal(q, width, slope, n, side) -> list[tuple[str, float, str]]:
    k = lambda y: 1.486 / n * (width * y + side * y * y) ** (5 / 3) / (width + 2 * y * math.sqrt(1 + side * side)) ** (2 / 3) * math.sqrt(slope)  # noqa: E731
    lo, hi = 0.0, 1.0
    while k(hi) < q and hi < 1e4:
        hi *= 2
    for _ in range(80):
        lo, hi = ((lo + hi) / 2, hi) if k((lo + hi) / 2) < q else (lo, (lo + hi) / 2)
    a, top = width * hi + side * hi * hi, width + 2 * side * hi
    return [("normal depth", hi, "ft"), ("velocity", q / a, "ft/s"), ("Froude number", q / a / math.sqrt(G * a / top), "")]


def _runoff(rain, cn, sqmi) -> list[tuple[str, float, str]]:
    s = 1000.0 / cn - 10.0
    q = max(rain - 0.2 * s, 0.0) ** 2 / (rain + 0.8 * s) if rain > 0.2 * s else 0.0
    return [("runoff", q, "in"), *([("volume", q / 12 * sqmi * 640, "acre-ft")] if sqmi else [])]


def _lag(length, cn, slope) -> list[tuple[str, float, str]]:
    from ..hydrology import lag_cn, scs_lag_hr

    lag = scs_lag_hr(length, cn, slope)
    return [("lag", lag, "hr"), ("lag in HEC-HMS", 60 * lag, "min"), ("time of concentration (lag / 0.6)", lag / 0.6, "hr"), *([("curve number in the equation", lag_cn(cn), "")] if lag_cn(cn) != cn else [])]


LEN, CELL = r"\b(?:long|length|wide|width|crest|weir|spillway|road|dam)\b", r"\b(?:cells?|mesh|grid|spacing|sections?|xs|dx|apart)\b"
SPEED = Need("speed", "speed of the water", "speed", r"\b(?:velocit\w+|speed|moves?|flows?|wave)\b", low=1e-3)
STEP = Need("step", "computation interval", "time", r"\b(?:step|interval|dt|time)\b", low=1e-3)
SIZE = Need("cell", "cell size or distance between sections", "length", CELL, low=1e-3)
HEIGHT = Need("height", "depth of water behind the dam", "length", r"\b(?:high|height|tall|deep|depth|dam)\b", low=1e-3)
VOLUME = Need("volume", "volume of the reservoir", "volume", r"\b(?:volume|storage|stor\w+|hold\w*|reservoir|lake|pond)\b", low=1e-6)
SLOPE = Need("slope", "slope", "slope", r"\b(?:slope|grade|steep\w*)\b", also=(("percent", 0.01), ("plain", 1.0)), low=1e-7, high=1.0)
WIDTH = Need("width", "width", "length", r"\b(?:wide|width|bottom)\b", low=1e-3)
FLOW = Need("flow", "flow", "flow", r"\b(?:flow|discharge|peak|q)\b", low=1e-6)
CN = Need("cn", "curve number", "plain", r"\b(?:curve numbers?|cn)\b", low=30, high=100)
N = Need("n", "Manning's n", "plain", r"(?:\bn\b|manning|roughness)", low=0.005, high=0.5)
COURANT = Need("courant", "Courant number", "plain", r"\bcourant\b", 1.0, low=0.01, high=10)

SUMS: tuple[Sum, ...] = (
    Sum("courant", "Courant number", r"courant", (SPEED, STEP, SIZE), lambda speed, step, cell: [("Courant number", speed * step / cell, "")], "velocity x interval / cell size",
        "HEC-RAS 2D User's Manual: Courant = V T / DX; at most 1 (largest 3) for the full momentum equations with the Eulerian-Lagrangian method, at most 1 for the Eulerian one, 2 (largest 5) for diffusion wave"),
    Sum("step", "Largest computation interval", r"\b(?:time ?step|step|interval|courant|dt)\b", (SIZE, SPEED, COURANT), lambda cell, speed, courant: [("computation interval at most", courant * cell / speed, "s")],
        "Courant number x cell size / velocity", "HEC-RAS 2D User's Manual, selecting an appropriate grid size and computational time step"),
    Sum("rise", "Largest computation interval from the flood's rise", r"\b(?:time of rise|rises? (?:in|over|within)|rising limb|tr)\b", (Need("rise", "time in which the flood rises", "time", r"\b(?:rises?|rising|rise)\b", low=1.0),),
        lambda rise: [("computation interval at most", rise / 20, "s")], "time of rise / 20", "HEC-RAS 1D Technical Reference Manual, computational time step"),
    Sum("samuels", "Distance between cross sections", r"\b(?:cross[- ]sections?|xs|samuels|spac\w+|sections?)\b", (Need("depth", "bankfull depth", "length", r"\b(?:deep|depth|bankfull|bank)\b", low=0.01), SLOPE),
        lambda depth, slope: [("distance between sections at most", 0.15 * depth / slope, "ft")], "0.15 x bankfull depth / bed slope (Samuels)", "HEC-RAS 1D Technical Reference Manual, performing a dam break study: cross section spacing"),
    Sum("weir", "Flow over a weir", r"\b(?:weir|spillway|crest|overtop\w*|over the (?:road|dam|top))\b",
        (Need("length", "length of the crest", "length", LEN, low=0.01), Need("head", "head over the crest", "length", r"\b(?:head|deep|depth|of water|water|over it|above it|over the (?:crest|top)|overtopp\w+(?: by)?|over by)\b", low=1e-3), Need("coef", "weir coefficient", "plain", r"\b(?:coefficient|c|cd)\b", 2.6, low=2.0, high=4.2)),
        lambda length, head, coef: [("flow", coef * length * head**1.5, "cfs")], "coefficient x length x head^1.5", "HEC-RAS 1D Technical Reference Manual, weir flow",
        lambda length, head, coef: length is None or head is None or head <= min(length, 60.0)),
    Sum("head", "Head that a weir needs", r"\b(?:head|how (?:high|deep)|depth)\b.*\b(?:weir|spillway|crest)\b|\b(?:weir|spillway|crest)\b.*\b(?:head|how (?:high|deep)|depth)\b",
        (FLOW, Need("length", "length of the crest", "length", LEN, low=0.01), Need("coef", "weir coefficient", "plain", r"\b(?:coefficient|c|cd)\b", 2.6, low=2.0, high=4.2)),
        lambda flow, length, coef: [("head over the crest", (flow / (coef * length)) ** (2 / 3), "ft")], "(flow / (coefficient x length))^(2/3)", "HEC-RAS 1D Technical Reference Manual, weir flow"),
    Sum("orifice", "Flow through a full opening", r"\b(?:orifice|gate|outlet|opening)\b",
        (Need("area", "area of the opening", "opening", r"\b(?:area|opening|gate)\b", low=1e-3), Need("head", "head over the middle of the opening", "length", r"\b(?:head|deep|depth|above|under)\b", low=1e-3),
         Need("coef", "orifice coefficient", "plain", r"\b(?:coefficient|c|cd)\b", 0.6, low=0.3, high=1.0)),
        lambda area, head, coef: [("flow", coef * area * math.sqrt(2 * G * head), "cfs")], "coefficient x area x (2 g x head)^0.5", "HEC-RAS 1D Technical Reference Manual, orifice flow"),
    Sum("normal", "Normal depth", r"\b(?:normal depth|how deep|depth|velocity)\b",
        (FLOW, WIDTH, SLOPE, N, Need("side", "side slope", "plain", r"\b(?:side slopes?|h:v|z)\b", 0.0, high=20)), lambda flow, width, slope, n, side: _normal(flow, width, slope, n, side),
        "Manning's equation, 1.486/n x area x (hydraulic radius)^(2/3) x slope^0.5", "HEC-RAS 1D Technical Reference Manual, Manning's equation"),
    Sum("critical", "Critical depth", r"\bcritical (?:depth|flow|velocity)\b", (FLOW, WIDTH), lambda flow, width: [("critical depth", ((flow / width) ** 2 / G) ** (1 / 3), "ft"), ("critical velocity", (G * flow / width) ** (1 / 3), "ft/s")],
        "((flow / width)^2 / g)^(1/3), for a rectangular section", "HEC-RAS 1D Technical Reference Manual, critical depth determination"),
    Sum("froude", "Froude number", r"\bfroude\b|\b(?:sub|super)critical\b", (SPEED, Need("depth", "depth of the water", "length", r"\b(?:deep|depth)\b", low=1e-3)), lambda speed, depth: [("Froude number", speed / math.sqrt(G * depth), "")],
        "velocity / (g x depth)^0.5", "HEC-RAS 1D Technical Reference Manual"),
    Sum("jarrett", "Least roughness of a steep stream", r"\b(?:jarrett|manning|roughness|n value|n)\b.*\b(?:steep|mountain|jarrett)\b|\b(?:steep|mountain|jarrett)\b.*\b(?:manning|roughness|n value|n)\b",
        (SLOPE, Need("radius", "hydraulic radius", "length", r"\b(?:radius|deep|depth)\b", low=0.05)), lambda slope, radius: [("Manning's n", 0.39 * slope**0.38 * radius**-0.16, "")], "0.39 x slope^0.38 x (hydraulic radius)^-0.16 (Jarrett)",
        "HEC-RAS 1D Technical Reference Manual, modeling steep streams"),
    Sum("breach", "Breach size and peak flow of an earthen dam", r"\bbreach\w*\b|\b(?:dam|embankment)\b.*\b(?:fail\w*|break\w*)\b|\bpeak\b.*\bdam\b", (VOLUME, HEIGHT), lambda volume, height, over=True: _breach(volume, height, over),
        "regression equations on dams that failed; they do not apply to concrete dams", "HEC-RAS 1D Technical Reference Manual, estimating dam breach parameters; Froehlich 1995 and 2008, MacDonald 1984, Von Thun 1990, USBR 1982"),
    Sum("wall", "Breach of a concrete, masonry or timber dam", WALL + r".*\b(?:breach\w*|fail\w*|break\w*|collaps\w*)\b|\b(?:breach\w*|fail\w*|break\w*|collaps\w*)\b.*" + WALL,
        (HEIGHT, Need("length", "length of the dam", "length", r"\b(?:long|length|crest)\b", low=5)), lambda height, length, kind="blocks": _wall(height, length, kind),
        "the wide, fast end of FERC's ranges: half the length of the dam, the whole dam for an arch, four times the height for a timber crib, all within 0.1 hour; 3.1 x width x head^1.5 with the reservoir still full",
        "FERC Engineering Guidelines Ch. 2, Appendix II-A; HEC-RAS Hydraulic Reference Manual, Estimating Breach Parameters"),
    Sum("opening", "Flow through a breach", r"\bbreach\w*\b.*\b(?:flow|discharge|pass\w*)\b|\b(?:flow|discharge)\b.*\bbreach\w*\b",
        (WIDTH, Need("head", "water over the bottom of the breach", "length", r"\b(?:head|deep|depth|over|above|water)\b", low=1e-3), Need("side", "side slope", "plain", r"\b(?:side slopes?|h:v|z)\b", 1.0, high=5)),
        lambda width, head, side: [("flow", 3.1 * width * head**1.5 + 2.45 * side * head**2.5, "cfs")], "3.1 x bottom width x head^1.5 + 2.45 x side slope x head^2.5, before the water below rises", "Fread 1988, the NWS DAMBRK model"),
    Sum("lag", "Lag of a watershed", r"\b(?:lag|time of concentration|tc)\b", (Need("length", "longest flow path", "length", r"\b(?:long|length|path)\b", low=10), CN, Need("slope", "average slope of the land", "percent", r"\b(?:slope|steep\w*)\b", also=(("slope", 100.0),), low=0.01, high=200)),
        lambda length, cn, slope: _lag(length, cn, slope), "length^0.8 x (1000/CN - 9)^0.7 / (1900 x slope^0.5), with CN from 50 to 95", "HEC-HMS Technical Reference Manual, SCS unit hydrograph; NRCS National Engineering Handbook, Part 630, Chapter 15"),
    Sum("tc", "Lag from the time of concentration", r"\b(?:lag|time of concentration|tc)\b", (Need("tc", "time of concentration", "time", r"\b(?:concentration|tc)\b", low=1),), lambda tc: [("lag", 0.6 * tc / 60, "min")], "0.6 x time of concentration",
        "HEC-HMS Technical Reference Manual, SCS unit hydrograph"),
    Sum("runoff", "Runoff by curve number", r"\b(?:runoff|curve number|cn|excess|loss\w*)\b", (Need("rain", "rainfall", "inches", r"\b(?:rain\w*|storm|precip\w*|falls?)\b", low=0.01), CN, Need("sqmi", "drainage area", "area", r".", 0.0)),
        lambda rain, cn, sqmi: _runoff(rain, cn, sqmi), "(P - 0.2 S)^2 / (P + 0.8 S), S = 1000/CN - 10", "HEC-HMS Technical Reference Manual, SCS curve number loss model"),
    Sum("volume", "Volume of a steady flow", r"\b(?:volume|acre|how much water)\b", (FLOW, Need("time", "time", "time", r".", low=1)), lambda flow, time: [("volume", flow * time / ACRE, "acre-ft")], "flow x time", "1 cfs for 24 hours is 1.98 acre-ft"),
    Sum("travel", "Travel time", r"\b(?:travel|arriv\w+|reach\w*|how (?:long|fast|soon)|get to)\b", (Need("distance", "distance", "length", r"\b(?:far|away|downstream|distance|below|miles?|long)\b", low=1), SPEED),
        lambda distance, speed: [("travel time", distance / speed / 60, "min")], "distance / velocity", "the front of a dam-break flood moves at about the water's own velocity, a small rise 1.5 times as fast"),
    Sum("chance", "Chance of a flood in a span of years", r"\b(?:chance|probab\w+|odds|risk|likely|likelihood)\b", (Need("period", "return period", "years", r"(?:-year|flood|storm|event|return)", low=1.01), Need("span", "span of years", "years", r"\b(?:in|over|within|next|during|life\w*)\b", low=1)),
        lambda period, span: [("chance", 100 * (1 - (1 - 1 / period) ** span), "%")], "1 - (1 - 1/T)^n", "USGS, floods and recurrence intervals"),
)
BY_ID = {s.id: s for s in SUMS}


FAR = 70.0  # the price of giving a number to a need whose words stand nowhere in the sentence, in letters
CLOSE = 3.0  # two ways of giving the numbers out that differ by no more than this are equally good


def fill(s: Sum, text: str, have: list[Quantity], known: Optional[dict[str, float]] = None) -> tuple[dict[str, float], list[Need], set[int]]:
    """What a sentence gives for the needs of a sum: (values by key, what is still missing, which quantities were used). The numbers go where the words of the needs stand nearest
    to them, all in all, and where the values can belong together. When two ways to give them out are equally good, none of the doubtful ones is taken."""
    price: list[dict[int, tuple[float, float]]] = []  # for every need: quantity -> (how far its words are, its value)
    for n in s.needs:
        row = {}
        for i, q in enumerate(have):
            f = 1.0 if q.kind == n.kind else next((f for k, f in n.also if k == q.kind), None)
            if f is None or not n.low <= q.value * f <= n.high:
                continue
            near = min((max(m.start() - q.end, q.at - m.end(), 0) + (3 if m.start() >= q.end else 0) for m in re.finditer(n.words, text, flags=re.I)), default=None)
            if n.kind == "plain" and (near is None or q.kind == "plain" and near > 25):
                continue
            if near is None and n.usual is not None and q.kind != n.kind:
                continue
            row[i] = (FAR if near is None else min(float(near), FAR - 1), q.value * f)
        price.append(row)
    ways: list[tuple[int, float, dict[str, float], set[int]]] = []

    def give(j: int, got: dict[str, float], used: set[int], cost: float) -> None:
        if j == len(s.needs):
            if s.fits is None or len(got) < 2 or s.fits(**{n.key: got.get(n.key) for n in s.needs}):
                ways.append((-len(got), cost, got, used))
            return
        for i, (c, v) in price[j].items():
            if not {i, *have[i].parts} & used:
                give(j + 1, {**got, s.needs[j].key: v}, used | {i, *have[i].parts}, cost + c)
        give(j + 1, got, used, cost)

    give(0, {}, set(), 0.0)
    ways.sort(key=lambda w: w[:2])
    _, cost, got, used = ways[0]
    for m, c, other, _ in ways[1:]:
        if m == ways[0][0] and c - cost <= CLOSE:
            got = {k: v for k, v in got.items() if other.get(k) == v}
    used = {k for i in used if any(price[j].get(i, (0, None))[1] == got.get(n.key) for j, n in enumerate(s.needs) if n.key in got) for k in (i, *have[i].parts)}
    for n in s.needs:
        if n.key not in got and known and known.get(f"{s.id}.{n.key}", known.get(n.key)) is not None:
            got[n.key] = float(known.get(f"{s.id}.{n.key}", known.get(n.key)))
    return got, [n for n in s.needs if n.key not in got and n.usual is None], used


def _time(hours: float) -> str:
    return shown(3600 * hours, "time") if hours >= 1 / 30 else f"{fmt(60 * hours)} min"


def _breach_said(r: dict, g: dict) -> str:
    by = {k: [(a.partition(", by ")[2], v) for a, v in r.items() if a.startswith(k)] for k in ("average breach width", "time to form", "peak flow")}
    span = lambda k, u: f"{fmt(min(v for _, v in by[k]))} to {fmt(max(v for _, v in by[k]))} {u}"  # noqa: E731
    each = lambda k, u: ", ".join(f"{m} {fmt(v)}" for m, v in by[k]) + f" {u}"  # noqa: E731
    return (f"The formulas give an average breach width of {span('average breach width', 'ft')}, {span('time to form', 'hours')} to form and a peak flow of {span('peak flow', 'cfs')}. One by one: width "
            f"{each('average breach width', 'ft')}; time {each('time to form', 'hours')}; peak {each('peak flow', 'cfs')}")


SAYS: dict[str, Callable[[dict, dict], str]] = {  # the answer as a sentence, from the results by name and what was given
    "courant": lambda r, g: f"The Courant number is {fmt(r['Courant number'])}",
    "step": lambda r, g: f"The computation interval should be at most {shown(r['computation interval at most'], 'time')}" + _offered(r["computation interval at most"]),
    "rise": lambda r, g: f"The computation interval should be at most {shown(r['computation interval at most'], 'time')}" + _offered(r["computation interval at most"]),
    "samuels": lambda r, g: f"Cross sections should stand at most {fmt(r['distance between sections at most'])} ft apart",
    "weir": lambda r, g: f"About {fmt(r['flow'])} cfs flow over it",
    "head": lambda r, g: f"The water has to stand {fmt(r['head over the crest'])} ft above the crest",
    "orifice": lambda r, g: f"About {fmt(r['flow'])} cfs flow through it",
    "normal": lambda r, g: f"Normal depth is {fmt(r['normal depth'])} ft. The water moves at {fmt(r['velocity'])} ft/s, with a Froude number of {fmt(r['Froude number'])}",
    "critical": lambda r, g: f"Critical depth is {fmt(r['critical depth'])} ft, and the water moves at {fmt(r['critical velocity'])} ft/s there",
    "froude": lambda r, g: f"The Froude number is {fmt(r['Froude number'])}, so the flow is {'supercritical' if r['Froude number'] > 1 else 'subcritical'}",
    "jarrett": lambda r, g: f"Manning's n should be about {fmt(next(iter(r.values())))}",
    "breach": _breach_said,
    "wall": lambda r, g: f"No formula tells how much of such a dam goes. The wide end of FERC's ranges is a breach {fmt(r['average breach width'])} ft wide on average, open within {fmt(60 * r['time to form'])} minutes. At most "
                         f"{fmt(r['largest flow through it'])} cfs run through it while the reservoir is still full, less where it is small",
    "opening": lambda r, g: f"About {fmt(r['flow'])} cfs flow through the breach",
    "lag": lambda r, g: f"The lag is {_time(r['lag'])}, so {fmt(r['lag in HEC-HMS'])} minutes in HEC-HMS. The time of concentration is {_time(r['time of concentration (lag / 0.6)'])}"
                        + (f". The equation holds for curve numbers from 50 to 95, so {fmt(r['curve number in the equation'])} counts in it" if "curve number in the equation" in r else ""),
    "tc": lambda r, g: f"The lag is {fmt(r['lag'])} minutes",
    "runoff": lambda r, g: f"{fmt(r['runoff'])} of the {fmt(g['rain'])} inches run off" + (f", which is {fmt(r['volume'])} acre-ft" if "volume" in r else ""),
    "volume": lambda r, g: f"That is {fmt(r['volume'])} acre-ft",
    "travel": lambda r, g: f"The water takes about {_time(r['travel time'] / 60)}",
    "chance": lambda r, g: f"The chance is {fmt(r['chance'])}%",
}


def _offered(seconds: float) -> str:
    """The interval to choose in HEC-RAS, which offers only certain ones."""
    from ..hec.ras_settings import STEPS

    s = max((x for x in STEPS if x <= seconds * 1.0001), default=None)
    return f", so choose {fmt(s)} s in HEC-RAS" if s and abs(s - seconds) > 1e-6 * seconds else ""


def work(s: Sum, got: dict[str, float], **more) -> Worked:
    """One sum with all it needs. Raises ValueError where the numbers make no sense."""
    given = {n.key: got.get(n.key, n.usual) for n in s.needs}
    try:
        res = [(a, float(b), c) for a, b, c in s.does(**given, **more)]
    except (ZeroDivisionError, OverflowError, TypeError, ValueError) as e:
        raise ValueError(f"{s.title}: these numbers do not go together ({e})") from e
    if not res or any(isinstance(v, complex) or not math.isfinite(v) for _, v, _ in res):
        raise ValueError(f"{s.title}: these numbers do not go together")
    guess = [f"{n.label} {shown(n.usual, n.kind)}" for n in s.needs if n.key not in got and n.usual]
    said = ", ".join(f"{n.label} {shown(given[n.key], n.kind)}" for n in s.needs if n.key in got)
    return Worked(s.id, s.title, f"{SAYS[s.id]({a: v for a, v, _ in res}, given)}. Worked out from: {said}{'. OpenEAP took ' + ' and '.join(guess) + ', which you did not give' if guess else ''}. Formula: {s.how}.",
                  res, given, guess, s.source)


def worked(question: str, known: Optional[dict[str, float]] = None, most: int = 2) -> list[Worked]:
    """The sums that a question asks for and gives the numbers for. known: values of the model at hand, by the key of the need, for what the question leaves out."""
    question = tidy(question)
    have = quantities(question)
    if not have:
        return []
    found = []
    for k, s in enumerate(SUMS):
        if not re.search(s.asks, question, flags=re.I):
            continue
        got, missing, used = fill(s, question, have, known)
        if missing or not used:
            continue
        wall = re.search(WALL, question, flags=re.I)
        if s.id == "breach" and wall:  # its formulas come from banks of earth
            continue
        more = {"over": not re.search(r"\b(?:piping|sunny|internal erosion|seepage)\b", question, flags=re.I)} if s.id == "breach" else \
            {"kind": {"arch": "arch", "timber": "crib", "crib": "crib"}.get(wall.group(0).lower(), "blocks")} if s.id == "wall" else {}
        try:
            found.append((-len(used), k, work(s, got, **more), used))
        except ValueError:
            continue
    out: list[Worked] = []
    seen: list[set[int]] = []
    for _, _, w, used in sorted(found, key=lambda x: x[:2]):
        if len(out) < most and not any(used < u for u in seen):  # a sum that uses more of the numbers says what this one would
            out.append(w)
            seen.append(used)
    return out


def missing(question: str, known: Optional[dict[str, float]] = None) -> Optional[tuple[Sum, list[Need]]]:
    """A sum that the question asks for with most of the numbers but not all: what to ask the user for."""
    question = tidy(question)
    have = quantities(question)
    best = None
    for s in SUMS:
        if re.search(s.asks, question, flags=re.I):
            got, lack, used = fill(s, question, have, known)
            if lack and used and len(lack) <= len(used) and (best is None or len(used) > best[0]):
                best = (len(used), s, lack)
    return best[1:] if best else None
