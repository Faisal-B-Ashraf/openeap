# Runs inside HEC-HMS (Jython 2.7), started by openeap/hec/hms_read.py on a copy of somebody's project. Not a module of the Python package.
# Computes one run and exports its results, the tables of its reservoirs and reaches, and what the rain gages hold.
import json
import os
import traceback

from hec.heclib.dss import HecDss
from hec.heclib.util import HecTime
from hms.model import JythonHms

spec = json.load(open(SPEC_FILE))  # noqa: F821 (SPEC_FILE is set on the first line of the script that OpenEAP writes)
WANTED = ("FLOW", "FLOW-COMBINE", "FLOW-BASE", "FLOW-UNIT GRAPH", "PRECIP-INC", "PRECIP-LOSS", "PRECIP-EXCESS", "ELEVATION", "STORAGE")
report = {"error": None, "series": [], "tables": {}, "rain": {}, "unread": []}


def place(name):
    # a file of the project, named from its folder or by its whole path
    name = name.replace("\\", os.sep).replace("/", os.sep)
    return name if os.path.isabs(name) else os.path.join(spec["folder"], name)


def results(begin):
    dss = HecDss.open(place(spec["dss"]))
    run, seen = ("RUN:" + spec["run"]).upper(), {}
    for p in dss.getPathnameList():
        a = str(p).split("/")
        if len(a) == 8 and a[6].upper() == run and a[3].upper() in WANTED:
            seen[(a[1], a[2], a[3], a[4] if a[4] == "TS-PATTERN" else "", a[5], a[6])] = 1  # a unit hydrograph is a pattern without a date
    for (a, b, c, d, e, f) in sorted(seen):
        path = "/%s/%s/%s/%s/%s/%s/" % (a, b, c, d, e, f)
        t = d and dss.get(path) or dss.get(path, True)
        if t is None or t.times is None:
            continue
        report["series"].append({"element": b, "what": c.upper(), "units": str(t.units), "hr": [(m - begin) / 60.0 for m in t.times], "values": list(t.values)})
    dss.done()


def tables():
    for name, (file, path) in spec["tables"].items():
        if not os.path.exists(place(file)):
            continue
        dss = HecDss.open(place(file))
        try:
            p = dss.get(path)
            if p is not None and p.xOrdinates is not None:
                report["tables"][name] = {"x": list(p.xOrdinates), "y": list(p.yOrdinates[0]), "units": [str(p.xunits), str(p.yunits)]}
        except:  # noqa: E722 (Java exceptions are not Python ones)
            report["unread"].append(name + ": " + traceback.format_exc())
        dss.done()


def gages(begin, end):
    for name, (file, path) in spec["gages"].items():
        if not os.path.exists(place(file)):
            continue
        dss = HecDss.open(place(file))
        try:
            a = path.split("/")
            t = dss.get("/".join(a[:4] + [""] + a[5:]), True)
            if t is not None and t.times is not None and "CUM" not in a[3].upper():
                wet = [(m, v) for (m, v) in zip(t.times, t.values) if 0 < v < 1e30]
                if wet:
                    a, b = max(begin, wet[0][0]), min(end, wet[-1][0])
                    known = len([1 for (m, v) in zip(t.times, t.values) if a < m <= b and 0 <= v < 1e30])
                    steps = [q[1] - p[1] for (p, q) in zip(wet, wet[1:])]
                    report["rain"][name] = {"step_min": t.interval, "units": str(t.units), "total": sum([v for (_, v) in wet]), "within": sum([v for (m, v) in wet if begin < m <= end]),
                                            "beside": sum([v for (m, v) in wet if begin - 1440 < m <= begin or end < m <= end + 1440]),
                                            "hours": (wet[-1][0] - wet[0][0]) / 60.0, "gaps": max(int((b - a) / max(t.interval, 1)) - known, 0),
                                            "last": wet[-1][1], "rises": len([1 for x in steps if x > 1e-6]), "falls": len([1 for x in steps if x < -1e-6])}
        except:  # noqa: E722
            report["unread"].append(name + ": " + traceback.format_exc())
        dss.done()


begin, end = HecTime(*spec["begin"]).value(), HecTime(*spec["end"]).value()
try:
    JythonHms.OpenProject(spec["name"], spec["folder"])
    JythonHms.ComputeRun(spec["run"])
    results(begin)
except:  # noqa: E722
    report["error"] = traceback.format_exc()
for look, times in ((tables, ()), (gages, (begin, end))):  # also when HEC-HMS stopped: the reason may stand in them
    try:
        look(*times)
    except:  # noqa: E722
        report["unread"].append(traceback.format_exc())
f = open(spec["out"], "w")
json.dump(report, f)
f.close()
JythonHms.Exit(0)
