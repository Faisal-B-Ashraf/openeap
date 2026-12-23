# Runs inside HEC-HMS (Jython 2.7), started by openeap/hec/hms_model.py. Not a module of the Python package.
# Writes the rainfall and the reservoir curves to the project's DSS file, computes the runs, and exports the results.
import json
import os
import traceback

import jarray
from hec.heclib.dss import HecDss
from hec.heclib.util import HecTime
from hec.io import PairedDataContainer, TimeSeriesContainer
from hms.model import JythonHms
from java.lang import Double
from java.lang.reflect import Array

spec = json.load(open(SPEC_FILE))  # noqa: F821 (SPEC_FILE is set on the first line of the script that OpenEAP writes)
folder = spec["folder"]
report = {"runs": {}, "error": None}


def curve(y):
    g = Array.newInstance(Double.TYPE, jarray.array([1, len(y)], "i"))
    for i in range(len(y)):
        g[0][i] = y[i]
    return g


def write_inputs():
    dss = HecDss.open(os.path.join(folder, spec["dss"]))
    start = HecTime(spec["start_date"], spec["start_time"]).value()
    for r in spec["rain"]:
        t = TimeSeriesContainer()
        t.fullName = r["path"]
        t.interval = spec["dt_min"]
        t.times = [start + spec["dt_min"] * (i + 1) for i in range(len(r["values"]))]
        t.values = r["values"]
        t.numberValues = len(r["values"])
        t.units = "IN"
        t.type = "PER-CUM"
        dss.put(t)
    for c in spec["curves"]:
        p = PairedDataContainer()
        p.fullName = c["path"]
        p.xOrdinates = c["x"]
        p.yOrdinates = curve(c["y"])
        p.numberCurves = 1
        p.numberOrdinates = len(c["x"])
        p.xunits, p.yunits = c["units"]
        p.xparameter, p.yparameter = c["names"]
        p.xtype = p.ytype = "UNT"
        dss.put(p)
    dss.done()
    return start


def export(run, start):
    dss = HecDss.open(os.path.join(folder, run["dss"]))
    out = {}
    for col in run["columns"]:
        path = "//%s/%s//%s/RUN:%s/" % (col["element"], col["parameter"], spec["dss_interval"], run["name"])
        t = dss.get(path, True)
        if t is None or t.times is None:
            raise ValueError("HEC-HMS wrote no results at " + path)
        out[col["key"]] = {"hr": [(m - start) / 60.0 for m in t.times], "values": list(t.values), "units": str(t.units)}
    dss.done()
    f = open(os.path.join(folder, run["out"]), "w")
    json.dump(out, f)
    f.close()


try:
    t0 = write_inputs()
    JythonHms.OpenProject(spec["name"], folder)
    for run in spec["runs"]:
        try:
            JythonHms.ComputeRun(run["name"])
            export(run, t0)
            report["runs"][run["name"]] = "ok"
        except:  # noqa: E722 (Java exceptions are not Python ones)
            report["runs"][run["name"]] = traceback.format_exc()
except:  # noqa: E722
    report["error"] = traceback.format_exc()
f = open(os.path.join(folder, spec["report"]), "w")
json.dump(report, f)
f.close()
JythonHms.Exit(0)
