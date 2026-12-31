"""OpenEAP looks for FEMA's own HEC-RAS model of the river below the dam by itself, and finds out whether it is the one behind FEMA's published levels.

find() searches FEMA's Engineering Library (research/fema_library.py). Several files can be of the same river: older studies, drafts, a part of it. So FEMA's 100-year flow goes through the sections and bridges
of each of them in HEC-RAS, and the levels are held against those of FEMA's flood map, section by section (fema_check.run_1d). Nothing in the project changes by that. take() puts the file that gives FEMA's
levels into the project, once the user has said yes: the sections, bridges and roughness of the breach floods are FEMA's then, from FEMA's first section on.

first() does both before the first HEC-RAS run of a project, so that nobody has to know that such a model exists. The HEC-RAS list says so beforehand, and there the user can say no (river_model)."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

from ..progress import of as progress_of
from ..research import fema_library as L
from . import fema_check, fema_study, ras_model, survey, their_model
from . import ras_settings as RS
from .hms_model import HecError
from .ras_scene import FT_PER_MI, Reach, folder, projection

FOLDER, FOUND, SOURCE = "fema_library", "found.json", "source.json"
TRIES = 6  # so many choices of files go through HEC-RAS at most
SHARED = 0.1  # files that cover more than this part of each other's river are two versions of it, not two parts
ON_IT_MI = 0.25  # a file that begins closer to the end of this project's model than this, or past it, has nothing to compare there
STEP, TAKES_S = "fema", 300.0  # the search as a step of a run (timing), and how long it takes: 2 to 10 minutes
FAILED = "fema_search"  # Run.cache: why a search did not work
REQUEST = "https://www.fema.gov/sites/default/files/documents/fema_flood-insurance-study-data-request-form.pdf"


def study_below(run, say: Callable[[str], None] = lambda s: None, http=None) -> tuple[fema_check.Study, list[fema_check.County]]:
    """FEMA's cross sections and levels on the river below the dam, out of the flood maps in force, and the counties that they come from."""
    along = fema_check.counties(fema_check.from_the_dam(run), float(RS.ras(run).values()["length_mi"]), http)
    return fema_check.levels(run, along, say), along


def river_line(run) -> str:
    """A search holds for this river, however the model of it changes."""
    return ras_model.fingerprint([[round(float(c), 5) for c in p[:2]] for p in Reach.of(run).line])


def names(run, study: fema_check.Study) -> list[str]:
    """What the river is called: on FEMA's map, in the national inventory of dams and on the stream map."""
    ev = run.evidence()
    known = [*(x.stream for x in study.sections), str(run.project.dam.river or "")]
    if not any(L.core(n) for n in known):
        known += map(str, (ev.first("downstream.mainstem_names") if ev is not None else None) or [])
    return list(dict.fromkeys(n for n in known if n.strip()))


def find(run, prog, say: Callable[[str], None] = lambda s: None, http=None, lib: Optional[L.Library] = None) -> dict:
    """FEMA's model of the river below the dam. What was found is kept beside the project's HEC-RAS files (last), the project itself stays as it is.
    The library keeps its models by county. Where the river runs on into the next one, and FEMA has levels there that no model covers yet, the search goes on there."""
    line, epsg, at = fema_check.from_the_dam(run), int(RS.ras(run).values()["epsg"]), folder(run) / FOLDER
    at.mkdir(parents=True, exist_ok=True)
    for f in at.glob("*.?01"):
        f.unlink()
    d = {"river": river_line(run), "stream": "", "counties": [], "when": datetime.now().isoformat(timespec="minutes"), "studies": [], "files": 0, "left": 0, "lost": 0, "models": [], "tried": []}
    try:
        study, along = study_below(run, say, http)
    except fema_study.NoLevels as e:
        d["no_levels"] = str(e)
        (at / FOUND).write_text(json.dumps(d, indent=1), encoding="utf-8")
        return d
    d["stream"], lib, had, far = study.stream, lib or L.Library(say), set(), float(RS.ras(run).values()["length_mi"])
    for c in along:
        if c is not along[0] and not _open(line, study, epsg, d, c):
            continue
        if d["counties"]:
            say(f"The river runs on into another county {c.from_mi:.1f} miles below the dam, and FEMA has levels there. Looking for its model there, too")
        d["counties"].append(c.number)
        before = d["left"]
        for stage in L.STAGES:
            try:
                got = L.look(line, c.number, names(run, study), at, say, stage, lib, L.FIRST_MI + c.from_mi)
            except L.LibraryError as e:
                raise HecError(str(e)) from None
            if stage == L.STAGES[0]:
                d["studies"] += [{"case": x.case, "name": x.name, "date": x.date, "open": bool(x.details)} for x in got.studies]
            d["files"], d["left"], d["lost"] = d["files"] + got.files, before + got.left, d["lost"] + got.lost
            there = [m for m in got.models if hash(m.geometry) not in had]  # the study of a whole river stands under each of its counties
            had |= {hash(m.geometry) for m in there}
            new = [{**_kept(at, len(d["models"]) + i, m), "county": c.number} for i, m in enumerate(there, 1)]
            for m in new:
                if m["from_mi"] > far - ON_IT_MI:
                    m["why_not"] = f"the file begins {m['from_mi']:.1f} miles below the dam, and the HEC-RAS model of this project ends at mile {far:g}."
            d["models"] += new
            _try(run, study, prog, say, http, epsg, at, d, [m["n"] for m in new if not m["why_not"]])
            if (b := best(d)) is not None and b["validated"] and any(m["county"] == c.number for m in d["models"] if m["n"] in b["models"]):
                break
    (at / FOUND).write_text(json.dumps(d, indent=1), encoding="utf-8")
    study.save(at / "study.json")
    return d


def _open(line, study: fema_check.Study, epsg: int, d: dict, c: fema_check.County) -> bool:
    """Whether FEMA has levels on the river from this county on that the model found so far does not reach."""
    river = np.column_stack(projection(epsg).transform(*np.array([p[:2] for p in line], float).T))
    b = best(d)
    from_mi = max(c.from_mi, b["to_mi"] if b is not None and b["validated"] else 0.0)
    return any(q.s / FT_PER_MI > from_mi + 0.05 for q in fema_check.place(study, river, epsg))


def _kept(at: Path, n: int, m: L.Model) -> dict:
    """The files of a model on disk, in feet, and what is known about it."""
    geometry, flows, why = m.geometry, m.flows, "" if m.flows else "The library has no steady flow file with the 100-year flood for it."
    if m.metric and flows:
        try:
            geometry, flows = (x.encode("cp1252", "replace") for x in their_model.in_feet(m.geometry.decode("cp1252", "replace"), m.flows.decode("cp1252", "replace")))
        except HecError as e:
            flows, why = None, str(e)
    (at / f"{n}.g01").write_bytes(geometry)
    if flows:
        (at / f"{n}.f01").write_bytes(flows)
    return {"n": n, **{k: v for k, v in asdict(m).items() if k not in ("geometry", "flows")}, "flows": bool(flows), "why_not": why}


def choices(models: Sequence[dict], new: Sequence[int], right: Sequence[int] = ()) -> list[list[int]]:
    """The files that go through HEC-RAS together: one, and others that go on where it ends. One choice for each file, the longest first. right: those that have given FEMA's levels already, which go on before any other."""
    out: list[list[int]] = []
    ready = sorted((m for m in models if m["flows"] and not m.get("why_not")), key=lambda m: (m["n"] not in right, -m["sections"]))
    for first in (m for m in ready if m["n"] in new):
        have, got = [], []
        for m in [first, *(x for x in ready if x is not first)]:
            if sum(max(min(m["to_mi"], b) - max(m["from_mi"], a), 0.0) for a, b in have) <= SHARED * max(m["to_mi"] - m["from_mi"], 0.01):
                have.append((m["from_mi"], m["to_mi"]))
                got.append(m["n"])
        if sorted(got) not in [sorted(x) for x in out]:
            out.append(got)
    return out


def _try(run, study, prog, say, http, epsg: int, at: Path, d: dict, new: list[int]) -> None:
    """FEMA's 100-year flow through each choice of files, until one of them gives FEMA's levels. After one that meets the rule and misses a few levels, only another version of the whole stretch is worth a try."""
    limits = run.limits["fema_validation"]
    todo = choices(d["models"], new, b["models"] if (b := best(d)) is not None and b["validated"] else ())
    sections, i = {m["n"]: m["sections"] for m in d["models"]}, 0
    while i < min(len(todo), TRIES):
        pick, rows, i = todo[i], [], i + 1
        good = max((t["compared"] for t in d["tried"] if t["validated"]), default=0)
        if good and sum(sections[n] for n in pick) < max(fema_check.FEWEST, good / 2):
            continue
        first = next(m for m in d["models"] if m["n"] == pick[0])
        say(f"FEMA's model {i} of {min(len(todo), TRIES)}: {first['file'].split('/')[-1]}, {first['sections']} cross sections on this river from mile {first['from_mi']:.1f} to {first['to_mi']:.1f}")
        t = {"models": pick, "validated": False, "compared": 0, "within": 0, "from_mi": None, "to_mi": None, "worst": None, "error": ""}
        try:
            reaches, flows, t["models"] = _placed(run, study, epsg, [(n, at / f"{n}.g01", at / f"{n}.f01") for n in pick])
            end = max(m["to_mi"] for m in d["models"] if m["n"] in t["models"])  # below FEMA's last section our own would set the level
            res = fema_check.run_1d(run, study, prog, say, http, farthest_mi=min(float(RS.ras(run).values()["length_mi"]), end + 0.05), name=f"{FOLDER}/run", theirs=(reaches, flows))
            rows = [{k: x[k] for k in fema_check.KEPT if k in x} for x in res["table"] if x["counts"]]
            if rows:
                a = fema_check.Agreement(rows, limits)
                t |= {"validated": a.validated, "compared": len(rows), "within": sum(abs(x["diff_ft"]) <= a.match_ft for x in rows), "from_mi": min(x["river_mile"] for x in rows),
                      "to_mi": max(x["river_mile"] for x in rows), "worst": a.worst, "table": rows}
        except (HecError, ValueError, KeyError, IndexError, StopIteration) as e:  # a file that can't be read must not end the search
            t["error"] = str(e) if isinstance(e, HecError) else f"{type(e).__name__}: {e}"
            say(f"This file can't be compared with FEMA's levels: {t['error']}")
        d["tried"].append(t)
        if len(pick) > 1 and not t["validated"]:  # one of them can be right, and another one that goes on where it ends is not. Or that one is a larger river, whose flood stands back into a creek that FEMA computed without it
            own = {m["n"]: [x for x in rows if m["from_mi"] <= x["river_mile"] <= m["to_mi"]] for m in d["models"] if m["n"] in pick}
            todo[i:i] = [[n] for n in pick if [n] not in todo and (t["error"] or own[n] and (n == pick[0] or fema_check.Agreement(own[n], limits).validated))]
        if t["validated"] and t["within"] == t["compared"]:
            return


def _placed(run, study, epsg: int, files: Sequence[tuple[int, Path, Path]]) -> tuple[list, dict, list[int]]:
    """FEMA's reaches in the project's coordinates with their flows, without a change to the project, and which of the files they come from: one that only goes on where the first one ends is left out if it can't be read."""
    to, reach = projection(epsg), Reach.of(run)
    known = [np.column_stack(to.transform(*np.array(x.line, float)[:, :2].T)) for x in study.sections if len(x.line) > 1]
    river = np.column_stack(to.transform(*np.array([p[:2] for p in reach.line], float).T))
    out, flows, used = [], {}, []
    for n, g, f in files:
        try:
            reaches = their_model.read(g)
            mine = their_model.moved(reaches, their_model.coordinates(reaches, epsg, reach.line[len(reach.line) // 2][:2], known, river), epsg)
            flows |= their_model.discharges(f, mine)
        except (HecError, ValueError, KeyError, IndexError, StopIteration):
            if not used:
                raise
            continue
        out += mine
        used.append(n)
    return out, flows, used


def best(d: dict) -> Optional[dict]:
    """The choice of files that comes closest to FEMA's levels: the study's case number and name, the river, the paths in the library, how many of FEMA's sections were compared and how many of them lie within
    half a foot, from what mile to what mile, and the largest difference. None where no file could be compared."""
    done = [t for t in d["tried"] if t["compared"]]
    if not done:
        return None
    t = max(done, key=lambda t: (t["validated"], 2 * t["within"] - t["compared"] if t["validated"] else 0, t["compared"] >= fema_check.FEWEST, t["within"] / t["compared"], t["compared"]))
    of = [next(m for m in d["models"] if m["n"] == n) for n in t["models"]]
    each = {k: " and ".join(dict.fromkeys(m[k] for m in of)) for k in ("case", "study", "date")}  # files of two counties come from two studies
    return {**t, **each, "river": d["stream"], "files": [m["file"] for m in of], "sections": sum(m["sections"] for m in of)}


def last(run) -> Optional[dict]:
    """The last search on this river. None: never looked."""
    try:
        d = json.loads((folder(run) / FOLDER / FOUND).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return d if d.get("river") == river_line(run) else None


def kept_study(run) -> fema_check.Study:
    """FEMA's sections and levels as the last search has read them."""
    return fema_check.Study.load(folder(run) / FOLDER / "study.json")


def take(run) -> dict:
    """Put the model that the last search has found into the project. The user has said yes to it."""
    d = last(run)
    if d is None or (b := best(d)) is None:
        raise HecError("OpenEAP has found no FEMA model of this river that it could take.")
    at, reach = folder(run) / FOLDER, Reach.of(run)
    to = their_model.save(run, kept_study(run), [(at / f"{n}.g01", at / f"{n}.f01") for n in b["models"]], int(RS.ras(run).values()["epsg"]), reach.line[len(reach.line) // 2][:2])
    (to / SOURCE).write_text(json.dumps({**{k: v for k, v in b.items() if k != "table"}, "mark": their_model.kept(run)}, indent=1), encoding="utf-8")
    return b


def source(run) -> Optional[dict]:
    """Where the project's FEMA model comes from (best), if OpenEAP has found it. None: the project has none, or the user has given the files."""
    try:
        d = json.loads((folder(run) / their_model.FOLDER / SOURCE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return d if d.get("mark") == their_model.kept(run) else None


def with_its_own_lengths(run) -> dict[tuple, float]:
    """The levels that FEMA's 100-year flood had in the search, where the sections keep FEMA's lengths beside the channel, by section and published level. Empty where the project's model does not come out of a search."""
    d = last(run) if source(run) else None
    return {(x["xs"], x["fema_ft"]): x["model_ft"] for x in ((best(d) if d else None) or {}).get("table", [])}


def due(run) -> bool:
    """Whether the next HEC-RAS run begins with a search: the user lets such a model in, the project has none, and nobody has looked on this river yet."""
    return their_model.let_in(run) and not run.offline and not their_model.kept(run) and last(run) is None


def first(run, prog, say: Callable[[str], None] = lambda s: None, http=None) -> None:
    """The first step of a HEC-RAS run: look for FEMA's model where nobody has yet, and take it where it gives FEMA's published levels. In 1D the river is held against them again, as it is in the project then: that is what makes a
    model a validated one. The 2D model would need half an hour to two hours for it, so there it stays with the user. A search that does not work never stops the flood."""
    from . import level, timing

    if not their_model.let_in(run) or their_model.kept(run):
        return
    tell = lambda s: say(s)  # noqa: E731 (a Progress would take the steps of the comparisons for those of the run)
    try:
        if due(run):
            progress_of(say).start(STEP)
            find(run, prog, tell, http)
        if (d := last(run)) is None or (b := best(d)) is None or not b["validated"]:
            return
        one = RS.ras(run).values()["method"] == "1d"
        say(f"{named(b)} gives FEMA's published levels. " + (f"Its cross sections, bridges and roughness become part of this model. {timing.AGAIN}" if one else
            "Its channel with the roughness there, and its bridges, become part of this 2D model. A 1D model takes its cross sections whole and comes closer to FEMA's levels"))
        take(run)
        level.keep_whose(run, level.FEMAS)
        if one:
            fema_check.check(run, prog, tell, http=http, study=kept_study(run))
    except Exception as e:  # noqa: BLE001 (public services and files of strangers)
        why = str(e) if isinstance(e, HecError) else f"{type(e).__name__}: {e}"
        run.cache[FAILED] = f"OpenEAP wanted to look for FEMA's own HEC-RAS model of this river, and it did not work: {why.rstrip('.')}. " + (
            "FEMA's model is part of this project now, but nobody has held it against FEMA's levels again." if their_model.kept(run) else "It tries again at the next HEC-RAS run.")
        say(run.cache[FAILED])


def held(run) -> bool:
    """Whether the river, as it is in the project now, has been held against FEMA's levels."""
    return (d := fema_check.done(run)) is not None and not d["old"]


def again(run, prog, say: Callable[[str], None] = lambda s: None, http=None) -> None:
    """After floods for which OpenEAP had to compute the study's bridges or the ground beside its stream in another way (their_model.alone, calm), and which began with a river that was held against FEMA's levels: once more, as the
    river is in the model now. Else a validated model would not be one any more at the end of its run, and only through what OpenEAP did by itself. The same after an update, where an older OpenEAP had made the comparison."""
    if held(run) or not their_model.mark(run) or (v := RS.ras(run).values())["method"] != "1d":
        return
    say(("An older OpenEAP had compared this river with FEMA's published levels, and this one builds the model in another way. Holding it" if fema_check.by_an_older_one(run) else
         "OpenEAP had to change how HEC-RAS computes FEMA's cross sections in this flood. Holding them") + " against FEMA's published levels once more, as they are in the model now")
    try:
        fema_check.check(run, prog, lambda s: say(s), http=http, study=their_model.load(run, int(v["epsg"])).study)
    except Exception as e:  # noqa: BLE001 (the floods are there, and the results say that this comparison is old)
        say(f"That did not work: {(str(e) if isinstance(e, HecError) else f'{type(e).__name__}: {e}').rstrip('.')}. The results say that the comparison with FEMA's levels is from before that change")


def noted(run) -> list[str]:
    """What the notes of a run say about FEMA's model where the run is made without it."""
    if their_model.mark(run):
        return [run.cache[FAILED]] if FAILED in run.cache else []
    d, limits = last(run), run.limits["fema_validation"]
    if not their_model.let_in(run):
        there = "the project has" if their_model.kept(run) else "OpenEAP has found" if d and (b := best(d)) and b["validated"] else ""
        return [f"This model leaves out the HEC-RAS model of the river that {there}, because the HEC-RAS list says so. The river comes from the terrain."] if there else []
    if d is not None:
        return [in_words(d, limits)]
    return [run.cache[FAILED]] if FAILED in run.cache else ["OpenEAP ran without the internet, so it has not looked for FEMA's own HEC-RAS model of this river."] if run.offline else []


def on_the_list(run) -> str:
    """What the HEC-RAS list says beside the question whether such a model may come in."""
    from . import level

    limits, d = run.limits["fema_validation"], last(run)
    if their_model.kept(run):
        b = source(run)
        said = f"This project has {named(b)}." if b else "This project has the one that you gave." if level.whose(run) == level.YOURS else "This project has FEMA's."
        return said + (" You have also given surveyed cross sections, and only one of the two can make the river at the same place. With that model your survey counts only where the model has no cross sections. Without it the river comes from the terrain and "
                       "your survey, and the model's bridges and roughness are gone." if beside_a_survey(run) else "")
    if d is not None:
        return in_words(d, limits)
    if their_model.usual(run) == their_model.LEAVE:
        return "You have given surveyed cross sections of the river, and FEMA's would take their place, so OpenEAP does not look for FEMA's unless you say so here."
    if run.offline:
        return "OpenEAP works without the internet here, so it can't look for FEMA's."
    return (f"The next HEC-RAS run looks for FEMA's in FEMA's Engineering Library first, once, which usually takes 3 to 10 minutes. It takes the model only where FEMA's 100-year flow through it gives FEMA's levels: "
            f"at least {100 * limits['share_within']:.0f}% of FEMA's cross sections, and no fewer than {fema_check.FEWEST}, within {limits['wsel_diff_warn_ft']:g} ft.")


def which_way(run) -> str:
    """What the question "1D or 2D?" says about such a model: only 1D takes its cross sections whole (412: at the one dam compared in both, 40 of 41 of FEMA's levels matched in 1D and 7 of 41 in 2D)."""
    has = their_model.let_in(run) and their_model.kept(run)
    if not has and not due(run):
        return ""
    return (" This project has a HEC-RAS model of the river." if has else " FEMA has published its own HEC-RAS model for a few rivers, and the next run looks for one here."
            ) + " 1D takes its cross sections whole, and that is the way to a model that FEMA's levels confirm. 2D takes only its channel and its bridges."


def beside_a_survey(run) -> bool:
    """Whether the project has both a HEC-RAS model of the river and surveyed cross sections. Only one of them can make the river at the same place, and OpenEAP doesn't know which one is newer or better: the user says it."""
    return bool(their_model.kept(run)) and survey.path(run, run.project.models.ras) is not None


def named(b: dict) -> str:
    """The model in a few words, so that everybody can find it again."""
    return f"FEMA's HEC-RAS model of {b['river'] or 'this river'} (study {b['case']}, {b['study']}, {b['date']}, {' and '.join(f.rsplit('/', 1)[-1] for f in b['files'])})"


def in_words(d: dict, limits: dict) -> str:
    """What the search has found, for people."""
    if d.get("no_levels"):
        return d["no_levels"] + " OpenEAP takes FEMA's own HEC-RAS model only where it gives FEMA's levels, so it has not looked for one here."
    b, closed = best(d), sum(not x["open"] for x in d["studies"])
    where = "this county" if len(d.get("counties", ())) < 2 else f"these {len(d['counties'])} counties"
    ask = f" The library did not give {n:,} of the files that it lists, so another search at a later time can bring more." if (n := d.get("lost", 0)) else ""
    ask += f" FEMA gives {closed} more {'study' if closed == 1 else 'studies'} of {where} only on request, with a form: {REQUEST}" if closed else ""
    if b is not None:
        a = fema_check.Agreement(b["table"], limits)
        said = f"{named(b)} was found in FEMA's Engineering Library. FEMA's 100-year flow through it, from mile {b['from_mi']:.1f} to mile {b['to_mi']:.1f}, against FEMA's published levels: {a.in_words()}. " + (f"{off} " if (off := fema_check.other_flows(b["table"], b["validated"])) else "")
        if b["validated"]:
            return said + "So this is the model behind FEMA's levels, or one like it, and its sections, bridges and roughness can take the place of those from the lidar."
        if a.few:
            return said + f"That is too few of FEMA's sections to say that it is right: at least {fema_check.FEWEST} are needed." + ask
        return said + "So it is not the model behind the levels that are in force, and OpenEAP does not recommend it." + ask
    if d["models"]:
        why = next((t["error"] for t in d["tried"] if t["error"]), next((m["why_not"] for m in d["models"] if m["why_not"]), "none of FEMA's levels lies on its part of the river"))
        return f"FEMA's Engineering Library has {len(d['models'])} HEC-RAS {'file' if len(d['models']) == 1 else 'files'} with cross sections on this river, but none could be compared with FEMA's levels: {why.rstrip('.')}." + ask
    if not d["studies"]:
        return f"FEMA's Engineering Library has no hydraulic study of {where}."
    looked = f"none of the {d['files']} HEC-RAS files that OpenEAP looked at has cross sections on this river" if d["files"] else "it gave none of the HEC-RAS files that OpenEAP asked for" if d.get("lost") else "none of them has HEC-RAS files that everybody can download"
    more = f" {d['left']} more files were not looked at." if d["left"] else ""
    return f"FEMA's Engineering Library has {len(d['studies'])} hydraulic {'study' if len(d['studies']) == 1 else 'studies'} of {where}, but {looked}.{more}{ask}"
