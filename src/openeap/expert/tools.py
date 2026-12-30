"""What the helper can do beside answering: read the draft EAP, tell what the comparison with FEMA and the input tests have found, and offer to start them.

It works without an AI model, and nothing starts before the user says yes to what will run and for how long. A model of the river is called validated here only with the label of fema_check behind it."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .advisor import Reply, Source
from .library import words

DRAFT = "EAP_draft.md"
MODEL = r"(?:model|models|results?|floods?|river|runs?|levels?|simulation|hydraulics)"
GOOD = r"(?:good|right|correct|valid|validated|calibrated|accurate|reliable|trustworthy|ok|okay)(?! (?:now|here|there|where|before|after|above|below|at|away))"
FEMA = re.compile(rf"\b(?:compare|comparison|check|match\w*|agree\w*|hold up|against)\b.*\bfema|\bfema\b.*\b(?:compare|comparison|match\w*|agree\w*)\b"
                  rf"|\b(?:validate|validated|validation|trust|rely on)\b.*\b(?:my|our|this|the) (?:\w+ ){{0,2}}{MODEL}\b"
                  rf"|\b(?:is|are|was|were) (?:my|our|this|the|these) (?:\w+ ){{0,2}}{MODEL} (?:\w+ ){{0,2}}{GOOD}\b|\b(?:my|our|this|the) (?:\w+ ){{0,2}}{MODEL} (?:is|are) (?:\w+ )?(?:validated|calibrated)\b"
                  rf"|\bhow (?:good|accurate|reliable|right) (?:is|are) (?:my|our|this|the|these) (?:\w+ ){{0,2}}{MODEL}\b|\b(?:checks?|proves?|shows?) .*\b{MODEL} (?:is|are) {GOOD}\b", re.I)
INPUTS = re.compile(r"\b(?:which|what) (?:\w+ ){0,3}(?:inputs?|values?|variables?|settings?|parameters?|assumptions?) (?:\w+ ){0,3}(?:matter|change|move|affect|influence|drive|most|worth)|\bsensitivity\b|\bhow (?:sensitive|uncertain) (?:is|are) (?:my|our|this|the|these|it)\b"
                    r"|\b(?:find|get|suggest|give me) (?:\w+ ){0,2}better (?:values|inputs|numbers)|\b(?:optimi[sz]e|calibrate|tune|improve) (?:my |our |the |this )?(?:\w+ ){0,2}(?:inputs?|values?|variables?|model|parameters?|roughness)\b"
                    r"|\btest (?:my |our |the )?inputs\b|\bbetter data\b", re.I)
EAP = re.compile(r"\b(?:eap|emergency action plan|draft)\b.*\b(?:say|says|said|about|mention\w*|write|written|tell|tells|stand|stands|state|states)\b|\b(?:say|says|mention\w*|written|stands?|states?)\b.*\b(?:eap|emergency action plan|draft)\b", re.I)
HOW = re.compile(r"\bhow (?:do|does|can|to|should) |\bwhat (?:is|does|are) (?:a |an |the )?(?:sensitivity|calibration|validation|uncertainty)\b", re.I)  # a question about the method, for the manuals
EMPTY = {"eap", "emergency", "action", "plan", "draft", "say", "says", "said", "about", "mention", "mentions", "write", "written", "tell", "tells", "stand", "stands", "state", "states", "what", "does", "where", "my", "our"}
MOST = 4  # passages of the EAP in one answer


@dataclass
class Offer:
    """A run that starts after the user's yes."""
    key: str  # fema | inputs
    button: str
    ahead: str  # what will run and for how long
    command: str  # the same on the command line


def answer(question: str, run) -> Optional[Reply]:
    """The answer to a question that one of the tools is for, or None. run: the project, prepared."""
    if run is None or not (question := " ".join(question.split())) or len(question.split()) > 40:
        return None
    if EAP.search(question):
        return _eap(question, run)
    if HOW.search(question):
        return None
    if FEMA.search(question):
        return _fema(run)
    if INPUTS.search(question):
        return _inputs(run)
    return None


def start(offer: Offer, path: Path, outdir: Path) -> None:
    """After the user's yes."""
    from ..hec import session

    {"fema": session.start_fema, "inputs": session.start_inputs}[offer.key](path, outdir)


def _ran(run) -> bool:
    from ..hec import ras_model

    return (ras_model.results(run) / "profiles.csv").exists()


def _fema(run) -> Reply:
    from ..hec import fema_check, ras_settings
    from ..hec.hms_model import HecError

    limits = run.limits["fema_validation"]
    done = fema_check.done(run)
    rule = f"{fema_check.rule(limits)} The size and the time of the breach stay estimates."
    if done is None:
        text = f"Nobody has compared this model with FEMA's levels yet, so it is not validated. {rule}"
    else:
        good = fema_check.Agreement(done["table"], limits).validated and not done["old"]
        label = "This river model is validated against FEMA." if good else "This river model is not validated."
        text = " ".join(x for x in (label, "The model has changed since the last comparison." if done["old"] else "", fema_check.in_words(done, limits), rule) if x)
    try:
        two = ras_settings.ras(run).values()["method"] == "2d"
    except (HecError, ValueError, KeyError):
        two = False
    ahead = "FEMA's 100-year flow goes through the river of your model, with the dam intact and the roads open. " + ("In 1D and then in 2D, together half an hour to two hours." if two else "It takes a few minutes.")
    r = Reply(text, [Source("run", "The comparison with FEMA in this project", text)] if done else [], "yes")
    if _ran(run) and (done is None or done["old"]):
        r.offer = Offer("fema", "Compare with FEMA", ahead, "fema-check")
    return r


def _inputs(run) -> Reply:
    from ..hec import input_tests, session
    from ..hec.hms_model import HecError

    done, ahead = input_tests.done(run), ""
    try:
        ahead = session.ahead_of_inputs(run)
    except (HecError, ValueError, KeyError):
        pass
    if done is None:
        text = ("OpenEAP can find that out for your dam: it changes one input at a time to a low and a high value, runs the breach floods again and ranks the inputs by how far they move the water. "
                "That shows where better data is worth the work. It does not show which value is right: only a measured flood does that.")
    else:
        text = ("The model has changed since these tests.\n" if done["old"] else "") + input_tests.in_words(done) + "\nThis shows where better data is worth the work, not which value is right: only a measured flood does that."
    r = Reply(text, [Source("run", "The input tests in this project", text)] if done else [], "yes")
    if ahead and _ran(run) and (done is None or done["old"]):
        r.offer = Offer("inputs", "Test the inputs", ahead, "input-tests")
    return r


def passages(draft: str, asked: set[str]) -> list[tuple[str, str]]:
    """(heading, text) of the paragraphs, list items and table rows of the draft that hold all the words asked for."""
    out, heading, columns = [], "", []
    for line in draft.splitlines():
        s = line.strip()
        if s.startswith("#"):
            heading, columns = s.lstrip("# "), []
        elif s.startswith("|"):
            cells = [c.strip().replace("**", "") for c in s.strip("|").split("|")]
            if set("".join(cells)) <= set("-: "):
                continue
            if not columns:
                columns = cells
            elif asked <= set(re.findall(r"[a-z0-9]+", s.lower())):
                out.append((heading, "; ".join(f"{k}: {c}" if k else c for k, c in zip(columns, cells) if c)))
        else:
            columns = []
            if s and asked <= set(re.findall(r"[a-z0-9]+", s.lower())):
                out.append((heading, s.lstrip("-* ").replace("**", "")))
    return out


def _eap(question: str, run) -> Reply:
    f = Path(run.outdir) / DRAFT
    if not f.exists():
        return Reply("There is no draft EAP in this project yet. The page Run and review makes it.", [], "yes")
    asked = {w for w in re.findall(r"[a-z0-9]+", question.lower()) if w not in EMPTY and words(w)}
    if not asked:
        return Reply("Name the place, person or subject you are looking for, for example: What does the EAP say about Mill Road?", [], "partly")
    found = list(dict.fromkeys(passages(f.read_text(encoding="utf-8"), asked)))
    if not found:
        return Reply(f"The draft EAP has nothing with the words: {', '.join(sorted(asked))}.", [], "yes")
    text = "\n\n".join(f"{h}: {t}" if h else t for h, t in found[:MOST])
    more = f"\n\n{len(found) - MOST} more places in the draft have these words." if len(found) > MOST else ""
    return Reply(f"The draft EAP says:\n\n{text}{more}", [Source("run", "The draft EAP", text)], "yes")
