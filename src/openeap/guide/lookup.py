"""Run the official-source research on a draft that may still be incomplete."""

from __future__ import annotations

from typing import Callable

from .engine import Draft


def run_research(draft: Draft, http=None, printer: Callable[[str], None] = print, only=None):
    """Query NID, USGS NLDI, 3DEP and FEMA NFHL for the dam location and save the cited facts.
    Needs only the dam name and location; the more of the project is filled in, the more it checks.
    only: the names of the steps to run (collect.FLOOD_STEPS after a cascade decision)."""
    from ..project import CascadeDam, Dam, DownstreamStructure, Project, ProjectMeta
    from ..research.collect import collect, derive_proposals
    from ..research.evidence import EvidenceLog
    from . import place

    dam = dict(draft.data.get("dam") or {})
    if dam.get("latitude") is None or dam.get("longitude") is None:
        raise ValueError("The dam location (latitude and longitude) is needed before looking anything up.")
    proj, _ = draft.validate()
    if proj is None:
        d = Dam.model_construct(**{"crest_length_ft": 500.0, "streambed_elev_ft": 0.0, "name": "dam", "nid_id": None,
                                   "normal_pool_elev_ft": None, **dam})
        ds = []
        for x in draft.data.get("downstream") or []:
            try:
                ds.append(DownstreamStructure(**x))
            except Exception:
                pass
        proj = Project.model_construct(project=ProjectMeta(name=(draft.data.get("project") or {}).get("name", "draft")),
                                       dam=d, downstream=ds, research_dir=draft.data.get("research_dir", "research"),
                                       datum_offset_ft=draft.data.get("datum_offset_ft"),
                                       downstream_dams_reviewed=draft.data.get("downstream_dams_reviewed"),
                                       cascade_dams={k: CascadeDam(**v) for k, v in
                                                     (draft.data.get("cascade_dams") or {}).items()})
        complete = False
    else:
        complete = True
    ev = EvidenceLog.load(draft.root / draft.data.get("research_dir", "research") / "facts.json")
    collect(proj, ev, http, printer=printer, only=only, move=True)
    line = place.settle(draft, ev)
    if line:
        printer(f"  → {line}")
        if draft.path:
            draft.save()
    if place.question(draft, ev):
        try:
            place.picture(draft, ev, http and http.get_bytes)
        except Exception as e:  # noqa: BLE001 - the question can be answered without it
            printer(f"  ! No aerial photo of the places: {type(e).__name__}: {e}")
    if complete:
        derive_proposals(proj, ev)
    ev.save()
    return ev
