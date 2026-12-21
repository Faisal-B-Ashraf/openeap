# OpenEAP

**An open-source, validation-first agent that drafts dam Emergency Action Plans (EAPs) in FEMA P-64 format from public data, with a pass/fail gate at every stage and a Professional Engineer's sign-off on every judgment call.**

OpenEAP takes a dam from the National Inventory of Dams, pulls rainfall from NOAA Atlas 14, sizes the spillway design flood for the hazard class, computes breach parameters with four published methods, writes the HEC-HMS and HEC-RAS setup sheets, checks the HEC-RAS results you bring back, and assembles a draft EAP with notification flowcharts and inundation maps. A Claude agent drives the process and writes the plain-language parts. It cannot approve anything, and it cannot put a number in the EAP that is not in the calculation record.

> **Draft-only tool.** OpenEAP output is a draft for review by the engineer of record. Automated checks do not replace engineering judgment, and the worked example uses assumed and synthetic values.

<p align="center">
  <img src="docs/img/flowchart_level3.png" width="58%"/>
  <img src="docs/img/inundation_sdf.png" width="34%"/>
</p>

**No AI account needed for the engineering.** Calculations, gates, sign-offs, HEC setup sheets and the draft EAP all run as plain Python. The Claude agent is an optional add-on (`pip install openeap[agent]` plus your own Anthropic API key) that guides you through the stages and drafts plain-language narrative.

## Why it's built this way

"The AI writes an EAP" is not something a dam safety engineer should trust. A tool that **flags every number outside the published range, and makes a named PE approve each judgment** is. So OpenEAP is a fixed pipeline with gates, not a free-form chatbot:

```
intake ──▶ hydrology ──▶ breach ──▶ hydraulics ──▶ EAP
   │           │            │            │           │
  gate        gate         gate         gate        gate   (PASS / WARN / FAIL / SIGNOFF)
```

- **FAIL** blocks the next stage until the input or calculation is fixed.
- **WARN** and **SIGNOFF** need a named engineer's decision, stored in `signoffs.yaml`. An approval records the value it approved and goes stale if that value changes.
- **Every computed value** goes in `calc_record.json` with its method and reference (Froehlich 2008, FEMA P-94, NOAA Atlas 14, ...).
- **Number provenance:** any number in model-written narrative must trace to the calculation record or the inputs, or the EAP gate fails.

The full list of checks and their limits is in [docs/validation_checks.md](docs/validation_checks.md).

## What it does

| Stage | Computes | Checks (examples) |
|---|---|---|
| **Intake** | Dam data from the NID API; stage-storage fit; spillway rating | Hazard class sign-off, storage/area consistency, spillway capacity vs NID max discharge, which nearby dams are downstream |
| **Hydrology** | SDF by hazard class (FEMA P-94 default or your state's rule), Atlas 14 balanced storm or PMP, SCS CN runoff, SCS unit hydrograph, level-pool routing | Atlas 14 table sanity, PMP vs 1000-yr ratio, unit hydrograph volume, routing mass balance < 1%, overtopping |
| **Breach** | Froehlich (2008), Froehlich (1995), MacDonald & Langridge-Monopolis (1984), Von Thun & Gillette (1990); peak-flow regressions; a DAMBRK-style breach hydrograph for sunny-day and SDF failures | Width/height, side slope and formation time against FERC ranges (Wahl 1998), spread across methods, simulated peak vs regressions, PE selection |
| **Hydraulics** | Writes HEC-HMS and HEC-RAS setup sheets; imports your RAS results | Arrival order, attenuation, RAS peak vs screening peak, volume balance, inundation boundary present, every downstream location covered, incremental consequence vs hazard class |
| **EAP** | FEMA P-64 basic elements: notification flowcharts for Levels 1 to 3, purpose, project description, response process, responsibilities, preparedness, inundation maps, appendices (analysis summary, gate report with sign-offs, revision record, distribution, contact log) | Contact phones, 911 on Level 3, every section present, maps for each breach scenario, all upstream gates open, final PE approval |

HEC-HMS and HEC-RAS are free, but they run on the engineer's machine. OpenEAP prepares their inputs and checks their outputs ([results format](docs/ras_results_format.md)); it does not replace them.

## Quick start

```bash
pip install -e ".[ui,dev]"

# 1. Worked example (offline): Lake Needwood Dam, MD (NID MD00046)
cd examples/lake_needwood
openeap run project.yaml --offline              # stops at the first closed gate and says why
openeap review project.yaml --offline           # walk through WARN / SIGNOFF items and record decisions
openeap run project.yaml --offline --through eap # build everything to see the full draft, gates and all

# 2. Your own dam
openeap init --nid MD00046 -o mydam/project.yaml   # starter project from the public NID record
openeap run mydam/project.yaml                     # fetches NOAA Atlas 14 on first run

# 3. Optional Claude agent (drives the stages, asks you for each sign-off, writes the narrative)
pip install -e ".[agent]"
ant auth login            # or: export ANTHROPIC_API_KEY=...
openeap agent mydam/project.yaml

# 4. Web UI
openeap ui
```

Outputs land in `out/`: `EAP_draft.docx`, `EAP_draft.md`, `calc_record.json`, `gate_report.json`, `figures/`, routed and breach hydrographs, and `hec/` setup sheets.

## Worked example: Lake Needwood Dam

Lake Needwood is a 65 ft, high-hazard earthen flood-control dam on Rock Creek in Montgomery County, Maryland. Dam data come from the public NID record and rainfall from NOAA Atlas 14 Volume 2. The curve number, lag, PMP depth and spillway rating are **assumed**, the downstream locations and contacts are **placeholders**, and the hydraulic results are **synthetic** (each is flagged by a gate). This is a demonstration of the workflow, not an EAP for the dam, which has its own EAP maintained by the owner.

| Result | Value | Gate finding |
|---|---|---|
| SDF (high hazard, FEMA P-94 default) | PMF, 32 in PMP (illustrative) | SIGNOFF: confirm SDF rule and PMP source |
| Peak inflow / routed outflow | 39,130 / 35,094 cfs | PASS: mass balance error 0.0004% |
| Peak pool | 2.04 ft over the crest | WARN: spillway inadequate for the SDF; breach modeled as overtopping |
| SDF breach (Froehlich 2008) | avg width 240 ft, tf 0.85 hr, peak 170,731 cfs | PASS vs regression median 103,800 cfs (ratio 1.6) |
| Sunny-day breach at normal pool | avg width 80 ft, tf 0.24 hr, peak 8,305 cfs | WARN: width/height 1.23 below the typical 2 to 4; methods disagree 5.6x on time |
| Hydraulics | synthetic | WARN: synthetic data, cannot be used for an EAP |

Run `pytest` to reproduce: 29 tests cover hand-calculation checks of every breach equation, TR-55 runoff, unit hydrograph volume, routing mass balance, gate logic, stale sign-offs, provenance, the full example, and the agent loop (with a fake client).

## Repository layout

```
src/openeap/
  data/        NID, NOAA Atlas 14, USGS 3DEP point-elevation clients (cached, offline-capable)
  hydrology.py design storms, SCS runoff and unit hydrograph, reservoir routing, SDF rules
  breach.py    breach parameter methods, peak-flow regressions, screening breach hydrograph
  gates/       gate framework and sign-off log
  pipeline.py  the five stages and their checks
  hec/         HEC-HMS and HEC-RAS setup sheets, RAS results import
  eap/         FEMA P-64 assembly, flowcharts, maps, number provenance, DOCX/Markdown
  agent.py     Claude agent (tool loop with human-in-the-loop sign-offs)
  cli.py       `openeap` command
  webui.py     Streamlit app
  config/      SDF profiles by hazard class, gate limits (each with its source)
examples/lake_needwood/   worked example
docs/                     design, validation checks, RAS results format
```

## Limitations and roadmap

- SDF rules differ by state. The bundled profile is a FEMA P-94 default; add your state's rule in `config/hazard_profiles.yaml`.
- PMP is an input (HMR-51/52 or a state site-specific study); OpenEAP does not compute it.
- The power-law stage-storage fit is a screening placeholder; use a surveyed curve for final work.
- Screening breach hydraulics are level-pool with a DAMBRK breach weir. Downstream routing and mapping come from HEC-RAS.
- Embankment dams only; concrete dams need structure-specific failure modes.
- Roadmap: HEC-RAS HDF5 result reader, DSS export for HMS, NOAA Atlas 15 when published, basemap tiles on inundation maps, state profiles contributed by users.

## References

FEMA P-64 (2013) *Emergency Action Planning for Dams*; FEMA P-94 (2013) *Selecting and Accommodating Inflow Design Floods for Dams*; FEMA P-946 (2013) *Inundation Mapping of Flood Risks Associated with Dam Incidents and Failures*; FEMA P-333 (2004) *Hazard Potential Classification System for Dams*; Froehlich (1995a, 1995b, 2008); MacDonald & Langridge-Monopolis (1984); Von Thun & Gillette (1990); Wahl (1998) USBR DSO-98-004; Fread (1988) NWS DAMBRK; NRCS NEH Part 630 Ch. 10, 15, 16 and TR-55; NOAA Atlas 14; USACE National Inventory of Dams.

## Author

Built by Faisal Ashraf, dam safety and hydraulics engineer. Contributions are welcome, especially state SDF profiles and checks from your agency's review checklists.

License: Apache-2.0.
