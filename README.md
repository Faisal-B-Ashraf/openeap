# OpenEAP

**An open-source agent that researches a dam in official sources and drafts its Emergency Action Plan (EAP) in FEMA P-64 format, with a pass/fail gate at every stage and a Professional Engineer's sign-off on every judgment call.**

OpenEAP starts where an EAP really starts: finding out what is known about the dam. One command queries the official public data services directly from the dam's location: the National Inventory of Dams, USGS NLDI (flow path, drainage area, dams upstream and downstream, gages), USGS 3DEP lidar (crest, pool, low spots on the crest, land slope), MRLC NLCD land cover and NRCS SSURGO soils (area-weighted curve number) and the FEMA National Flood Hazard Layer (effective study, 1% water-surface profile, flood zones). An optional Claude research agent goes further, into documents that have no API (state dam safety records, inspection reports, design documents, reservoir surveys, PMP studies), and records each fact with its link and a verbatim quote it actually read. Where the facts disagree with each other or with the project inputs, the research gate puts both values in front of the engineer.

It then pulls rainfall from NOAA Atlas 14, sizes the spillway design flood for the hazard class, computes breach parameters with four published methods, builds and runs HEC-HMS and HEC-RAS on your computer (the flood from one goes into the other, and you see every variable and can change it before each run), checks the results, and assembles a draft EAP with notification flowcharts and inundation maps. None of this needs an AI model. An optional Claude agent can drive the process and write the plain-language parts. It cannot approve anything, and it cannot put a number in the EAP that is not in the calculation record.

> **Draft-only tool.** OpenEAP output is a draft for review by the engineer of record. Automated checks do not replace engineering judgment, and the worked example uses assumed and synthetic values.
>
> **Is a flood validated?** OpenEAP sets its HEC models up by the guides and looks for known mistakes, and a run in which it finds none can still be wrong. Only an official source can confirm a model. So OpenEAP looks for FEMA's own HEC-RAS model of the river below your dam, builds on its cross sections and bridges, and holds it against FEMA's published levels of the 100-year flood. It calls a model **validated** only where at least 80% of FEMA's cross sections, and no fewer than five, are within half a foot, and says from which mile to which mile. That is so at 79 dams in 19 states so far. In the solver that a dam failure runs on 74 of these 79 meet the rule, too (December 30, 2026). Such a model is rare: of 4,714 earth dams that were searched for one, about 2 in 100 have it. Everywhere else the model comes from lidar and public bridge records. OpenEAP calls it a **screening** model, and it is not validated: of 74 such models none reached the 80%, and 423 of 2,222 cross sections were within half a foot. FEMA's levels confirm the river, not a dam failure: no official source has one. The report, the engineer's sign-off, the draft EAP and the maps say which of these your model is. [More about it](docs/training_record.md#which-of-these-models-an-official-source-confirms)

What is new in this version, and what to run again if you used an older one: [docs/whats_new.md](docs/whats_new.md).

<p align="center">
  <img src="docs/img/flowchart_level3.png" width="58%"/>
  <img src="docs/img/inundation_sdf.png" width="34%"/>
</p>

**You don't need to know the program.** `openeap setup` (or the Guided setup page of `openeap ui`) fills in everything open data can supply or compute (hydraulic length, land slope, an area-weighted curve number from NLCD land cover and NRCS soils, the NAVD88 datum tie, the lidar pool, lag time, Atlas 14 rainfall, the design flood rule for the dam's state, class and size, and the 24-hour PMP read from the HMR-51 maps) and applies documented defaults, each recorded with its source and reviewed in the gate report. It finds the downstream locations itself (road and rail crossings with their bridges, buildings with occupancy and population, schools, hospitals, fire and police stations) in a screening flood corridor from lidar. It asks only for what no public service has (contacts) or where two sources disagree, and for each question it says why it is needed, where it goes and where engineers find it. It reads your files (stage-storage or stage-area tables, spillways, contacts, downstream locations, Atlas 14, HEC-RAS results). See [docs/guided_setup.md](docs/guided_setup.md).

**When HEC-HMS or HEC-RAS goes wrong.** Both programs stop with messages that seldom name the cause, or they finish, say nothing, and the flood is wrong. OpenEAP explains the message in plain words, looks over every finished run for mistakes that the programs do not report, proposes a way out, and asks before it changes anything that the flood depends on: *the storage curve looks like thousands of cubic feet, not acre-feet. Which is it?* It runs again and shows both answers side by side. `openeap doctor` does it for your project, `openeap check-run` for any HEC-RAS result or HEC-HMS project, also of a model that somebody else made. See [docs/troubleshooter.md](docs/troubleshooter.md). And `openeap ask "How far apart may cross sections be?"` answers questions in your own words from HEC's manuals, with the link to the page ([docs/helper.md](docs/helper.md)).

**Where AI is used, and where it isn't.** The official-source queries, the guided setup, all calculations, gates, sign-offs, the HEC-HMS and HEC-RAS models and the EAP document are plain Python, so every number is reproducible and no AI is needed. Two small trained parts belong to OpenEAP and run on your own processor: one notices runs that look like models with a known mistake, beside the troubleshooter's written rules, and one finds the answer that a question is about. The [training record](docs/training_record.md) says what they learned from, how well they do, and where their knowledge ends. An optional AI model reads documents (inspection and design reports, drawing notes) and puts answers into whole sentences. It can be **a free open-source model on your own computer through Ollama** (`openeap ai --get` downloads the one that fits it; nothing leaves your computer) or **Claude**. Either way a value from a document is offered only if its quote is found word for word in the source, a number in an answer has to stand in its sources, and you accept each change. A third optional model, the [EAP writer](docs/eap_writer.md), writes the plan's running text on your own computer. Its file is not published yet. Claude also powers the optional web research agent and the guided agent (`pip install openeap[agent]`).

## Why it's built this way

"The AI writes an EAP" is not something a dam safety engineer should trust. A tool that **flags every number outside the published range, and makes a named PE approve each judgment** is. So OpenEAP is a fixed pipeline with gates, not a free-form chatbot:

```
research ──▶ intake ──▶ hydrology ──▶ breach ──▶ hydraulics ──▶ EAP
    │           │           │            │            │           │
   gate        gate        gate         gate         gate        gate   (PASS / WARN / FAIL / SIGNOFF)
```

- **FAIL** blocks the next stage until the input or calculation is fixed.
- **WARN** and **SIGNOFF** need a named engineer's decision, stored in `signoffs.yaml`. An approval holds for the numbers it was given for. When one of them changes, the item is open again and says what has changed since.
- **Every computed value** goes in `calc_record.json` with its method and reference (Froehlich 2008, FEMA P-94, NOAA Atlas 14, ...).
- **Number provenance:** any number in model-written narrative must trace to the calculation record or the inputs, or the EAP gate fails.

The full list of checks and their limits is in [docs/validation_checks.md](docs/validation_checks.md).

## What it does

| Stage | Computes | Checks (examples) |
|---|---|---|
| **Research** | Official sources: NID record; USGS NLDI flow path, dams up/downstream with their NID records (a sizeable one that the breach flood would likely overtop is put to you as one yes/no question: does it fail too?), streamgages, the watershed (NHDPlus, and measured at the dam in the 3DEP lidar, with the dam's own small stream where the national map leaves it out; the way on where a mapped stream ends in a drain or on dry land); downstream locations in a screening flood corridor (3DEP lidar sections; flood day: each breach regression's hydrograph routed down the valley, the largest governing, on top of the NID maximum discharge and the side streams' design-flood inflows summed in time, normal depth at each section): road and rail crossings (Census TIGER/Line) with the National Bridge Inventory bridge, buildings with occupancy and population (FEMA USA Structures), critical facilities (USGS National Structures Dataset); side streams joining the reach below the dam (NHDPlus network: confluence river mile, name, drainage area, mean annual flow, and each one's basin, length, land slope and curve number); USGS 3DEP lidar crest, crest low point, toe and pool surfaces (lidar sees ground and water surfaces only, so it never sets the dam height), the reservoir's volume at each level above the lake and the lowest way out of it over the ground, which is the spillway at most dams, and basin land slope; MRLC NLCD 2021 and NRCS SSURGO curve number (TR-55 Table 2-2); FEMA NFHL effective study, FIRM panel, lettered cross sections with the 1% water surface, flood zones at downstream locations. Claude agent: state records, inspection reports, design data, bathymetry, PMP study, FIS report and model availability, critical facilities | Every fact cited; agent can only cite pages it opened and quotes found in them; drainage area, height and normal pool vs project; crest low spot; cascade dams; FEMA study present; storage curve age; PMP study; every proposed project change signed off |
| **Intake** | Dam data from the NID API; stage-storage table from the lidar and the record, or a fit through the record; spillway rating | Hazard class sign-off, storage/area consistency, the volumes on record vs the lidar, spillway capacity vs NID max discharge and vs the lowest way out in the lidar, which nearby dams are downstream |
| **Hydrology** | SDF by hazard class and size (the state's rule, e.g. NYSDEC, or the FEMA P-94 default; percentages applied to the flow), PMP read from the HMR-51 maps at the dam for the drainage area, Atlas 14 balanced storm or PMP, coincident side-stream inflows below the dam (one storm over the dam's watershed and each side stream: the HMR-51 PMP for the combined area at the confluence; HEC-RAS lateral inflow hydrographs, run with and without the breach), SCS CN runoff, SCS unit hydrograph, level-pool routing | Atlas 14 table sanity, PMP figures signed off, stippled HMR-51 regions, entered PMP vs HMR-51, PMP vs 1000-yr ratio, unit hydrograph volume, routing mass balance < 1%, overtopping |
| **Breach** | Froehlich (2008), Froehlich (1995), MacDonald & Langridge-Monopolis (1984), Von Thun & Gillette (1990); peak-flow regressions; for dams of concrete, masonry and timber the ranges of FERC and HEC; a DAMBRK-style breach hydrograph for sunny-day and SDF failures | Width/height, side slope and formation time against FERC ranges (Wahl 1998), spread across methods, simulated peak vs regressions, PE selection |
| **Hydraulics** | Looks for FEMA's own HEC-RAS model of the river, asks whether you want a 1D or a 2D model, builds it on FEMA's cross sections and bridges (1D) or on USGS lidar with the HEC-HMS flows, asks what the flood finds at the roads, runs the design flood with the dam intact, the design flood breach and the sunny-day breach, and reads the limits, depths and arrival times ([HEC models](docs/hec_models.md)); or imports the results of your own model | Every finished run looked over for mistakes that HEC-RAS does not report ([troubleshooter](docs/troubleshooter.md)), the river of the model held against FEMA's published levels, arrival order, attenuation, RAS peak vs screening peak, volume balance, a limit for every scenario the regulator requires, every downstream location covered, incremental consequence vs hazard class |
| **EAP** | A Word file with the basic elements of FEMA P-64 ([the draft EAP](docs/eap_draft.md)): a page for the signatures, notification flowcharts for Levels 1 to 3 with the order of the calls, purpose, project description, response process, responsibilities, preparedness, inundation maps (every limit the regulator requires for the dam's state and hazard class, e.g. NYSDEC Class C: SDF breach, sunny-day breach and SDF with the dam intact, each as its own line, with breach arrival times, depths and flows at cross sections down the river, and as shapefiles in the state's projection; impacted properties outlined and numbered, and dry homes whose only road is flooded; an index and detail sheets on 11 x 17, each at its own standard scale and zoomed in where places are dense, on aerial imagery: the state's own where sharper, else USDA NAIP; tax parcels from the state's service or the county file; plus GIS layers, an interactive map and a QGIS project; [maps](docs/maps.md)), appendices (analysis summary, checks and sign-offs, revision record, distribution, where every fact came from, logs for an emergency) | Contact phones, 911 on Level 3, every section present, a map limit for every scenario the regulator requires, all upstream gates open, final PE approval |


## Before you start: install HEC-HMS and HEC-RAS

OpenEAP runs both programs, so **both must be installed on your computer**. They are free, from the US Army Corps of Engineers:

- [HEC-HMS](https://www.hec.usace.army.mil/software/hec-hms/downloads.aspx) computes the design flood, the reservoir and the side streams.
- [HEC-RAS](https://www.hec.usace.army.mil/software/hec-ras/download.aspx) 6.0 or newer (Windows) routes the breach down the valley. For a 1D model take 6.6, which stands there among the older versions, and not 7 ([why](docs/hec_models.md#hec-ras-7-in-1d)).

OpenEAP finds them, asks whether you want HEC-RAS in 1D (fast) or 2D (better maps), fills in every variable of both models (storm type, curve number, mesh cell size or cross section spacing, computation interval, breach width, all of them) with a suggestion and the reason for it, and shows you the list before each run. Before the first HEC-RAS run it looks through FEMA's library for FEMA's own model of your river. It asks what the flood finds at each road that stands on a bank across the valley: blocked (the suggestion), open, or the culvert, bridge or gates that you enter. It says what the run will do and how long it takes on your computer, and shows a progress bar with the time left while it goes on. Change what you like and press Run. HEC-HMS results go straight into HEC-RAS, and HEC-RAS results into the maps. See [docs/hec_models.md](docs/hec_models.md).

## Quick start

### On Windows, without typing

1. [Download OpenEAP](https://github.com/Faisal-B-Ashraf/openeap/archive/refs/heads/main.zip) (a ZIP file).
2. Right-click the file, choose **Extract All**, and put the folder where it can stay, for example into your Documents.
3. Open that folder and double-click **Start OpenEAP**. When Windows warns about a file from the internet, choose **More info**, then **Run anyway**.

The first start takes 3 to 10 minutes. If the computer has no fitting Python, OpenEAP offers to install Python 3.14 from python.org. Then it fetches the packages it needs, shows how far it is, and opens in your browser. From then on it
opens at once. Press **Try HEC-HMS and HEC-RAS** on its first page: that runs a small dam whose floods are known through both programs of your computer.

Your dams are kept in the folder `OpenEAP projects` in your Documents. For a new version, download and extract the ZIP again and start the file in the new folder. The dams stay where they are, and you can delete the old folder.

### In a terminal

You need Python 3.10 to 3.14, the 64-bit one. After an update (`git pull`), run the `pip install` line again: new versions can need new packages.

```bash
pip install -e ".[ui,dev]"
openeap selftest       # once HEC-HMS and HEC-RAS are installed: a small dam whose floods are known, through both programs

# 1. Worked example (offline): Lake Needwood Dam, MD (NID MD00046)
cd examples/lake_needwood
openeap run project.yaml --offline              # stops at the first closed gate and says why
openeap review project.yaml --offline           # walk through WARN / SIGNOFF items and record decisions
openeap run project.yaml --offline --through eap # build everything to see the full draft, gates and all

# 2. Your own dam, guided: it asks for what it needs and explains each item
openeap setup mydam/project.yaml --nid MD00046     # or --name/--lat/--lon for a dam with no NID ID
openeap setup mydam/project.yaml --ai ollama       # optional: a local open-source model reads your reports
openeap ui                                         # the same, in the browser (Guided setup page)

# 2b. The same steps one by one
openeap init --nid MD00046 -o mydam/project.yaml   # starter project from the public NID record
openeap research mydam/project.yaml                # official sources, every fact cited
openeap research mydam/project.yaml --miles 25     # the same for more than the usual 15 miles of river
openeap review mydam/project.yaml                  # decide on conflicts and proposed updates
openeap apply-research mydam/project.yaml          # apply the updates you approved
openeap run mydam/project.yaml                     # fetches NOAA Atlas 14 on first run
openeap models mydam/project.yaml                  # review every HEC-HMS and HEC-RAS variable, then run both
openeap models mydam/project.yaml --to-mile 21     # a longer HEC-RAS model, after a look further down the river where that is needed
openeap fema-check mydam/project.yaml              # hold the river of the HEC-RAS model against FEMA's levels
openeap doctor mydam/project.yaml                  # what looks wrong in the runs, and what to do about it
openeap run mydam/project.yaml                     # the hydraulics gate, the maps and the EAP

# 3. The full agent: web research, then every stage, asking you for each sign-off
pip install -e ".[agent]"
ant auth login            # or: export ANTHROPIC_API_KEY=...
openeap research mydam/project.yaml --agent        # research only
openeap agent mydam/project.yaml                   # research (if not done) and the whole EAP

# 4. Web UI
openeap ui

# 5. Questions, and HEC models from anywhere
openeap ask -p mydam/project.yaml "Why does the water at Mill Road stand so high?"
openeap ai --get                                   # optional: the free model that fits this computer, through Ollama
openeap check-run other/model.p01.hdf              # look over a HEC-RAS result that somebody else made
openeap check-run other/model.hms                  # or a HEC-HMS project
openeap explain "Volume Elevation relationship does not have increasing volume"   # what a message of HEC-RAS or HEC-HMS means
```

Outputs land in `out/`: `EAP_draft.docx`, `EAP_draft.md`, `calc_record.json`, `gate_report.json`, `figures/`, `maps/` (map sheet PDFs, GIS layers, interactive map, QGIS project), routed and breach hydrographs, and `hec/` (the HEC-HMS and HEC-RAS models and their results).

## Worked example: Lake Needwood Dam

Lake Needwood is a 65 ft, high-hazard earthen flood-control dam on Rock Creek in Montgomery County, Maryland. Dam data come from the public NID record and rainfall from NOAA Atlas 14 Volume 2. The PMP is read from HMR-51 at the dam; the curve number, lag and spillway rating are **assumed**, the downstream locations and contacts are **placeholders**, and the hydraulic results are **synthetic** (each is flagged by a gate). This is a demonstration of the workflow, not an EAP for the dam, which has its own EAP maintained by the owner.

| Result | Value | Gate finding |
|---|---|---|
| SDF (high hazard, Maryland: FEMA P-94 default) | PMF; 24-hr PMP 34.7 in read from HMR-51 Figs 20 and 25 at the dam for 12.8 sq mi | SIGNOFF: confirm SDF rule and PMP; WARN: stippled region of the HMR-51 maps (Sec 1.4.2) |
| Peak inflow / routed outflow | 42,655 / 34,109 cfs | PASS: mass balance error under 0.001% |
| Peak pool | 1.86 ft over the crest | WARN: spillway inadequate for the SDF; breach modeled as overtopping |
| SDF breach (Froehlich 2008) | avg width 243 ft, tf 0.87 hr, peak 223,828 cfs | WARN vs regression median 105,435 cfs (ratio 2.1) |
| Sunny-day breach at normal pool | avg width 80 ft (35 ft at the bottom), tf 0.24 hr, peak 19,275 cfs | WARN: width/height 1.23 below the typical 2 to 4; methods disagree 2.9x on time |
| Hydraulics | synthetic | WARN: synthetic data, cannot be used for an EAP |

**Live research on the real dam** (`openeap research`, official sources only, no API key, December 2026; the log is in [`examples/lake_needwood/research/facts.json`](examples/lake_needwood/research/facts.json), 42 cited facts):

| Finding | Source | Gate |
|---|---|---|
| Drainage area 12.76 sq mi vs 12.8 in NID | USGS NLDI basin (NHDPlus) | PASS |
| Crest 365.6 ft NAVD88, 62.9 ft above the water surface below the dam (302.7 ft). Lidar cannot see the streambed under water or the foundation, so this only bounds the 65 ft NID height from below | USGS 3DEP lidar | PASS (consistent) |
| Datum offset 300.6 ft: the lidar crest tied to the 65 ft top of dam on the project datum | USGS 3DEP lidar + NID | SIGNOFF: proposed update |
| Pool on the lidar date 324.5 ft NAVD88 = 23.9 ft on the project datum; the assumed storage curve implies 28.6 ft | USGS 3DEP lidar | WARN, with a proposed update for the engineer |
| Crest low point 7.9 ft below the crest, 150 ft off the valley centerline (likely the spillway) | USGS 3DEP lidar | WARN: confirm with a crest survey |
| No dams upstream or downstream on the mainstem | USGS NLDI | PASS |
| Effective FEMA study 24031C, FIRM panel 24031C0332D (2006), 121 lettered cross sections with 1% WSELs | FEMA NFHL | PASS; the hydraulics gate checks the 100-yr run against them |
| No reservoir survey since 1965 | (searched) | WARN: for the engineer, or for `--agent` to look for |
| No state or site-specific PMP study recorded, so HMR-51 is used | (searched) | INFO |

Run `pytest` to reproduce: more than 2,000 tests cover the research stage with fake services (lidar crest analysis on a synthetic dam and the crest search off a hillside NID point, the NLCD grid reader and TR-55 curve number, cascade failure (which dams are found, the overtopping screen, what a yes changes), FEMA cross sections, the agent's citation rules), the HMR-51 PMP lookup and state design flood rules, guided setup (automatic fill from official data, file readers, the quote check on AI-read values, the terminal and web flows), hand-calculation checks of every breach equation, TR-55 runoff, unit hydrograph volume, routing mass balance, gate logic, stale sign-offs, provenance, map sheet scale choice (a narrow gorge, a wide valley, a town) and exact print scale, imagery fallback and registration, the regulator's required limits by state and hazard class, limit clean-up and shapefile export, impacted and cut-off properties on a made-up village (islands, dead-end streets, freeways and ramps, lot lines), parcel files in a state plane projection, the HEC-HMS and HEC-RAS variable lists, model files and result readers for 1D and 2D (three more tests run the real programs where they are installed), road crossings of every kind and the tables HEC-RAS makes for them, 217 real messages of HEC-RAS and HEC-HMS and what the troubleshooter makes of them, its checks on unaltered and broken runs, its changes and the log of them, the trained parts, the helper's answers, sums and search, the times said before a run and the progress bar, the full example, and the agent loop (with a fake client).

## Repository layout

```
src/openeap/
  guide/       guided setup: requirements catalog, engine, file readers, optional AI helper (Ollama or Claude)
  research/    official-source collector, lidar crest analysis, evidence log, Claude research agent
  data/        NID, NOAA Atlas 14, USGS 3DEP point-elevation clients (cached, offline-capable)
  hydrology.py design storms, SCS runoff and unit hydrograph, reservoir routing, SDF rules
  breach.py    breach parameter methods, peak-flow regressions, screening breach hydrograph
  gates/       gate framework and sign-off log
  pipeline.py  the five stages and their checks
  hec/         HEC-HMS and HEC-RAS: variable lists, roads, model files, runs, results
  expert/      the troubleshooter (messages, checks of finished runs, ways out) and the helper (answers, sums, search in HEC's manuals)
  eap/         FEMA P-64 assembly, flowcharts, map sheets, imagery, web map, QGIS project, number provenance, DOCX/Markdown
  agent.py     Claude agent (tool loop with human-in-the-loop sign-offs)
  cli.py       `openeap` command
  webui.py     Streamlit app
  config/      requirements catalog, SDF profiles and required map limits by state and hazard class, gate limits (each with its source), imagery and parcel services by state
examples/lake_needwood/   worked example
tools/                    HMR-51 map digitizing (method and checks), the lab that tests and trains the troubleshooter and the helper, sample output generator
docs/                     what is new, guided setup, HEC models, the draft EAP, troubleshooter, helper, training record, maps, design, validation checks, RAS results format
```

## Limitations and roadmap

- SDF rules differ by state. OpenEAP carries New York's (NYSDEC) and a FEMA P-94 default; add your state's rule in `config/hazard_profiles.yaml`.
- NOAA Atlas 14 has no rain for Oregon and Washington. There OpenEAP asks for the design storm's 24-hour rain and uses an NRCS storm type.
- The PMP comes from the HMR-51 24-hour maps (east of 105°W). A state or site-specific PMP study governs where one exists; enter it. HMR-52 storm patterns, other durations (the 6-hour PMP for small basins) and the western reports (HMR-55A/57/59) are not built in.
- The reservoir's volume by level comes from the lidar above the water of the day it was flown, and from the record below it. Where the lidar does not show it, a curve through the volumes on record stands in. Use a survey for final work.
- Side streams get the dam's storm at the same time (a coincident storm, its depth set by the area at each confluence). A storm centered on a large side stream instead of the dam, which can give higher water below that confluence, is not searched; the with/without-breach runs keep the breach's own effect visible either way.
- Screening breach hydraulics are level-pool with a DAMBRK breach weir. Downstream routing and mapping come from HEC-RAS.
- The HEC-RAS model OpenEAP builds has no breaklines along levees and does not include the failure of dams on side streams ([details](docs/hec_models.md#what-it-does-not-do-yet)).
- The size of a culvert or bridge comes from the National Bridge Inventory or from you. What neither has is a guess, marked "assumed".
- A run that passes every check can still be wrong. The troubleshooter sees what leaves a trace in the numbers; it does not replace the engineer's review ([what it cannot do](docs/troubleshooter.md#what-it-cannot-do)).
- No formula tells how much of a concrete, masonry or timber dam goes. OpenEAP takes the wide, fast end of FERC's ranges, says what less would give, and asks you to approve it or to enter the part that can go ([details](docs/hec_models.md#dams-of-concrete-masonry-and-timber)).
- Python 3.15 is not supported yet: one of the packages (h5py, which reads the results of HEC-RAS) has no ready-made version for it.
- Tax parcels come from a state service where one exists (Maryland; 38 New York counties); elsewhere you supply the county file, or the maps show buildings without parcel lines.
- Roadmap: NOAA Atlas 15 when published, state profiles, imagery and parcel services contributed by users.

## References

FEMA P-64 (2013) *Emergency Action Planning for Dams*; FEMA P-94 (2013) *Selecting and Accommodating Inflow Design Floods for Dams*; FEMA P-946 (2013) *Inundation Mapping of Flood Risks Associated with Dam Incidents and Failures*; FEMA P-333 (2004) *Hazard Potential Classification System for Dams*; Froehlich (1995a, 1995b, 2008); MacDonald & Langridge-Monopolis (1984); Von Thun & Gillette (1990); Wahl (1998) USBR DSO-98-004; Fread (1988) NWS DAMBRK; NRCS NEH Part 630 Ch. 10, 15, 16 and TR-55; NOAA Atlas 14; Schreiner & Riedel (1978) NOAA HMR-51 *Probable Maximum Precipitation Estimates, United States East of the 105th Meridian*; NYSDEC *Guidelines for Design of Dams* (rev. 1989); USACE National Inventory of Dams.

## Author

Built by Faisal Ashraf, dam safety and hydraulics engineer. Contributions are welcome, especially state SDF profiles and checks from your agency's review checklists.

License: Apache-2.0. The interactive map carries [Leaflet](https://leafletjs.com) 1.9.4 inside, under its own [BSD 2-Clause License](src/openeap/eap/leaflet/LICENSE).
