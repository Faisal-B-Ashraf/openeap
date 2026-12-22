# Guided setup

`openeap setup` (terminal) and the **Guided setup** page of `openeap ui` walk an engineer through
every input OpenEAP needs. You don't have to know the program's file format or which inputs matter.
It works the way an experienced reviewer would: it says what it needs, why, where it goes, where
engineers usually find it, and what it will do if you don't have it.

No AI is needed for any of this. The list of inputs, the order, the checks and the fallbacks are
data in [`src/openeap/config/requirements.yaml`](../src/openeap/config/requirements.yaml), which you can
edit (add a state-specific input, tighten a range, change a fallback).

## How it decides what to ask

The rule: **OpenEAP never asks for what open data can supply or compute.** It asks only where a human
decision or a document is genuinely needed.

1. **Filled in automatically.** When research has run (from the page, `openeap setup`, or `openeap research`),
   every empty input that an official service supplies is filled in and recorded with its source and
   "filled in automatically": the downstream locations (road and rail crossings, buildings, critical
   facilities in a screening flood corridor; see [How downstream locations are found](#how-downstream-locations-are-found)), hydraulic length (USGS NLDI mainstem, extended from the channel head to the divide), land slope (USGS 3DEP), the area-weighted curve
   number (MRLC NLCD 2021 land cover + NRCS SSURGO soil groups, TR-55 Table 2-2), the datum offset to NAVD88
   (lidar crest tied to the top of dam), the normal pool (lidar pool on the flight date), dams downstream
   (NLDI). Automatic values follow the research when it is refreshed. Values you, a file, a document or NID
   provided are never replaced.
2. **Computed or downloaded.** Lag time (SCS lag equation, shown with its value), the 24-hour PMP (read from
   the HMR-51 maps at the dam for the drainage area, shown with its value and figures), the storage curve, the
   sunny-day pool, NOAA Atlas 14 rainfall.
3. **Defaults applied without a question.** Spillway design flood rule (your state's where OpenEAP has it,
   New York so far, otherwise FEMA P-94), starting pool (normal),
   failure modes, the NID back-calculated spillway, CN 75 until research computes the CN. Each is shown as 🟡
   and recorded as `assumed: ...`.
4. **Reviewed in the gate, not in setup.** Every automatic or assumed input that matters (datum offset, normal
   pool, curve number, the screening spillway) appears in the gate report as a sign-off or warning
   (`research.auto.*`, `intake.outlet.*`), where the PE reviews it once with everything else.
5. **Asked.** Only: a conflict between sources (e.g. NID drainage area vs the USGS basin), a value offered by a
   document or the web research agent (to confirm), and inputs no public service has: notification
   contacts and your HEC-RAS results (and the PMP west of the 105th meridian). A required
   one blocks the run until it is in; the page says which stage would stop.

| Status | Meaning | Asked? |
|---|---|---|
| ✅ done | Provided, with a recorded source (you, a file, NID, or filled in automatically) | No |
| 🟡 assumed | A documented default or screening value; the gate report flags it | No |
| 🧮 will compute | OpenEAP calculates it from other inputs | No |
| 🌐 will fetch | OpenEAP downloads it from an official source on the first run | No |
| ⚠️ conflict | Two sources disagree beyond a tolerance | Yes: choose which governs |
| 💡 suggested | A document, the AI helper or the web research agent offers a value | Yes: confirm it |
| ❔ confirm | A value with no recorded source | Yes: say where it came from |
| ❌ missing | Not provided, and nothing public can supply or stand in for it | Yes; a required one blocks the run |

Any value can still be changed under **All inputs**. Research written by an older OpenEAP version is
refreshed automatically the first time the page opens it (when the services can be reached).

**The design flood and the PMP.** The design flood rule comes from the dam's state, its hazard class and,
where the state says so, its size: for New York, NYSDEC's Guidelines for Design of Dams (existing dams,
Section 5.3: Class C 50% of the PMF, Class B 150% of the 100-year flood, Class A the 100-year flood; profile
`new_york` has Table 1 for new dams, by size). Percentages and PMF fractions are applied to the flood
hydrograph, not to the rainfall, as NYSDEC states. The PMP is needed only when the rule is a fraction of the
PMF. No official service publishes PMP depths as data (NOAA's modernized PMP is not expected before 2027), so
OpenEAP carries the six HMR-51 24-hour maps as a grid (10 to 20,000 sq mi; how they were digitized and
checked is in `tools/hmr51/README.md`) and reads them at the dam: the 10 sq mi map for basins up to 10 sq mi,
log-log interpolation between maps for larger ones. The source names the figures and pages. The hydrology
gate asks the PE to sign off on it, warns where the dam is in a stippled region of the maps (HMR-51 Sec 1.4.2:
terrain effects not evaluated), compares it with the Atlas 14 1000-year rainfall, and warns if an entered PMP
differs from HMR-51 by more than 10%. Enter the PMP yourself when a state or site-specific study governs, or
west of the 105th meridian (HMR-55A/57/59).

**When the datum offset stays assumed.** The offset is tied through the dry dam crest. If lidar cannot find
a crest near the NID point (it also searches along the dam axis and the NHDPlus flow line, since NID points
are often on an abutment or the outlet), the offset is left out, the FEMA profile comparison is skipped, and
the research gate says why. Enter it from record drawings if you have them.

## How downstream locations are found

Research lists the roads, buildings and critical facilities the breach flood could reach, from official open
data, and uses them for the EAP table, the maps and the HEC-RAS reference points. Nothing is asked.

1. **Screening corridor.** USGS 3DEP lidar sections cross the NHDPlus flow path every 0.25 mi to river mile 3,
   then every 0.5 mi, 8,000 ft wide, starting at RM 0.2 (past the dam's toe and spillway outlet). Each section
   is square to the channel's general direction over half a mile, so it crosses the valley rather than a
   single meander. Sections
   whose lowest point sits more than 10 ft above their neighbours (on a terrace or road fill, not the channel)
   are left out and their neighbours span the gap. "Neighbours" means the line through the two sections on
   each side, so a steep reach is not mistaken for a terrace, and the first section is always kept.
2. **Flow.** Each breach peak-flow regression (Froehlich 1995a, MacDonald and Langridge-Monopolis 1984, USBR
   1982, pool at the top of dam) becomes a triangular hydrograph holding the reservoir volume, routed reach by
   reach down the valley (modified Puls, storage from the lidar sections). The largest routed peak governs at
   each section. The NID maximum discharge (the spillway's outflow with the pool at the top of dam) is added
   everywhere, and below each side stream's confluence its inflow in the dam's spillway design flood: the
   hydrology stage's own side-stream hydrographs (HMR-51 PMP for the combined area at the confluence, or the
   Atlas 14 depth; CN runoff, SCS lag and unit hydrograph), summed in time with the others that join above,
   since one storm makes them peak at different times. This is the flood-day envelope, which covers the
   sunny-day breach.
3. **Water surface.** Manning normal depth at each section (n = 0.08, slope of the lidar low points over 2 mi).
   The corridor reaches 200 ft past the water's edge. It is one valid polygon (the area between each pair of
   sections, joined with the channel), and the same polygon decides what is inside.
4. **What is listed.** Road and rail crossings of the flow path (Census TIGER/Line; driveways left out), each
   with its National Bridge Inventory bridge when the NBI record carries the same road over the same stream
   (the NID river or any NHDPlus name along the flow path, which can change at a confluence);
   NBI bridges over the mainstem that TIGER misses (bridges over side streams and tributaries are left out); FEMA USA Structures buildings with
   ground (3DEP) at or below the screening water surface plus 1 ft, grouped by half mile and bank with
   occupancy and population; USGS National Structures Dataset schools, hospitals, fire, EMS, police,
   prisons, town halls, courthouses, post offices and campgrounds. Crossings within 500 ft of the dam are
   marked as at the dam.

The corridor is a screening one, wider than the breach flood will be: it finds what to look at. The gate
report asks the PE to review the list on a map and add what public data misses, and the HEC-RAS results
replace the screening depths.

## Tax parcels: pulled by state, or one question

The inundation maps show tax parcels where they can be had. There is no free national parcel layer, so
OpenEAP keeps a registry of state services (`config/parcels.yaml`: Maryland statewide; New York's public
service, which covers 38 of its 62 counties). Research pulls the parcels inside the corridor from the
dam's state service when it covers the county, and nothing is asked.

When it does not (Columbia County, NY, for example), setup asks one question: it names the county, links
the state's parcel page (https://gis.ny.gov/parcels for New York), and takes the county file you download:
a zipped shapefile with its `.prj`, a GeoPackage or GeoJSON, in any coordinate system. The question can be
skipped; the maps then show building footprints without parcel lines. See [maps](maps.md).

## When it does ask: four ways to answer

1. **From official sources**: values the research found (NID, USGS NLDI, 3DEP lidar, FEMA NFHL), each
   with its link. Lidar only offers what it can see: dry ground and water surfaces. It never offers a dam height
   (the streambed under the tailwater and the foundation are invisible to it); it ties the project datum to NAVD88
   through the dam crest and gives the pool on the flight date. Run research from the page or `openeap research`.
2. **Type it**: with a plausible-range check and a place to say where it came from.
3. **Upload a file**: the readers recognise common column names and units:

   | File | What OpenEAP does with it |
   |---|---|
   | Stage-storage table (CSV/Excel) | Reads elevation and storage; converts m, m³, ft³, million gallons |
   | Stage-area table | Integrates storage with the conic method `dV = dh/3 (A1 + A2 + sqrt(A1 A2))` |
   | Spillways | Name, crest, length, C (3.0 if missing, with a note) |
   | Downstream locations | Name, type, latitude, longitude (fixes a missing minus sign), river mile |
   | Contacts | Role, organization, phone, levels (e.g. `1;2;3`), who they notify |
   | NOAA Atlas 14 CSV | Checks it parses, saves it in `inputs/` |
   | HEC-RAS results (zip) | Checks the OpenEAP results format, saves it in `ras_results/` |

4. **I don't have it**: shows exactly what OpenEAP will assume, calculate or download instead, and
   which gate check will flag it.

Every answer is saved in `project.yaml` under `input_sources`, and the draft EAP lists them in Appendix E.

## Optional AI helper

An AI helper adds two things: it **reads documents** (inspection reports, design reports, drawing notes,
state letters) and pulls out input values, and it **answers questions** ("where do I find the PMP?")
and picks values out of what you type. Choose one:

- **A local open-source model through [Ollama](https://ollama.com)**: install Ollama, `ollama pull qwen3`
  (or any model you prefer), then pick it in the UI or run `openeap setup --ai ollama`. Nothing leaves
  your computer. Set `OLLAMA_HOST` if it runs elsewhere and `OPENEAP_OLLAMA_MODEL` to choose a model.
- **Claude**: `pip install "openeap[agent]"`, `ant auth login` (or set `ANTHROPIC_API_KEY`), then pick
  Claude or run `openeap setup --ai claude`.

Whichever you use, the helper cannot put a value in your project by itself:

- each value must come with a quote, and the quote must be found word for word in the document (or in
  your message), with the same number in it; anything else is rejected and counted;
- you accept each value, and its source (document, page, quote) is recorded.

Small local models miss more values than large ones, but the quote check keeps what they do return honest.

## Terminal example

```text
$ openeap setup mydam/project.yaml --nid MD00046
Started from the National Inventory of Dams record MD00046.
Look the dam up in official sources now (NID, USGS, FEMA)? [Y/n]: y
  ✓ NID inventory
  ✓ USGS NLDI flow path
  ...
[14/27 settled]  Reservoir: Normal pool elevation (project datum) (ft)
  Needed: recommended.  Why: Starting pool for the design flood and the pool at failure for the sunny-day breach.
  Goes in: project.yaml -> dam.normal_pool_elev_ft; used by: hydrology, breach
  Where to find it: Record drawings (principal spillway crest), owner's operating records, or the lidar pool on the flight date (research).
  💡 USGS 3DEP lidar (bare earth) gives 23.9. Use it?
   u1) Use 23.9 from USGS 3DEP lidar (bare earth)
   e) Enter it
   a) I don't have it: Taken from the storage curve at the normal storage.
   s) Skip for now
   q) Save and quit
```
