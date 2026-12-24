# Guided setup

`openeap setup` (terminal) and the **Guided setup** page of `openeap ui` walk an engineer through
every input OpenEAP needs. You don't have to know the program's file format or which inputs matter.
It works the way an experienced reviewer would: it says what it needs, why, where it goes, where
engineers usually find it, and what it will do if you don't have it.

No AI is needed for any of this. The list of inputs, the order, the checks and the fallbacks are
data in [`src/openeap/config/requirements.yaml`](../src/openeap/config/requirements.yaml), which you can
edit (add a state-specific input, tighten a range, change a fallback).

## Before you start: HEC-HMS and HEC-RAS

OpenEAP runs both programs, so both must be installed on the same computer. Setup looks for them first, says which it
found and links to the official download page of any that is missing. You can do the whole setup before you install them.
Their variables are not setup questions: OpenEAP fills in every one and shows you the two lists before it runs each
program. See [HEC-HMS and HEC-RAS](hec_models.md).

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
5. **Asked.** Only: a conflict between sources (e.g. NID drainage area vs the USGS basin), [which place is the dam](#which-place-is-the-dam)
   when the lidar shows it away from the point given, [pool level or storage](#pool-level-and-storage) when both cannot be right, whether [another dam fails too](#cascade-failure-one-yes-or-no-per-dam), a value offered by a
   document or the web research agent (to confirm), and inputs no public service has: notification
   contacts (and the PMP west of the 105th meridian). A required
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

**← Back**, at the top of each question, returns to the one before it, with your answer and its source still in
their boxes, also when you had skipped it. Change it, or press *Leave it as it is*; setup then goes on with the first
open question. Text you typed but did not save is still there when you return to its question. Back works in a new
window too: it starts from the answers in the project file. In the terminal it is `b`.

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
a crest near the dam's point, the offset is left out, the FEMA profile comparison is skipped, and
the research gate says why. Enter it from record drawings if you have them.

## Which place is the dam

The watershed, the river below the dam, the crest elevation, the breach and the maps all start from the dam's place, and the point in the National Inventory of Dams is
often not on it: it can stand on an abutment, at the outlet, in the lake or on the next road. So research first looks for the dam in the lidar, within 3,000 ft of the point: a bank of the
dam's length, level along its top, that falls away on one side and has the lake on the other.

| What the lidar shows | What OpenEAP does |
|---|---|
| The dam and its lake, within 150 ft of the point | Nothing to ask |
| The dam and its lake, farther away | Looks everything up at the crest and asks "Which place is the dam?" |
| A bank of the dam's length without a lake behind it, farther away | Stays at the point given, and asks the same |
| Two or three dams on the same stream | Asks which one, the likeliest first |
| No bank like that | Stays at the point given. The gate report asks for a look at the map |

The question shows all places on an aerial photo with links to a map. Your answer is kept as `dam.place`. When it differs from what research went by, research has to run again, and the page says so.

## Pool level and storage

The sunny-day flood starts from the normal pool. Often no record gives its level, and OpenEAP takes the water surface that the lidar saw. If the reservoir stood low on the day of the flight,
the breach flood comes out too small, and nothing in the results shows it. So the level is held against the volumes on record:

- a lake cannot be deeper on average than it is at the dam, where it is deepest;
- it gets wider towards its surface, never narrower. A record that puts 90% of the water into the lowest half of the dam's height says the opposite.

Where both cannot be true (13 of 242 dams tried), setup asks, and offers the level that the volumes give. The dam's papers are the best answer. The same goes for a record with one number
for the normal and the maximum storage, which 1 dam in 25 has: OpenEAP then works out the volume at the top of the dam from the lake's area, and asks for the real one. Such a record does not
tell where the pool stands either, so without a level from the lidar the pool is taken to stand at the crest of the spillway.

The pool is held against the spillway too, because an open spillway lets everything above its crest run off, and a model that starts with a higher pool drains it from its first minute. OpenEAP
works the spillway out from the width and the discharge in the National Inventory of Dams. Where its crest comes out below the pool (1 dam in 20), the width is not the one that passes this
flow: the crest moves to the pool, and the length follows so that the same flow passes with the water at the top of the dam. Where that length would not fit on the dam, or where the two
levels are your own, setup asks which one is right. A spillway with gates is not asked about.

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

## Cascade failure: one yes or no per dam

If another dam on the river could fail along with yours, the flood is different, and only an engineer can say
whether to count on it. So OpenEAP looks for those dams itself and asks one question about each that matters.

**Finding them.** Downstream: the dams USGS NLDI lists on the flow path, plus National Inventory of Dams (NID) dams
that sit on it (not one just up a side stream, even if it carries the river's name). Upstream: the dams on the mainstem, plus NID dams inside the watershed (within 15 miles). Each is
matched to its NID record by name and place, which gives its type, height, storage, spillway capacity and hazard
class. Saddle dams and dikes on the same reservoir are left out: they
carry your dam's NID ID with a suffix, or their own ID with the same storage.

**Which ones are asked about.** All of these have to hold:

| Test | Rule | Where it comes from |
|---|---|---|
| Sizeable | at least 25 ft high, or 50 ac-ft of storage | lower bounds of the USACE "small" size class, 33 CFR 222.6, Appendix D, Table 1 |
| Downstream: likely overtopped | the breach volume its spillway cannot pass, V (1 - Q / Qb), is more than its storage above normal pool. On the flood day the storm already uses part of both | triangular flood hydrograph; the arriving peak Qb is the routed breach flood of the screening corridor |
| Downstream: changes the flood | its own breach peak is 10% or more of the flood there | OpenEAP's threshold, not a regulation |
| Upstream: changes the flood | its storage is 10% or more of what your dam releases | the same threshold |

The question shows those numbers, then two buttons (or `y` / `n` in the terminal) and a line for the reason, which
goes in the report. A sizeable dam that passes the flood is taken to hold; it stays under All inputs, where you can
open it and say otherwise. A dam under the size limits is only listed in the gate report, and one past the end of the
screening corridor is listed as not screened. OpenEAP never adds a cascade
failure by itself, and the AI helper cannot answer this question.

**What a yes does.** The flood corridor is computed again: a downstream dam's own breach is routed from there down and
added to the flood, and an upstream dam's storage is added to the volume your dam releases. The places, homes and roads
in the corridor are looked up again too; the lidar samples and side streams already in the research folder are reused. `hec/ras_plans.md` and `hec/ras_breach_data.md` then carry the second dam's
breach, triggered when the water reaches its crest, so HEC-RAS confirms or refutes the overtopping. The maps mark the
dam and say that its failure is included, and the EAP gate checks that its owner is in the notification contacts.

Breach of the second dam: Froehlich (2008) for earth and rockfill; for concrete, masonry and timber dams the ranges of
FERC Engineering Guidelines Chapter 2, Appendix II-A, Table 1 (arch: the whole crest; gravity: half the crest length;
both in 0.1 hour). For a gravity or masonry dam that is an upper bound, and it can be far too much for a long crest: enter
the width of the monoliths that would go (`breach_width_ft`) and the time (`breach_time_hr`). The rest comes from NID
numbers: replace them with the dam's drawings where you can.

```yaml
cascade_dams:
  NY00123:                 # the NID ID
    name: Lower Mill Dam
    include: true          # true: it fails too; false: it holds
    note: Earth dam with no overflow protection
    max_discharge_cfs: 2100   # optional: any value here replaces the NID's
    breach_width_ft: 90       # optional: in place of the estimate, and breach_time_hr
  old_mill:                # a dam research missed: enter it in full
    include: true
    river_mile: 3.4
    height_ft: 26
    max_storage_acft: 180
    crest_length_ft: 150
    dam_type: Masonry
```

References: FERC Engineering Guidelines, Chapter 2, Sections 2-3.1.4 and 2-4.1.5 (route the failure wave to see whether
a downstream dam would breach) and Chapter 6, Section 6-3.2.2 H (decided case by case; the routing includes the
failures); FEMA P-946 (2013), Sections 4.5 and 5.1; NYSDEC TOGS 3.1.5, Section IV.D.8; Washington Department of Ecology
Publication 92-55E, Section 5.3.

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
   | HEC-RAS results of your own (zip), if you have a model | Checks the OpenEAP results format, saves it in `ras_results/` |

4. **I don't have it**: shows exactly what OpenEAP will assume, calculate or download instead, and
   which gate check will flag it.

Every answer is saved in `project.yaml` under `input_sources`, and the draft EAP lists them in Appendix E.

## Optional AI helper

An AI helper adds two things: it **reads documents** (inspection reports, design reports, drawing notes,
state letters) and pulls out input values, and it **answers questions** ("where do I find the PMP?")
and picks values out of what you type. Choose one:

- **A local open-source model through [Ollama](https://ollama.com)**: install Ollama, then `openeap ai --get`
  downloads the model that fits your computer's memory. Pick it in the UI or run `openeap setup --ai ollama`. Nothing leaves
  your computer. Set `OLLAMA_HOST` if it runs elsewhere and `OPENEAP_OLLAMA_MODEL` to choose another model.
- **Claude**: `pip install "openeap[agent]"`, `ant auth login` (or set `ANTHROPIC_API_KEY`), then pick
  Claude or run `openeap setup --ai claude`.

Whichever you use, the helper cannot put a value in your project by itself:

- each value must come with a quote, and the quote must be found word for word in the document (or in
  your message), with the same number in it; anything else is rejected and counted;
- you accept each value, and its source (document, page, quote) is recorded.

Small local models miss more values than large ones, but the quote check keeps what they do return honest.

Questions about the HEC models themselves go to [the helper](helper.md), which works without any AI model too.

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
   b) Back to: Drainage area
   q) Save and quit
```
