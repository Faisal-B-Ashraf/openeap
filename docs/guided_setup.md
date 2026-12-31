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
For a 1D model take HEC-RAS 6.6 and not 7 ([why](hec_models.md#hec-ras-7-in-1d)).
Their variables are not setup questions: OpenEAP fills in every one and shows you the two lists before it runs each
program. See [HEC-HMS and HEC-RAS](hec_models.md).

## Several dams

Each dam has a folder of its own with a `project.yaml` in it. The page lists the dams of the folder in which it was started (for the file **Start OpenEAP** that is
`OpenEAP projects` in your Documents) and opens the one you worked on last. **A new dam** begins another one; its folder is named after the NID ID or the dam. **A project
file somewhere else** opens one by its path. What was typed, drafted or found for one dam does not go along to the next.

## How it decides what to ask

The rule: **OpenEAP never asks for what open data can supply or compute.** It asks only where a human
decision or a document is genuinely needed.

1. **Filled in automatically.** When research has run (from the page, `openeap setup`, or `openeap research`),
   every empty input that an official service supplies is filled in and recorded with its source and
   "filled in automatically": the downstream locations (road and rail crossings, buildings, critical
   facilities in a screening flood corridor; see [How downstream locations are found](#how-downstream-locations-are-found)), hydraulic length (the longest way of water inside the watershed, over the USGS 3DEP lidar's ground), land slope (USGS 3DEP), the area-weighted curve
   number (MRLC NLCD 2021 land cover + NRCS SSURGO soil groups, TR-55 Table 2-2), the datum offset to NAVD88
   (lidar crest tied to the top of dam, [or the lake to the normal pool](#pool-level-and-storage)), the normal pool (lidar pool on the flight date), the reservoir's storage at each level ([measured in the lidar](#the-reservoirs-volume-and-its-spillway-in-the-lidar)), dams downstream
   (NLDI). Automatic values follow the research when it is refreshed. Values you, a file, a document or NID
   provided are never replaced.
2. **Computed or downloaded.** Lag time (SCS lag equation, shown with its value), the 24-hour PMP (read from
   the HMR-51 maps at the dam for the drainage area, shown with its value and figures), the storage curve, the
   sunny-day pool, NOAA Atlas 14 rainfall ([Oregon and Washington](#oregon-and-washington) have none).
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
   contacts (and the PMP west of the 105th meridian, and the rain in [Oregon and Washington](#oregon-and-washington)). A required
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
| ⚪ optional | Not provided, and OpenEAP does well without it, for example the results of a HEC-RAS model of your own | No |

**← Back**, at the top of each question, returns to the one before it, with your answer and its source still in
their boxes, also when you had skipped it. Change it, or press *Leave it as it is*; setup then goes on with the first
open question. Text you typed but did not save is still there when you return to its question. Back works in a new
window too: it starts from the answers in the project file. In the terminal it is `b`.

Any value can still be changed under **All inputs**. Research written by an older OpenEAP version is
refreshed automatically the first time the page opens it (when the services can be reached). In the
terminal `openeap setup` offers it, and the report of `openeap run` says when a research is an older one's.

**When a service does not answer.** The look-up asks 19 public services, and now and then one of them is out of order. What it would have told is then *not known*, which is another thing than *there is none*. The setup page
lists what is missing and what the plan lacks for it, and "Refresh research" looks it up again. Until then the gates, the lists of the HEC models and the draft say "not known": the draft writes that its list of places is not
complete, and before a model runs without the roads or the side streams below the dam, OpenEAP asks whether to go on without them.

**How far down the river.** The look-up goes 15 miles down the river, and the maps and the HEC-RAS model can go as far. Where the flood still matters at that point, the review page says so after the run and offers a longer one, which
looks further down the river first ([how far is far enough](hec_models.md)). To look further by yourself, open *How far down the river to look* on the setup page, enter the miles and look the dam up again, or run
`openeap research <project file> --miles 25`. OpenEAP keeps the number in project.yaml (`reach_mi`).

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
west of the 105th meridian (HMR-49, 55A, 57 or 59, or the state's own study).

**Alaska, Hawaii, Puerto Rico and the other islands.** The stream map that OpenEAP follows, [NHDPlus](https://www.epa.gov/waterdata/nhdplus-national-data), covers the 48 contiguous states. Elsewhere OpenEAP finds
neither the river below the dam nor its watershed, and it can't build the HEC-RAS model. It says so at the top of the setup and in the gate report. HEC-HMS, the calculations and the EAP work with your own numbers,
and a HEC-RAS model of your own can be looked over on the page **Check a model made elsewhere**. No dam there has been tried.

<a id="oregon-and-washington"></a>
**Oregon and Washington.** NOAA Atlas 14 covers every other state, and its successor Atlas 15 is due in September 2027 at the earliest
([NOAA](https://water.noaa.gov/about/atlas15)). In these two states setup asks for what the atlas would have told: the 24-hour rain of the design
storm where the rule is a storm of so many years, or the PMP where the rule is the PMF. It names the sources: Oregon's
[maps up to the 1,000-year storm](https://www.oregon.gov/ODOT/Programs/ResearchDocuments/SPR656_Rainfall_Analysis_Final_Report_web.pdf), Washington's
[Technical Note 3](https://apps.ecology.wa.gov/publications/documents/9255g.pdf) for dam safety, NOAA's older
[Atlas 2](https://www.weather.gov/owp/hdsc_noaa_atlas2) and the [PMP reports](https://www.weather.gov/owp/hdsc_pmp). The storm gets the shape that the
NRCS gives for the place: type IA west of the crest of the Cascades, type II east of it. [Washington's highway manual](https://wsdot.wa.gov/publications/fulltext/Hydraulics/HRM/App4C_2014.pdf)
says that type II does not fit the storms on record in the east of the state, and the NRCS itself
([Engineering Handbook, Part 630, Chapter 4](https://directives.nrcs.usda.gov/sites/default/files2/1712930592/29495.pdf)) advises against its old types without a look at the local rain, so ask the state's dam safety office which storm it wants.
You can pick another type on the list of HEC-HMS values. The gate asks for a sign-off on the depth, because there is no table to check it against.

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

A line of the length on record does not show every dam: the crest bends, the record counts something else, or its height counts from the foundation and not from the ground below the dam. So OpenEAP looks again, with
lines of 500, 200 and 1,200 ft, then for a dam of six tenths of the height on record, and last on the small streams around the point that no map has, because the drainage area on record can be wrong too. What it finds then
has to be the dam on record: at the same place as the best line of the length on record, or about as long. A lower dam and one on such a small stream count only with a lake of half to twice the acres on record. Of 350 dams
tried, 92 did not show at first. These looks find 55 of them, 23 of which stand more than 150 ft from the inventory's point: Lower Shaker Lake Dam in Cleveland would have stood in the middle of its own lake, 585 ft away.

**Dams that bend.** The search goes by a straight line. From there OpenEAP walks along the crest to both ends, as far as the dam is long on record, and keeps the way that it took. The reservoir, its ways out and the land below the dam
go by that way. Of 272 dams that show clearly, 45 bend so much that the crest gets farther from the straight line than 15% of the dam's length. At Benbrook Lake in Texas the line ran through the lake itself, and the lowest way out of
the reservoir seemed to lie in it. Along the real crest it is the spillway.

The question shows all places on an aerial photo with links to a map. Your answer is kept as `dam.place`. When it differs from what research went by, research has to run again, and the page says so.

## The dam's own stream and its watershed

The national stream map (NHDPlus V2) leaves many a small stream out. Of 1,205 high hazard dams between New York and Virginia, 15% stand more than 1,200 ft from every stream on it. The service that answers for the map then
names the larger stream whose land holds the dam's point. Its watershed is several times too large, and a flood that begins down there misses the homes right below the dam. On a mapped stream, too, the map's watershed goes down to
the next confluence: at a third of 788 such dams it is more than 1.25 times as large as the one in the inventory, at a fifth more than twice. The storm's flood then comes into the lake too late and too low.

So OpenEAP lets the water run over the ground that the lidar shows, in cells of 35 ft: down the steepest way, out of a hollow over the lowest place of its rim, and under the bank of a road, because the lidar shows the bank and not its
culvert. All ground whose water comes into the dam's lake is its watershed, and the longest way of water in it gives the lag time.

- **The dam's stream is not on the map.** OpenEAP also looks for the dam on the streams that it finds in this way. When the dam stands on one that the map leaves out, the river begins there and runs down to the first mapped stream,
  which brings its own water as a side stream. The gate `research.own_stream` asks you to look at the way on the satellite map. If the lidar doesn't show the dam either, OpenEAP takes the stream at the point when it has about the area
  on record and the mapped one hasn't, and says so.
- **Which watershed counts.** The one whose area is nearer to the record. Where no record has it, as at 8% of the high hazard dams, the lidar's counts when the dam shows in it and the mapped stream above the dam runs through it. Then
  setup fills it in, and if the map's is 1.5 times as large or more, the gate `research.watershed` asks you to compare the two.
- **Another mapped stream has the area.** The inventory's point can lie on the land of a side stream while the dam stands across the river beside it. At Navarro Mills Lake in Texas the map answers with a brook that drains 11.5 square
  miles. 320 are on record, and the creek with that area runs half a mile away. OpenEAP takes the stream near the point that has the area on record, unless the lidar shows the dam on another one. The gate `research.mapped_stream`
  names both. So it goes, too, where two streams meet right at the dam: Glendale Dam in Pennsylvania has 41.9 square miles on record, each of the two streams drains 21, and OpenEAP follows the one that both make.
- **Neither fits.** The point lies more than 500 ft from the stream, the areas differ by half, and the lidar shows nothing better: the gate `research.which_stream` asks where the dam really stands. If more than 15 square miles are on
  record and a stream with that area runs within three miles, the question names it and the place where it comes nearest. At Tourist Park Dam in Marquette, Michigan, the Dead River runs a mile from the point on record.
- **Only the shore is on the map.** The national map draws the shore of the sea and of the Great Lakes as if it were a stream, and the land beside it belongs to no river. A dam there on a creek that the map lacks gets the shore for
  its stream: 42 dams with a high or significant hazard in New England, around the Great Lakes and in the Northwest stand like that. The map gives Lower Shaker Lake Dam in Cleveland 3,485 square miles, where 4.8 are on record.
  OpenEAP follows the creek in the lidar down to the shore. If the lidar doesn't show it, the gate `research.gaps` says that nobody knows yet which way a flood takes.
- **The area on record is far off.** A dam in Indiana has 1.62 square miles on record, and 0.156 drain to it, a slipped decimal. The peak of the design flood would come out about ten times too large. When the project's number and the
  measured one are 1.5 times apart or more, setup shows both, and the gate `research.drainage_area` asks which one is right. It also says so when the map and the lidar agree with each other and not with the record.

The lidar's watershed is measured up to 15 square miles. Larger streams are on the map, and the piece down to the next confluence adds little to them.

### Acres where square miles belong

The National Inventory of Dams gives the drainage area in square miles. For about 3,750 of 4,950 dams in Missouri and 2,070 of 2,490 in Georgia it holds the acres of the state's own list instead, and for some in other states. About
1,650 of them are high hazard dams. At Bedgood's Lake Dam in Georgia 580 stand on record. With 580 square miles the design flood would be 3.3 million cfs and the water 268 ft over the top of the dam. 580 acres are 0.91 square miles.

Two things together give such a number away: the full reservoir would hold less than half an inch of the runoff from so many square miles, and no mapped stream near the dam drains them. OpenEAP then reads it as acres, looks for the dam
and its watershed with that, and compares.

- When 0.5 to 2 times as much drains to the dam, setup puts the area in square miles into the project. Its source names both numbers, and the gate `research.area_in_acres` asks you to confirm it.
- For an area that you typed, or where the watershed does not bear it out, setup asks which one is right.
- A project that has not been looked up yet gets the warning `intake.drainage_area` when its reservoir would hold less than a tenth of an inch.

Outside Missouri and Georgia most dams with such a number do stand on a river. There the number has to be at least twice the lake's own acres, and no river of more than 1,000 square miles may pass within three miles of the point: a
dam on the Hudson has thousands of square miles on record, and they are true.

## Pool level and storage

The sunny-day flood starts from the normal pool. Often no record gives its level, and OpenEAP takes the water surface that the lidar saw. If the reservoir stood low on the day of the flight,
the breach flood comes out too small, and nothing in the results shows it. So the level is held against the volumes on record:

- a lake cannot be deeper on average than it is at the dam, where it is deepest;
- it gets wider towards its surface, never narrower. A record that puts 90% of the water into the lowest half of the dam's height says the opposite.

Where both cannot be true (13 of 242 dams tried), OpenEAP takes the level that the volumes give, and setup asks with both of them. The dam's papers are the best answer.

Where OpenEAP has measured the reservoir in the lidar, it can tell a low day better. The record says how large the lake is at normal pool and how much water fits between that pool and the top of the dam, and
the ground above the lake shows at which level that is so. When both, and the level that the two volumes point to by themselves, lie higher than the water of that day by more than 12% of the dam's height, the
reservoir stood low. That is so at 1 dam in 15. At a water supply dam in Pennsylvania the lidar's water stands at 53 ft and the normal pool at about 69, which makes the sunny-day flood half as large again.
No record gives the lake's area at nearly 1 dam in 4. There the two volumes have to do, and they count only if the water that they leave below the lake goes with its area and its depth. At a dam in Utah, 92 ft high,
the lidar's water stands at 48 ft and the normal pool at about 83, and the sunny-day flood is more than twice as large from there.

Where the lake stood low, the lidar shows ground that is under water at other times, and with it the lowest way out of the reservoir. At 5 of the 17 dams that this happened to, it lies below the level that the volumes point to, at the dam
in Utah 9 ft. The volume on record for the normal pool can be that of a higher water level, and then the spillway shows the real one. Or something stands on the spillway's sill that the lidar leaves out: gates, boards, or the fusegates
that keep the lake at its old level over a sill that was lowered, as at Springton Dam in Pennsylvania. OpenEAP can't tell these two apart. So setup shows all three levels, with the way out on an aerial photo, and asks. Until you
decide, the level from the volumes counts, because it gives the larger flood.

The same question comes up for a record with one number for the normal and the maximum storage, which 1 dam in 25 has: OpenEAP then works out the volume at the top of the dam from the lake's area, and asks for the real one. Such a record does not
tell where the pool stands either, so without a level from the lidar the pool is taken to stand where the lake has the area on record, or at the crest of the spillway, or at 80% of the dam's height. Where the inventory
names flood control among the dam's purposes, the one number and the area are those of the reservoir when a flood has filled it, and the lidar's level is the pool that is kept.

A lake close below the top of the dam leaves little room above it, and at one dam in five the volume on record for the top is far more than fits there. Storage would have to grow with more than the
4.5th power of the depth, and the flattest lakes of the Bureau of Reclamation's
[guideline](https://damfailures.org/sites/default/files/wp-pdf/ReservoirSedimentationTechGuide10_1982.pdf) (Strand and Pemberton 1982, page 22) have 4.5. OpenEAP computed with such reservoirs until version
0.12.1, and they swallowed most of the design storm. What it does now depends on the level:

- It is your own, from the dam's papers, or counted down from a crest that the lidar shows clearly. Then the volume is doubtful. The flood is computed with the one that the lake's area gives, and setup asks for the real one.
- It is the lidar's and can't be counted on: the lake stands level with the crest that it shows, so the river runs over that wall and the top of the dam is higher, or no line of the dam is clear. Then setup shows two levels, the
  one that the volumes on record point to and the lidar's, and the flood is computed with the first until you decide.

**How the levels come to the ground.** The project counts from the streambed, and the maps and HEC-RAS count from NAVD88. The crest that the lidar shows ties the two together, because it is the top of the dam. Where the river runs over
all that the lidar shows of the dam, the lake does it: it stands at the normal pool, the streambed no higher than the ground right below the dam, and the top of the dam no lower than what the lidar shows. The offset then follows the
normal pool that you enter.

The pool is held against the spillway too, because an open spillway lets everything above its crest run off, and a model that starts with a higher pool drains it from its first minute. OpenEAP
works the spillway out from the width and the discharge in the National Inventory of Dams. Where its crest comes out below the pool (1 dam in 20), the width is not the one that passes this
flow: the crest moves to the pool, and the length follows so that the same flow passes with the water at the top of the dam. Where that length would not fit on the dam, or where the two
levels are your own, setup asks which one is right.

**Pipes and gates.** OpenEAP's models take every spillway as an open weir. A pipe that runs full lets out far less than a weir as long as its inlet: 18 ft of a riser's edge under 5 ft of water would be a weir for 600 cfs, and a
3 ft pipe through that dam, 33 ft high, carries about 180. Gates hold the lake above their sill, so with the sill as the crest the lake runs out before the flood comes. Either way the design flood comes out too low. So for a pipe
and for gates type in the **flow with the water at the top of the dam** in place of the length. The dam's papers have it in the rating curve. OpenEAP works out the weir that lets out as much there. For gates the crest is the normal
pool, and the flow is that of the open gates, or less where a gate can stick. Setup asks about a spillway whose name says pipe, riser, culvert, low-level outlet or principal spillway (`intake.spillway_pipe`), and about gates whose
crest stands below the normal pool (`intake.spillway_gates`). In the national inventory 13% of the high hazard dams have a spillway with gates. OpenEAP puts its crest at the normal pool, or higher where its width and discharge on
record say so, and lets it pass that discharge with the water at the top of the dam.

**Where a sunny-day failure starts.** FEMA's default is the normal pool (FEMA P-946, Table 6-1), and at a dam that stores water it makes little difference. A dam that holds back floods keeps a small pool: at the 88 such dams
among 249 tried, the reservoir holds about five times as much at the crest of the spillway. After a storm it can stand that high for days, and a failure then sends a much larger flood down the valley without any rain. FEMA's table names
that level too. So where the flood from the spillway's crest is more than 1.5 times the one from the normal pool (70 of those 88 dams, and 10 of the others), setup shows both levels, volumes and floods and asks which of the two the
plan is made for (`breach.sunny_day_from`). At those 80 dams the larger flood is 3.5 times the smaller one in the middle, and at a dam in Connecticut 175,000 cfs against 5,700. Until you decide, the plan has the normal pool, and the gate
report keeps the question open. Any other level can be typed in as `breach.piping_pool_elev_ft`.

## The reservoir's volume and its spillway in the lidar

**The volume.** The volumes on a dam's record set the size of its breach flood, and they are often far off. So research measures them. A piece of ground belongs to the reservoir when its rain runs to
the lake, and what lies below the water's level is full. OpenEAP adds this up at 15 levels, from the lake to a little over the top of the dam, on cells of 12 ft or more, and fills in the storage table.
Below the lake the lidar sees nothing, so there the record's volume for normal pool stays. At Lake Needwood the table has 6,980 acre-feet at the top of the dam and the inventory 7,023. At 182 dams in
26 states the inventory is within 25% of the lidar at 63% of them, and more than 1.5 times too large or too small at 16%.

The table is a sign-off when you run the project (`research.auto.dam.stage_storage`), and `intake.volume_at_top` says how far the record is from it. A table of your own is never replaced. Where it holds
more than 1.5 times as much or as little as the lidar shows, setup asks.

**The spillway.** The same measurement gives the lowest way out of the reservoir over the ground, around the dam's ends or through an opening in its crest, how wide it is and where. At most dams that is the spillway, often a
grassed channel around the dam's end. At one dam in five it lies at the level of the lake: the lake itself runs off there, and the spillway's crest is the level of the lake.
The wall of a spillway can be narrower than the cells of the reservoir, so OpenEAP looks at the whole way from the lake to the valley again on cells of 3.5 ft. The width is that of the narrowest place on the way. Where the finest public
lidar was at hand, it comes within a quarter of the width on record at 12 of 16 dams, and within one and a half times at all of them.
No inventory gives its level: two dams in three have a discharge on record, one in three a width. OpenEAP goes by them in this order:

| What is known | What OpenEAP takes |
|---|---|
| A discharge and a width that can pass it | The crest follows from the two. `intake.way_out` holds it against the lidar: at 46 such dams the two agree within a tenth of the dam's height 93% of the time |
| Only a discharge, and the channel in the lidar passes between a third and three times as much | The crest stands at the way out, and the length is the one that passes the discharge on record with the water at the top of the dam |
| Only a discharge, and no such channel (a bridge over it, or narrower than the cells) | The crest stands at 88% of the dam's height, or at the normal pool if that is higher, and the length passes the discharge on record again. Enter the real spillway |
| The same at a spillway with gates, at a dam of concrete, masonry or timber, where the discharge is that of a pipe, or where the record has one number for both volumes | The crest stands at the normal pool |
| No discharge, or one that is less than a third of what the channel passes (often that of a pipe) | Setup shows the place on an aerial photo and asks whether it is a spillway |

A way out far below the top of the dam need not be a spillway. In August 2018 a flood cut deep into the ground beside West Fork Kickapoo 1 Dam in Wisconsin ([ASDSO](https://damsafety.org/incidents/WI00418-3333)), and the lidar shows that
gap. Where the lowest way out lies more than 0.4 of the dam's height below its top, setup and the gate report say that it can be damage, or a gap from work on the dam.

An open spillway can't hold the lake above its own crest. If the normal pool in your project stands higher than the way out, setup says so beside the offer, and asks for the pool once more when you take the spillway.

**Another way out.** A saddle between two hills, or a road over the divide, can lie lower than the top of the dam too. A large flood then leaves the reservoir there as well, often into another valley with other people in it.
OpenEAP looks along the whole rim. Where the design flood stands half a foot or more over such a place, more than 500 ft from the dam, it names the place, says where the water meets the stream again, and asks (gate `hydrology.other_ways_out`), and the
plan says that its maps leave this water out. HEC-HMS and HEC-RAS keep it behind the dam. OpenEAP says nothing where the water comes back to the stream within a mile of the place, as from a spillway beside the dam, or where it only fills an arm of
the reservoir.

Why 88%: 14,600 earth and rockfill dams in the inventory have a width and a discharge that give the level of the crest. Half of them have it between 83 and 94% of the dam's height, and 85% within a tenth of the height of
OpenEAP's guess. Up to version 0.12.1 every spillway without a level stood at the normal pool, which comes that close at 42%. At a normal pool stands the inlet of the pipe that takes the everyday flow. The spillway lies higher,
and a storm has to fill the room between the two first. So storms ran off too early: at 35 of 271 real dams the design breach is more than 15% larger with the new levels, and at two of them nearly twice as large. The draft EAP does not take such a level as a sign for an emergency: Emergency
Level 1 then begins halfway between the normal pool and Level 2.

## Larger rivers: the peak of the design flood from a study

OpenEAP works out the design flood as one storm that falls evenly over the whole watershed. The NRCS suggests no more than 20 square miles for that
([NEH 630, Chapter 16](https://directives.nrcs.usda.gov/sites/default/files2/1720461096/Chapter%2016%20-%20Hydrographs.pdf)), and one in five dams with a high or significant hazard has more. The peak can be far off there:

| Dam | Watershed on record | PMF in OpenEAP, from the inventory's record alone | PMF in studies of the dam |
|---|---|---|---|
| Lake Delhi Dam, Iowa | 347 sq mi | 159,800 cfs | [143,900 cfs](https://publications.iowa.gov/36622/1/122111_FINAL_Lake%20Delhi%20Dam_Design%20Alternatives%20Report.pdf) (2011) |
| Edenville Dam, Michigan | 985 sq mi | 208,500 cfs | [62,000 to 116,525 cfs](https://www.four-lakes-taskforce-mi.com/uploads/1/2/3/1/123199575/edenville_dam_design_basis_report_03.17.2021__2_.pdf) (four studies, 1994 to 2020) |

So setup asks for the peak that a study gives, and says of which flood: the one that the design flood rule asks for, as it runs into the reservoir, in cubic feet per second. Where the rule says 50% of the PMF, that is half of the PMF's own peak.
OpenEAP keeps the shape of its own flood and brings all of its flows to the study's peak. In HEC-HMS that is the ratio applied to the flood. Side streams below the dam keep the rule's storm and ratio. The gate `hydrology.sdf_peak` asks you to
confirm the number and shows OpenEAP's own beside it.

A study's peak helps at small watersheds too, and west of 105° W or over 20,000 square miles, where HMR-51 has no PMP: none is needed then, and the 1,000-year storm of NOAA Atlas 14 gives the flood its shape.

Without a study you can go on. The gate `hydrology.large_watershed` then asks you to confirm the computed peak, HEC-HMS's once it has run. It says when the watershed answers more slowly than the storm lasts, because several days of rain can bring a larger flood there, and where
to look for a better number: the dam's design or spillway study, the state's dam safety office, the county's flood insurance study, USGS StreamStats.

## Numbers that the record lacks

Of 19,313 dams with a high or significant hazard in the inventory of 2013, 27% lack at least one of these: the dam's length or height, the volume at its top, the lake's area, the drainage area. Research measures what the ground
shows, and setup fills it in with the source. The last column holds it against the record at the test dams that have the number.

| What is missing | What OpenEAP takes | Against the record |
|---|---|---|
| The dam's length | Its crest in the lidar, walked from the middle to both ends. A spillway up to 300 ft wide belongs to it. It ends at the hillside, or where the ground beside it is as high as the crest. You confirm it when you run the project (`research.auto.dam.crest_length_ft`) | 216 dams: within a factor of 1.25 at 79%, of 1.5 at 91% |
| The volume at the top of the dam | The volume on record for normal pool, and the room between the lake and the top of the dam | 231 dams: 1.25 at 61%, 1.5 at 82% |
| The volume at normal pool | The lake's area and its depth at the dam | 221 dams: 1.5 at 60%, 2 at 82% |
| The lake's area | The lake on the day of the lidar's flight | 224 dams: 1.25 at 57%, 1.5 at 71% |
| The drainage area | The watershed ([how it is measured](#the-dams-own-stream-and-its-watershed)) | |
| The dam's height | Nothing. The lidar does not see the streambed under water, so setup asks | |

Where the lidar does not show a volume, or shows one that can't go together with the other volume on record, setup offers a rough guess that follows from the other one, says what it goes by, and asks. It offers the length in the same
way where the lake stands as high as the crest, because the crest hardly shows there. A guess is never filled in by itself. A number of yours from drawings or a survey stays, whatever the lidar shows.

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

Where the river reaches the sea within the reach, the last section stands at its mouth, and research looks up high tide there: mean higher high water less NAVD88 at the nearest NOAA tide station that has both,
at most 60 miles away. The HEC-RAS model holds the sea at that level ([where the river ends in the sea](hec_models.md)). A stream can also come out into a large river that the tide comes up, like the Hudson, miles above the sea.
Research looks for that place in the lidar, and takes high tide from the station nearest to it. Where the river ends in one of the Great Lakes, which the ground at its end shows, the model takes that lake's ordinary high water
mark from the Corps of Engineers. The stream map leads many a river on along the shore, as if the beach were its lower course: 409 of 5,148 dams with a high or significant hazard in the ten river regions with a coast have that within
15 miles. The flood's way ends at the river's mouth. Where it is short, the sections of the corridor stand closer, so that at least a few of them lie between the dam and the shore.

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
carry your dam's NID ID with a suffix, or their own ID with the same storage. Miles count along the stream from your dam.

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

Many small dams upstream can matter together where none does alone: one storm falls on all of them. Where they hold 10% or more of the water behind your dam, the gate report asks the engineer to judge it (`research.cascade_together`), and
the draft EAP says that the maps leave their failure out.

**A dam that is missing.** The [national inventory](https://catalog.data.gov/dataset/national-inventory-of-dams-nid) lists dams of at least 25 ft with more than 15 ac-ft, dams
over 6 ft with at least 50 ac-ft, and those of high or significant hazard. An old mill dam or a farm pond can be missing. At the end of All inputs open *Another dam on the
stream*, or use the terminal:

```
openeap dams project.yaml                                   # the dams OpenEAP knows, with their keys
openeap dams project.yaml --add "Old Mill Dam" --mile 1.4 --height 20 --storage 300
openeap dams project.yaml --add NY00123                     # with its ID the inventory gives the rest
openeap dams project.yaml --change NY00456 --storage 650    # a better number than the inventory's
```

It needs a name, the place (miles along the stream, or latitude and longitude from a map), the height and the storage. Where nobody knows the storage, the surface
of the pond will do: OpenEAP then takes 0.4 x height x surface (USDA NRCS Agriculture Handbook 590, page 12) and says in the report that it is a rough number. A point more
than 1,000 ft from the stream that the flood follows is refused, because the flood doesn't come through a dam on a side stream. From then on the dam is like the others: screened,
asked about, in the HEC-RAS model, on the maps and in the EAP.

**Another dam or a dike at the same reservoir** is no cascade. It holds the same water, and when it fails the flood runs down from there, often into another valley. OpenEAP doesn't compute that in the project of the
main dam. It names the structures that the inventory has there, by this dam's ID or by the reservoir's volume, asks you to approve that the plan covers one dam alone, and says so in the plan (gate `research.same_reservoir`).
Make a project of its own for each whose failure can reach people.

**What a yes does.** The flood corridor is computed again: a downstream dam's own breach is routed from there down and
added to the flood, and an upstream dam's storage is added to the volume your dam releases. In HEC-RAS your dam then fails when the flood from above
has filled its reservoir, not before. The places, homes and roads
in the corridor are looked up again too; the lidar samples and side streams already in the research folder are reused. [The HEC-RAS model that OpenEAP makes](hec_models.md#other-dams-that-fail-too)
computes the second breach in the same run, and `hec/ras_plans.md` and `hec/ras_breach_data.md` carry it for a model that you make by hand. It is triggered when the water reaches its crest, so HEC-RAS confirms or refutes the overtopping. The maps mark the
dam and say that its failure is included, and the EAP gate checks that its owner is in the notification contacts.

Breach of the second dam: Froehlich (2008) for earth and rockfill; for concrete, masonry and timber dams the ranges of
FERC Engineering Guidelines Chapter 2, Appendix II-A, Table 1, and of HEC's manual (arch: the whole dam, narrower at the bottom like its
valley; gravity, masonry and buttress: half the length; timber crib: four times the height; all in 0.1 hour), as for [your own dam](hec_models.md#dams-of-concrete-masonry-and-timber). For a gravity or masonry dam that is an upper bound, and it can be far too much for a long crest: enter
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
  old_mill:                # a dam research missed, as the form writes it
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
   It takes one to four minutes, because OpenEAP measures the dam, its reservoir, its stream and its watershed in the
   lidar. The page and the terminal say so beforehand and show a bar that names the step and the time left.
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

### Editing the project file by hand

`project.yaml` is a plain text file, and you may change it in any editor. OpenEAP reads it again before every step. If it can't, it names the line and the cure and changes nothing:

```
$ openeap run mydam/project.yaml
Error: project.yaml can't be read. The mistake is in line 10 or just above it: `name: Needwood: the lake`. A text with a colon
and a space in it needs quotes around it. Open the file in a text editor and mend it there. Nothing was changed.
```

A name that OpenEAP doesn't know, usually a typing mistake, would leave its value unused. The first gate lists such names with the one you probably meant, and for a HEC-HMS or HEC-RAS variable the
[troubleshooter](troubleshooter.md) asks which of the two values the run should use. The same goes for a value that a variable can't take, such as `step_s: fast`.

Write an hour and a half as `1.5`. OpenEAP refuses `1,5` and `1:30`, which other programs would take for 15 and for 90.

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
Look the dam up in official sources now (NID, USGS, FEMA)? That takes about 1 to 4 minutes. [Y/n]: y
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
   a) I don't have it: Worked out from the volumes at normal pool and at the top of the dam.
   s) Skip for now
   b) Back to: Drainage area
   q) Save and quit
```
