# HEC-HMS and HEC-RAS

OpenEAP runs both programs for you and passes the results of one into the other. Before each run it shows you
every variable it will use, already filled in with a suggested value and the reason for it. Change any of them,
or none.

## What you need

OpenEAP does not include either program. Install both on the computer that runs OpenEAP (they are free):

| Program | Version | Download |
|---|---|---|
| HEC-HMS | 4.4 or newer (tested with 4.13 and 4.14) | <https://www.hec.usace.army.mil/software/hec-hms/downloads.aspx> |
| HEC-RAS | 6.0 or newer, on Windows (tested with 6.2) | <https://www.hec.usace.army.mil/software/hec-ras/download.aspx> |

Guided setup starts by looking for them and says which it found. If yours is somewhere unusual, set `OPENEAP_HMS`
or `OPENEAP_RAS` to its folder. Open HEC-RAS once by hand after you install it, so that you can read and accept its terms.

Without them, everything up to the breach stage still works: OpenEAP's own SCS and level-pool calculation stands in
for HEC-HMS, with a warning in the gate report. The hydraulics stage stays closed until there are HEC-RAS results.

## The order

```
rain, watershed, reservoir ──▶ HEC-HMS ──▶ pool and flood into the reservoir, side streams ──▶ breach ──▶ HEC-RAS ──▶ maps
         list 1 (you review)                                                              list 2 (you review)
```

- In the app: page **2. HEC models**. Both lists are there, each with a Run button. The programs run in the background.
- In the terminal: `openeap models project.yaml` walks through both lists. Or, one step at a time:

```bash
openeap models project.yaml --list hms                 # every HEC-HMS variable, its value and the reason
openeap models project.yaml --set hms:curve_number=80  # change one (by name or by its number in the list)
openeap models project.yaml --reset hms:curve_number   # back to the suggestion
openeap models project.yaml --run hms
openeap models project.yaml --set ras:method=1d        # your answer to "1D or 2D?" (1d or 2d)
openeap models project.yaml --list ras
openeap models project.yaml --run ras                  # or --run all
```

- With the Claude agent (`openeap agent`): it shows you each list before it runs a program, and cannot run one whose list you have not seen.

OpenEAP asks one question before the HEC-RAS list: do you want a 1D or a 2D model? It suggests one and says why, but it does not run HEC-RAS until
you have answered.

What you change is saved in `project.yaml`, and the calculation record keeps both your value and the suggestion. When an input
changes after a run, the gate report says that the results are out of date.

## How long it takes

Before anything runs, OpenEAP lists the steps with the time each takes on your computer, in the app, in the terminal and when you use the agent. The question
1D or 2D shows the time of both. While the programs run you see a progress bar: the step, the time so far, the time left and when it will be done. In the app you
can leave the page meanwhile. Keep the computer on and awake.

The times come from the size of the model (cells or cross sections, computation interval, hours of flood) and from runs measured on Lake Needwood, 14 miles of
valley, on an ordinary 8-core computer: 48 to 68 minutes in 2D, 11 in 1D. OpenEAP compares them with what your computer really needs, so the next estimate is closer.
It keeps those few numbers in a file of its own (`%LOCALAPPDATA%\OpenEAP\pace.json`, or `~/.cache/openeap/pace.json`), nothing about your project.

## 1D or 2D?

| | 1D | 2D |
|---|---|---|
| What it is | Cross sections along the river; one water level per section | A mesh of cells over the valley; water goes wherever the ground lets it |
| Time to run | Minutes | Up to an hour or more |
| Good for | Valleys with two clear sides, long rivers, a first look, many what-ifs | Flat ground, towns, side valleys, places where the flood splits; the maps of the EAP |
| Weak where | The flood leaves the valley, spreads over a plain or runs up a side valley | Very long rivers, where the cells get too large |

Both use the same HEC-HMS flows, lidar, Manning's n, breach and runs, and both fill the same maps, depths and arrival times. Each keeps its own HEC-RAS
project (`out/hec/ras/model` and `model_1d`), so you can run one, change your answer, and run the other. The maps use the last one you ran.

How far the two are apart on Lake Needwood, design flood with the breach (HEC-RAS 6.2; elevations from the streambed at the dam):

| River mile | Peak flow 1D / 2D, 1,000 cfs | Highest water 1D / 2D, ft | Water up 1 ft after, hours, 1D / 2D |
|---|---|---|---|
| 2.2 | 127 / 129 | -3.4 / 1.4 | 0.41 / 0.43 |
| 4.2 | 109 / 111 | -21.8 / -24.0 | 0.76 / 0.79 |
| 6.2, above a railroad bank | 73 / 88 | -23.1 / -29.8 | 1.14 / 1.17 |
| 8.2, below it | 59 / 74 | -66.5 / -62.0 | 2.16 / 1.68 |
| 14.2 | 61 / 70 | -110.3 / -103.0 | 3.98 / 3.15 |

Down to the railroad they agree within 3% in flow and 1 to 5 ft in level. At the railroad 1D holds back more water than 2D does; see
[how much passes under a bridge](#how-much-passes-under-a-bridge). Of all the ground that either model floods, both flood 82%.

## What is on the lists

**HEC-HMS** (28 variables, plus two for each side stream): design flood rule, storm type (Atlas 14 balanced storm, SCS Type II
or III), PMP depth, where the heaviest rain falls, areal reduction; drainage area, loss method and curve number, initial
abstraction, impervious area, transform method, lag, peak rate factor, base flow; starting pool, normal pool, crest,
weir coefficients, every outlet, storage curve; curve number and lag of each side stream; time step, length and start of the run.

**HEC-RAS, 2D** (66 variables, plus one for each kind of land cover in the valley): map projection, datum, terrain; river length, room
beside the flood, cell size, cell and face filters; Manning's n of the stream channel and of each kind of land cover, width of the channel; crest width and weir coefficient; breach formula, width, side slopes, time to form, overtopping
or piping, trigger pool for each failure; inflow, side streams, downstream slope, culverts; equations, computation
interval, Courant limits, output interval, start and length of each run, tolerances, iterations, turbulence, cores.

**HEC-RAS, 1D** (60 variables, plus the land cover): the same ground, dam, breach and flows; distance between cross sections, how far they go past the flood
and up the valley sides, step of their property tables; extra roughness right below the dam and how far it reaches; least flow in the river; solution method,
computation interval, time to settle before the start, mixed flow and its two numbers, theta, tolerance, iterations.

## What OpenEAP builds in HEC-RAS: 2D

A storage area for the reservoir, the dam as a connection with its crest, spillway and breach, and one 2D flow area for the
valley on USGS 3DEP lidar in NAVD88 feet. The side streams enter where each one meets the valley. The runs:

| Run | What it is |
|---|---|
| `sdf_no_breach` | The design flood with the dam intact (the reference for arrival times) |
| `sdf` | The same flood, and the dam fails when its pool peaks |
| `sunny_day` | The dam fails at normal pool in fair weather |

Results go into the maps (limits, depths), the arrival times and the downstream table. Everything is in `out/hec/`: open
`out/hec/hms` in HEC-HMS and `out/hec/ras` in HEC-RAS to look at the models or keep working on them.

Manning's n comes from the National Land Cover Database (30 m), with the stream drawn into it: OpenEAP follows the lowest ground in the
lidar near the mapped river, and makes the channel as wide as its drainage area suggests (the nationwide curve of Bieger and others, 2015).
Each class starts at the middle of the range in the HEC-RAS 2D manual. The model has it as a normal RAS Mapper land cover layer, so you can
see it, and edit it, in HEC-RAS. If the land cover server is down, OpenEAP takes USGS's Annual NLCD of the same year. If that is down too, it
uses the land cover at the nearest of about 400 points it looked up before, or else one value beside the stream. The notes say which.

The spillway goes where the ground below the dam is low enough to take its flow, clear of the breach where there is room
(HEC-RAS refuses a dam whose top is lower than the ground it pours onto). The first cells below the breach are cut down to its bottom:
on a hillside they would hold water above the pool and make the breach flow jump. If the sunny-day flood has not passed the end of the valley when
its run ends, OpenEAP runs it again for longer. A first look at the largest flood,
on a wide mesh of large cells, shows how far the water spreads. The real mesh then covers that ground and the room beside it, no more.
Where a road or railroad crosses the valley on a bank of 3 ft or more, the cells are lined up in pairs along its top, so that the faces between
them lie on the crest, as with a breakline. On a plain grid a quarter of the flood ran through one railroad bank of the Lake Needwood model.
A side stream enters where its mapped line (NHDPlus) crosses the edge of the mesh, and OpenEAP finds its bed in the lidar from there to the river.
If a road bank or a dam stands across that bed, the lidar shows it as solid and the stream would fill the ground behind it, so OpenEAP cuts the bank
open, down to the bed beside it, and the notes list it. Rises longer than 1,000 ft are left as they are: that is ground over a buried stream, and
a flood runs over it. A reservoir on a side stream whose dam stands above the river's flood is left out of the mesh, and the stream comes in over that dam.
Otherwise its dam is cut open like a bank. Either way the reservoir holds nothing back, which is on the safe side.
OpenEAP lowers the breach trigger if HEC-RAS's
own pool peaks lower than HEC-HMS's. When the pool and the water below the
dam stand almost level after the peak, HEC-RAS's flow through the breach jumps between steps; the hydrograph at the dam then follows the
falling pool. All of this is noted in the gate report.

## What OpenEAP builds in HEC-RAS: 1D

A storage area for the reservoir at the head of one river, the dam as an inline structure with its crest, spillway and breach, and lidar cross sections down
the valley. OpenEAP

- puts the sections at most 0.15 of the depth over the bed slope apart (Samuels' rule) and never over 500 ft, closer together at the dam, square to the valley,
  and turns them until none crosses another;
- runs them up both valley sides until they are well above the flood. Quick first looks at the largest flood show whether the water reaches the end of
  one; if so, the sections go up to that water and beyond;
- counts the side valleys the flood backs into as storage: the nearest section gets a strip that holds as much water at each level and carries none. Without
  it the flood would arrive too soon and too large far down the valley;
- lays a section along the top of each road or railroad bank that has a real opening (a bridge, a railroad, a stream draining over 5 square miles), with
  no other section within 300 ft, because HEC-RAS swings between sections that are close together and unlike each other. The water goes through the
  opening and over the road, and the bank holds the rest back. Where the water narrows into the opening and widens again it loses 0.3 and 0.5 of the change
  in velocity head ([HEC on these losses](https://www.hec.usace.army.mil/confluence/rasdocs/rasum/6.5/entering-and-editing-geometric-data/viewing-and-editing-data-through-tables/contraction-and-expansion-coefficients-unsteady-flow));
- cuts the channel down to the streambed at the dam where the lidar shows the stream's water instead of its bed (at most half a mile), so that the breach can drain;
- gives each its stream channel between the banks and the land cover's Manning's n beside it, doubled right below the dam and back to normal over half a mile
  ([HEC's guidance](https://www.hec.usace.army.mil/confluence/rasdocs/ras1dtechref/6.3/performing-a-dam-break-study-with-hec-ras/mannings-roughness-coefficients) is
  to double it; the distance is OpenEAP's choice);
- marks low ground behind a ridge as storage: below the top of the ridge it carries no flow, above it the water flows (permanent ineffective flow area);
- keeps at least 1% of the breach's peak in the river, because a 1D model gets unstable in a nearly dry one
  ([HEC's rule of thumb](https://www.hec.usace.army.mil/confluence/rasdocs/ras1dtechref/6.2/performing-a-dam-break-study-with-hec-ras/initial-conditions-and-low-flow));
- solves it with the finite volume method, which holds up better when a flood wave runs down a nearly dry river
  ([HEC on the 1D options](https://www.hec.usace.army.mil/confluence/rasdocs/r2dum/6.5/running-a-model-with-2d-flow-areas/new-1d-computational-options)). You can choose
  finite difference instead; mixed flow is then on, so that the water may run fast below the breach and in steep places
  ([HEC on steep streams](https://www.hec.usace.army.mil/confluence/rasdocs/ras1dtechref/latest/performing-a-dam-break-study-with-hec-ras/modeling-steep-streams)).

Before the sunny-day breach the river settles for 6 hours at its average flow, and what still drains away after that is not taken for the flood.
If HEC-RAS is not stable, OpenEAP tries a shorter interval, then the other solution method, and notes what it used. If none of them runs cleanly, it keeps the
finished run with the smallest errors, and the checks tell you about them. It does not change a value you set.
The flood limit is drawn on the lidar from the water levels at the sections, evenly between one and the next. Low ground that the water cannot reach from
the river stays dry. Up the side valleys the flood is drawn at the level of the river beside them, for at most 5,000 ft.

## How much passes under a bridge

A bank across the valley makes the flood squeeze through its opening, and an opening passes no more than critical flow at the water level above it. OpenEAP holds
the flow HEC-RAS sends through each bank against that (`hydraulics.bank_openings`). On Lake Needwood, 2D sent about 75,000 cfs through a railroad opening some 50 ft
wide where at most about 57,000 can pass at that level: the whole drop of 18 ft happened across one row of cell faces, because the cells (100 ft) are wider than the
opening. The water above the bank is then too low on the 2D maps, by up to 10 ft there, and the flow below it too high. The 1D model, with a section
along the top of the bank, stayed within what can pass. Where homes stand above such a bank, put the real bridge or culvert into HEC-RAS.

## What it does not do yet

- In 1D, bridges are openings in a bank, not bridge structures, and small culverts and their banks are left out. Choose 2D where one of those matters.

- Other dams that fail too (cascade) are not in these runs. The hydraulics gate says so; add them in HEC-RAS and bring the results.
- Buildings are part of the "developed" land cover classes, not separate blocks. Manning's n of one land cover class does not change with depth.
- Cell faces follow the banks of roads and railroads that cross the river, not levees or roads beside it. Look at the mesh there.
- Bridges are openings in the terrain, not structures with a deck: OpenEAP cuts the bank open where there is a bridge in the National
  Bridge Inventory, a railroad, or a river that drains over 5 square miles, as wide as the stream beside it. Smaller culverts stay
  blocked. You can block or open them all on the list. State guidance differs: Maryland's, for one, goes by the size of the culvert and
  its distance from the dam.
- It does not make the 100-year run that is compared with FEMA's study.
- The hydraulics gate always asks a PE to review the model. A model that ran is not yet a model that is right.

To use a HEC-RAS model of your own instead, see [the results format](ras_results_format.md).

## Windows 11 and HEC-RAS 6.0 to 6.3

These versions call a Windows tool, `wmic`, that newer Windows 11 no longer has, and stop with "forrtl: severe (24)". OpenEAP
puts a small stand-in on the path while HEC-RAS computes. It changes nothing in Windows or in HEC-RAS.
