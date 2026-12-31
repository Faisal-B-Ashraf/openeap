# HEC-HMS and HEC-RAS

OpenEAP runs both programs for you and passes the results of one into the other. Before each run it shows you
every variable it will use, already filled in with a suggested value and the reason for it. Change any of them,
or none.

## What you need

OpenEAP does not include either program. Install both on the computer that runs OpenEAP (they are free):

| Program | Version | Download |
|---|---|---|
| HEC-HMS | 4.4 or newer (tested with 4.13 and 4.14) | <https://www.hec.usace.army.mil/software/hec-hms/downloads.aspx> |
| HEC-RAS | 6.0 or newer, on Windows (tested with 6.2, 6.6 and 7.0.1), but not HEC-RAS 2025, which is another program. For a 1D model take [6.6 and not 7](#hec-ras-7-in-1d) | <https://www.hec.usace.army.mil/software/hec-ras/download.aspx> |

Guided setup starts by looking for them and says which it found. If yours is somewhere unusual, set `OPENEAP_HMS`
or `OPENEAP_RAS` to its folder. Open HEC-RAS once by hand after you install it, so that you can read and accept its terms.
HEC's versions stand side by side on one computer. Where OpenEAP finds an older 6 beside version 7, it takes the 6 for 1D and the 7 for 2D.

Without them, everything up to the breach stage still works: OpenEAP's own SCS and level-pool calculation stands in
for HEC-HMS, with a warning in the gate report. The hydraulics stage stays closed until there are HEC-RAS results.

### Try them first

On the page of a new installation, press **Try HEC-HMS and HEC-RAS**. In a terminal:

```bash
openeap selftest             # a small dam in Tennessee, in 1D and in 2D
openeap selftest --only 1D   # only the 1D model
openeap selftest --more      # also with a culvert and bridges under the roads
```

This runs a dam whose floods are known through the HEC-HMS and the HEC-RAS of your computer. Its ground, rain and records are part of OpenEAP, so it needs no
network. It holds the largest flow, the highest water and the time until the water comes against the floods of OpenEAP's own lab, at four places below the dam.
Within 3%, 0.5 ft and 3 minutes they count as the same; what lies outside is marked, and the command ends with exit code 1. HEC-RAS 7 has floods of its own there, because its 1D levels are up to 0.6 ft off those of 6.6. Do it once after you install, and
again when you install a new version of a HEC program or of OpenEAP: what already ran with the same versions is not run again.

The command writes to a folder `openeap-selftest` where you are, or to the one you name, and the page to the folder `selftest` beside what else OpenEAP keeps for the
computer (on Windows in `%LOCALAPPDATA%\OpenEAP`). The file `selftest.json` in it holds the versions, the run times and the floods,
and nothing about you or your projects. If the floods differ, attach it when you [open an issue](https://github.com/Faisal-B-Ashraf/openeap/issues).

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
changes after a run, the gate report says that the results are out of date. It says so too after an update of OpenEAP that builds the HEC-RAS model in a better way: at one dam such an update changed the flow below
a closed railroad by more than 40%.

A value that looks like a slip, such as minutes where the list wants hours, is asked about as soon as you type it. When a program stops, or when it finishes and the
flood looks wrong, the [troubleshooter](troubleshooter.md) says why and what to do. Questions of any kind go to the [helper](helper.md): `openeap ask "..."`.

## How long it takes

Before anything runs, OpenEAP lists the steps with the time each takes on your computer, in the app, in the terminal and when you use the agent. The question
1D or 2D shows the time of both. While the programs run you see a progress bar: the step, the time so far, the time left and when it will be done. In the app you
can leave the page meanwhile. Leave the computer switched on, and a laptop open and plugged in. OpenEAP asks Windows not to fall asleep while it computes: Windows 11 puts a computer that nobody
touches to sleep after 5 to 15 minutes, also when it is plugged in, and HEC-RAS stands still then. The screen may turn off.
OpenEAP stops a flood that has not moved for 30 minutes, and one that is not through after six hours, unless it moves on and will be through within a day at its pace. Where HEC-RAS has computed all of it and does not close, OpenEAP closes it and keeps the results.

The times come from the size of the model (cells or cross sections, computation interval, hours of flood) and from runs measured on Lake Needwood, 14 miles of
valley, on an ordinary 8-core computer: 43 to 68 minutes in 2D, 11 in 1D. OpenEAP compares them with what your computer really needs, so the next estimate is closer.
It keeps those few numbers in a file of its own (`%LOCALAPPDATA%\OpenEAP\pace.json`, or `~/.cache/openeap/pace.json`), nothing about your project.

In 1D HEC-RAS first works out how much water every road lets past, about 22 seconds for a closed road on such a computer. OpenEAP keeps these tables (folder `tables`
beside the model). A second run with the same valley and roads goes straight to the flood, for example with another computation interval or solver, or with a breach that
opens more slowly. A breach of another width changes the first cross section below the dam, so HEC-RAS works the tables out again.

OpenEAP also keeps every flood that HEC-RAS has finished (folder `finished` beside the model, at most 4 GB). When a run is cut off, for example because Windows starts the computer again for its
updates, run it again: it goes on from there. After a change that touches only one flood, such as the breach on a sunny day, HEC-RAS computes that flood and OpenEAP takes the others as they are.
It compares everything that HEC-RAS reads, to the last digit, and the version of HEC-RAS as well. After an update of OpenEAP that builds the model in another way, the page says that an older version made the results.
Run HEC-RAS again then. The finished floods whose model comes out as it was are taken, too. To have all floods computed anyway, tick "Compute all floods again" below the button, or type `openeap models project.yaml --run ras --again`.

## 1D or 2D?

| | 1D | 2D |
|---|---|---|
| What it is | Cross sections along the river; one water level per section | A mesh of cells over the valley; water goes wherever the ground lets it |
| Time to run | Minutes | Up to an hour or more |
| Good for | Valleys with two clear sides, long rivers, a first look, many what-ifs | Flat ground, towns, side valleys, places where the flood splits; the maps of the EAP |
| Where FEMA has a HEC-RAS model of the river | Takes its cross sections, bridges and roughness. This is the way to a [validated](#the-three-levels-of-a-model) model | Takes only its channel and its bridges |
| Weak where | The flood leaves the valley, spreads over a plain or runs up a side valley; the stream falls more than 1 ft in 10 | Very long rivers, where the cells get too large |

Both use the same HEC-HMS flows, lidar, Manning's n, breach and runs, and both fill the same maps, depths and arrival times. Each keeps its own HEC-RAS
project (`out/hec/ras/model` and `model_1d`), so you can run one, change your answer, and run the other. The maps use the last one you ran.

How far the two are apart on Lake Needwood, design flood with the breach and every road blocked (HEC-RAS 6.6, ground from 5 ft lidar, NAVD88):

| River mile | Peak flow 1D / 2D, 1,000 cfs | Highest water 1D / 2D, ft | Peak after that at the dam, hours, 1D / 2D |
|---|---|---|---|
| 0.95 | 132 / 117 | 328.0 / 328.2 | 0.15 / 0.16 |
| 2.2 | 132 / 124 | 298.7 / 301.9 | 0.36 / 0.37 |
| 4.2 | 102 / 99 | 286.9 / 287.6 | 0.67 / 0.78 |
| 6.2, above a railroad bank | 52 / 57 | 286.2 / 286.7 | 1.41 / 1.94 |
| 8.2, below it | 50 / 54 | 233.9 / 237.5 | 3.01 / 2.98 |
| 14.0 | 46 / 47 | 189.6 / 189.8 | 5.53 / 6.06 |

In the first two miles 1D gives up to 12% more flow, because in 2D the flood also has to spread sideways. From there on the two are within 8%. With every road open 1D gives 13% more in the first mile and 3 to 8% more after it, at levels
between 5 ft lower and 3 ft higher. What then runs on below the railroad, 55,000 cfs in 1D and 52,000 in 2D, hangs on [how much passes through an open road](#how-much-passes-through-an-open-road).

How far they are apart at 34 real dams in 15 states, over the first 1 to 4 miles, with the same flows, lidar and roughness in both (HEC-RAS 6.6, December 2026). Each dam counts with the middle of its places along the river. A flood that a blocked road stops before the first of these places is left out:

| Flood | Peak flow in 1D against 2D, in the middle | Within 10% | Within 25% | Highest water within 2 ft |
|---|---|---|---|---|
| Design flood, the dam fails | 5% more | 22 of 33 | 30 of 33 | 25 of 33 |
| Design flood, the dam holds | the same | 30 of 32 | 31 of 32 | 25 of 32 |
| Sunny-day failure | 26% more | 9 of 27 | 12 of 27 | 23 of 27 |

Where several blocked roads follow each other, 1D sends more of the flood on. At a dam in Lexington, Kentucky, with ten of them, 27% more water went over the second road than in 2D on the sunny day, and 81% more over the sixth, 3.8 miles down. The ponds between the roads hold less in 1D:
a cross section stands for the whole stretch to the next one, and small side valleys are left out. The water above the roads stood within 0.7 ft of 2D. More flow is the safe side, and 2D shows how much of it the ponds hold back.

That the two agree does not show that either is right. Held against FEMA's levels, OpenEAP's own models have missed by more than half a foot at most cross sections so far ([the numbers](training_record.md#which-of-these-models-an-official-source-confirms)). A flood that fills the valley comes out nearly the same in both. The much smaller one of a sunny-day failure does not: 1D gives more flow there, for the reason in the last paragraph of this section, while the water stands about as high.

Such an agreement does not come by itself. A 1D model multiplies the flow areas with the distances from one cross section to the next, on the left, in the channel and on the right. Measured from the middle of one overbank to the
middle of the next, these distances gave the 1D models of 17 dams 3 to 33% more room for the flood than the valley has, and the floods became too small on the way down. OpenEAP takes the ground between two cross sections, divided
by their mean width. The checks measure the same in models made by others.

A small reservoir empties within minutes, and such a short flood fades faster in 2D than in 1D. At a dam in West Virginia with 56 acre-feet 1D gives 7% more flow 0.3 miles below the dam and 72% more at 0.8 miles, with water 0.2 to 1.5 ft
higher that comes up to 4 minutes earlier. Water that goes aside, onto the flat ground beside the creek or up a side valley, comes back late in 2D, while in 1D it leaves with the rest. So for a small dam 1D errs on the high side. A flood that lasts for hours
agrees much better: within 5% over the first 1.9 miles in the design flood at a dam in Oklahoma.

## What is on the lists

**HEC-HMS** (28 variables, plus two for each side stream): design flood rule and the ratio applied to the flood, which also brings it to [the peak of a study](guided_setup.md#larger-rivers-the-peak-of-the-design-flood-from-a-study); storm type (Atlas 14 balanced storm, SCS Type II
or III, on the Pacific coast also I and IA), PMP depth, where the heaviest rain falls, areal reduction; drainage area, loss method and curve number, initial
abstraction, impervious area, transform method, lag, peak rate factor, base flow; starting pool, normal pool, crest,
weir coefficients, every outlet (a pipe or gates by the flow with the water at the top of the dam), storage curve; curve number and lag of each side stream; time step, length and start of the run.

**Which survey the ground comes from.** The government's lidar service (USGS 3DEP) holds several surveys of the same place: lidar with cells of 1 m, an older series with cells of a ninth of an arc second (about 10 ft, from flights up to about 2012), and the
seamless national elevation data (33 and 100 ft), which are kept up to date. Left to itself it picks one by the size of the cells that it is asked for, whatever its age. Tried in December 2026 at three dams, the old series and the newest one differ by more than 5 ft at 4%
of the ground below a dam in Ohio, 8% in Missouri and 33% in West Virginia, where the lakes lie 1.5 to 3.8 ft apart. So OpenEAP leaves the old series out wherever it would come first, and uses it only where there is nothing else. Up to version 0.12.1 it did not, and terrain with cells of
15 ft or more (10 ft in the north) came from the old one. Even the newest survey can be older than the last flood, a new road or a rebuilt spillway: compare it with the aerial photo.

**Your own terrain.** Instead of the national lidar the HEC-RAS list takes a file of yours ("Your own terrain file", a GeoTIFF in feet, NAVD88). HEC-RAS takes a terrain as it comes. It computed all 16 test models that
had their ground in meters to the end, and OpenEAP itself, given a file in meters, built a valley without its road banks and said nothing. So it now holds your file against the streambed that the lidar shows, as soon as you have typed its name and before anything runs:

- Levels in meters are turned into feet. The list says so, and you can say no.
- Levels that are off by the same amount everywhere are most likely on another datum, NGVD 29 for example. OpenEAP asks: move them, leave the file out, or take it as it is?
- Where the valley of the file lies beside the river, its map projection is most likely wrong. OpenEAP asks whether to take the lidar instead.
- Where your file ends before the model does, the lidar goes on, and the notes say how much of the valley is yours and how far the two are apart where they meet.
- A survey of the streambed under its water lies 1 to 5 ft below the lidar, which sees the water. That is no mistake, and OpenEAP takes it as it is.
- When the file changes, the results count as out of date, also when its name has stayed the same.

**HEC-RAS, 2D** (about 75 variables, plus one for each kind of land cover in the valley): map projection, datum, terrain; river length, room
beside the flood, cell size, cells for the sunny-day flood, cell and face filters; Manning's n of the stream channel and of each kind of land cover, extra roughness right below the dam and how far it reaches, width of the channel and how much wider it is drawn; crest width and weir coefficient; breach formula, width, side slopes, time to form, overtopping
or piping, trigger pool for each failure; inflow, side streams, downstream slope; what the [roads](#roads-and-railroads-across-the-valley) are in the model; equations, computation
interval, Courant limits, when the interval doubles, output interval, start and length of each run, tolerances, iterations, turbulence, cores.

**HEC-RAS, 1D** (about 64 variables, plus the land cover): the same ground, roughness, dam, breach and flows; distance between cross sections, how far they go past the flood
and up the valley sides, step of their property tables; how the water gets through an open road; least flow in the river; solution method,
computation interval, time to settle before the start, mixed flow and its two numbers, theta, tolerance, iterations.

## What OpenEAP builds in HEC-RAS: 2D

A storage area for the reservoir, the dam as a connection with its crest, spillway and breach, and one 2D flow area for the
valley on USGS 3DEP lidar in NAVD88 feet. The side streams that bring a flood of the design storm, or have a mean flow on record, enter where each one meets the valley. The runs:

| Run | What it is |
|---|---|
| `sdf_no_breach` | The design flood with the dam intact (the reference for arrival times) |
| `sdf` | The same flood, and the dam fails when its pool peaks |
| `sunny_day` | The dam fails at normal pool in fair weather |

On a sunny day the average flow of the river comes into the lake. Where the failure starts above the crest of an open spillway, as at many dams that hold back floods, that spillway would empty the lake while the river below settles,
and the breach would wait for a level that the lake no longer has. As much water then comes in as the spillways let out at that level, so that the lake stays there until the dam fails.

Results go into the maps (limits, depths), the arrival times and the downstream table. Its level and depth at a mile are those of the lowest ground across the valley there, in every flood at the same
place. At a road a 2D run is read about 200 ft above and below the bank, a 1D run at the cross sections next to it. Everything is in `out/hec/`: open
`out/hec/hms` in HEC-HMS and `out/hec/ras` in HEC-RAS to look at the models or keep working on them. You can move or rename the
folder of the dam, or copy it to another computer, as long as it stays whole: the checks look at HEC-RAS's own result files (`.hdf`)
in it. Where somebody deleted them to save room, the maps and the draft stay, and OpenEAP says which runs it can't look over any more.

Manning's n comes from the National Land Cover Database (30 m), with the stream drawn into it: OpenEAP follows the lowest ground in the
lidar near the mapped river (but not into a quarry beside it), and makes the channel as wide as its drainage area suggests (the nationwide curve of Bieger and others, 2015). Where the
dam's stream runs into a larger river, that river's drainage area counts from there on.
Each class starts at the middle of the range in the HEC-RAS 2D manual. The model has it as a normal RAS Mapper land cover layer, so you can
see it, and edit it, in HEC-RAS. If the land cover server is down, OpenEAP takes USGS's Annual NLCD of the same year. If that is down too, it
uses the land cover at the nearest of about 400 points it looked up before, or else one value beside the stream. The notes say which.
Right below the dam the n is higher, as in 1D: double at the foot of the dam and back to normal over half a mile, in four steps. RAS Mapper shows them as land cover classes of their own ("Deciduous
forest, 0 to 660 ft below the dam"). [HEC advises it](https://www.hec.usace.army.mil/confluence/rasdocs/ras1dtechref/6.3/performing-a-dam-break-study-with-hec-ras/mannings-roughness-coefficients) for the
turbulence, sediment and debris of the breach. Run with and without it in 1D at two dams, the water stood 3 to 5 ft higher in the first 1,000 ft, where it is 20 ft deep. Further down the flood came 2 to 7 minutes
later, 2 to 5% smaller and a few inches lower. The peak at the dam stayed the same. Enter 1 to leave it out.

**A creek narrower than a cell.** A cross section of a 1D model counts what the creek carries and what the plain beside it carries each by itself. In 2D HEC-RAS gives each side of a cell one Manning's n and one
hydraulic radius ([2D manual](https://www.hec.usace.army.mil/confluence/spaces/R2DUM/pages/39292322/Creating+Hydraulic+Property+Tables+for+2D+Flow+Areas)). So the woods beside a creek that is narrower than a cell slow the creek too: with a creek 10 ft wide, cells of 50 ft and woods, such a side
carries 32 to 70% of what creek and plain carry by themselves, the less the shallower the water. The design flood hardly notices: in Oklahoma it is 1 to 2% larger with the wider creek. A small flood that stays near the creek comes out too low and too late further down. OpenEAP
therefore draws the creek 2.5 times as wide as it is in the land cover, at most one cell wide. That gives such a side about the right flow with 4 ft of water on the plain. What it did to the sunny-day flood at two dams:

| Sunny-day failure | Peak in 1D, cfs | in 2D, creek as wide as it is | in 2D, 2.5 times as wide |
|---|---|---|---|
| Oklahoma, creek 16 ft wide, mile 0.74 | 1,031 | 762 | 865 |
| mile 1.87 | 809 | 450 | 608 |
| Arkansas, creek 10 ft wide, mile 0.73 | 3,816 | 3,335 | 3,677 |
| mile 1.79 | 2,024 | 1,602 | 1,760 |

The highest water stays within about a foot between all three at most places. The list of the 2D model has the number under “The stream in the 2D roughness, times its width”; 1 draws the creek as wide as it is.

**Where the dam stands.** The point that the National Inventory of Dams gives is often not on the dam. OpenEAP looks for the dam's crest in the lidar: a bank of the
dam's length, level along its top, with the ground falling away on one side and the lake on the other. In a test on 288 dams in 27 states it found one beyond doubt at
195. At 1 in 3 of these the inventory's point lies more than 150 ft from the crest, at 1 in 5 more than 300 ft, at 12 more than 1,000 ft. Research then looks everything up at the crest, and
guided setup asks you [which place is the dam](guided_setup.md#which-place-is-the-dam).

The breach stands at the deepest place at the foot of the dam. OpenEAP finds the lowest ground along the foot in the lidar. The stream map is often off there: at 1 in 7 of 213 dams it crosses the dam
more than 200 ft from that place, usually because the stream was led around the dam when it was built. The river's line then follows the lowest ground from the deepest place down to the
mapped stream, and the notes say so. Without this a 1D model of a dam in Pennsylvania cut a trench through the hillside and let a third of the breach's peak out.

All distances down the valley count from the dam's own line. The stream on the map begins 130 to 250 ft below it at 4 of 40 dams: there the river's line goes on up to the breach. Where it begins
above the dam, it is cut there.

**How deep the breach goes.** Down to the streambed on record, the dam's height below its crest, unless you enter another bottom. The lidar cannot show that bed: it sees the water below the dam, or fill. At
11 of 22 dams its lowest ground at the foot of the dam lay 0.7 to 7 ft higher. HEC-RAS cannot open a breach below the ground of the first cells, so OpenEAP cuts the ground down to the bottom of the breach there, and a
note says by how much. With the breach stopped at the lidar's ground instead, the sunny-day flood came out up to 47% smaller.

**How the breach grows.** HEC-RAS holds a breach still for one step each time its self-adjusting computation interval doubles (seen in 6.2 and 6.6), and the lost growth never comes back. OpenEAP
lets the interval double only after the breach has formed, or after 100 steps where that takes longer: HEC-RAS 6.6 takes a waiting time of 101 steps or more as 1, without a word, and then doubles at once.
HEC-RAS also widens and deepens a breach at one pace, the larger of the two over the time to form. A small reservoir behind a high dam can give a formula's breach that is hardly wider than its own
side slopes. OpenEAP then keeps the average width and makes the sides steeper, so that the bottom is a third of it. While a dam is piping, HEC-RAS 6.6 lets water through the hole only over the
width of the breach's bottom: a V stayed shut for minutes until its roof fell in, and at a dam in Ohio the jump that followed made the 1D model unstable.

HEC's manuals do not say in full how a breach takes shape on the way. In runs of nine dams with 6.6, in 1D and 2D, it went like this. An overtopped breach starts at the crest, and its side slopes count
from the first step. A piping one is a square hole around the level where it starts, growing up and down at that same pace and no wider than the breach's bottom. When the top of the hole reaches the
pool the roof falls in; from there the bottom goes down and the sides lean over evenly until the breach is formed. OpenEAP uses this to work out the peak at the dam a second time without HEC-RAS, from the
reservoir's storage and the weir equation, and shows both. At the first five dams in 2D the two agreed within 3%. In 1D HEC-RAS had up to 8% less at 13 of 19 dams,
11 to 13% less at three very small reservoirs, and 15 to 28% less at three where the water below the dam holds the flow through the breach back.

**A breach that stands deep in water.** Once the reservoir has run out, and in a narrow valley already while the flood is at its highest, the water below the dam stands almost as high in the breach as the water above it. HEC-RAS then
lowers the flow after a curve of HEC's and raises that curve to the *submergence exponent* (Unsteady Computation Options and Tolerances). Its default is 1, HEC's curve itself.

- **In 2D OpenEAP suggests 3**, as HEC's 2D manual advises against swings. With 1 the flow through such a breach jumped from step to step: at dams in Nebraska and North Carolina it was written with 2.4 and 3.5 times the peak. With 2 it still
  jumped in Nebraska, by up to twice the peak. Half the computation interval and HEC-RAS's two stability factors did not stop it, and iterations between the reservoir and the 2D area made HEC-RAS stop at both dams where they
  were tried, in the step in which the breach opens. With 3 the volume error of the two smallest reservoirs also fell from 3.7% to about 2%. What is left is made after the flood has gone, so the gate on the volume error also looks at how
  large it was when the flood had left the dam.
- **What can still happen with 3**: an hour or so after the peak, when the water below the dam stands at 90% or more of the height above it, the flow can begin to jump. At a dam in Pennsylvania it was written as 0 and 154,000 cfs by
  turns while the reservoir lost 75,000, with an interval of 6 seconds, and it stayed steady with 2. The flood in the valley was the same with both to a hundredth of a foot, and only five cells right at the breach had their highest
  water lifted. OpenEAP takes the hydrograph at the dam from the falling reservoir then, and a note says so.
- **Is 3 too much in 2D?** It lets less water through a drowned breach than HEC's curve does. With 2 instead of 3 the peak at six dams was 1 to 6% higher and the water below the dam 0.1 to 0.3 ft, with 1, at the dam in Nebraska with
  the most drowned breach of them, 16% and 0.7 ft. To see which is right, the breach was computed a second time at five dams with the full flow equations in place of the weir formula
  ([how](training_record.md#how-far-the-cells-below-a-breach-should-reach)). With the mesh cells below the breach as OpenEAP lays them, 3 agrees with those equations on average, and mostly within 8%. HEC's own curve lets
  9% too much out there on average, and up to a quarter while the breach stands deep in water.
- **In 1D OpenEAP suggests 2.** There the flow was steady with it at all dams tried. Against HEC's own curve it takes 8% off the peak in Nebraska and 2% in Oklahoma, where 3 took 13% and 4%.
- **Where the price is high OpenEAP says so.** One of the checks works out how much higher the reservoir stands than HEC's curve asks for. From half a foot on it is a note, from 1 ft on a question with the ways out. In 2D it is silent where the
  cells below the breach reach far enough.

**The cells right below a breach in 2D.** HEC-RAS takes the water that holds a breach back from the mesh cells that the breach pours into. The flow comes into them without its speed, so it comes to rest there and piles up: in ordinary cells by as
much as 9 ft over the water around them, and 7 to 14% too little leaves the reservoir. In cells that are much too large the level further down the valley counts, and too much leaves it. HEC's guide ("Modeling Weirs in 2D Areas") advises an
elongated cell that extends farther into the tailwater. OpenEAP lays one cell with the breach in its middle that reaches 1.6 times the breach's width beyond it, downstream and to both sides, and rings of smaller cells around it, because HEC-RAS
allows a cell only eight sides. The 1.6 comes from the comparison with the full flow equations. It is on the list as "Reach of the cells right below the breach", and 0 gives cells like all others. No cell gets smaller than those. Other dams that
fail in the same model still have ordinary cells below them.

Over drowned roads the same exponent holds the water above them up, so OpenEAP does not use it there in 2D ([see there](#roads-and-railroads-across-the-valley)).

**The flow down the valley** is the sum over all arms of the flood that hang together with the water at the foot of the dam. A side stream that still runs in a valley of its own beside the river counts only from
where the two meet. A sum over the whole width of the mesh has it in from the start: at a dam in South Carolina 10,700 cfs instead of 7,800 for the mile above the mouth.

**The flow at the dam, checked against the pool.** In 2D HEC-RAS works out the flow over the dam and through the breach from the water levels of the step before. Where the water below stands almost as high
as the pool, a little more of it means much less flow, and the next step corrects too far: the flow jumps up and down from one step to the next, without a word. The valley and the pool get the average, so the
depths hold. The flows that HEC-RAS writes are single steps, and at a dam in Pennsylvania they were 29% too low all through the breach flood, at one in Arkansas up to 42% too high. OpenEAP does four things about it:

- HEC-RAS may lengthen its interval only when the water is slow everywhere (a Courant number under 0.1; HEC's 2D manual only asks for less than half of the upper limit). In Pennsylvania the flow began to jump when the interval went
  from 3 to 6 seconds while the breach stood deep in water. With this limit the difference from the pool went from 20% to 1% of the peak.
- Water that goes over the ends of the dam comes down on the hillside, and a cell there holds it until it runs over the lowest of its sides, which can be higher than the pool. A strip along the foot of the
  dam, one and a half cells wide, is therefore cut down to a few feet under the top wherever the design flood goes over, and falls from there towards the river. Past ground that is more than 10 ft higher than
  the top nothing goes over. In Arkansas the difference went from 42% to 0.8%, at a dam in Indiana from 9% to 0.4%. The notes say how deep the cut is.
- The mesh starts at the foot of the dam, in a straight line where the breach comes out, and there the ground is cleared. At a dam in West Virginia with a wide foot it had bulged 85 ft closer, onto ground 9 ft
  above the bottom of the breach, and the water ran back into the empty reservoir for hours. The line ends a few hundred feet past the ends of the dam. A valley beside the dam that the flood backs up into belongs
  to the mesh: below a dam in Iowa it is an arm of a lake, 1.5 miles long, and without it the design flood below the lake came out twice as large.
- The dam is one straight line in the 2D model, also where the real one bends. Near the stream, where the breach stands, that line lies on the crest that the lidar shows at 226 of 233 dams. At a dam in South Carolina
  that bends, the design flood without a failure had a peak of 9,698 cfs at a pool of 40.27 ft in HEC-RAS, and 9,732 cfs at 40.26 ft in HEC-HMS.
- The flow at the dam and the pool are written every few seconds, at least 30 times while the breach forms and while the reservoir runs out. OpenEAP compares the two after every run. Where they are more than 3% of
  the peak apart over five values in a row, the hydrograph at the dam follows the pool from there on: what flowed in, less what the reservoir gained. The notes say so.

A 1D model solves the dam together with the cross sections beside it, and its flow does not jump that way. There the hydrograph is the flow of the dam itself, also written every few seconds.
But it is what the weir formula gives, and with HEC-RAS's defaults the river below can get something else: at a dam in New Hampshire 135 cfs ran down the river for hours while the formula, and the results, said 555. HEC has a
stability factor for the flow over structures, from 1 to 3. With 3 the two are the same again, and dam failures in Kansas and Pennsylvania came out the same within 0.03%, so OpenEAP suggests 3. A check compares the two flows in any 1D run.

The spillway goes where the ground below the dam is low enough to take its flow, clear of the breach where there is room
(HEC-RAS refuses a dam whose top is lower than the ground it pours onto). Along the foot of the dam a slot 30 ft wide goes down to the bottom of the breach, as long as the breach is wide at its top:
HEC-RAS cannot breach below the lowest ground in the cells there, and a cell left on the hillside would hold water above the pool and make the breach flow jump. A wider cut is a hole that keeps part of a
small flood: over three and a half cells it held a third of what a small dam in Oklahoma lets go on a sunny day. If the sunny-day flood has not passed the end of the valley when
its run ends, OpenEAP runs it again for longer. A first look at the largest flood,
on a wide mesh of large cells, shows how far the water spreads and how long the flood takes. The real mesh then covers that ground and the room beside it, no more, and where blocked roads hold the
flood up for longer than the list says, the storm runs are made as long as it needs. Without a failure the storm can take longer than the flood from the breach: at a dam in Iowa it filled the valley
behind a closed railroad for 17 hours, the breach for 8. While the water still rises when that run ends, OpenEAP runs it again for longer, too.
Where the water still stands at the edge of that wide mesh, mostly in a side valley it backs up into, OpenEAP gets the terrain for another 5,000 ft there and gives the flood all the ground that is lower
than it. At 9 of 28 real dams the model otherwise ended in a straight wall across such a valley, with up to 33 ft of water against it. If the water comes to the edge of the real mesh all the same, OpenEAP lays
the mesh out again around the place where it stood, twice at most, and runs the floods of that mesh once more. If the terrain further out does not come, because its service is down, the finished floods stay, the notes say
where the map ends in a straight line, and a later run goes on from there. Up a side valley it follows the level water as before. Where the ground outside goes on falling, the
flood has found a second way out of the valley, over a low ridge or around the end of a blocked road. OpenEAP follows it for some 1,500 ft and lets it leave there through an outflow line of its own ("Outlet 2",
normal depth on the slope of the ground outside), because a wall would hold it back. The notes say how much water left that way and where. At a dam in Ohio 6% of the design flood, up to 3,200 cfs, runs around the
end of the blocked US 33 onto the plain of the Hocking River. The model and the map end there, the flood does not: somebody has to see who lives beyond.
At the lower end the water leaves along the river's own valley and, where that opens onto a plain, along all of the plain: everywhere that the low ground stays as low for 2,400 ft past the end. Up a hillside or a
neighbor valley it rises, and no water leaves there. A model in Indiana had 3,300 ft of wall across the plain of the Great Miami River before that, with 9 ft of water against it.
Where a road or railroad crosses the valley on a bank of 3 ft or more, the cells are lined up in pairs along its top, so that the faces between
them lie on the crest, as with a breakline. On a plain grid a quarter of the flood ran through one railroad bank of the Lake Needwood model.
A side stream enters where its mapped line (NHDPlus) crosses the edge of the mesh, and OpenEAP finds its bed in the lidar from there to the river. The mesh goes up its valley as far as the river's flood backs
up into it, and no further: where the stream's water stands more than 3 ft above the river's highest level at the mouth, it is the stream's own flood. HEC-HMS gives that flood as it arrives at the mouth, so a
way of miles through the mesh would slow and flatten it a second time. At a dam in Pennsylvania a creek came in 3.5 miles up its valley, and the design flood in the river was 8% too small and over an hour late.
If a road bank or a dam stands across that bed, the lidar shows it as solid and the stream would fill the ground behind it, so OpenEAP cuts the bank
open, down to the bed beside it, and the notes list it. Rises longer than 1,000 ft are left as they are: that is ground over a buried stream, and
a flood runs over it. A reservoir on a side stream whose dam stands above the river's flood is left out of the mesh, and the stream comes in over that dam.
Otherwise its dam is cut open like a bank. Either way the reservoir holds nothing back, which is on the safe side.
OpenEAP lowers the breach trigger if HEC-RAS's
own pool peaks lower than HEC-HMS's. All of this is noted in the gate report.

**Where the model ends.** Research looks 15 miles down the river (`reach_mi`), and the model goes as far, with one exception. FEMA P-946 (6.3 and 8.1.1) ends a study at the confluence with a large river
that can carry the flood. Where the dam's stream runs into a river of more than 100 sq mi, and what is left of the breach flood there is at most 2.5 times that river's mean flow (NHDPlus), the model ends at the
first lidar section past its mouth. A large river carries several times its mean flow in most years, so this is on the cautious side. After the run the gates hold the flow that HEC-RAS brings there against the
same limit. That was so at 47 of 288 real dams. To go on along the river, enter a longer *Length of river modeled*. The model ends where you say, also between two sections of the screening.
It can't be longer than the river that OpenEAP has looked at. `openeap models <project file> --to-mile 21` looks further down the river first where it has to, and then runs the longer model. The 2D area is closed there by a straight line across the valley. It stops on the ridge
beside the valley where another stream comes down on the other side and joins the river above the end: the flood backs up into that valley too, so it belongs to the model. Such a river's own flow is never added: the lidar shows its water and not its bed, so its
usual flow is in the ground already, and adding it would drown its valley. Depths on that river count from its usual level.

**How far is far enough: the incremental rise.** The incremental rise is how much higher the design flood gets at a place because the dam fails: the highest water with the failure, less that of the same flood with the dam intact.
FEMA P-946 (8.1.2) lets a study end where it is 2 ft or less, and 1 ft or less where the land is not rural or where people can't be warned and get out in time. After the run, the page *Run and review* (stage Hydraulics) shows it down the
river as a chart and as a table. It also stands in the draft EAP and in the calculation record. At the last cross section OpenEAP holds it against one of these two numbers:

- 1 ft where the buildings in the flood's way further down stand as close as in a town: 200 and more to the square mile of flooded land, in any half mile of the river before the rise falls to 1 ft. So many homes the
  [Census Bureau](https://regulations.justia.com/regulations/fedreg/2022/03/24/2022-06180.html) asked of a block to count it as urban in 2020.
- 1 ft where people live in the flood's way further down and the flood comes to the end of the model within an hour after the dam begins to fail. The Bureau of Reclamation
  ([DSO-99-06](https://damfailures.org/sites/default/files/wp-pdf/DSO-99-06.pdf)) calls a warning adequate that comes more than an hour ahead of the flood.
- 1 ft where OpenEAP does not know who lives there: the look-up of the buildings failed, or the model already goes to the end of the river that it has looked at.
- 2 ft in all other places.

You can pick the other number on that page, or set any from 0.1 to 10 ft as `end_rise_ft` in project.yaml. The sunny-day flood has to fall below 1 ft over the river's own level. FEMA (8.1.1) also lets the study of a sunny-day failure end
where the flood stays in the channel, or where no homes stand in its way. If that is so at your dam, approve the early end and say why.

Where the floods still do more than that at the last cross section, the gate `hydraulics.model_end` says that the model ends too early, and the page offers the longer run right there with the new length filled in. Nothing starts before you
click. The length comes from the quick flood that the look-up follows down the river. OpenEAP scales it to what HEC-RAS found at the end of the short model and adds a quarter of the way and half a mile. In one step it offers at most three
times the last length and a mile, because a guess from a short model is rough. Where its guess goes further than that, it says so, and you can type the larger number at once. 130 HEC-RAS runs of real dams were cut short on purpose to try this rule: the longer model was long enough in 94 of 100 trials for 2 ft, in 88 for 1 ft and in 95 for the sunny-day flood. Where it still is not,
OpenEAP says so again. If the river is not known so far down yet, OpenEAP looks further first, a mile or a tenth of the way past the new end. HEC-HMS runs again where new side streams come in. If the river further down brings a question, such
as another dam that the flood might take along, the run stops and asks.

Before the first run the quick flood gives a hint. At 66 runs it said rightly 54 times whether the failure still adds more than 1 ft at the end of the model. Where it says so, the page offers to start with the longer model.

**Where the river ends in the sea.** The national stream map (NHDPlus) marks the last piece of a river and the pieces that the tide comes up. It also draws the shore as if it were a stream, and leads many a river on along the
beach. OpenEAP ends the river at its mouth, also where the map marks no tide there. The model goes down to the river's mouth, and the sea sets the water at its
lower end, not the river's slope. HEC's Hydraulic Reference Manual ("Downstream Boundary Conditions") has a stage hydrograph for that, the water level against time, for a stream that flows into an estuary or bay. OpenEAP
holds the sea at high tide through the whole run: mean higher high water, the average of the higher of each day's two high tides, from the nearest [NOAA tide station](https://tidesandcurrents.noaa.gov) that gives it in
NAVD88. *Water level at the downstream end* and *The level that stays there* are on the HEC-RAS list. A storm from the sea can stand much higher, and you can enter its level. Choose a level that stays for a river that runs into a lake,
too, and enter the lake's.

At the Great Lakes OpenEAP does that by itself. The lidar at the river's end shows which lake it is, and the model holds that lake at its ordinary high water mark, as the
[Corps of Engineers](https://www.lre.usace.army.mil/Missions/Great-Lakes-Information/Links/Ordinary-High-Water-Mark-and-Low-Water-Datum/) gives it: 573.4 ft on Lake Erie, for example, 1 to 3 ft above what the lakes have on
average. These levels are on the International Great Lakes Datum of 1985, which stands on the same leveling as NAVD88 and differs from it by a few tenths of a foot at most. Of 1,666 dams on mapped streams of that region, 150 have
the lake within ten miles of the river.

A large river can carry the tide far inland: the Hudson does for 150 miles. A creek that runs into it comes out into water at the sea's level, which takes in its flood like a bay. OpenEAP finds that place in the lidar: ground that
lies under water for most of the tide, at least 800 ft wide in every direction, along 1.5 miles or more of the stream's mapped line. A cove behind a causeway doesn't count, nor does a marsh, which stands higher. The model ends at the
first place there with room for what is left of the breach flood on paper: 10 cfs for every foot of the water's width, which is what the tide itself moves twice a day at 1 to 2 ft/s in water 5 to 10 ft deep. It holds the tidal water
at high tide, from the NOAA station nearest to that place. Where the water is too narrow for the flood the model goes on, and the gate `hydraulics.model_end` holds what HEC-RAS brings to its end against that room. Of 3,475 dams on
mapped streams between New York and Virginia, 341 run into such a river of more than 100 square miles within ten miles, 83 of them into the Hudson.

The beach, the marsh behind it and every low place in the shore belong to the model. OpenEAP reads the open water off the lidar, which shows a bay or a lake as ground at the water's own level (a harbor or a river mouth less than
800 ft wide counts as part of the valley). In 2D the mesh ends two and a half cells past the shore, and the sea's level is given all along it. In 1D and in 2D the maps show the flood down to the shore, and a salt marsh that the tide covers anyway counts as flooded only where the water stands higher than the tide.
HEC-RAS lets water out at such a level only where the ground at the model's edge lies under it, and says nothing about it: a beach at the edge held the whole flood back like a dam. So the strip of open water in the model is cut down in the terrain to 3 ft
under the level, or deeper where the flood needs the room, and the notes on the run say how deep. In 1D the last cross section stands at the river's mouth. Where a beach lies between it and the open water, the section gets
the beach's height: OpenEAP looks in the lidar for the way along the shore that lets the least water through, over the crest of the beach and across the river's mouth. In HEC-RAS the beach stays as it is. In truth a large flood
can wash it away, and then the water behind it stands lower.

FEMA P-946 (8.1.1) ends the study where the flood enters a bay or the ocean, so the gates ask for no longer river there. The lidar shows the water of a tidal river and mostly not its bed, so the flood
there comes out rather too high than too low. This was tried at two dams, Bunnells Pond in Bridgeport, Connecticut, and Watson Reservoir in Newport County, Rhode Island. Below the second one a beach 8 to 10 ft high stands in front
of a marsh at the sea's level, with a gap of about 100 ft for the river. The design flood stands at 9.8 ft behind it in 1D and at 10.0 ft in 2D (NAVD88). Without the beach it was 6.9 ft in 1D.

A shorter *Length of river modeled* saves time, but look at the next road first: where a road that is taken as closed crosses a little below the end, its bank backs the flood up into the model. At a dam in Kentucky the
water at the lower end stood 12 ft too low because such a road lay 0.8 miles further down. OpenEAP names that road beside the length and in the notes on the run.

**Where the stream goes underground.** In limestone country a creek can sink into a cave, and the national stream map goes on as a straight line through the mountain. No flood follows it there. OpenEAP looks for it on
the lidar: for 1,000 ft the lowest ground within 400 ft of the mapped line stands 30 ft or more above the valley it comes from. That was so at 2 of 350 real dams, both in Tennessee. The flood's way then ends at the foot of the
hill, and no section, road or building on the hill counts as flooded. The valley above the hill is closed, so the flood stands in it like in a lake; the first estimate works out how high, with the whole reservoir in it.
What the cave lets through is not counted, so the water stands rather too high than too low.
OpenEAP suggests 2D there and builds the mesh up to the top of the hill, so that water leaves the model only over the lowest ground around the valley. A 1D model needs a lower end where its water runs out, so OpenEAP
doesn't build one that reaches such a place, and says why. The same happens at a tunnel, and where a stream was moved after the map was made: the gate `research.stream_into_hill` asks you to look at the place.
At one of the two dams HEC-RAS 6.6 has run the sunny-day flood in 2D for 20 hours: 38,800 cfs at the dam, all of the water stays in the valley, and at the end it stands still in two pools, one above a closed road
3 miles down and one above the cave.

**Where the mapped stream ends on dry land.** In dry country and above cities a stream can end on the national map a mile or two below the dam: it goes into a storm drain, or sinks into the gravel at the foot of the
mountains. That is so within ten miles at 121 of 22,815 dams on mapped streams, 34 of them of high hazard. In the Great Basin it is one dam in 15, in Arizona one in 17, along the Rio Grande one in 22, in California one in 45.
A flood doesn't stop there. OpenEAP takes the lidar in cells of 100 ft and follows the lowest ground from the end of the mapped line, always on from the lowest cell that the water has reached, and out of a hollow over its lowest rim. The way goes on until it comes to the next
mapped stream that leads on, or to a lake or a hollow that can hold the whole reservoir and a storm of 24 inches from all of the dam's watershed. The model then holds the water at its lower end at that level, and the maps end at its edge. Dams,
gages and side streams on the next stream count too. At 29 real dams in California, Nevada, Utah and Oregon it found a way each time. Over open ground the water spreads and splits, which 1D can't show, so OpenEAP suggests 2D there.
The lidar shows neither storm drains nor walls nor underpasses, so the gate `research.overland` asks you to look at the way on the satellite map.

**Where the map doesn't have the dam's stream.** Small dams often stand on a side stream that the national map leaves out. OpenEAP then takes that stream from the lidar ([the dam's own stream and its
watershed](guided_setup.md#the-dams-own-stream-and-its-watershed)), and the model begins in it. Where it comes out into the mapped stream, that one's water joins the flood like a side stream's, along its own line on the map. What the
mapped stream brings is measured in the lidar too, or, where its watershed reaches beyond the ground that was looked at, taken from the map's by the length of the stream above the place.

**How large the cells are.** OpenEAP suggests the smallest cells with which the runs together take less than an hour, but none so large that fewer than ten lie across the design flood's mean width. The narrowest tenth of a valley then
still has four or five of them. A mesh has at most 25,000 cells. The width counts down to the end of the model. The first look at the valley goes on for up to 15 miles, and where the model ends earlier at a large river, that river's wide plain
says nothing about the creek above it. You can enter another size: smaller cells show more and take longer, and the list says how much longer.

**The sunny-day flood has a finer mesh of its own.** It is much narrower than the design flood: at 12 real dams 3% to 77% as wide, in the middle 45%. In cells that suit the design flood it is
often only two or three cells wide, and its water then comes out too low. Run at two dams with cells of 150 ft and 100 ft, two to three across, it was 1.4 and 2.0 ft lower over half of the way than with
cells of 50 ft and 75 ft. HEC asks for five to seven cells across the water that matters. So OpenEAP takes a second first look, at the sunny-day flood, and lays a mesh
along the river with cells of a sixth of its width, or as small as a run of a quarter of an hour allows. At the same two dams the water in it was the same, within 0.05 ft over half of the way, as in a mesh of
equal cells that reached 1,000 ft further to each side. It is a second geometry (`openeap.g02`) in the same HEC-RAS project, on the same terrain, with the same dam and
the same roads. You can enter the size of these cells, or enter the size of the other ones to have one mesh for all runs.

**When the water reaches the edge.** Where it stands against the edge of a mesh and the ground right behind that edge is lower than the water, OpenEAP makes the mesh wider and runs the floods on it again,
up to twice. The new mesh holds the ground of all floods that were computed on the old one, and the water that leaves the dam beside the river, as over a spillway that empties into the next valley. If the water still goes on after that, it says so and in how many cells. Where the hillside stands right behind the edge a wider mesh would show the same flood, so the mesh stays.

## What OpenEAP builds in HEC-RAS: 1D

A storage area for the reservoir at the head of one river, the dam as an inline structure with its crest, spillway and breach, and lidar cross sections down
the valley. OpenEAP

- puts the sections at most 0.15 of the depth over the bed slope apart (Samuels' rule) and never over 500 ft, closer together at the dam, square to the valley. In a bend such lines would cross
  each other, so there their direction changes more slowly, at most 35 degrees off square, and what still crosses is cut short. Where a stream winds through its plain, the
  direction of the valley counts and not that of the loops, and where no place on a loop suits, a section stands halfway between its two neighbors. The water in the channel then follows the
  loop, and the flood on the plain takes the short way across it: the reach lengths beside the channel are those of the plain. The sections beside a road come first and the
  others keep clear of them. Where the bed falls more steeply than in the rest of the valley the same rule brings them closer together, down to 100 ft. At a dam in Indiana the
  stream falls 5 ft over the bank of the Great Miami River: with sections 500 ft apart there the flow between them swung, and the water above that place stood 2 ft too high. The depth in the rule
  is that of the largest flood. For the smaller sunny-day flood the sections then stand farther apart than the rule names, which matters little: at a dam in North Carolina half the distance changed
  its peaks by 1% and its level by less than 0.5 ft at 9 of 10 places, and on a steep stream in Vermont a third of the distance by 2% and 1.5 ft;
- lays no section where something covers the stream in the lidar: a farm road over a culvert, a footbridge, the yard of a mill. No list of roads has them, and the high ground there would be the
  riverbed for half the way to the next sections. Where a section would stand more than 2 ft above the bed that the lidar shows within 400 ft up and down the stream, it moves to the nearest place where the
  bed is seen. At a dam in Coatesville, Pennsylvania the water stood 2.5 ft too high at such a place. Where there is none near, as above the railroad below Lake Needwood in Maryland, where the creek runs
  360 ft under a parkway, a yard and the railroad, the channel is cut through the cover, down to the bed that the sections above and below it have, and a note says so;
- runs them up both valley sides until they are well above the flood. Quick first looks at the largest flood show whether the water reaches the end of
  one; if so, the sections go up to that water and beyond. Where a ridge parts the stream from a lower valley beside it, they end on the ridge as long as the flood stays below it, because HEC-RAS would fill that valley
  too. They go on where the flood of the first look also stands behind the ridge, within a foot of the river's level: then it gets there from further up or down. In Iowa the shoulder of a road's bank passed for such
  a ridge. The sections below the road were 270 ft wide in a valley of 1,800 ft, and above the road the water stood 7 ft higher than in 2D;
- counts the side valleys the flood backs into as storage: the sections beside them get a strip that holds as much water at each level and carries none. Without
  it the flood would arrive too soon and too large far down the valley. Behind a low ridge the water stands no deeper than it runs over the ridge, or as high as the river where the valley opens to it. Filled to
  the level of the river beside it, such a valley in Kansas took so much of the flood that 1D had 29% less than 2D from the first mile on; now it has 10% less to 17% more. Nor does a valley hold more than gets over the ridge while
  the river stands above it, or more than the whole flood brings (see [where the flood limit runs](#where-the-flood-limit-runs-in-1d)). The farther a place lies from the river, the longer the stretch of the river
  that fills it, so its water is shared out over the sections of a stretch twice as long as it is far away, and at least 1,000 ft. Given to the nearest section alone, the plain at the lower end of a model in
  Indiana made the last one 21 miles wide, and the water swung there;
- moves the cross sections closer together, to 100 ft, where the flow of a run swings from one to the next, and runs the floods again. A small flood in a narrow creek does that where the creek falls by
  feet between two sections: its flat banks fill within a few inches, and the place opens and closes again and again. In Nebraska 280 to 650 cfs went by in turns for hours, with every solver and interval;
  with closer sections the run was calm. OpenEAP says so in its notes. It tries a shorter interval first, because closer sections need HEC-RAS's tables for every road anew;
- does the same where HEC-RAS makes or loses more than half a percent of the water between two cross sections. At a dam in Indiana a short stretch right below a closed road ran empty where the water jumps:
  3,400 cfs came there and 4,400 went on. With closer sections above and below it that was gone. Of 568 unaltered 1D runs none made or lost so much;
- keeps ground beside the stream still where the flow swings because of it, and runs the floods again. Behind a ridge, or under a few inches of water on a wide flat, such ground holds still water until the
  flood stands over its rim (an ineffective area). From there on HEC-RAS lets it carry flow with all of its depth at once. The level falls for that, the ground is still again, and so on: 6.7 miles below a dam in
  Ohio a flood of 82,000 cfs jumped between 9,000 and 380,000 cfs, and its highest water came out 6 to 17 ft too high over a quarter of a mile. No interval, solver or distance of the cross sections helped.
  OpenEAP knows such a place by water that passes the rim again and again, or stands right at it while the flow jumps. With only the water above the rim flowing there it was calm. HEC advises the same for large areas of that kind
  ([HEC on model stability](https://www.hec.usace.army.mil/confluence/spaces/RASUM/pages/146343386/.Model+Stability+v6.4)). OpenEAP says so in its notes, because the flood can stand a little higher at such
  places than it would;
- sets a low weir across the river where the ground falls steeply between two cross sections, by 4 ft or more: at an old mill dam that still stands in the lidar, or at a waterfall. HEC-RAS's finite volume solver holds the
  water above such an edge too high, by 1 to 15 ft at 42 places below 18 of 65 dams, and a small flood can stop there ([what HEC-RAS does without a word](training_record.md#what-hec-ras-66-does-without-a-word)).
  OpenEAP looks at every finished flood for that, and runs it again with a weir only where its own run has the error and the flood does not cover the fall. Where it does, a weir would hold it back. So such a
  flood has a geometry file of its own (g02 to g04). The crest follows the ground 0.4 ft above it or more, because HEC-RAS breaks off with a lower one, and OpenEAP raises it until the run holds. A note names the places
  and what is left of the error;
- puts a blocked road, a culvert, a bridge or gates between two cross sections at the feet of the road's bank, and lays one section along the top of a bank that is open
  (see [roads](#roads-and-railroads-across-the-valley)). No other section stands within 300 ft of that one, because HEC-RAS swings between sections that are close together and unlike each
  other. Where the water narrows into the opening and widens again it loses 0.3 and 0.5 of the change
  in velocity head ([HEC on these losses](https://www.hec.usace.army.mil/confluence/rasdocs/rasum/6.5/entering-and-editing-geometric-data/viewing-and-editing-data-through-tables/contraction-and-expansion-coefficients-unsteady-flow)).
  Both stand at the opening itself, as 0.8. HEC-RAS turns a loss into a force on the water around the cross section, and at the section above the road that is the whole plain: at a road in Illinois it
  rocked to and fro against that force, by up to 20,000 cfs;
- keeps 22 ft between the sections above and below the dam, whatever its real width, and takes the water that the two short sections above the dam hold off the reservoir's storage curve, so that
  the model has as much water as the reservoir. With the real width these sections would hold more near the streambed than a small reservoir has there: at a dam in Arkansas 300 ft instead of 22 ft
  made the flood a mile down 12% larger;
- puts one more section close behind the first one below the dam and below each road, as far from it as the two sections across the dam or road are apart. HEC-RAS's finite volume solver lets the water start from
  rest there, and it charges the length of the next stretch for it too: with 22 ft across the dam and 322 ft to the next section the water stood several feet too high at the foot of the dam and held the breach
  back ([what HEC-RAS does without a word](training_record.md#what-hec-ras-66-does-without-a-word));
- raises the ground of ponds and low spots beside the river to the river's own level, plus 1 ft. They are full of water before the flood comes, and a 1D model would let the river flow through them;
- takes a pit beside the stream, a quarry or a pond that lies more than 3 ft lower than the stream's bed, as full to its rim. A cross section has one water level over its whole width. So a 1D model
  fills the pit as soon as the water is over the rim, and lets the flood run through its whole depth: beside a quarry in Ohio, 63 ft lower than the creek, the solution missed by up to 4.7 ft. A dry
  pit would keep some of a small flood, and the 1D model doesn't show that. A note names the place. Use 2D if it matters. A plain that lies lower than the river is no pit, because the water runs
  off there;
- cuts the channel down to the streambed at the dam where the lidar shows the stream's water instead of its bed (at most half a mile), so that the breach can drain. It cuts no deeper than the stream gets by itself toward the end of that half mile, because water could not
  leave a deeper channel. Where that is a foot or more above the streambed on record, a note says so: a lake or a river stands right below the dam, or the dam's height on record counts a part below the ground;
- cuts the foot of the dam away in the first 150 ft, as wide as the breach. At a dam in Arkansas it stood 6 ft above the valley floor there, and with the flood behind that sill the run
  went unstable as soon as the reservoir was nearly empty. The first section goes down to the bottom of the breach, which HEC-RAS needs, the next one only to the valley floor. With both down to
  the bottom they made a hole that a small flood had to fill first;
- gives each its stream channel between the banks and the land cover's Manning's n beside it, doubled right below the dam and back to normal over half a mile
  ([HEC's guidance](https://www.hec.usace.army.mil/confluence/rasdocs/ras1dtechref/6.3/performing-a-dam-break-study-with-hec-ras/mannings-roughness-coefficients) is
  to double it; the distance is OpenEAP's choice);
- puts that channel on the lowest ground near the stream's line. Where the lidar shows level water, as on a river, a pond or a marsh, it stands at the stream's line in that water and not at its edge. Where a creek comes out into a river, its line still runs over the river's bank at the next sections, so the channel stands where the ground goes on falling
  beside the line, up to 300 ft away. In West Virginia it had stood on the bank, 5 ft over the river's bed, and HEC-RAS got through no flood;
- lets low ground behind a ridge and wide flats only hold water until the flood stands high enough to flow there, and carry flow from that level on (ineffective flow areas). Behind a high bank of the
  stream that is the level at which the water gets over the bank, or around it over the ground up to 2,000 ft further up the valley, whichever is lower. HEC-RAS 6.6's finite volume
  solver gives each side of the valley one hydraulic radius, whatever its own conveyance table says. A few inches of water on a flat would slow the whole side, and the flood would stand too high, by up to
  3.9 ft at the dams where it was tried ([the proof](training_record.md#what-hec-ras-66-does-without-a-word)). Beside a road such ground carries no flow at all: there the road rules the level. Right below the dam and close behind a road only the water above that level flows, because
  HEC-RAS can break off where all of it switches on or off at once. Where it stays unstable with every way of computing, OpenEAP does the same at all cross sections, tries once more and says so;
- lets the creek carry the flood once where it winds back through the same cross section. The second crossing only holds water until the ground between the two is under water. With both open the same water
  counted twice, and a small flood below a dam in Nebraska came out 5% too small and 45 minutes too late 4.6 miles down;
- starts with ground behind a bank full of water where it lies lower than the stream's own water, because a cross section has one level over its whole width. Along a creek between levees that can be a
  lot of room which the flood does not find: over 12 miles below a dam in Nebraska 14,000 acre-feet, 89% of what its reservoir holds, with 1% of the breach's peak in the river, and 2,800 with
  40 cfs. A note says how much it is when it passes 3%. Use 2D there;
- keeps the river's average flow in it before the flood, and at least 5 cfs. HEC's rule of thumb is
  [1% of the peak](https://www.hec.usace.army.mil/confluence/rasdocs/ras1dtechref/6.2/performing-a-dam-break-study-with-hec-ras/initial-conditions-and-low-flow), for the older finite difference solver.
  The finite volume solver "can start with channels completely dry" and is "very stable for low flow modeling" (HEC-RAS User's Manual 6.6, page 284). With 1% the pond above the first closed road below a
  dam in Oklahoma was full to the brim before the flood came, and the sunny-day flood below it came out twice as large;
- solves it with the finite volume method, which holds up better when a flood wave runs down a nearly dry river
  ([HEC on the 1D options](https://www.hec.usace.army.mil/confluence/rasdocs/r2dum/6.5/running-a-model-with-2d-flow-areas/new-1d-computational-options)). You can choose
  finite difference instead; mixed flow is then on, so that the water may run fast below the breach and in steep places
  ([HEC on steep streams](https://www.hec.usace.army.mil/confluence/rasdocs/ras1dtechref/latest/performing-a-dam-break-study-with-hec-ras/modeling-steep-streams)).

A run of the design flood ends 2 hours after the flood should have passed the lower end. On a wide plain it can take longer. If the flow at the lower end is still near its highest then and more water is on its way to it, OpenEAP runs that
flood again for twice as long, up to 72 hours.

Before every run the river settles for 3 hours at its first flows, with what the dam lets go coming in. HEC-RAS has to guess the water at each section, and without that time
the part of its guess that is too high runs down the valley as a flood of its own. Where a pond needs longer, OpenEAP sees it and gives the river 12 hours.
However long it is, the river starts as if its first flow had run for ever, and a closed road lets no more than the river's everyday flow through its small opening. So in 1D the storm runs begin in the full hour before the dam lets more through
than that. In 2D the valley starts dry, and they begin before 1% of the storm's water has come. Below a dam in New Hampshire 109 cfs at the start filled everything behind the closed roads, 8,420 acre-feet, when the storm had brought less than
90. The design flood below the last of these roads was 5,350 cfs then. With the earlier start the road holds the flood back, 110 cfs get through, and the water above it stands 5 ft lower.
After a run OpenEAP adds up the water itself. The finite volume solver keeps it in cells between the cross sections, each with a level and a table of volumes of its own, while HEC-RAS's log adds the river up
from the sections. So the log names a volume error where nothing is missing: 6.7% at a dam in Ohio, 3.6% without the time to settle, 1.1% at one in Indiana. By the cells the balance of these runs closed
to 0.001%, and that is the number OpenEAP reports and acts on. The other one stands beside it where they are far apart. A finite difference run is counted as HEC-RAS counts it.
If HEC-RAS is not stable, OpenEAP tries a shorter interval, then the other solution method, and notes what it used. If none of them runs cleanly, it keeps the
finished run with the smallest errors, and the checks tell you about them. It does not change a value you set. A flow that jumps up and down at a section counts as unstable, when its jumps add up to more than the
flood itself there. Jumps below a tenth of the flood do not count: those move the water by inches. At a dam in Pennsylvania a blocked highway close below holds a pond 60 ft deep, and the water that shoots
down to it from the dam jumped to and fro between 24,800 and 39,600 cfs, where 27,700 left the dam. The flood below came out up to 10% too large. With an interval of 3 seconds in place of 6 it ran calmly.

**Where a stream is too steep for 1D.** HEC gives a slope of 1 ft in 10 as the limit of the 1D equations
([HEC on the limits of 1D](https://www.hec.usace.army.mil/confluence/spaces/RAS1DTechRef/pages/43815989/1D+Steady+Flow+Program+Limitations)).
Below a dam in New Hampshire the stream drops 135 ft within 600 ft, and no 1D run was stable there. Where the stream falls more than that over 200 ft, OpenEAP suggests 2D, and says after a 1D run that this
place is the likely cause of a flow that swings.

### Where the flood limit runs in 1D

The flood limit is drawn on the lidar from the water levels at the sections, evenly between one and the next. Past the ends of the sections HEC-RAS computes nothing in 1D, so OpenEAP follows the water over the
ground from the stream on:

- Low ground that the water cannot reach from the river stays dry. Up a side valley the flood stands as high as the river at the place where the valley joins it, not as high as the river across the ridge.
- Behind a ridge the water is no deeper than over the ridge, and it gets only as far as the water goes that runs over the ridge while the flood lasts. OpenEAP works that out with the weir formula, from how long
  the river stands how high above each foot of the ridge. All of it together is never more than the flood brings.
- That water fills the hollows behind the ridge. A full hollow stands where as much runs out of it as comes in, over its lowest place or back into the river further down.
- HEC-RAS has one level across the whole valley in 1D, also behind a bank inside the cross sections. There the map shows the water that comes through the gaps in the bank, which stands lower. The deeper the flood runs
  over the bank right there, the closer the two levels come, because both sides of a drowned bank carry the flood as one river.
- The water is followed for at most 5,000 ft. A valley that meets the stream at the foot of the dam fills beside the dam. Where the water goes on past those 5,000 ft, or past the end of the terrain, the map says
  so with a dashed line, and a check says how much of it the dam's failure adds. A 2D model follows it all the way.

At 55 dams OpenEAP held this against the same sunny-day floods in 2D. Beside the cross sections 2D has 823 acres under water. The 1D maps draw 181 acres too much there and miss 145, and where both have water the levels
differ by 1.9 ft on average. Behind the banks between the cross sections they differ by 0.8 ft. Before, OpenEAP filled all lower ground within reach and drew 612 acres too much. So a home far up a side valley is a reason to run 2D.

## Roads and railroads across the valley

A road on a bank holds the flood back until the water runs over it or through its culvert or bridge. The lidar shows the bank but not what is under it, so OpenEAP asks.

First it looks where a bank really is. It follows each road's and railroad's own line on the map, which can lie 100 ft off, and looks for a ridge there that stands 3 ft or more over the ground on
*both* sides. Many roads have none: they cross on a bridge as long as the valley is wide, or lie on the valley floor. "Blocked" would build a dam there that does not exist. In the valleys below 203 dams it
found 398 banks. At 372 other crossings it found none, and the question and the notes name them. An opening of more than 300 ft counts as a long bridge. A road on the dam itself is left out, one right
below it is not: at 21 of 249 dams a road or railroad stands on a bank of its own within 500 ft below the dam.

Where no road on the map crosses the river, OpenEAP looks in the lidar for a bank that no map names, 6 ft high or more, and asks only if there is one. When the look-up of the roads failed, it says so and asks whether to go on
without them. The lidar still shows the banks then, but not which openings in them are bridges that debris may close.

Then it lists the banks that can hold the flood back. Your answer can be the same for all of them, or road by road:

| Answer | What the model has | What it does to the flood |
|---|---|---|
| Blocked (suggested) | The bank is solid. The water has to go over it | Deeper water above the road, a smaller and later flood below it until the road is overtopped |
| Bridges open, culverts blocked | The bank is open where there is a bridge in the National Bridge Inventory, a railroad, or a river that drains over 5 square miles, as wide as the stream beside it; the other banks are solid | Between the two |
| Open | The bank is cut open where the stream goes through it, down to the stream's bed | Less water above the road, a larger and earlier flood below it |
| The structure | A box, pipe, arch or other culvert, a bridge with piers, a low spot in the road, gates, or a rating curve, with the share that debris closes | What passes is worked out by HEC-RAS |
| Both ways | Two models, one with all roads blocked and one with all open | The maps show the worse of the two at every place |

Blocked is on the safe side above the road and can be on the unsafe side below it, because HEC-RAS lets a bank stand whatever runs over it. At 25 of 44 dams looked at for this, one bank that is modeled as closed stops
more than half of the sunny-day flood, and the maps below it show little. At a dam in Pennsylvania 1,110 of 32,100 cfs get past a road 3.4 miles down. A closed road right below the dam even makes the breach
smaller, because the water ponds against the dam: 6,300 instead of 10,400 cfs at a dam in Nebraska. OpenEAP says so in the question where it can see it beforehand. After the run it names each road that
holds the water back by 2 ft or more and what gets past it, and offers to run it both ways. An open road whose bridge is on no public record gets an opening as wide as the stream. Where that guess holds the water back by 2 ft or
more, OpenEAP names the road and asks for the real width. Blocked closes the opening at the stream alone. On a wide plain the flood can run along the bank and get past where that ends, or
through the underpass of a street: at Interstate 80 below a dam above Reno 13,400 of 13,700 cfs do. The table of roads in the plan says so ("flows around"). In 2D OpenEAP also adds up what runs through each closed bank below its
top, inside cells that reach across it, and asks where that is a fifth of the flow past the road or more. Values of a bridge come from the National Bridge Inventory where it has the bridge; what is not on record is a guess, and the table of roads in
the gate report and in the plan marks it "assumed". A few states say what to do: Maryland's guidance for small ponds asks for culverts of 36 inches or less within 1,000 ft of the
dam to be blocked and larger ones half blocked ([MDE](https://mde.maryland.gov/programs/water/DamSafety/Pages/dambreakguidelines.aspx)); New York's draft takes culverts and bridges
as working ([DOW TOGS 3.1.5](https://extapps.dec.ny.gov/docs/water_pdf/togs315.pdf)).

In 2D a road is a connection inside the flow area with its crest from the lidar. A bridge there carries no water by itself: HEC-RAS takes its two inner and two outer sections for what it holds back, and the water runs through
the sides of the mesh cells under it, which keep the terrain's ground. So OpenEAP cuts the opening of a bridge that you enter out of the road's fill, down to the stream's bed on both sides. The bridge's connection is as long as
its opening and a cell to each side, and the road beside it stands as connections of its own. Where the water falls freely over it, HEC-RAS takes the weir equation, as HEC advises
([HEC on roads in a dam break](https://www.hec.usace.army.mil/confluence/spaces/RAS1DTechRef/pages/43816732/Modeling+Bridge+and+Culvert+Crossings)). Where the flood drowns the road it takes the 2D equations, as HEC's 2D
manual advises for a structure deep under water. A road counts as drowned when the water below it stands at 70% or more of the height above it, both measured from the top of the road, when the water above it stands highest in the first look at the flood. The weir
equation jumps from step to step over such a road, or, with the exponent that steadies it, holds the water above it too high: by 0.2 to 1.3 ft at 10 of 20 blocked roads that were looked at. Where the water falls, the 2D equations
hold it too low: by 3 ft in cells of 100 ft at a road in a test valley. "Water over a road" on the list takes one way for all roads. The line of a road follows the corners of the mesh cells: where a line ends in the
middle of a cell's side, HEC-RAS 6.6 can refuse the whole model. In 1D a road is a bridge or culvert between two cross sections. HEC-RAS counts over it
only what the shorter of its two sides lets over, and the valley below a high bank is often much narrower than the pond above it. So the part of the crest that has no room in the section below the road stands over a strip past
that section's end, which can hold water but carries none below the top of the road. A blocked road lets the river's own flow through a small opening, 1.5 to 3 ft deep, so that the
ground above it is not full of water when the flood comes. Where the river stands deeper than that below the road, the opening lies under water and stays small: one that reached above the river let 616 cfs of the flood
through a blocked road in Nebraska, now it is about 117. Ground in front of a blocked road carries water from the road's own lowest level there on, because HEC-RAS lets nothing over the part of a road that has still ground in front of it.
Where the stream falls steeply under a road, HEC-RAS 6.6 writes a level for the cross section right above it that can lie feet under the pond there. OpenEAP reads the pond's level where the solver has it, so its table of roads can show
more water than HEC-RAS's own profile. If a version of HEC-RAS leaves that level out of its results, a note names the roads. In 1D the water over a road is read at the next cross section above it, up to 700 ft away. At a road whose opening is wide and lets the flood through, that can show 1 to 2 ft more water over the road than there is, which is the safe side. And where a run holds that pond more than a foot higher than the flow over a blocked road asks for, OpenEAP puts the road into the model as a weir across the river, with the same crest, and runs the
floods again. If HEC-RAS does not get through with the weir, the closed bridge comes back, and a note says by how much the water stands too high. A road often runs on to lower ground behind a rise, where the flood gets to only over the road itself. Its overflow there begins when the water
can get there and away again below, not when it stands that high above the road. The same rule keeps a bank whole where the line that OpenEAP found along its top has left it for the ground beside it. Where the lidar shows a pond that is full to the top of the road, or of another dam, there is no room for an opening: it is a weir, and the
river runs over it. An open road lets the water through wherever its bank is low enough, from the level on at which the water gets there over the ground above the road.

The opening of an open road follows the stream's own way in the lidar, from the bed above the road to the bed below it. As under a bridge, the road's fill goes over the whole width of the opening, down to the
ground of the valley on both sides, and the stream runs through it with its own width. An opening that the lidar shows stays as it is if it reaches down to the stream. The highway's other roadway or a ramp close
to the road is opened with it, and the table of roads names how far away it is. The opening ends where the road's fill ends. That can be far at an interchange: OpenEAP follows the stream for up to 2,000 ft on each side. A levee beside the stream stays whole, and so does a bank that has an answer of its own. If the stream is not to be found on both
sides of a road, the table of roads says that its bank stands as the lidar shows it.

A bank so
close to the dam that the model has no room for it (less than two cells below the foot of the dam in 2D, 300 ft in 1D) stays open whatever you choose, and its question says so. In 2D OpenEAP cuts
the opening into the terrain there, as wide as the stream. A closed bank that no cell face follows would hold the water in some places and let it through in others: below a dam in Nebraska it cut
the breach's own flow by a half, and nothing said so.

HEC-RAS works out the water level above each road from a table that it makes before the run. One wrong point in such a table can hold back every larger flow: in one test 27,000 cfs became 1,900 without a message. In a
model that OpenEAP makes, each table reaches past the largest flood, is looked at after the first run, and is made again where HEC-RAS put a wrong level into it. In your own model the
[troubleshooter](troubleshooter.md) looks at them.

Debris takes away from the width of a bridge or box culvert, not from its height, as [HEC advises](https://www.hec.usace.army.mil/confluence/spaces/RAS1DTechRef/pages/43816732/Modeling+Bridge+and+Culvert+Crossings). From a round pipe it
takes the same share of the area. Debris seldom closes an opening of 100 ft or more, and the question says so where one is that wide.

## How much passes through an open road

A bank across the valley makes the flood squeeze through its opening, and an opening passes no more than critical flow at the water level above it. HEC-RAS's 2D equations do not keep to that where the opening is narrow. They
measure it at the level of the water above, as if nothing had to be spent on speeding the water up, and the whole drop happens across one row of cell sides. On Lake Needwood, with every road open, they sent about 76,000 cfs
through a railroad opening 45 ft wide where at most about 49,000 can pass. The water above the bank came out up to 9 ft too low, the flow below it too high, and no message said so.

So an open road whose opening is less than two mesh cells wide is a structure of its own in OpenEAP's 2D model: a weir with the shape of the bank and its opening. A wider opening stays a gap in the terrain, and so does one where
the water below stands at 85% or more of the height above, both measured from the bottom of the opening in the first look at the flood. There the 2D equations come closer. "A road counts as drowned from" on the list moves that limit
along with the one of the blocked roads. Where that line runs was measured in a straight valley 600 ft
wide with a bank across it, computed once more with a grid of 10 ft as the yardstick. This is how high the water stands above the bank, in feet, when 12,000 cfs go through an opening 20 ft wide at its bottom and about 60 ft on average:

| Water below the bank | Fine grid | 2D equations, cells of 100 ft | 50 ft | 25 ft | Weir of the opening's shape, cells of 100 ft | 50 ft | 25 ft |
|---|---|---|---|---|---|---|---|
| 6 | 20.3 | 14.2 | 17.3 | 19.5 | 20.0 | 21.3 | 22.7 |
| 10 | 20.4 | 14.9 | 17.5 | 19.6 | 20.1 | 21.5 | 22.9 |
| 15 | 20.5 | 17.4 | 18.5 | 20.0 | 20.1 | 21.9 | 23.3 |
| 18.5 | 21.3 | 19.9 | 20.4 | 21.1 | 20.7 | 23.2 | 24.1 |
| 20 | 22.1 | 21.2 | 21.6 | 22.0 | 21.7 | 24.0 | 24.7 |

**In 1D** it is no better with a cross section along the top of the bank. In a single narrow section the finite volume solver holds the water as high as above it, again as if nothing had to be spent on speeding it up. The finite
difference solver, HEC-RAS's own choice, errs the other way where the water falls freely: it held the pond above the same opening 17 ft too high. The same valley and the same 12,000 cfs, and beside them 34,000 cfs through an opening 100 ft
wide at its bottom and about 140 ft on average, at an interval of 5 seconds:

| Water below the bank | 60 ft opening: fine grid | Section along the bank | Weir of the opening's shape | HEC-RAS bridge, energy equation | 140 ft opening: fine grid | Section along the bank | Weir of the opening's shape |
|---|---|---|---|---|---|---|---|
| 6 | 20.3 | 15.5 | 19.9 | 19.7 | 21.0 | 16.1 | 21.2 |
| 10 | 20.4 | 17.0 | 20.0 | 19.7 | 21.0 | 17.0 | 21.2 |
| 15 | 20.5 | 19.3 | 20.0 | 19.7 | 21.3 | 19.7 | 21.2 |
| 18.5 | 21.3 | 21.4 | 20.5 | 20.0 | 22.3 | 21.9 | 21.6 |
| 20 | 22.1 | 22.5 | 21.5 | 20.9 | 23.2 | 23.0 | 22.4 |

So in 1D such a road is a weir with the shape of its bank and opening as well, between two cross sections at the feet of the bank. A bridge would do as well, and HEC-RAS would have to work out its tables first, about 20 seconds for
each road. The section along the top stays where the road leaves the flood more than 60% of the room that it has just above the bank, or where the water below stands at 85% of the height above. *Water through an open road*
(`through_roads`) on the HEC-RAS list takes one of the two ways for all of them.

HEC-RAS lets water over an inline weir only where the weir stands over the ground of the cross section above it. An opening need not lie where the mapped stream crosses the road (at the railroad below Lake Needwood it is 165 ft
beside it), so OpenEAP moves the crest along until the opening stands over the stream bed. In a model of your own, look at the inline structure's plot: where the section's ground covers the opening, HEC-RAS takes the ground as the crest,
without a word.

Two more things keep HEC-RAS stable at such a weir. It gives the weir the water level of the whole stretch that ends right above it, and that is the level halfway up to the next cross section. So OpenEAP puts one more cross section
close above the road, as far from the last one as the road is wide. And the water has to come through these two sections before it reaches the weir, so their ground is cut down to 1 ft under the low part of the opening where it is
higher. At Randolph Road below Lake Needwood humps beside the creek left the water half of the room that the opening has. On a calm river HEC-RAS stopped there with "1D Solution went unstable" at every interval over 1 second.

OpenEAP holds the flow through each bank against critical flow after every run (`hydraulics.bank_openings`), and the [troubleshooter](troubleshooter.md) looks for such places in any model, 1D or 2D. Where homes stand above such a
bank, enter its real bridge or culvert under "Roads and railroads across the valley" on the HEC-RAS list.

## Dams of concrete, masonry and timber

The breach formulas come from banks of earth and rock that washed away. A wall fails otherwise: a gravity, masonry or buttress dam loses blocks or slabs, an arch goes as a whole, all within minutes. No formula tells how much of
it goes, so OpenEAP starts from the wide, fast end of the ranges that the agencies give (FERC Engineering Guidelines Ch. 2, Appendix II-A, Table 1; HEC-RAS Hydraulic Reference Manual, "Estimating Breach Parameters"; FEMA P-946,
Section 9.2.2) and asks you to approve it:

| Kind of dam | Breach that OpenEAP suggests | What the agencies give |
|---|---|---|
| Concrete gravity, masonry, stone, buttress | half the length of the dam, upright sides, open within 0.1 hour | one or more blocks, usually up to half the length; 0.1 to 0.3 hours (HEC up to 0.5) |
| Concrete arch | the whole dam: its crest at the top, 0.8 of that on average; 0.1 hour | 0.8 of the length to all of it; up to 0.1 hour |
| Timber crib | four times the height, upright sides, 0.1 hour | one to five times the height, 0.1 to 1 hour |

The sign-off says what half of that width, and what the longer time, would give. The blocks of a concrete dam are usually about 50 ft wide (USACE EM 1110-2-2200, paragraph 2-1), so with the drawings at hand you can enter the ones
that could go. Do the same where a part of the dam is a bank of earth. On a sunny day such a dam fails at its normal pool as well, for example when a block slides. In HEC-RAS the opening then grows from the top down,
which it calls overtopping, also where the water stands below the crest. The breach's weir coefficient is 2.6, for an arch 3.1 (HEC's ranges: 2.6 to 3.0 and 3.1 to 3.3).

**HEC-RAS's peak comes out far below the quick estimate at such a dam, and that is no mistake.** An opening that wide lets so much water out within minutes that the valley right below fills up to eight or nine tenths of the pool's
height, and that water holds the rest back. This is what got out at three dams, as a share of what the same opening would let out with nothing below it:

| Dam | Sunny day, 1D | Sunny day, 2D | Design flood, 1D | Design flood, 2D |
|---|---|---|---|---|
| Masonry, 50 ft high and 369 ft long, Tennessee | 0.62 | 0.66 | 0.51 | 0.47 |
| Concrete gravity, 42 ft high and 418 ft long, South Carolina | 0.71 | 0.69 | 0.73 | 0.77 |
| Masonry, 25 ft high and 175 ft long, New York | 0.61 | 0.47 | 0.73 | 0.51 |

The check that holds HEC-RAS's peak against the quick estimate knows this and tells you how high the water stood below the dam. At the dam in New York the valley is narrow. There 2D has the water right below the dam 5 ft higher than
1D, so it lets less out. Where you have both, take the higher flow and the higher water for the map.

## Other dams that fail too

When you say in the setup that another dam fails too, its failure is computed in the same HEC-RAS run (`hec/other_dams.py`, `hec/dams_above.py`). The setup asks about every
sizeable dam that the flood would likely overtop; the HEC-RAS list has the same yes or no, and every number below, each with a suggested value.

**A dam below yours** stands in the model as a structure of its own, in 1D and in 2D.

1. OpenEAP looks for it in the lidar near the inventory's point: a bank across the stream, as high as on record or with that dam's water behind it. A road or a railroad
   close by is not taken for it. Where the lidar shows no such dam, the gate says so and the model goes on without it.
2. Lidar shows the water of a reservoir and not its bed. OpenEAP digs the bed so deep that the reservoir holds the normal storage on record, and fills it to the level of the lidar
   before the clock starts. Where that dam holds, OpenEAP does so in 1D only. There the river's own flow would run over the lake as a film of water an inch or two deep, and HEC-RAS's 1D solver can break off over that. In 2D such a lake stays level ground, as high as its water. On the maps the depth over it is counted from there either way.
3. Its spillway is a rating curve: the largest discharge on record with the water at the top of the dam, less what low places along its top let past (in 2D those that the lidar shows, in 1D those of the dam's top in the model). Before the flood it lets out what all streams on the way bring.
4. Its breach has the width, the slopes and the time of the breach stage, which asks you to approve them. It starts when the water reaches the top of that dam. So the run also
   tests your answer: a dam that the flood never reaches does not fail, and the gate, the maps and the EAP say so.
5. A design storm alone can run over that dam hours before your dam fails. Its reservoir would then be empty when the flood comes, and the flood below it would look smaller. So in
   the design flood it holds until the flood from your dam arrives, which is the worst case. The notes say where that happens, and you can switch it off.
6. A dam that you take to hold, or have not decided about, stands. If the flood runs more than half a foot over it, OpenEAP asks again.

**A dam above yours** fails outside the model, which begins at your reservoir. Its breach flood, worked out from its record, runs into the reservoir whole. On the sunny day it fails first.
If its flood brings your reservoir to the top of your dam, your dam fails then and not before. If not, your dam fails when its reservoir stands highest: FEMA P-946 (Section 8.2) wants the flood of an upstream dam
routed through the reservoir below it, and the more water stands behind your dam when it fails, the larger the flood. The breach stage works your dam's breach out for the reservoir as it stands then, not for the normal pool:
with more water behind it the breach gets wider. *Fails at the start* (`above_sunny_day`) stays a choice, and the flood from above then comes on
top. In the design flood both fail in the same storm, and the flood from above arrives when your reservoir is at its highest. What the valley between the two dams would hold back is left out, which is the safe side.

*Tried in HEC-RAS 6.6 at a dam in Ohio* (29 ft high, 260 acre-feet at normal pool and 1,000 at the top of the dam) with a made-up dam 1.2 miles above it, and a real one 1.05 miles below that holds. With 900 acre-feet behind the made-up dam its flood brings the reservoir to the top of the lower dam
within an hour. With 450 the reservoir rises by 10 ft and stays 2.6 ft under the top.

| Peak flow at the lower dam, cfs | 1D | 2D |
|---|---|---|
| Sunny day, 900 acre-feet above: it fails when its reservoir reaches the top | 27,400 | 28,400 |
| Sunny day, 450 acre-feet above: it fails when its reservoir stands highest | 12,300 | |
| The same, it fails at the start | 12,100 | |
| Design flood, 900 acre-feet above | 82,100 | |

What each dam below yours did is in `other_dams.csv` beside the other results: how deep the flood ran over it and when, when its breach began, and the largest flow past it.

*Tried in HEC-RAS 6.6 with two dams half a mile apart in South Carolina:* on a sunny day the flood of the upper dam runs up to 2.4 ft over the second one and starts its breach 12 to 14 minutes later.

| Peak flow, cfs | Upper dam | Second dam, set to fail | Second dam, set to hold |
|---|---|---|---|
| Sunny day, 1D | 10,400 | 15,100 | 5,200 |
| Sunny day, 2D | 10,500 | 13,700 | |
| Design flood, 1D | 23,100 | 26,100 | 16,600 |
| Design flood, 2D | 22,200 | 21,600 | |

So a second dam can turn a flood that fades into one that grows, and one that holds takes a third to a half of it away. That is why OpenEAP asks.

## What it does not do yet

- Buildings are part of the "developed" land cover classes, not separate blocks. Manning's n of one land cover class does not change with depth.
- Cell faces follow the banks of roads and railroads that cross the river, not levees or roads beside it. Look at the mesh there.
- Dams on side streams are left out, also when they would fail in the same storm.
- Water that a large flood drives over a low place in the reservoir's rim, away from the dam, stays in the reservoir of both models. OpenEAP finds such places in the lidar and asks about them
  ([how](guided_setup.md#the-reservoirs-volume-and-its-spillway-in-the-lidar)), but it doesn't compute the flood on the other side.
- The hydraulics gate always asks a PE to review the model. A model that ran is not yet a model that is right.

### If you change the model in HEC-RAS or HEC-HMS

You can open OpenEAP's models in HEC's own programs and look at everything. If you change one there, OpenEAP notices. It keeps a copy of the files as they were when it read the results, and holds them against the files
in the folder, number by number, because HEC-RAS and HEC-HMS write a file in their own way whenever somebody saves it. Then it lists what was changed, such as "Manning's n of cross section 29901 (0.07 instead of 0.035),
and the same at 96 more places", and asks which run counts.

- **The EAP keeps the floods of OpenEAP's own run** until you decide, also when you pressed Compute in HEC-RAS or HEC-HMS.
- **If the change is right, set it in OpenEAP** where that is possible. Nearly every number of the model is on the page of HEC models, and from there the report carries it with your reason.
- **Or let the plan rest on the changed run.** Some things have no place in OpenEAP, such as the surveyed ground of one cross section or a finer mesh at one bend. Compute every plan of the changed model in HEC-RAS, and choose
  "Take the run as it was changed" (`openeap doctor project.yaml --fix changed_by_hand=take`). Maps, tables and checks then come from that run without a new one, the report and the plan name every change, and an earlier approval
  of the model no longer counts. In a 1D model the cross sections must be the same ones. The next run of HEC-RAS from OpenEAP takes OpenEAP's own model again.
- **Your changed model is not lost.** When OpenEAP writes its model again, it moves the changed one, whole, into a folder beside it, such as `model_changed_2026-12-26_0914`. Close HEC-RAS before you do that.
- It does not see a terrain that was changed in RAS Mapper, or a table that was changed in the .dss files of HEC-HMS.

To use a HEC-RAS model of your own instead, see [the results format](ras_results_format.md). The plan then goes by its results, also after OpenEAP has run HEC-RAS itself. OpenEAP says so, and `openeap models project.yaml --own` lets the plan go by
OpenEAP's own floods again.

## HEC-RAS 7 in 1D

Version 7 can lose a dam failure in 1D. In December 2026 the design floods of five dams, each with its dam failure, ran in 7.0.1 with the very files that 6.6 had gone through:

- At two dams the run broke off with the steps that 6.6 is calm with. The lake had run empty and the water below the dam stood almost as high as in it, and from there on the flow at the breach jumped from step to step. OpenEAP then tries steps of 1 second by itself. With them both floods got through.
- In North Carolina the highest levels are then those of 6.6 to 0.4 ft, with up to 5% less flow right below the dam.
- In Iowa a whole trial of OpenEAP's got through that way, with all three floods. In the design flood 92 of the 100 cross sections that the models of both versions have in common show the highest level of 6.6 to 0.25 ft, and three right below the dam are up to 2.6 ft lower. But in the first look at this flood, which OpenEAP takes before with shorter cross sections, the water at a road deep under it stood up to 10 ft too high.
- At the other three the highest levels are those of 6.6, to 0.2 ft.

Fifteen changes of steps, tolerances, solver settings, cross sections and bridge tables did not cure it ([training record](training_record.md#the-versions-of-hec-ras)). HEC does not list it among the [known issues](https://www.hec.usace.army.mil/confluence/rasdocs/raski/7.0.1). In 2D both versions gave the same floods in the valley of OpenEAP's self-test, to 1% and 0.3 ft. No real dam was tried in 2D with version 7.

So keep a version 6 for 1D, best 6.6, which HEC's download page has among the older versions. HEC installs [each version independently of the others](https://www.hec.usace.army.mil/confluence/rasdocs/rasrn/7.0). OpenEAP finds both and says which one it takes for 1D. HEC's test versions 6.7 Beta count as version 7 here, because [7.0 grew out of them](https://www.hec.usace.army.mil/confluence/rasdocs/rasrn/7.0). Where OpenEAP finds version 7 only, it warns you before a 1D run, and it names the version when such a run breaks off or its flow jumps.
`OPENEAP_RAS` with the folder of one version makes OpenEAP take that one for everything.

## Windows 11 and HEC-RAS 6.0 to 6.6

These versions call a Windows tool, `wmic`, that newer Windows 11 no longer has, and stop with "forrtl: severe (24)". OpenEAP
puts a small stand-in on the path while HEC-RAS computes, so its own runs go on. It changes nothing in Windows or in HEC-RAS. For runs that you start in HEC-RAS yourself, install version 7.0 or newer beside the older one,
which does without the tool, or bring it back as [HEC describes](https://www.hec.usace.army.mil/confluence/rasdocs/raski/latest/wmic-window-11-os-issue).

## The three levels of a model

OpenEAP says which of three levels your HEC-RAS model has: on the page *Run and review* (stage Hydraulics), at the engineer's sign-off, in the draft EAP and in the title block of the maps.

| Level | What it is |
|---|---|
| Validated model | The river in it gives FEMA's published flood levels: at least 80% of FEMA's cross sections, and no fewer than five, within 0.5 ft ([how it is compared](#hold-the-river-against-femas-levels)). In our trials only models on FEMA's own cross sections reached it. Where FEMA's study is an approximate one (zone A on its flood map), made without a survey of the channel or the bridges, OpenEAP adds "against an approximate FEMA study" |
| Model on your own data, not validated | It stands on your surveyed cross sections, your HEC-RAS model, your terrain file, or floods that you computed elsewhere, and FEMA's levels have not confirmed it |
| Screening model, not validated | OpenEAP made it from public data: lidar, and bridge sizes of the National Bridge Inventory. It serves for a first draft that an engineer reviews |

A model on your own data is held against FEMA's levels in the same way, and becomes a validated one if it meets the rule. The draft EAP lists the comparison section by section in Appendix A.

FEMA's levels or FEMA's own model can begin further down than your model or end before it. Then only that part is validated, and OpenEAP says which: "Validated model, only from mile 0.1 to mile 1.5 below the dam, not validated elsewhere". No official source confirms the levels elsewhere, and that can be the stretch right below the dam.

**The riverbed.** Lidar shows the water of the day it was flown and not the bed under it. OpenEAP takes the ground as the lidar shows it, so its floods come out a little high, which is the safe side for an EAP. "The bed of the river under the lidar's water" on the HEC-RAS list has an estimate instead: OpenEAP then estimates how deep that water was: the depth at which the river's average flow runs in a channel as wide as that water, with the fall of the water over a mile. It lowers the channel by that much, in 1D and in 2D. Where the national stream map has no average flow, the channel stays as the lidar shows it.
At 52 dams, 1,752 of FEMA's cross sections, this took away the models' lean: in the middle they had stood 0.8 ft too high, and with it 0.1 ft too low. The single sections came no closer: half of them stayed more than 1.5 ft off, with and without it. More of them came out too low: 34% by more than 1 ft, against 19% without the estimate. In dam failures at two dams the levels fell by 0.2 to 0.8 ft in the middle and by up to 2.3 ft. So the estimate is a choice and not the rule.

**Your surveyed cross sections.** Give the path of a table (.csv) at "Your surveyed cross sections of the river" on the HEC-RAS list, with one row for each surveyed point and the columns `section`, `x`, `y` and `elevation`:

```
section,x,y,elevation
XS-1,-81.03412,34.06211,151.2
XS-1,-81.03405,34.06214,146.8
```

`x` and `y` are longitude and latitude, or feet in the map projection of the list. `elevation` is in feet NAVD88. At least two sections are needed, each with a name of its own. OpenEAP puts the points of a section in order from bank to bank, and says how many sections of the table it left out because they lie too far from the river or beyond the model. OpenEAP cuts the surveyed channel into the terrain, and between two sections the bed is part of the one and part of the other. It stops where the survey stands more than 1.5 ft
beside the terrain on dry ground, because its levels then probably belong to another datum. Above the first and below the last section the terrain stays as it is. Where the project has FEMA's or your own HEC-RAS model of the river as well, OpenEAP asks which one of the two makes the river: with the model, your survey counts only where the model has no cross sections.

**Your own HEC-RAS model** goes in on the page *Run and review*, or with `openeap fema-check project.yaml --mine --geometry Creek.g01`. Its flow file is not needed: FEMA's published 100-year flow goes through it.

## Which input matters most

On the page **Run and review**, under *Which input matters most?*, **Test the inputs** moves one input at a time to a low and a high value, runs the breach floods again and ranks the inputs by how far they move the water. In the terminal: `openeap input-tests project.yaml`. You see where better data is worth the work, and for every place in
your list the lowest and the highest water and the earliest and the latest arrival. It does not say whether the model is right. Where your project stands on FEMA's HEC-RAS model or on your own, the tests do too.

| Input | Low and high value |
|---|---|
| Roughness of the whole valley | 20% down and up (HEC's guidance for dam failures) |
| Width and time of the breach | The lowest and the highest of the published formulas (FEMA P-946, section 9.6) |
| Volume of the reservoir | The spread between the record and the lidar |
| Slope at the lower end of the model | Half and double |

The last two ranges are OpenEAP's own choice. The tests run in 1D, also for a project in 2D, because about ten runs in 2D would take days. They stand in a folder of their own: your model, its results and the draft EAP stay as they are. OpenEAP says before it starts how long it will take.

An example, below a small dam in South Carolina on FEMA's own HEC-RAS model, 2.5 miles of river. In the design flood the roughness moves the water most, by 1.1 ft at the middle cross section and 1.9 ft at most. The reservoir's volume moves it by 0.4 ft, the time of the breach by 0.2 ft and its width by 0.1 ft at the middle section. In the sunny-day failure the volume comes first, with 0.7 ft. The slope at the lower end moves nothing but the last cross sections, by up to 3 ft.

## Hold the river against FEMA's levels

A model may be called validated only where an official source confirms it. For most rivers below dams that source is FEMA: its flood maps give the level of the 100-year flood at every cross section. OpenEAP can compare:

- On the page **Run and review**, in the stage Hydraulics: **Compare with FEMA**.
- In the terminal: `openeap fema-check project.yaml`.

OpenEAP downloads the database of the county's flood map (no key, no sign-in), sends FEMA's flow through the river of your model, and says at each of FEMA's sections how far the two levels lie apart. The dam holds in that run and the roads
are open, because they are in FEMA's model. In 1D this takes a few minutes. A project in 2D runs both, 1D first, and both have to agree; that takes half an hour to two hours.

**What counts.** The river counts as validated where the levels lie within 0.5 ft at 80% of the sections or more. The rest can be off by any amount, so OpenEAP always names the largest difference and its place, and how many sections are within 1 ft and 2 ft. Look at that place before
you rely on the flood there. Sections whose level comes from the lower end of the model are left out: there the run is given FEMA's level, so a match says nothing.
At least five others are needed. When you change the ground, the channel, the roughness, the roads or the reach, the comparison no longer counts and has to be made again. The size and the time of the breach stay estimates, whatever the comparison says.

**What to expect.** In trials at 74 dams, the 1D models that OpenEAP makes from the lidar alone came within 0.5 ft at 423 of 2,222 sections (19%), and 63% were within 2 ft. No dam reached 80%. The best had 4 of 6 sections (67%), and among those with more sections 19 of 35 (54%). The lidar sees the water and not the bed, and nobody has told OpenEAP how wide
the bridges are. FEMA's roughness instead of OpenEAP's changed almost nothing.

**With FEMA's own model.** Where a county's study was made in HEC-RAS, the model itself is often free in [FEMA's Engineering Library](https://hazards.fema.gov/wps/portal/frisel). OpenEAP looks for it by itself before the first HEC-RAS run of a
project, once, which takes about 3 to 10 minutes. Where a model there meets the rule above, its cross sections, bridges and roughness become part of yours. A 2D model has no cross sections. It gets the riverbed from bank to bank out of them, FEMA's roughness, its low dams, and under a road that you set to open
FEMA's bridge. The HEC-RAS list says so beforehand, at "A HEC-RAS model of this river that exists already": with
"Leave it out" the river comes from the terrain, and nobody looks. In 1D OpenEAP then holds the river of your model against FEMA's levels at once. In 2D that takes half an hour to two hours, so it waits for you to press **Compare with FEMA** on the page
**Run and review**. A search that does not work, because FEMA's site does not answer for example, never stops the flood: the notes of the run say so, and the next run tries again. You can also look again at any time, with **Look for FEMA's model** on that
page or in the terminal:

```
openeap fema-check project.yaml --find
```

It asks the library for the county's studies, downloads the HEC-RAS files that carry this river's name, and the others after them if those don't fit, lays their cross sections against the river below the dam, and sends FEMA's 100-year flow
through each file that lies on it. A library often holds two or three versions of the same creek, and only one of them is behind the levels on the map, so OpenEAP goes on until one meets the rule above. Then it says what it found, with the
study's case number and the names of the files, and asks before it puts anything into your project. In trials below dams in Ohio, Alabama, Colorado and Iowa that took 2 to 4 minutes, and 206 of 209 sections came within 0.5 ft.

Expect to find none. For this version the search went through FEMA's files for 4,714 earth dams of high or significant hazard, 18 to 135 ft high. At 144 of them there were HEC-RAS files and published levels to try, and at 84, about 2 in 100, the
files gave FEMA's levels. Not every study is open: of the 1,178 counties with such dams, 383 have geometry files that everybody can download. For the others OpenEAP names FEMA's
[request form](https://www.fema.gov/sites/default/files/documents/fema_flood-insurance-study-data-request-form.pdf).

FEMA keeps its flood maps and its models by county. Where your river runs on into the next one, OpenEAP takes FEMA's levels from there, too, and looks for a model where the first one ends. Of 123 dams with a FEMA model on their river, 20 have a
river that leaves the county within 6 miles. OpenEAP follows it through at most four counties, as far as your model goes. When you make the model longer afterwards, look again.

Some of FEMA's maps still give their levels on the older datum NGVD 29, in December 2026 those of about 80 counties and towns, among them Fairfax in Virginia and Hennepin in Minnesota. The lidar and OpenEAP's models stand on NAVD 88. The two lie up to 1.5 ft
apart in the East and the Middle West, and 2 to 5 ft in the West. OpenEAP says so there, and uses neither the levels nor the model.

**Where FEMA's levels belong to another flow than its study names.** A steady flow file lists from which cross section on the flow is another one. In some files the entries don't stand in the river's order. HEC-RAS then passes over some of them and
says nothing, on its screen or in its report. Of 365 of FEMA's files 16 are like that, all of them in Iowa, and at three dams there FEMA's published levels came out of HEC-RAS with 1,058 cfs where its file and its study name 1,888 to 3,063 cfs: about 1 ft
lower than with the right flows. OpenEAP reads such a file the way HEC-RAS does, so that the comparison is a fair one, and tells you where the flows differ. The cross sections, bridges and roughness are confirmed all the same. The flood map is not.

If you have the files already, give OpenEAP the geometry file and the steady flow file:

```
openeap fema-check project.yaml --geometry Creek.g01 --flows Creek.f01
```

From FEMA's first section on, OpenEAP then uses FEMA's cross sections, bridges and roughness, in this comparison and in the floods of the dam failure. Above that section its own ones stay, and the comparison says nothing about them.
Run HEC-RAS again afterwards.

In three whole trials in 1D with the live services, from the storm to the draft EAP, OpenEAP found FEMA's model of the river by itself. Below one dam in Iowa 38 of 38 compared sections were within half a foot of FEMA's levels in steady flow. In the solver of
the dam failure 63 of 63 were below another one, with 0.41 ft as the largest miss, and 33 of 33 below a dam in South Carolina. These models count as validated from mile 2.4 to 12.7, from mile 0.3 to 9.7 and from mile 0.1 to 2.3, and not elsewhere.

**In 2D a model on FEMA's channel is another matter.** A 2D model takes less from FEMA's: the channel, the roughness in it, and the bridges and culverts at roads whose bank the lidar shows. The ground beside the channel is the lidar's, and the friction is counted from cell to cell.
At the one dam compared in both so far, a dry dam in South Carolina, 40 of 41 sections were within half a foot of FEMA's levels in 1D and 7 of 41 in 2D (21 within one foot, 39 within two), most of the others too high. Three reasons are likely:

- FEMA's model lets the water over some 190 ft of one road. In the lidar a knoll stands in front of more than half of them, so in 2D the flood has to pass beside it, and above that road it stands 1.0 to 1.4 ft too high.
- The stream is no wider than one cell of 30 ft, so the channel and its banks share one roughness. With cells of 20 ft the flood stood 0.5 to 1.2 ft lower in the first tenth of a mile.
- The lidar's ground beside the stream leaves less room for the water than FEMA's sections: at 16 of 22 sections, in the middle about 10% less.

That 2D model counts as screening. Where FEMA has a model of your river and you want a validated one, take 1D.

**What FEMA's model was not made for.** FEMA's studies compute floods up to the 500-year one, and a dam failure can be many times as large. A model that matches FEMA's levels can still be wrong for it, and the comparison does not show that. OpenEAP looks after
these things:

- *Sections that end under water.* Above FEMA's own flood OpenEAP makes them longer with the lidar and turns an end that would cross the next section toward high ground. Before the first run it goes by its own estimate of the flood, after it by the
  computed levels. Where an end still stands in the flood, it asks.
- *Room between the sections.* HEC-RAS multiplies the flow areas with the reach lengths on both sides of the channel, and that is the water that the valley holds back. FEMA's steady floods need these lengths for the friction only, and FEMA often took nearly the
  winding channel's length for the straight way over the plain. Below three dams the model held 17 to 57% more of a dam failure's flood than the ground has room for. For a dam failure OpenEAP therefore takes the ground between two sections divided by their mean
  width. Where that moves a level by more than half a foot, the report says at how many sections, and where it moves most. The largest was 4.3 ft, above a railroad in Colorado: FEMA's file has 4,299 ft beside the channel there, and the ground
  gives 503 ft.
- *Friction.* FEMA's levels come out of HEC-RAS's steady flow. A dam failure runs in the 1D finite volume solver, which counts the friction in another way: at each section over half of the way above it and half of the way below, and over the
  harmonic mean of the lengths left of the channel, in it and right of it. Steady flow counts it over the way below. And right below a weir in the river that solver lets the water start from rest. HEC-RAS 6.2 counts the height for that twice, and both versions count it as far as half of the way to the next section, so OpenEAP puts a second section close behind the first one below each low dam in FEMA's model. Where FEMA's sections stand unevenly, where a creek is steep or where the channel winds, the same flood on the same sections stands up to 1.9 ft
  away from FEMA's levels. So OpenEAP carries FEMA's roughness over. The sections get the n with which FEMA's own flood stands as high in that solver as in FEMA's own model, all of a stretch at once: a section as a whole gets between 0.45 and 2.24 times FEMA's n, and at half of the
  sections it is between 0.75 and 1.4 times. One side of the valley can get more where its length counts differently, too: of the two sides at 4,137 sections 1 in 100 got over 3 times, at most 4.4 times. That comes out of HEC-RAS's steady flow through FEMA's file as it stands and is not fitted to FEMA's published levels. For the comparison OpenEAP then holds FEMA's 100-year flow in the solver of the dam failure until the river stands still, and
  takes the levels from there. Where HEC-RAS goes unstable with all of that flow in the river from the first moment on, the flow begins with a tenth and rises for two hours. Below 79 dams 2,296 of 2,467 sections came within half a foot of FEMA's published levels that way, and 74 of these dams meet the 80% rule (HEC-RAS 6.6; with 6.2 it was 223 of 225 sections at three of these dams). That is FEMA's 100-year flood, and a dam failure is larger. There the two ways of counting drift apart again: the solver of the dam failure takes one speed for a whole cross section,
  where steady flow has the channel run faster than the plain beside it, and it knows no losses where a valley narrows or widens. Worked out with HEC-RAS's own equations between the roads below 78 dams, 75% of the sections stand within half a foot of steady flow at twice
  FEMA's flood and 61% at three times, on average 0.2 and 0.5 ft too low. With FEMA's roughness as it is that would be 52% and 44%, 0.6 and 1.1 ft too low. HEC-RAS itself computed FEMA's own
  500-year flood, 1.17 to 1.71 times the 100-year one, in the solver of a dam failure, on the rivers below 7 dams in 7 states: 176 of 201 sections (88%) stand within half a foot of HEC-RAS's steady
  flow and 195 within one foot, and 6 of the 7 dams reach 80%. Nothing was fitted to that flood. At a bridge or culvert that solver takes the
  higher one of two levels for the water above it, and no HEC manual that we searched says so: the one of HEC-RAS's table for the road, and the one that its own equation gives for a river without a road. That holds within 0.1 ft above 242 of 247 of FEMA's bridges and
  culverts. Where a road lies deep under water its table has hardly any fall, and the friction of the river, which that solver counts half a way farther up, holds the water higher. So OpenEAP works both levels out beforehand and makes the section right above such a road
  smoother where that is worth a tenth of a foot or more, until the water stands no more than a quarter of a foot too high. Where the water speeds up over a short way above a long culvert that does not help: above a highway's culvert in South Carolina FEMA's flood stands 1.9 ft too high whatever the roughness. The sections farther up
  then go by that level, and the report names the road. In the dam failures looked at so far that solver stood within 0.1 ft of the table above 47 of 58 roads and more than a foot too high above 3, all of them deep under water. The inside of a bridge keeps FEMA's roughness. Where FEMA's sections begin within half a mile of the dam, the doubled roughness that HEC advises right below a dam that fails comes on top, as on OpenEAP's own sections. At a dam in South Carolina that lifts the water by 0.9 ft on a sunny day and by 3.1 ft in the design flood within the first 500 ft, and lowers it by 0.7 to 0.8 ft from half a mile to a mile down. The comparison with FEMA's levels goes without it, because FEMA's flood is no dam failure. The search for FEMA's model compares with FEMA's own lengths and roughness in steady flow, as FEMA did, because that shows which file is behind the levels.
  "The lengths and the roughness of that model in a dam failure" on the HEC-RAS list turns all of that off. For a model of your own that comes without a steady flow file OpenEAP suggests that, because it was made for unsteady flow.
- *Steep falls of the riverbed.* At a cross section that solver takes the level of the water above it. Where the bed falls steeply to the next section it takes a lower one, and none of HEC's manuals says so. OpenEAP found the rule in HEC-RAS's results. With D
  for the depth of the water above such a section and F for the fall of the bed below it, the level is lower where D is less than twice F. The friction there then comes out too large, and the water above the fall stands too high: below a dam in Oklahoma by up to
  1.3 ft with FEMA's own flood in the river. Above a fall of 18 ft in Iowa it went up and down by 5 ft every three hours. So FEMA's section at such a fall gets a slot beside the channel, 0.1 ft wide and just deep enough. In HEC-RAS it looks like a line that goes
  straight down from the ground, and it holds next to no water. The section's description in HEC-RAS says that it is no ground, and by how much its roughness differs from FEMA's. The line "The lengths and the roughness of that model in a dam failure" on the HEC-RAS
  list turns the slots off, too.
- *Ground beside a weir.* FEMA's files often keep ground beside the channel without flow until the water is over a rim (HEC-RAS calls it an ineffective area). Right above a weir in the river HEC-RAS counts the ground of the section as a part of the weir's crest.
  Behind such a rim all of it joins at once, from the ground up. Beside a low dam in the Great Miami River in Ohio the flow over the dam jumped from 23,000 to 156,000 cfs from one step to the next, and HEC-RAS lost the solution. So where FEMA's own flood stays below
  the rim, OpenEAP lets only the water above the rim flow there. FEMA's levels stay as they are. The section's description in HEC-RAS says so, and the report names the weir. Some of FEMA's sections have such ground without any level. It never carries flow, as in
  HEC-RAS itself.
- *Ground without flow.* FEMA's files mark ground beside the stream, most of it next to bridges, that holds still water until the flood stands over its rim. From then on HEC-RAS lets it carry flow with all of its depth, from one step to the next. A steady flood
  does not mind that. Below a dam in Lexington, Kentucky HEC-RAS lost the flood of a dam failure there with every solver and interval. OpenEAP then computes it once more and lets only the water above the rim flow at such places, as it does with its own cross
  sections. After such a run it sends FEMA's flood through the river once more by itself, as the model has it then, and that comparison is the one in the report.
- *Bridges.* Before a run HEC-RAS works out a table for every bridge: how high the water stands above it for each flow. Many of FEMA's bridges use two equations for low flow, and the table can jump from the one to the other. At four bridges in Kansas it held the
  water up to 7 ft too high. OpenEAP then computes such a bridge with the energy equation alone, and only such a bridge: with that all 91 sections there still gave FEMA's levels within 0.5 ft, and with every bridge changed only 74. The project keeps the change, and
  the comparison with FEMA has to be made once more. FEMA's file can name the level from which on a road counts as a weir, and with one above the road's lowest point the table can stay at one
  and the same level for all larger floods. OpenEAP leaves such a level out where the table shows this, and names the road. Right beside a road FEMA's file can hold ground without flow until the water is over its rim, and the table can get stuck at that rim. Then this ground flows from the bed up, in a flood that stands over the rim. With the energy equation for high water a table can go to the top of the bridge's deck in one step and stay there: at an old railroad bridge in Ohio the water stood 6.8 ft too high from 23,564 to 143,839 cfs. Such a bridge gets pressure flow and a weir for high water. A table can also be wrong at every flow, most often at a bridge deep under water. So OpenEAP holds each one against HEC-RAS's steady flow in FEMA's own model. Where FEMA's flood stands more than 0.3 ft higher or lower in the table, OpenEAP takes pressure flow and a weir in place of the study's energy equation for high water, and then leaves out the losses for a stream that narrows and widens. A single flow of a table can come out wrong with one equation too. OpenEAP then has the table made at other flows, up to four times for each flood, and keeps the best one. What is still wrong then it puts right in the table, or asks about. A wrong level counts from the last right flow of a table on, because from there HEC-RAS draws up to it. Above a highway bridge in Tennessee the design flood came up to such a level and no further, and stood about 6 ft too high. The same level came back with every way and with every set of flows. There OpenEAP gives HEC-RAS its own table without the wrong part, as the "user curves" of that bridge (6.2, 6.6 and 7.0.1 compute with them point by point): HEC-RAS's right levels stay, and between them the water runs over the road as over a weir with the road's profile. Above that highway the water came down by 6 ft. The wrong table had also kept back 11% of the flood's peak, so over the 5 miles below the road the water now stands about 1 ft higher. To see how near such a table comes to a right one, right tables were spoiled on purpose and put right in this way: at roads deep under the flood 96% of the levels were within 0.25 ft of HEC-RAS's own. Where HEC-RAS does not get through a flood with such a table, or runs on another one than the file has, OpenEAP goes back to the best of HEC-RAS's own. The notes of the run name each road with a table of either kind. If you change such a bridge in HEC-RAS, switch its curves off there first (Bridge and Culvert editor, HTAB Curves): as long as they are on, HEC-RAS makes no table of its own for that bridge, and the change does nothing. OpenEAP says so where it finds such a change. Not every such difference is a mistake in the table. At a bridge below a dam in South Carolina (SC01803) HEC-RAS's steady flow goes over to pressure flow right above FEMA's flow: it has 920.9 ft at FEMA's 5,297 cfs and 920.4 ft at 6,000. The table has pressure flow at both, 920.1 and 920.4 ft.
- *Levees.* Where water runs over a levee, FEMA's model lets it go for good. Below a dam in Nebraska that was 64% of a sunny-day failure. The land behind the levee gets this water, and no map of the 1D model shows it. OpenEAP says where and how much, and offers
  2D, which follows it.
- *The first feet below the dam.* The flood comes into dry ground there from rest, which FEMA's model never has to do. OpenEAP keeps two sections of its own close together above FEMA's first one.
- *The stretch below FEMA's last section.* At about four of ten dams FEMA's model ends less than 5 miles below the dam. OpenEAP goes on from there with its own cross sections out of the lidar, and the notes of the run and the draft EAP say from which mile on no official source confirms the
  levels.
- *Roads.* Your answer to the question about each road counts on FEMA's stretch, too. An open road keeps FEMA's bridge or culvert. A blocked one is closed up to the crest that the lidar shows, and the flood goes over it. HEC-RAS lets water over a road only where the road stands over the ground of the cross sections right above and below it. FEMA's sections can stand
  hundreds of feet from a road that its model lacks, and turned another way. So OpenEAP lays the crest on them by the road's own length across the valley, and what of it a section has no room for gets a strip past that section's end. Ground that FEMA's
  file keeps still in front of a blocked road flows once the water runs over the road. The comparison with FEMA is always made with FEMA's own bridges.
- *Dams and weirs in FEMA's model.* FEMA's model can hold your dam itself: OpenEAP takes that one out, because the dam that fails is already there. Other dams on the stretch stay as FEMA has them and hold. A weir that is no higher than the bed of the river below it is left out: it holds nothing
  back, and below a dam in Arkansas HEC-RAS sent the flood backwards over one until it lost the solution. FEMA's levels stayed as they were without it.
