# HEC-HMS and HEC-RAS

OpenEAP runs both programs for you and passes the results of one into the other. Before each run it shows you
every variable it will use, already filled in with a suggested value and the reason for it. Change any of them,
or none.

## What you need

OpenEAP does not include either program. Install both on the computer that runs OpenEAP (they are free):

| Program | Version | Download |
|---|---|---|
| HEC-HMS | 4.4 or newer (tested with 4.13 and 4.14) | <https://www.hec.usace.army.mil/software/hec-hms/downloads.aspx> |
| HEC-RAS | 6.0 or newer, on Windows (tested with 6.2 and 6.6) | <https://www.hec.usace.army.mil/software/hec-ras/download.aspx> |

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

A value that looks like a slip, such as minutes where the list wants hours, is asked about as soon as you type it. When a program stops, or when it finishes and the
flood looks wrong, the [troubleshooter](troubleshooter.md) says why and what to do. Questions of any kind go to the [helper](helper.md): `openeap ask "..."`.

## How long it takes

Before anything runs, OpenEAP lists the steps with the time each takes on your computer, in the app, in the terminal and when you use the agent. The question
1D or 2D shows the time of both. While the programs run you see a progress bar: the step, the time so far, the time left and when it will be done. In the app you
can leave the page meanwhile. Keep the computer on and awake.

The times come from the size of the model (cells or cross sections, computation interval, hours of flood) and from runs measured on Lake Needwood, 14 miles of
valley, on an ordinary 8-core computer: 43 to 68 minutes in 2D, 11 in 1D. OpenEAP compares them with what your computer really needs, so the next estimate is closer.
It keeps those few numbers in a file of its own (`%LOCALAPPDATA%\OpenEAP\pace.json`, or `~/.cache/openeap/pace.json`), nothing about your project.

## 1D or 2D?

| | 1D | 2D |
|---|---|---|
| What it is | Cross sections along the river; one water level per section | A mesh of cells over the valley; water goes wherever the ground lets it |
| Time to run | Minutes | Up to an hour or more |
| Good for | Valleys with two clear sides, long rivers, a first look, many what-ifs | Flat ground, towns, side valleys, places where the flood splits; the maps of the EAP |
| Weak where | The flood leaves the valley, spreads over a plain or runs up a side valley; the stream falls more than 1 ft in 10 | Very long rivers, where the cells get too large |

Both use the same HEC-HMS flows, lidar, Manning's n, breach and runs, and both fill the same maps, depths and arrival times. Each keeps its own HEC-RAS
project (`out/hec/ras/model` and `model_1d`), so you can run one, change your answer, and run the other. The maps use the last one you ran.

How far the two were apart on Lake Needwood, design flood with the breach (OpenEAP 0.11, HEC-RAS 6.2; elevations from the streambed at the dam):

| River mile | Peak flow 1D / 2D, 1,000 cfs | Highest water 1D / 2D, ft | Water up 1 ft after, hours, 1D / 2D |
|---|---|---|---|
| 2.2 | 127 / 130 | -3.4 / 1.6 | 0.41 / 0.44 |
| 4.2 | 109 / 112 | -21.8 / -23.7 | 0.76 / 0.80 |
| 6.2, above a railroad bank | 73 / 89 | -23.1 / -29.1 | 1.14 / 1.18 |
| 8.2, below it | 60 / 76 | -66.5 / -61.7 | 2.16 / 1.69 |
| 14.2 | 61 / 71 | -110.3 / -102.7 | 3.98 / 3.20 |

Down to mile 4 they agreed within about 3% in flow and 2 to 5 ft in level. At the railroad 1D held back more water than 2D did; see
[how much passes under a bridge](#how-much-passes-under-a-bridge). Of all the ground that either model flooded, both flooded 84%. A comparison at many real dams with version 0.12 is being made; see the [training record](training_record.md).

## What is on the lists

**HEC-HMS** (28 variables, plus two for each side stream): design flood rule, storm type (Atlas 14 balanced storm, SCS Type II
or III), PMP depth, where the heaviest rain falls, areal reduction; drainage area, loss method and curve number, initial
abstraction, impervious area, transform method, lag, peak rate factor, base flow; starting pool, normal pool, crest,
weir coefficients, every outlet, storage curve; curve number and lag of each side stream; time step, length and start of the run.

**HEC-RAS, 2D** (about 68 variables, plus one for each kind of land cover in the valley): map projection, datum, terrain; river length, room
beside the flood, cell size, cells for the sunny-day flood, cell and face filters; Manning's n of the stream channel and of each kind of land cover, extra roughness right below the dam and how far it reaches, width of the channel; crest width and weir coefficient; breach formula, width, side slopes, time to form, overtopping
or piping, trigger pool for each failure; inflow, side streams, downstream slope; what the [roads](#roads-and-railroads-across-the-valley) are in the model; equations, computation
interval, Courant limits, when the interval doubles, output interval, start and length of each run, tolerances, iterations, turbulence, cores.

**HEC-RAS, 1D** (about 60 variables, plus the land cover): the same ground, roughness, dam, breach and flows; distance between cross sections, how far they go past the flood
and up the valley sides, step of their property tables; least flow in the river; solution method,
computation interval, time to settle before the start, mixed flow and its two numbers, theta, tolerance, iterations.

## What OpenEAP builds in HEC-RAS: 2D

A storage area for the reservoir, the dam as a connection with its crest, spillway and breach, and one 2D flow area for the
valley on USGS 3DEP lidar in NAVD88 feet. The side streams that bring a flood of the design storm, or have a mean flow on record, enter where each one meets the valley. The runs:

| Run | What it is |
|---|---|
| `sdf_no_breach` | The design flood with the dam intact (the reference for arrival times) |
| `sdf` | The same flood, and the dam fails when its pool peaks |
| `sunny_day` | The dam fails at normal pool in fair weather |

Results go into the maps (limits, depths), the arrival times and the downstream table. Everything is in `out/hec/`: open
`out/hec/hms` in HEC-HMS and `out/hec/ras` in HEC-RAS to look at the models or keep working on them.

Manning's n comes from the National Land Cover Database (30 m), with the stream drawn into it: OpenEAP follows the lowest ground in the
lidar near the mapped river (but not into a quarry beside it), and makes the channel as wide as its drainage area suggests (the nationwide curve of Bieger and others, 2015).
Each class starts at the middle of the range in the HEC-RAS 2D manual. The model has it as a normal RAS Mapper land cover layer, so you can
see it, and edit it, in HEC-RAS. If the land cover server is down, OpenEAP takes USGS's Annual NLCD of the same year. If that is down too, it
uses the land cover at the nearest of about 400 points it looked up before, or else one value beside the stream. The notes say which.
Right below the dam the n is higher, as in 1D: double at the foot of the dam and back to normal over half a mile, in four steps. RAS Mapper shows them as land cover classes of their own ("Deciduous
forest, 0 to 660 ft below the dam"). [HEC advises it](https://www.hec.usace.army.mil/confluence/rasdocs/ras1dtechref/6.3/performing-a-dam-break-study-with-hec-ras/mannings-roughness-coefficients) for the
turbulence, sediment and debris of the breach. Run with and without it in 1D at two dams, the water stood 3 to 5 ft higher in the first 1,000 ft, where it is 20 ft deep. Further down the flood came 2 to 7 minutes
later, 2 to 5% smaller and a few inches lower. The peak at the dam stayed the same. Enter 1 to leave it out.

**Where the dam stands.** The point that the National Inventory of Dams gives is often not on the dam. OpenEAP looks for the dam's crest in the lidar: a bank of the
dam's length, level along its top, with the ground falling away on one side and the lake on the other. In a test on 288 dams in 27 states it found one beyond doubt at
195. At 1 in 3 of these the inventory's point lies more than 150 ft from the crest, at 1 in 5 more than 300 ft, at 12 more than 1,000 ft. Research then looks everything up at the crest, and
guided setup asks you [which place is the dam](guided_setup.md#which-place-is-the-dam).

The breach stands at the deepest place at the foot of the dam. OpenEAP finds the lowest ground along the foot in the lidar. The stream map is often off there: at 1 in 7 of 213 dams it crosses the dam
more than 200 ft from that place, usually because the stream was led around the dam when it was built. The river's line then follows the lowest ground from the deepest place down to the
mapped stream, and the notes say so. Without this a 1D model of a dam in Pennsylvania cut a trench through the hillside and let a third of the breach's peak out.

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

Once the reservoir has run out, the water stands at almost the same level on both sides of the breach. With HEC-RAS's default submergence exponent of 1 the flow then swings back and forth, and HEC-RAS
makes a little water in every step. HEC's 2D manual advises 3 against that, and OpenEAP suggests it in 1D and 2D. At five dams the peak stayed the same, the swings were gone, and the volume error of the
two smallest reservoirs fell from 3.7% to about 2%. What is left is made after the flood has gone. The gate on the volume error therefore also looks at how large it was when the flood had left the dam.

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
  above the bottom of the breach, and the water ran back into the empty reservoir for hours.
- The flow at the dam and the pool are written every few seconds, at least 30 times while the breach forms and while the reservoir runs out. OpenEAP compares the two after every run. Where they are more than 3% of
  the peak apart over five values in a row, the hydrograph at the dam follows the pool from there on: what flowed in, less what the reservoir gained. The notes say so.

A 1D model solves the dam together with the cross sections beside it, and its flow does not jump that way. There the hydrograph is the flow of the dam itself, also written every few seconds.
But it is what the weir formula gives, and with HEC-RAS's defaults the river below can get something else: at a dam in New Hampshire 135 cfs ran down the river for hours while the formula, and the results, said 555. HEC has a
stability factor for the flow over structures, from 1 to 3. With 3 the two are the same again, and dam failures in Kansas and Pennsylvania came out the same within 0.03%, so OpenEAP suggests 3. A check compares the two flows in any 1D run.

The spillway goes where the ground below the dam is low enough to take its flow, clear of the breach where there is room
(HEC-RAS refuses a dam whose top is lower than the ground it pours onto). The first cells below the breach are cut down to its bottom:
on a hillside they would hold water above the pool and make the breach flow jump. If the sunny-day flood has not passed the end of the valley when
its run ends, OpenEAP runs it again for longer. A first look at the largest flood,
on a wide mesh of large cells, shows how far the water spreads. The real mesh then covers that ground and the room beside it, no more.
Where the water still stands at the edge of that wide mesh, mostly in a side valley it backs up into, OpenEAP gets the terrain for another 5,000 ft there and gives the flood all the ground that is lower
than it. At 9 of 28 real dams the model otherwise ended in a straight wall across such a valley, with up to 33 ft of water against it. If the water comes to the edge of the real mesh all the same, OpenEAP lays
the mesh out again around the place where it stood, twice at most, and runs the floods of that mesh once more. Up a side valley it follows the level water as before. Where the ground outside goes on falling, the
flood has found a second way out of the valley, over a low ridge or around the end of a blocked road. OpenEAP follows it for some 1,500 ft and lets it leave there through an outflow line of its own ("Outlet 2",
normal depth on the slope of the ground outside), because a wall would hold it back. The notes say how much water left that way and where. At a dam in Ohio 6% of the design flood, up to 3,200 cfs, runs around the
end of the blocked US 33 onto the plain of the Hocking River. The model and the map end there, the flood does not: somebody has to see who lives beyond.
At the lower end the water leaves along the river's own valley and, where that opens onto a plain, along all of the plain: everywhere that the low ground stays as low for 2,400 ft past the end. Up a hillside or a
neighbor valley it rises, and no water leaves there. A model in Indiana had 3,300 ft of wall across the plain of the Great Miami River before that, with 9 ft of water against it.
Where a road or railroad crosses the valley on a bank of 3 ft or more, the cells are lined up in pairs along its top, so that the faces between
them lie on the crest, as with a breakline. On a plain grid a quarter of the flood ran through one railroad bank of the Lake Needwood model.
A side stream enters where its mapped line (NHDPlus) crosses the edge of the mesh, and OpenEAP finds its bed in the lidar from there to the river.
If a road bank or a dam stands across that bed, the lidar shows it as solid and the stream would fill the ground behind it, so OpenEAP cuts the bank
open, down to the bed beside it, and the notes list it. Rises longer than 1,000 ft are left as they are: that is ground over a buried stream, and
a flood runs over it. A reservoir on a side stream whose dam stands above the river's flood is left out of the mesh, and the stream comes in over that dam.
Otherwise its dam is cut open like a bank. Either way the reservoir holds nothing back, which is on the safe side.
OpenEAP lowers the breach trigger if HEC-RAS's
own pool peaks lower than HEC-HMS's. All of this is noted in the gate report.

**Where the model ends.** Research looks 15 miles down the river (`reach_mi`), and the model goes as far, with one exception. FEMA P-946 (6.3 and 8.1.1) ends a study at the confluence with a large river
that can carry the flood. Where the dam's stream runs into a river of more than 100 sq mi, and what is left of the breach flood there is at most 2.5 times that river's mean flow (NHDPlus), the model ends at the
first lidar section past its mouth. A large river carries several times its mean flow in most years, so this is on the cautious side. After the run the gates hold the flow that HEC-RAS brings there against the
same limit. That was so at 47 of 288 real dams. To go on along the river, enter a longer *Length of river modeled*. The 2D area is closed there by a straight line across the valley. It stops on the ridge
beside the valley where another stream comes down on the other side and joins the river above the end: the flood backs up into that valley too, so it belongs to the model. Such a river's own flow is never added: the lidar shows its water and not its bed, so its
usual flow is in the ground already, and adding it would drown its valley. Depths on that river count from its usual level.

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

**The sunny-day flood has a finer mesh of its own.** It is much narrower than the design flood: at 12 real dams 3% to 77% as wide, in the middle 45%. In cells that suit the design flood it is
often only two or three cells wide, and its water then comes out too low. Run at two dams with cells of 150 ft and 100 ft, two to three across, it was 1.4 and 2.0 ft lower over half of the way than with
cells of 50 ft and 75 ft. HEC asks for five to seven cells across the water that matters. So OpenEAP takes a second first look, at the sunny-day flood, and lays a mesh
along the river with cells of a sixth of its width, or as small as a run of a quarter of an hour allows. At the same two dams the water in it was the same, within 0.05 ft over half of the way, as in a mesh of
equal cells that reached 1,000 ft further to each side. It is a second geometry (`openeap.g02`) in the same HEC-RAS project, on the same terrain, with the same dam and
the same roads. You can enter the size of these cells, or enter the size of the other ones to have one mesh for all runs.

**When the water reaches the edge.** Where it stands against the edge of a mesh and the ground right behind that edge is lower than the water, OpenEAP makes the mesh wider and runs the floods on it again,
up to twice. If the water still goes on after that, it says so and in how many cells. Where the hillside stands right behind the edge a wider mesh would show the same flood, so the mesh stays.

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
  bed is seen. At a dam in Coatesville, Pennsylvania the water stood 2.5 ft too high at such a place;
- runs them up both valley sides until they are well above the flood. Quick first looks at the largest flood show whether the water reaches the end of
  one; if so, the sections go up to that water and beyond;
- counts the side valleys the flood backs into as storage: the sections beside them get a strip that holds as much water at each level and carries none. Without
  it the flood would arrive too soon and too large far down the valley. The farther a place lies from the river, the longer the stretch of the river that fills it, so its water is shared out over the
  sections of a stretch twice as long as it is far away, and at least 1,000 ft. Given to the nearest section alone, the plain at the lower end of a model in Indiana made the last one 21 miles wide, and the
  water swung there;
- puts a blocked road, a culvert, a bridge or gates between two cross sections at the feet of the road's bank, and lays one section along the top of a bank that is open
  (see [roads](#roads-and-railroads-across-the-valley)). No other section stands within 300 ft of that one, because HEC-RAS swings between sections that are close together and unlike each
  other. Where the water narrows into the opening and widens again it loses 0.3 and 0.5 of the change
  in velocity head ([HEC on these losses](https://www.hec.usace.army.mil/confluence/rasdocs/rasum/6.5/entering-and-editing-geometric-data/viewing-and-editing-data-through-tables/contraction-and-expansion-coefficients-unsteady-flow)).
  Both stand at the opening itself, as 0.8. HEC-RAS turns a loss into a force on the water around the cross section, and at the section above the road that is the whole plain: at a road in Illinois it
  rocked to and fro against that force, by up to 20,000 cfs;
- keeps 22 ft between the sections above and below the dam, whatever its real width, and takes the water that the two short sections above the dam hold off the reservoir's storage curve, so that
  the model has as much water as the reservoir. With the real width these sections would hold more near the streambed than a small reservoir has there: at a dam in Arkansas 300 ft instead of 22 ft
  made the flood a mile down 12% larger;
- raises the ground of ponds and low spots beside the river to the river's own level, plus 1 ft. They are full of water before the flood comes, and a 1D model would let the river flow through them.
  A quarry beside the river is taken the same way, although it could hold some of the flood if it is dry: below a dam in Ohio one is 95 ft deeper than the creek;
- cuts the channel down to the streambed at the dam where the lidar shows the stream's water instead of its bed (at most half a mile), so that the breach can drain;
- cuts the foot of the dam away in the first 150 ft, as wide as the breach, as in 2D. At a dam in Arkansas it stood 6 ft above the valley floor there, and with the flood behind that sill the run
  went unstable as soon as the reservoir was nearly empty;
- gives each its stream channel between the banks and the land cover's Manning's n beside it, doubled right below the dam and back to normal over half a mile
  ([HEC's guidance](https://www.hec.usace.army.mil/confluence/rasdocs/ras1dtechref/6.3/performing-a-dam-break-study-with-hec-ras/mannings-roughness-coefficients) is
  to double it; the distance is OpenEAP's choice);
- lets low ground behind a ridge and wide flats only hold water until the flood stands high enough to flow there, and carry flow from that level on (ineffective flow areas). HEC-RAS 6.6's finite volume
  solver gives each side of the valley one hydraulic radius, whatever its own conveyance table says. A few inches of water on a flat would slow the whole side, and the flood would stand too high, by up to
  3.9 ft at the dams where it was tried ([the proof](training_record.md#what-hec-ras-66-does-without-a-word)). Beside a road such ground carries no flow at all: there the road rules the level;
- keeps at least 1% of the breach's peak in the river, because a 1D model gets unstable in a nearly dry one
  ([HEC's rule of thumb](https://www.hec.usace.army.mil/confluence/rasdocs/ras1dtechref/6.2/performing-a-dam-break-study-with-hec-ras/initial-conditions-and-low-flow));
- solves it with the finite volume method, which holds up better when a flood wave runs down a nearly dry river
  ([HEC on the 1D options](https://www.hec.usace.army.mil/confluence/rasdocs/r2dum/6.5/running-a-model-with-2d-flow-areas/new-1d-computational-options)). You can choose
  finite difference instead; mixed flow is then on, so that the water may run fast below the breach and in steep places
  ([HEC on steep streams](https://www.hec.usace.army.mil/confluence/rasdocs/ras1dtechref/latest/performing-a-dam-break-study-with-hec-ras/modeling-steep-streams)).

A run of the design flood ends 2 hours after the flood should have passed the lower end. On a wide plain it can take longer. If the flow at the lower end is still near its highest then, OpenEAP runs that
flood again for twice as long, up to 72 hours.

Before every run the river settles for 3 hours at its first flows, with what the dam lets go coming in. HEC-RAS has to guess the water at each section, and without that time
the part of its guess that is too high runs down the valley as a flood of its own. Where a pond needs longer, OpenEAP sees it and gives the river 12 hours.
After a run OpenEAP adds up the water itself. The finite volume solver keeps it in cells between the cross sections, each with a level and a table of volumes of its own, while HEC-RAS's log adds the river up
from the sections. So the log names a volume error where nothing is missing: 6.7% at a dam in Ohio, 3.6% without the time to settle, 1.1% at one in Indiana. By the cells the balance of these runs closed
to 0.001%, and that is the number OpenEAP reports and acts on. The other one stands beside it where they are far apart. A finite difference run is counted as HEC-RAS counts it.
If HEC-RAS is not stable, OpenEAP tries a shorter interval, then the other solution method, and notes what it used. If none of them runs cleanly, it keeps the
finished run with the smallest errors, and the checks tell you about them. It does not change a value you set. A flow that jumps up and down at a section counts as unstable, unless the jumps stay below a
tenth of the flood there: those move the water by inches.

**Where a stream is too steep for 1D.** HEC gives a slope of 1 ft in 10 as the limit of the 1D equations
([HEC on the limits of 1D](https://www.hec.usace.army.mil/confluence/spaces/RAS1DTechRef/pages/43815989/1D+Steady+Flow+Program+Limitations)).
Below a dam in New Hampshire the stream drops 135 ft within 600 ft, and no 1D run was stable there. Where the stream falls more than that over 200 ft, OpenEAP suggests 2D, and says after a 1D run that this
place is the likely cause of a flow that swings.
The flood limit is drawn on the lidar from the water levels at the sections, evenly between one and the next. Low ground that the water cannot reach from
the river stays dry. Up a side valley the flood stands as high as the river at the place where the valley joins it, not as high as the river across the ridge, and is followed for at most
5,000 ft. A valley that meets the stream at the foot of the dam fills beside the dam. Where the water goes on past those 5,000 ft, or past the end of the terrain, the map says so with a dashed line, and
a check says how much of it the dam's failure adds. A 2D model follows it all the way.

## Roads and railroads across the valley

A road on a bank holds the flood back until the water runs over it or through its culvert or bridge. The lidar shows the bank but not what is under it, so OpenEAP asks.

First it looks where a bank really is. It follows each road's and railroad's own line on the map, which can lie 100 ft off, and looks for a ridge there that stands 3 ft or more over the ground on
*both* sides. Many roads have none: they cross on a bridge as long as the valley is wide, or lie on the valley floor. "Blocked" would build a dam there that does not exist. In the valleys below 203 dams it
found 398 banks. At 372 other crossings it found none, and the question and the notes name them. An opening of more than 300 ft counts as a long bridge. A road on the dam itself is left out, one right
below it is not: at 21 of 249 dams a road or railroad stands on a bank of its own within 500 ft below the dam.

Then it lists the banks that can hold the flood back. Your answer can be the same for all of them, or road by road:

| Answer | What the model has | What it does to the flood |
|---|---|---|
| Blocked (suggested) | The bank is solid. The water has to go over it | Deeper water above the road, a smaller and later flood below it until the road is overtopped |
| Bridges open, culverts blocked | The bank is open where there is a bridge in the National Bridge Inventory, a railroad, or a river that drains over 5 square miles, as wide as the stream beside it; the other banks are solid | Between the two |
| Open | The bank is cut open at the stream | Less water above the road, a larger and earlier flood below it |
| The structure | A box, pipe, arch or other culvert, a bridge with piers, a low spot in the road, gates, or a rating curve, with the share that debris closes | What passes is worked out by HEC-RAS |
| Both ways | Two models, one with all roads blocked and one with all open | The maps show the worse of the two at every place |

Blocked is on the safe side above the road and can be on the unsafe side below it, because HEC-RAS lets a bank stand whatever runs over it. At 25 of 44 dams looked at for this, one bank that is modeled as closed stops
more than half of the sunny-day flood, and the maps below it show little. At a dam in Pennsylvania 1,110 of 32,100 cfs get past a road 3.4 miles down. A closed road right below the dam even makes the breach
smaller, because the water ponds against the dam: 6,300 instead of 10,400 cfs at a dam in Nebraska. OpenEAP says so in the question where it can see it beforehand. After the run it names each road that
holds the water back by 2 ft or more and what gets past it, and offers to run it both ways. Values of a bridge come from the National Bridge Inventory where it has the bridge; what is not on record is a guess, and the table of roads in
the gate report and in the plan marks it "assumed". A few states say what to do: Maryland's guidance for small ponds asks for culverts of 36 inches or less within 1,000 ft of the
dam to be blocked and larger ones half blocked ([MDE](https://mde.maryland.gov/programs/water/DamSafety/Pages/dambreakguidelines.aspx)); New York's draft takes culverts and bridges
as working ([DOW TOGS 3.1.5](https://extapps.dec.ny.gov/docs/water_pdf/togs315.pdf)).

In 2D a road is a connection inside the flow area with its crest from the lidar. Water runs over it by the weir equation, which HEC advises where it falls freely over a road
([HEC on roads in a dam break](https://www.hec.usace.army.mil/confluence/spaces/RAS1DTechRef/pages/43816732/Modeling+Bridge+and+Culvert+Crossings)). Its line follows the corners of the mesh cells: where a line ends in the
middle of a cell's side, HEC-RAS 6.6 can refuse the whole model. In 1D a road is a bridge or culvert between two cross sections. A blocked one lets the river's own flow through a small opening, so that the ground
above it is not full of water when the flood comes. An open road lets the water through wherever its bank is low enough, from the level on at which the water gets there over the ground above the road. A bank so
close to the dam that the model has no room for it (less than two cells below the foot of the dam in 2D, 300 ft in 1D) stays open whatever you choose, and its question says so.

HEC-RAS works out the water level above each road from a table that it makes before the run. One wrong point in such a table can hold back every larger flow: in one test 27,000 cfs became 1,900 without a message. In a
model that OpenEAP makes, each table reaches past the largest flood, is looked at after the first run, and is made again where HEC-RAS put a wrong level into it. In your own model the
[troubleshooter](troubleshooter.md) looks at them.

Debris takes away from the width of a bridge or box culvert, not from its height, as [HEC advises](https://www.hec.usace.army.mil/confluence/spaces/RAS1DTechRef/pages/43816732/Modeling+Bridge+and+Culvert+Crossings). From a round pipe it
takes the same share of the area. Debris seldom closes an opening of 100 ft or more, and the question says so where one is that wide.

## How much passes under a bridge

A bank across the valley makes the flood squeeze through its opening, and an opening passes no more than critical flow at the water level above it. OpenEAP holds
the flow HEC-RAS sends through each bank against that (`hydraulics.bank_openings`). On Lake Needwood, 2D sent about 77,000 cfs through a railroad opening some 50 ft
wide where at most about 64,000 can pass at that level: the whole drop of 18 ft happened across one row of cell faces, because the cells (100 ft) are wider than the
opening. The water above the bank is then too low on the 2D maps, by up to 7 ft there, and the flow below it too high. The 1D model, with a section
along the top of the bank, stayed within what can pass. The same at a highway across a plain in Illinois that the flood overtops: for 30,000 cfs the 2D water above it stood 0.7 ft below the lowest
level at which so much can pass, the 1D water 0.8 ft above that level. Where homes stand above such a bank, put the real bridge or culvert into HEC-RAS.

## What it does not do yet

- Other dams that fail too (cascade) are not in these runs. The hydraulics gate says so; add them in HEC-RAS and bring the results.
- Buildings are part of the "developed" land cover classes, not separate blocks. Manning's n of one land cover class does not change with depth.
- Cell faces follow the banks of roads and railroads that cross the river, not levees or roads beside it. Look at the mesh there.
- It does not make the 100-year run that is compared with FEMA's study.
- The hydraulics gate always asks a PE to review the model. A model that ran is not yet a model that is right.

To use a HEC-RAS model of your own instead, see [the results format](ras_results_format.md).

## Windows 11 and HEC-RAS 6.0 to 6.3

These versions call a Windows tool, `wmic`, that newer Windows 11 no longer has, and stop with "forrtl: severe (24)". OpenEAP
puts a small stand-in on the path while HEC-RAS computes. It changes nothing in Windows or in HEC-RAS.
