# Training record

What OpenEAP's troubleshooter and helper were trained on, how, how well they did on dams and questions they had never seen, and where their knowledge ends.
Anyone can make every number on this page again with the scripts in [`tools/expert_lab/`](../tools/expert_lab).

## In short

| Part | What it is | Trained on | State |
|---|---|---|---|
| Trained eye for HEC-HMS | two small forests of decision trees, and the range of every number in sound runs | 8,291 storm models of 293 real dams | done, tested on 57 dams set aside, and once on 62 that nobody had looked at |
| Trained eye for HEC-RAS, 2D and 1D | the same | HEC-RAS 6.6 runs of 164 real dams | **the runs are being made** (from Dec 23, 2026) |
| Search of the helper | a small text encoder (all-MiniLM-L6-v2, 22 million numbers) | 5,357 passages of HEC's manuals with their headings, and 2,662 questions that an open model wrote about OpenEAP's answers | done, tested on 480 questions of another model |
| Checks | rules with a reason, written by hand from HEC's and FEMA's guides | not trained. Their limits were set so that sound runs of the dams below pass | done |
| Local language model (optional) | Qwen 3.5 or Gemma 4 through Ollama | not trained here, used as its makers publish it | in use |

The trained eye never overrules a check. It backs what the checks say, or asks where they are silent, and says that it is a likeness and not a proof.

## The dams

288 dams in 27 states, drawn from the National Inventory of Dams: hazard class high or significant, with a stream of the national river network below them.

| | smallest | middle | largest |
|---|---|---|---|
| Height | 18 ft | 39 ft | 135 ft |
| Storage at the top of the dam | 101 acre-ft | 1,134 acre-ft | 32,000 acre-ft |
| Watershed | 0.42 sq mi | 3.4 sq mi | 120 sq mi |
| Crest length | 149 ft | 794 ft | 3,485 ft |

276 are earth or rockfill. PA and SC have 27 each, TN 24, IA and OK 23, KS 20, CT 19, IN 18, WI 12, NE 11, AR, NC and NY 10; fifteen other states have 1 to 8. None lies west of Colorado or on the Gulf coast.
For HEC-RAS 203 of them are used: embankment dams that the lidar shows where they should be, with a valley that a model can be built in.

Two more draws of 62 dams each followed on December 24, 2026, by the same rules, in 26 states, none within about 3 miles of a dam that was there already. They tested the storm model checks (see [the scores](#scores-hec-hms-december-24-2026)).

**No dam of any client is among them, and no data from any client was used.** Everything comes from open data:

| Data | From | Terms |
|---|---|---|
| Dams | National Inventory of Dams, US Army Corps of Engineers | public domain |
| Ground | USGS 3D Elevation Program, 1/3 arc-second (about 10 m) | public domain |
| Streams, watersheds | NHDPlus version 2.1, EPA and USGS | public domain |
| Roads and railroads | US Census Bureau, USGS National Map | public domain |
| Land cover | ESA WorldCover 2021 | CC BY 4.0, © ESA WorldCover project, contains modified Copernicus Sentinel data (2021) |
| Rain | NOAA Atlas 14 | public domain |

### Where the lab is simpler than a real study

OpenEAP looks these things up at every dam. For 288 dams at once the lab made do with less:

- one hydrologic soil group for the whole watershed, drawn at random;
- one table of rain depths, scaled by the 100-year storm of the state. West of 104.9° W the probable maximum storm is 3.2 times the 100-year storm;
- the streams' mean flow from their watershed's size and the state;
- the dam's height as the inventory gives it, which is the largest of up to three heights;
- 10 m ground instead of 1 m lidar;
- 2D: cells of 60 to 150 ft, coarser than OpenEAP suggests in the larger valleys. In about half of the runs, and in all runs of the first round, Manning's n is one value for the whole valley; in the others it follows the
  land cover, as OpenEAP suggests. With one value a small flood that stays in the channel loses its peak too fast: at a dam in Oklahoma half as much was left 2.5 miles down as in 1D, where the channel has an n of its own;
- 1.5 to 6 miles of river below the dam, short enough for a mesh of about 3,000 cells and never more than OpenEAP itself would take; at most a day of the design storm;
- no bridge inventory. Roads are blocked.

## Sound models and planted mistakes

Every dam gets models that are sound, then the same models with exactly one mistake in them. The sound ones differ as two careful engineers would differ: another Manning's n, breach formula, lag, storm shape, step, solution method,
weir coefficient, start pool within the season. How far careful engineers differ is an assumption of this lab.

<details><summary>The 30 mistakes planted in HEC-HMS</summary>

| What | Mistakes |
|---|---|
| Storm | the 100-year storm where a larger one is due; depth in another unit; the day's rain spread evenly; rain that stops before the storm is over |
| Losses | curve number or loss rate far too low; far too high; no loss method; initial loss in millimeters or as a depth instead of a ratio; the impervious share the wrong way round |
| Watershed | lag in minutes and hours mixed up; far too short; far too long; no unit hydrograph; a peak rate factor that does not fit the land; area in another unit; far too small; far too large; base flow as large as a flood |
| Run | flow ratio left out or used twice; interval far too long; run ends too early |
| Reservoir | starts far too low; far too high; storage in another unit; on another datum; outflow in cubic meters; no spillway; spillway at the wrong level; many times too wide or narrow; top of the dam at the wrong level |

</details>

<details><summary>The 55 mistakes planted in HEC-RAS</summary>

| What | Mistakes |
|---|---|
| Roughness | Manning's n far too low; far too high; decimal point in the wrong place; bank stations at the ends of the sections |
| Mesh, sections | cells far too large; mesh ends inside the flood; sections too narrow; too far apart; reach lengths wrong; property tables that end below the flood |
| Solution | interval too long; diffusion wave; loose tolerances; HEC-RAS's own tolerance for the reservoir's level; the interval doubles while the breach opens; no time for the river to settle; far too much water in the river |
| Run, results | ends too early; results written too seldom |
| Ends | slope too steep; too flat; no way out |
| Breach | too narrow; wide; slow; fast; shallow; deeper than the ground beside the dam; no bottom width while the dam pipes; never opens; opens long before the pool is highest; weir coefficient |
| Reservoir | starts too low; too high; storage in another unit; on another datum; ends below the top of the dam; only the room above the water that lidar saw |
| Ground | dam and ground on different datums; ground in meters; holes and spikes; one cross section 10 to 100 ft off; cells that reach across a road bank; a road's table that ends below the flood |
| Floods | in another unit; of another storm; stretched or squeezed; the flood that leaves the dam used as the one that enters; side streams missing; counted twice |
| Dam | top too low; too high; no spillway; spillway too low; weir coefficient |

</details>

A mistake that changes the answer by less than 8% (HEC-HMS) or 5% (HEC-RAS) is not one that has to be found. Those runs are left out of the training and of the scores.

## How it was trained

1. **Signs, not raw results.** Every run is turned into 49 (HEC-HMS) or about 180 (HEC-RAS) numbers without a unit: the lag against the one that the length and slope of the watershed give, the storage
   at normal pool against the record, the cells across the flood. A small dam and a large one then speak the same language. Numbers that only say how large a dam is are left out.
2. **Two forests.** One learns to tell sound runs from wrong ones, the other which mistake it is (LightGBM, 180 and 60 rounds of trees with 12 and 7 leaves). OpenEAP reads them with plain numpy.
3. **The range of sound runs.** For mistakes that nobody planted, every number is also held against everything that sound runs had.
4. **Dams it does not know.** All runs of a dam stand on one side: the scores below come from dams that the forests in question had never seen. The limit from which it asks is set so that it asks about 2 in 100 sound runs.
5. **Set aside.** One dam in five was set aside by a fixed rule before the first training, and looked at once, at the end.
6. **Knowing less.** A third of the training shows runs of which nothing is known but the run itself, as with a model from elsewhere.

## Scores: HEC-HMS (December 24, 2026)

| | 57 dams set aside before the first training | 62 dams that nobody had looked at, tested once |
|---|---|---|
| Sound storm models | 322 | 351 |
| Storm models with a mistake that changes the flood | 1,311 | 1,372 |
| **Wrong models it asks about** | **99.8%** | **99.1%** |
| the checks alone | 98.2% | 97.4% |
| the trained eye alone | 98.4% | 98.4% |
| **Sound models it asks about** | **2.2%** | **2.0%** |
| the checks alone | 1.6% | 1.7% |
| the trained eye alone | 0.6% | 0.0% |
| Right cause named by the trained eye as the first of its guesses | 99.6% | 99.1% |
| Right cause among what the checks say | 95.9% | 96.1% |

The right column is the one to go by. The first version, a day earlier, asked about 99.6% of the wrong and 4.0% of the sound models of the 57 dams. But the limits of its checks had been set while looking at runs of all 288 dams, so that was no independent
test. At 62 dams drawn for the purpose it still asked about 99.5% of the wrong models, and about 10.2% of the sound ones. The reasons were looked for at each of them:

- five limits were too tight: a pool that starts at the crest of the spillway, four to five time steps on the rise of the unit hydrograph (HEC-HMS itself warns below four), an outflow 2% above the inflow, a loss rate from HEC's own table, and water over the
  dam beside a spillway that is many times larger;
- the records of some dams contradict themselves. One number for the storage at normal pool and at the top of the dam put the pool at the top of the dam, and a width on record that cannot pass the discharge on record put the spillway below the pool;
- at one dam the national elevation data has a hole in the middle of the reservoir.

All of it was corrected. Those 62 dams joined the training, and the finished version was tested once at the third draw.

- What OpenEAP knows about the place makes the difference. The river network, the land, the rain tables and the dam's record tell a wrong storm model from a sound one. Without them it asks about 53% of the wrong models and names the right cause of 70% of them
  first: half of the mistakes leave no trace in the results.
- Mistakes of a kind that was left out of the training on purpose: 94% of them are noticed, most by the range of sound runs, with 3% of the sound runs asked about. The signs themselves were written with these mistakes in mind, so a mistake that
  nobody thought of will do worse.
- The weakest are mistakes that change little: the trained eye finds 82% of the start pools that are too low, 91% of the lags that are too long and 94% of the loss rates that are too high. The checks find most of the rest.

**The runs are made by a copy of HEC-HMS's methods** in numpy, a thousand times faster (curve number or initial and constant loss, SCS or Clark unit hydrograph, Modified Puls routing). 200 of them were made again with HEC-HMS 4.13 itself: the peak inflow
agrees within 0.5% in 9 of 10, the highest pool within 0.03 ft, and the findings are the same in all 190 that HEC-HMS ran to the end. It refused 9; the copy knew 7 of them.

## Scores: HEC-RAS

The runs with planted mistakes are being made: HEC-RAS 6.6, every model computed by HEC-RAS itself. Their scores follow when they are done.

### What the sound models showed about OpenEAP itself

Before any mistake was planted, HEC-RAS computed OpenEAP's own model of three floods at 35 of the dams, in 1D and in 2D (December 23 and 24, 2026). Nothing should look wrong in a sound model, so whatever the checks asked about there was
followed up. 88 times it was a mistake of OpenEAP's or something that HEC-RAS does without a word, the storm models' and the second round's finds included. All of them are corrected, and the runs for the training are made with the corrected code. The ones that changed a flood most:

| What was wrong | How much | Now |
|---|---|---|
| 1D: the stream map crossed the dam beside its deepest place, and the model cut a trench through the hillside | 13,400 instead of 40,600 cfs at a dam in Pennsylvania | the lidar gives the place |
| HEC-RAS's own table for a blocked road ended below the flood, or had a wrong level in it | 27,000 cfs became 1,900 | sized, checked and repaired before the run |
| 2D: water ran to and fro through an empty breach | 156,000 cfs at a dam in Tennessee, really 64,000 | another weir exponent under water |
| 2D: the flow through the dam jumped from step to step | up to 78% off at a dam in West Virginia | 0.7%, and held against the falling pool after every run |
| 2D: the valley got more water than the reservoir lost. HEC-RAS takes a step as solved once the reservoir's level moves by less than a tolerance (0.05 ft unless it is changed, 0.02 ft in OpenEAP), and a small reservoir falls by only 0.01 ft in a step | 2 to 3% at four of the first eight dams of the second round. At one of them, in Nebraska, the peak at the lower end came out 1.6% too high | a tolerance of 0.0001 ft: 0.1 and 0.2% at the two where it was tried, and the runs take no longer |
| 2D: the breach stopped at the water or the ground that the lidar shows at the foot of the dam | 25,700 instead of 31,900 cfs at a dam in Oklahoma. The same at 11 of 22 dams, by 6 to 47% | goes down to the streambed on record |
| 2D: the flow down the valley counted side streams that still run in valleys of their own | 10,700 instead of 7,800 cfs at a dam in South Carolina | only the flood from the dam |
| 2D: the mesh ended in a wall across side valleys that the flood backs up into, or across a plain | at 9 of 28 dams, with up to 33 ft of water against it | the mesh follows the water, and on a plain it leaves along all of the lower end |
| 1D: where a stream winds through its plain in large loops, all cross sections went, because each stood behind the one before it in some loop, and the flood on the plain had to go at least 40% of the way around each loop | none on 6,000 ft of stream, 2,570 ft of valley, at a dam in Kansas, where the flood's peak at the lower end came out 17% too small, 29,200 instead of 35,300 cfs. Gaps of 1,620 and 1,250 ft of valley at two others. A 2D model of the same 5.5 miles, made to check it: five miles down the old 1D flood was 22% below the 2D one and 26 minutes late, the new one is 6% below it and 14 minutes late, with levels within about a foot | sections stand square to the valley, not to the loops, new ones stand in what is left of a gap, and over the plain the flood takes the short way |
| 1D: a flood in a side valley stood as high as the river at the nearest cross section, also across a ridge, and a valley that meets the stream at the foot of the dam was cut off | at 33 dams 2,490 acres too much, 676 of them at a dam in Pennsylvania, and 670 acres left out. Beside a dam in Ohio 17 ft of water were missing | the water comes from the place where the valley joins the river. Where the model ends and the flood goes on, the map has a dashed line |
| 2D: the sunny-day flood was only two or three cells wide | 1.4 and 2.0 ft too low at two dams | a finer mesh of its own |
| 1D: when the pond behind a blocked railroad reached the next cross section upstream, the flow at that one section jumped for a few minutes, and the results table took the jump for the flood's peak | 417 instead of 158 cfs at one place, at a dam in Pennsylvania. The levels were right | no cross section shows more than the larger of its two neighbors |
| 1D: the loss at the opening of a road stood at the cross section above the road, too, where HEC-RAS puts it on the water of the whole plain. The plain rocked to and fro against it | the flow above a wide plain in Illinois swung by up to 20,000 cfs every 8 minutes, more from hour to hour, while the level moved by an inch or two | all of the loss stands in the opening itself. The flood is calm; its highest levels change by 0.1 ft at most, its flows by up to 2% |
| 1D: for hours HEC-RAS let another flow over the dam than its own weir formula gives, with the pool hanging at the top of the dam | 135 instead of 555 cfs in the storm run without a failure at a dam in New Hampshire, and the peak 5% too small | HEC's stability factor for structures stands at 3. Dam failures in Kansas and Pennsylvania stay the same within 0.03%. A check compares the two flows |
| 1D: ground behind a ridge or on a wide flat slowed the whole side of the valley as soon as a few inches of water stood on it, because the solver gives each side one hydraulic radius (see the last row of the next table) | the water stood up to 1.7 ft too high at a dam in Pennsylvania, 2.1 ft in Illinois, 3.9 ft in Kentucky, 3.8 ft in Indiana and 1.1 ft in Iowa, and the flood's peak came out up to 8% too small. In Pennsylvania the level jumped by 1.8 ft within 4 minutes | such ground holds water until the flood stands high enough to flow there, and carries flow from then on. Beside roads it stays closed for good: there the change made the flow flicker |
| 1D: the low part of an open highway that lies behind a higher part stayed dry until the water stood over the higher one. In 2D half of the flood runs there | at a dam in Illinois the water gets there from 354.5 ft on in 2D, and in 1D it did not below 357 ft | OpenEAP looks over the ground above the road from which level on the water gets to each part of it: 355.4 ft there |
| 2D: the channel that OpenEAP cuts at the foot of the dam ran through the bank of a closed road right below it | the peak of the design flood at a dam in Nebraska was 32,600 instead of 25,000 cfs (23,700 in 1D), and of the sunny-day flood 8,300 cfs got past the road instead of 340 | the channel ends at the foot of the bank |
| A road within 500 ft of the dam's point on the map was taken for a road on the dam and not asked about by name | at 21 of 249 dams such a road stands on a bank of its own below the dam, among them a state highway 22 ft high and a railroad 26 ft high | it is asked about, and a road that stands on the dam still is not |
| 1D: a run waited for a brook of 8 cfs to fill the pond behind a blocked highway | 72 hours long instead of 8 at a dam in Pennsylvania | only a flood is waited for, not what the river brings on any day |
| 2D: wherever the water stood against the edge of the mesh, OpenEAP laid out a wider mesh and ran all floods on it again, up to twice, also where the hillside right behind the edge is higher than the water | done twice at a dam in North Carolina, and the user was still told that the flood is cut off there. At two of the four places the hill stood right behind the edge | it looks at the ground behind the edge first |
| 1D: where a stream turns back on itself near a road, two cross sections could stand in the wrong order in the valley, because the road had turned them | 96 ft behind each other at a dam in Minnesota, where HEC-RAS got 308 ft for the 579 ft between them; at 2 of the next 60 dams | the order is looked at once more when the sections have their final directions |
| 1D: a cross section could stand on ground that covers the stream in the lidar, such as a farm road over a culvert, a footbridge or the yard of a mill. Its high ground then was the bed for half the way to the next sections | 6 ft above the creek's bed at a dam in Coatesville, Pennsylvania. The sunny-day flood stood 2.5 ft too high there and 1 ft too high in the 1,000 ft above it. At about 6 of 42 dams one or two sections stood more than 4 ft too high | such a section moves to the nearest place where the lidar shows the bed |
| 1D: the stream follows the lowest ground that the lidar shows within 200 ft of its line on the map, also where that is a quarry beside it | the riverbed of the model at a dam in Ohio fell 87 ft into a quarry that begins 100 ft beside the creek, and rose out of it again. The only one of the 164 training dams | ground that lies below a level which the stream still holds 1,000 ft further down, with a rim between it and the stream, is not the stream |
| The flood's way followed the national stream map everywhere, also where a creek sinks into a cave and the map goes on through a mountain | at a dam in Tennessee the first estimate led 88,000 cfs over a ridge 340 ft high and 11 miles on, to places that no flood reaches. Two of the 350 dams looked at | the way ends at the foot of the hill, the valley above it fills like a lake, and OpenEAP asks you to look at the place. Run in HEC-RAS in 2D: no water leaves the valley, and after 20 hours it stands still |
| Questions about a run counted the miles along the flood's own path in 2D and from the first cross section in 1D, the maps and lists along the stream | a closed road at mile 2.40 of a dam in Minnesota was called "something across the valley" at mile 2.13, and asked about a second time by its name | all miles count along the stream |
| 1D: blocked roads were left out where the valley bends | 14 of 68 | all of them stay |
| Runs of the design flood ended before the side streams' floods, or in 1D the flood itself, had passed the lower end | at 3 of 21 and at 2 of 35 dams | they go on by themselves |
| The results table left out the last cross section, and near a lower end that lies at an angle to the river it showed too little flow | the last section at every dam looked at; 84,000 instead of 201,000 cfs 400 ft before the end at a dam in Indiana. The flood itself was right | the section is there, and what leaves through the lower end counts |
| A dam could not be modeled, "the dam is probably not where its coordinates say". The geometry library had lost 306 of the valley's 307 acres in one step | 1 dam in Oklahoma | every such step is checked, also for the evacuation zones |
| HEC-RAS refused the 2D design flood, "too many 2D face intersections". The profile of the dam's top ended 0.03 ft before the dam's line on the map, because its stations are rounded, and a corner of the mesh lay just past that end | 1 dam in South Carolina | the profile goes to the end of the line |
| HEC-RAS refused the 2D design flood. Where the mesh turns away before the dam ends, it ties the rest of the dam to the nearest cell, and that one lay up on the hillside | 1 dam in Illinois | the dam's line stays above that cell |
| The national elevation data has a hole, 14 acres of zeros in a reservoir at 1,900 ft | the normal pool came out 1,867 ft below the streambed at a dam in Pennsylvania, 1 of 350 | such holes are filled from the ground around them |
| One number on record for the storage at normal pool and at the top of the dam put the normal pool at the top of the dam | 3 to 7 ft too high at 7 of 350 dams | it stands at the crest of the spillway, and setup asks |
| The spillway worked out from the width and the discharge on record began below the pool that the lidar shows, so the reservoir ran off before the storm came | by 1 to 10 ft at 13 of 350 dams | the crest moves to the pool and still passes the discharge on record, or setup asks |
| The mean flow of a large river was added, though the lidar shows the river full of water | a plain by the Savannah River 5 ft under water | not added |

Eight of these 35 dams belong to the 39 that are set aside for the last test. The forests will not have seen them, but OpenEAP's models and checks were improved with them in view. The last test is therefore also counted without them.

### What HEC-RAS 6.6 does without a word

Twelve of the finds are HEC-RAS's own ways. The run finishes, no message says anything, and the flood is off. None of them was found in HEC's published lists of known and resolved issues, versions 6.0 to 7.0.2, though its manuals name some of the settings that help. OpenEAP avoids them in its own models, and the checks look for them in models made by anybody.

| HEC-RAS 6.6 | Seen at | What helps |
|---|---|---|
| 2D: a breach stands still for one step each time the computation interval doubles, and never makes up for it (also in 6.2) | a breach 140 ft wide when the plan asked for 176 | let the interval double only after the breach has formed |
| "Time step count to double" over 100 is taken as 1 | twelve counts tried | 100 at most |
| 2D: the flow through the dam jumps from step to step | 78% off the falling pool | room at the foot of the dam, a longer interval only when the water is slow everywhere |
| 2D: water runs to and fro through an empty breach with the default submergence exponent of 1 | 156,000 instead of 64,000 cfs | an exponent of 3 |
| 2D: with the default tolerance for a reservoir's level the valley gets more water than the reservoir loses | 2 to 3% | 0.0001 ft |
| While a dam is piping, the side slopes of the breach carry no water. A V-shaped breach stays shut, then opens at once | the 1D run at a dam in Ohio went unstable | a bottom of a third of the average width |
| The table it makes for a road ends below the flood, or has a wrong level in it | 27,000 cfs became 1,900 | larger tables, looked at after the first run |
| 1D finite volume: the log names a volume error where nothing is missing | 6.7% named, 0.001% by its own cells | count the water by the cells |
| 1D finite volume: the flow at one cross section jumps for minutes when a pond reaches it | 417 instead of 158 cfs | hold it against the sections beside it |
| 1D finite volume: the flow over the dam leaves its own weir formula for hours | 135 instead of 555 cfs | stability factor 3 for inline structures |
| 1D finite volume: the two loss coefficients for unsteady flow are swapped. The number for an expansion works where the water contracts, the other one where it expands | 0.5 for an expansion alone raised the water at a contraction by 0.56 ft, 0.5 for a contraction alone by nothing | the same number for both |
| 1D finite volume: the friction does not follow the conveyance that HEC-RAS shows in the cross section's own table. Each side of the valley gets one hydraulic radius, so where water spills over a ridge or onto a wide flat that side carries less although the water rises. Then one flow fits at two levels, and the run jumps between them | 1.8 ft within 4 minutes, and levels up to 3.9 ft too high. Seen in two of HEC's own examples too: the troubleshooter works out from the tables how much too high the water will stand, and at the five places where it expects most a second run with the other solver confirmed it (0.33 to 0.35 ft expected, 0.26 to 0.32 found at Beaver Creek; 1.06 to 1.17 expected, 0.84 to 1.05 found on the Mississippi) | let such ground carry flow only from the level on at which it no longer slows the side, or use the finite difference solver |

The last one was proven at the dam in Pennsylvania with two models of the same valley that differ only in the fourth digit of Manning's n. That parts each side of a cross section into up to 19 pieces, and HEC-RAS's table then shows 5% more conveyance at half
of the places and up to 11% more, but the highest levels stayed the same within 0.001 ft at half of the places and within 0.07 ft at the worst. At the lower end, where the flow follows from the level and the slope alone, the finite volume solver's flow is what one
hydraulic radius gives at every level, and only 67 to 99% of what the table gives. The finite difference solver's flow is the table's. A check now works out from the result file how much too high the water stands because of it, in anybody's model: 1.8 ft at that
place, where the corrected run came out 1.6 ft lower.

### Models that OpenEAP did not make

`openeap check-run` looks over any HEC-RAS result. All models above are OpenEAP's own, so the checks had only seen its way of building one. HEC's own example projects (those that come with HEC-RAS 7.0.2, computed with 6.6) are other people's models with
nothing planted in them. 59 of their 64 unsteady flow plans ran here, 50 in 1D, four with a river in 1D and 2D areas beside or above it, and five with the whole valley in 2D. (Two have meshes of 87,000 cells and were too much for
this lab, two more were not tried for the same reason, and one stopped with an error.) They showed twenty-two things that the checks read wrong and asked about needlessly:

- rivers drawn as a sketch and not on a map, 4,000 times smaller than the cross sections' stations say: the reach lengths looked 4,000 times too long;
- a computation interval of 5 minutes, fine for a flood that rises for a day;
- a river that fills its channel before the flood comes: its bank stations looked far too wide apart;
- river stations below zero;
- a river line drawn roughly on the map, beside reach lengths taken from the river miles;
- holes and bars of 8 ft in the bed of the Mississippi, under 25 ft of water;
- the small ups and downs of a river over eight months, added up;
- a pond beside the river, taken for the reservoir;
- water that leaves over a levee beside a cross section on purpose;
- a levee between two basins, held against the bed of a river elsewhere;
- a breach that the water digs by itself, held against the pace of a planned one;
- a breach time by Von Thun and Gillette, called too short because Froehlich's is longer;
- a wrong level in a road's table that the flood only passes on its way up;
- the same at a flood that stands 7 ft above that level, because the river below the road backs it up;
- a steady flow run, called broken;
- a river that rises from the first step on, called a falling one;
- a connection between two ponds, taken for the dam;
- a canal whose flood fills only a part of it, and whose banks therefore looked too wide apart;
- a computation interval of 15 minutes in that canal: long, but not a mistake that spoils the model;
- a plain in 2D behind a levee, beside a river in 1D. It was taken for the valley, and asked for a way out of its own, although it gives its water back to the river. The checks now follow the river there;
- a river along the edge of a mesh with cells 500 ft wide. Those cells hold the river and the foot of a ridge, and the end of the mesh lies up on the ridge, where the water does not come;
- a dam in the middle of a single 2D area: the ground beside its breach was looked up in the wrong cells.

And four that they missed:

- a breach that forms in five seconds, in a reservoir made of cross sections (its volume is not known there, and the check compared the time only with a formula that needs it);
- a river that starts with 1,000 cfs while 13,500 cfs come in from the first step on;
- a plan that closes the sides of the valley to find a floodway, as many models made for flood insurance maps have one beside the real flood;
- everything below a junction. The checks looked at the one reach with the dam in it and did not say so. Now they follow the flood from reach to reach, and name the rivers and 2D areas that they did not look at.

All are mended. Of the 59 plans 31 now get no question. The other 28 get one that is right as far as it could be looked up by hand in the model: at 15 the water stands above the end of the cross sections, by 2 to 41 ft, at 4 the results are written every hour
while the breach forms in 30 to 48 minutes, 4 compute a dam failure with the diffusion wave equations (in one of them the dam never fails, because its breach waits for a pool 6 ft higher than the flood brings), one is a floodway plan, at one the breach forms in five
seconds, at a levee the storage curve ends below the levee's top, at a dam on the Mississippi the gates chase the water level, by 20,000 cfs from hour to hour, and a canal is computed in steps of 15 minutes. At the levee one more is a matter of taste: a river that is there only to give it a water level has no banks. HEC made these projects to show how something is entered, not as studies.

### The two versions of HEC-RAS

HEC-RAS 6.6 runs in the lab, 6.2 on the PC that OpenEAP was developed on. The same made-up valley in both: peaks at five places within 0.2%, water balance 0.38% (6.2) and 0.30% (6.6).

## The helper

- **Its answers are written, not generated.** 219 of the 230 answers on modeling and action plans rest on a page of HEC's manuals or FEMA P-946, and a script checks that the page says it. Nine are advice, such as whom to ask, and two tell
  what OpenEAP's own HEC-RAS runs showed about the way a breach grows. Twenty more are about OpenEAP itself.
- **What the search model learned from**: HEC's manuals, which are in the public domain, and questions about each answer that an open model (Qwen 3.5) wrote. It started as all-MiniLM-L6-v2 and went through them four times. One question in five
  was kept out, and those fitted how much words and meaning count.
- Sums are done by formula and changes to a model are made by OpenEAP. A language model only puts into words what was found, and an answer with a number that is not in its sources is not shown.

The test: 480 questions that another open model (Gemma 4) wrote after it had seen nothing but one of 160 answers. They were not used to train, fit or choose anything. Is that very answer the one the helper finds?

| Asked by | first | among the first five |
|---|---|---|
| a dam owner without technical words (160) | 54% | 76% |
| an engineer who is new to the programs (160) | 72% | 94% |
| an engineer with long experience (160) | 65% | 85% |
| **all** | **64%** | **85%** |
| all, before the training | 30% | |
| all, by the words alone, without the search model | 25% | 54% |

A miss is not always wrong: several answers can fit one question, and only the one it was written for counts. The helper gives an answer straight away only where it is sure. That was so for 8% of these questions, and 95% of those were right. For the
others it shows the closest with five more to pick from, or hands them to the language model.

With HEC's manuals the same model wrote questions about 60 pages drawn by chance. The very page is among the first three for 53 of 60 questions in an expert's words, 47 in a newcomer's and 23 in an owner's.

**The language models** were not trained here. They sat an exam of 106 questions on dam failure modeling with four choices each, from memory and without OpenEAP: Qwen 3.5 9B had 86 right, Qwen 3.5 4B 81, Gemma 4 E4B 76. The questions were written
with Claude's help from HEC's manuals and FEMA P-946.

## What was not used

- Text written by Claude as something for a language model to learn. OpenEAP's answers and texts were written with Claude's help; the search model sees them as the things to be found.
- HEC's class materials. Their cover asks not to copy or forward them without the Corps' approval.
- HEC's user forum, which asks programs to stay away. OpenEAP only links to it.
- Any model, report or number from a client.

## What it is good for, and where it ends

**Inside**: emergency action plans of embankment dams of 18 to 135 ft with up to 32,000 acre-feet, watersheds up to 120 square miles; HEC-HMS 4.x with one watershed above the dam; HEC-RAS 6.x unsteady flow, in US units, 1D or 2D, of a dam that fails or holds.

**Outside**, where it may ask needlessly or stay silent:

- concrete and arch dams, tailings dams, levees, chains of dams above one another;
- the far West, the Gulf coast, snowmelt, flat coastal land, tides;
- larger rivers and watersheds that need more than one part in HEC-HMS;
- steady flow, bridge scour, sediment, water quality;
- several mistakes at once. It was trained on one at a time. The checks look at each number for itself and do better there;
- a small error in a judgment, such as a curve number of 70 that should be 78. Nothing in the results shows it.

A model that passes all of this is not proven right. An engineer still has to review and sign it.

## What the test cannot show

- The limits of the checks were set while looking at runs of the first 350 dams, also those set aside. Only the 62 dams of the last draw are an independent test of the checks. The forests never saw the 57 dams set aside either.
- The third draw follows the same rules as the first, and its dams lie in the same parts of the country. It says nothing about dams of another kind.
- The search for the dam and for road banks in the lidar was improved with pictures of many of these dams.
- One person's program planted the mistakes, wrote the signs and set the exam. A mistake that a real engineer makes can look different.
