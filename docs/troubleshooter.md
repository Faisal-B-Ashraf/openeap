# The troubleshooter

HEC-HMS and HEC-RAS can go wrong in two ways. They stop, with a message that names the place where the program gave up and seldom the reason. Or they
finish, report nothing, and the flood is wrong. The second is the dangerous one. HEC-RAS 6.6 finishes without a word when the flood into the reservoir is
missing, when Manning's n is a tenth of what it should be, when the breach stops high above the streambed, and even when the breach has a negative width.

OpenEAP looks after both. It is made of rules, measured numbers, HEC's own manuals, and a small part that learned from thousands of models that were broken on purpose
([training record](training_record.md)). All of it runs on your computer. It needs no AI program and no account.

| Where | What |
|---|---|
| App, page **2. HEC models** | The findings stand under the two programs, each with its ways out as buttons |
| `openeap doctor project.yaml` | The same in the terminal: what is wrong, why, and what to do about it |
| `openeap check-run model.p01.hdf`, `openeap check-run model.hms`, or the page **Check a model made elsewhere** in the app | A HEC-RAS result or a HEC-HMS project [that somebody else made](#models-that-somebody-else-made) |
| `openeap explain "message"` | What an error message of HEC-RAS or HEC-HMS means (`--program hms` for HEC-HMS) |

`--json` gives the findings to another program. `openeap doctor project.yaml --fix step_long --run` takes the first way out of one problem and runs again without
questions, and `--keep road_holds="Both culverts were seen blocked in 2024"` keeps something as it is. Where two of a kind are open, such as two dams that the flood overtops, OpenEAP says how to name each: `--keep dam_overtopped.old_mill="…"`.

## What it does

1. **It explains.** The cause in plain words, the numbers it saw, where in the model, how to see it yourself in HEC-RAS or HEC-HMS, and HEC's page about it.
2. **It proposes a way out**, most often more than one, and says what each does to the flood. Where only you can know which is right, it asks:
   *is the reservoir's storage curve in acre-feet, or in the thousands of cubic feet it looks like?*
3. **It asks before it changes anything that the flood depends on.** By itself it changes only how HEC-RAS computes (a shorter computation interval, another solution
   method), only after HEC-RAS lost the solution, and at most twice. Values you set are never changed without your word.
4. **It runs again and shows both answers**: peak at the dam, water levels and arrival times before and after, for each flood.
5. **It learns from what was tried.** A change that did not help is not offered again, and the next way out takes it back, because it only costs time or changes the answer for nothing.
6. **It writes everything down**: what was found, who changed what, from which value to which, and what that did, in `out/hec/doctor_log.md` and in Appendix G of the draft plan.

What it calls *wrong* closes the gate of the hydrology or the hydraulics stage. It opens again when the cause is gone, or when you keep it for a reason and sign it.
The report carries your reason. A reason holds only while the number it was about stays the same.

## When a program stops

OpenEAP knows the messages of both programs from breaking models on purpose, in about 180 ways, and reading what came back. Where a message only follows from
another one, it tells you the first. Some reasons stand nowhere on the screen: HEC-RAS 6.6 writes why it refuses a road in the 2D area only into its result file, and OpenEAP reads it there.

HEC-HMS has a message for every field that is empty and for every number it can't use. OpenEAP names the field and the element, and says what the field means, its unit and the range that HEC gives.

It also knows what comes from the computer and not from the model:

- HEC-RAS waits at its terms of use (read and accept them yourself, OpenEAP does not do it for you) or at a window that wants a click;
- the Windows settings have a comma as the decimal sign, and HEC-RAS then reads 914.4 as 9144;
- the project's folder has an accent or another letter outside plain English in its path, or the path is very long. OpenEAP then makes the model in a plain folder,
  `C:\Users\Public\OpenEAP`, and a note in the project says where;
- the result file is open in another program, or the disk is full.

A run that makes no progress is stopped and explained instead of waiting for ever.

Often HEC-RAS only says that the solution went unstable. OpenEAP then looks at the model's numbers for what may have led to it, such as an interval that is too long, a breach that opens too fast or has no bottom,
a storage curve in other units, a cross section with a spike in it, or ground beside the river that began to carry flow with its whole depth just as the water passed its level. It does the same for a run of a model that somebody else made.

## Before a program runs

A value you type is held against the one that OpenEAP works out. It asks when yours is

- the same value in other units: a lag time in minutes where the list wants hours, a drainage area in acres instead of square miles, a dimension in meters;
- the same elevation on the other datum: NAVD88 where the list wants the project's own;
- more than 2.5 times the value from the dam's data, or less than 1/2.5 of it;
- a culvert, bridge or gate that does not fit under its road;
- fine by itself and wrong together with another one: a breach by piping that is almost 0 ft wide at its bottom, or two Courant numbers so close that the interval goes up and down without end.

HEC-RAS does not start with a flood from HEC-HMS that cannot be right.

## In a run that finished

Every run is measured, and the numbers are held against physics, against HEC's guidance, against the dam's record and against the other runs of the same dam. It asks about:

| | What it looks for |
|---|---|
| Breach | too narrow, wide, slow or fast for the dam; stops above the streambed; goes down below it, or deeper than the ground beside the dam; negative bottom width; starts long before the pool is highest; never opens; does not open the way the plan says; weir coefficient out of range; stands so deep in water that HEC-RAS holds the flood back too much; in 2D, water that piles up in short mesh cells right below it and keeps a part of the flood behind the dam |
| Reservoir | starts too low or too high; storage curve in other units, on another datum, off the dam's record, or ending below the highest water |
| Dam | top too low or too high; spillway missing; a flow over it that is not what its own formula gives; ground below it lower or higher than on the dam's papers; dam and ground on different datums |
| Floods | into the reservoir another one than HEC-HMS's, in other units, with the wrong time step, or held back twice; water that flows into the reservoir all the time and that no storm brings; side streams missing, counted twice, or coming into the river at the wrong places; a storm run that begins in the middle of the storm, so that the valley is full before the flood comes or its first water is missing; peak outside what dams of this size have done; a flood that travels at a speed that does not fit its depth; the dam failing giving *less* water than the dam holding |
| Ground | meters in a model in feet; ground that lies beside the river, as with a terrain file on the wrong map projection; holes and spikes; one cross section far above or below its neighbours, or a row of them with the same ground; Manning's n too low, too high, with the decimal point in the wrong place, the same for stream and woods, or the wrong way round |
| Mesh and sections | cells too large; the flood at the edge of the mesh or at the end of a section; sections too far apart; one section with far more flow than its neighbours; no section close behind the dam or a road, where 1D then has the water too high; more or less room between the 1D sections than the valley has, so that the flood fades too fast or too slowly; low ground behind a levee or a hill that a 1D model floods though no water gets there; a flood plain of which the model lets nothing flow; a wide plain that 1D cannot follow, or a stream too steep for it |
| Roads | a blocked road that holds the flood back by 2 ft or more; a blocked road in a 2D model that the flood gets past though the water never comes near its top, because the cells reach across the bank; HEC-RAS's own table for a road too short or with a wrong level in it; in 1D, a road of which HEC-RAS counts only a part, because the cross section on one side of it is shorter than the stretch that goes under; in 2D, water over a road, a levee or a dam that HEC-RAS computes the wrong way: by the weir formula where it stands deep under the flood, or with the 2D equations where the water falls over it; a narrow opening, or the crest of a bank, that the 2D equations send more water through than critical flow allows; the same at a single narrow cross section in 1D, as along the top of an open road |
| Ends | no way out for the water; a slope that is too steep or too flat; a fixed water level at the end of the river where OpenEAP knows of no lake, sea or large river; the model ends where the dam's failure still raises the flood by more than FEMA lets a study leave out (2 ft, or 1 ft near towns), with the longer model as the first way out; the run ends before the flood has passed |
| Solution | interval too long for the cells; diffusion wave used for a dam failure; results written too seldom to catch the peak; loose tolerances; cells that never settle; water made or lost; ground beside the river that begins to carry flow all at once, where HEC-RAS did not settle; a flow that swings; a flood at the start that is not real |
| Storm model (HEC-HMS) | see below |
| Files | results that are older than the plan, flow or geometry beside them: somebody changed the model and did not run it again. In OpenEAP's own models, whatever somebody changed in HEC-RAS or HEC-HMS: every change is listed, and you say [which run counts](hec_models.md#if-you-change-the-model-in-hec-ras-or-hec-hms) |
| Version | a problem that HEC itself lists for the version of HEC-RAS that made the run, where the model uses that feature. Where a 1D dam failure swings or breaks off in version 7, the version stands first among the reasons ([why](hec_models.md#hec-ras-7-in-1d)) |
| OpenEAP itself | a look at the run that broke off by a mistake of OpenEAP's own, with the part of the run that nobody has checked |

### Models that somebody else made

`openeap check-run` and the page **Check a model made elsewhere** take a HEC-RAS result (`.p01.hdf`), a HEC-HMS project (`.hms`), or the folder of either. Your files stay as they are.

**A HEC-RAS result** gets the checks that need only the run itself. They were tried on HEC's own example projects ([what came out](training_record.md#hec-ras-models-that-openeap-did-not-make)). With `--project` and `--flood` the model is also compared
with what is known about the dam. Steady flow runs are not looked at: a dam's failure needs a flood that comes and goes. In a model with several rivers the checks follow the flood from the dam through every junction below it, and where the river is in 1D with
2D areas behind its levees they follow the river. What they did not look at, they name.

**A HEC-HMS project** is copied, and HEC-HMS on your computer computes the copy. OpenEAP takes the run that was computed last, or the one you name with `--run`. It reads the project's own numbers and the results of every element, and asks about:

| | What it looks for |
|---|---|
| Network | a watershed or a river that flows nowhere; water that would run in a circle |
| Rain | none on a watershed; more than the largest storm that is thought possible; far too little for a design storm; a storm of the past with 15 in or more in a day, which few states have ever measured, so the gage may be in millimeters; a gage that holds a running total; gaps; a run that begins or ends in the middle of the storm; a run that holds no flood at all; steps of rain that are longer than the watershed needs to answer; an HMR 52 storm with a time interval that HEC-HMS would compute for ever |
| Watersheds | a time interval too long for the unit hydrograph; a unit hydrograph that does not hold one inch of runoff; a lag far too long or too short for the size; acres typed as square miles, and an area that is not that of the shape on HEC-HMS's map; losses, Snyder's and Clark's numbers and the first base flow outside of HEC's ranges; all of the rain runs off, or almost none; more water than rain; a peak that no flood has reached |
| Reaches | a flood that grows on its way, dips before it comes, or never comes out; a flood that runs far too slowly or too fast for the length of the river on HEC-HMS's map; a time step far outside of what the routing needs; a table that the flood fills to its last row |
| Reservoirs | a weir coefficient in the wrong unit; a spillway above the top of the dam; no top at all; a storage table in another unit, or one that ends below the flood; a start so high that it spills; more out than in; water made or lost; water over the dam; a breach that never starts, or with odd numbers |

With `--project project.yaml` the watershed, the rain, the losses and the reservoir are also held against what is known about the dam, as below. Where a mistake brings others along, such as acres that make the lake overflow, the mistake comes first.
It does not judge snow, gridded rain, erosion and sediment, or runs over whole years beyond these checks ([how it was tried](training_record.md#hec-hms-models-that-somebody-else-made)).

### The storm model against the place

HEC-HMS has no way to know that a lag of 90 hours should have been 90 minutes. OpenEAP has, because it looked the place up. After every HEC-HMS run it holds the model against

| | Held against | Asks when |
|---|---|---|
| Watershed's size | the river network | it is more than 1.35 times too large or small, or looks like acres |
| Lag, unit hydrograph | the NRCS lag equation with the length and slope of this watershed; the wetland and slope for the peak rate factor | the flood comes far too fast or slow, or runs off without any delay |
| Rain | the rain tables of this place and the storm the state asks for | it is another storm, in another unit, falls evenly, or stops before it is over |
| Losses | what the soil and the land take up in the same storm, by the curve number | the ground takes far more or far less |
| Start of the lake | the normal pool | it starts well below or above it |
| Storage table | the volumes and levels on record | it is in another unit, on another datum, or far off |
| Outflow table | the spillway's crest, width and the dam's top on record | the spillway is missing, at another level, or lets out many times too much or too little |
| The run itself | the laws of physics | more runoff than rain, water lost or made, an interval too long for the watershed, a run that ends while the lake still rises, a base flow as large as a flood |

### What it learned

Rules see what their writer thought of. Beside them stands a part that was trained: it knows the numbers of 16,800 storm models of 291 real dams and of 1,344 HEC-RAS runs of 109 real dams, unaltered ones and ones with a mistake planted in them.

- It **backs a finding**, or says that the numbers look more like another cause.
- It **asks where the rules are silent**, when a run looks like those that had a mistake. It names the most likely cause and the two numbers that gave it away.
- It **says when something is unlike every unaltered run** it has seen, also when it cannot tell what it is.
- It **gives a hint** at a HEC-RAS run that looks a little like the wrong ones, but not enough for a question. The hint names the likeliest cause and the numbers to look at.

It never closes a gate by itself, and it never hides what a rule found. This is how rules and trained part together did at dams that they had not seen. "Wrong" are models in which a mistake was planted on purpose, "unaltered" those in which none was:

| | Dams | Wrong models that they ask about | Unaltered models that they ask about |
|---|---|---|---|
| HEC-HMS | 116 | 99.2% | 3.0% |
| HEC-RAS, 1D | 39 | 97.8% | 13.3% |
| HEC-RAS, 2D | 39 | 96.4% | 8.8% |

These were kinds of mistakes that the rules had been written for. Of 116 HEC-RAS runs with mistakes of 12 kinds that nobody had thought of before, they asked about 67%. One in three got past them. Rules for these kinds came in afterwards, and with them it is 94% of the same runs. But the next mistake may be one that nobody has thought of yet.

So about one unaltered HEC-RAS run in nine gets a question that it does not need. In those runs it was always a rule that asked, and most often as a question: look at it, and keep the value with your reason. The [training record](training_record.md) has the data, the scores, also the
weak ones, and the limits.

**A run without a finding is not a validated flood.** These numbers say how well OpenEAP notices mistakes that somebody planted. None of the models was held against an official study, so nobody knows how near their floods are to the truth. OpenEAP says that after every run, in the gate report
(`hydraulics.validated`), at the engineer's sign-off, in the draft EAP and on the maps. What can confirm a model is FEMA's published model or flood profile of the river at the same flow, a stream gauge, or high water marks of a real flood.

## What it cannot do

- A flood that passes every check can still be wrong. The checks see what leaves a trace in the numbers. A curve number of 70 that should be 78 leaves none.
- A storm model of a place that OpenEAP knows nothing about is hard to judge. About half of the mistakes then leave no trace. Give it the project (`--project`) and it knows the place.
- Its limits come from HEC's and FEMA's guides and from runs of real embankment dams. They fit dam failure studies, not bridge scour, sediment or water quality.
- It does not replace the review of the model by an engineer. The hydraulics gate always asks for that.
