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
| `openeap check-run model.p01.hdf` | The same checks on any HEC-RAS result, also of a model that OpenEAP did not make |
| `openeap explain "message"` | What an error message of HEC-RAS or HEC-HMS means (`--program hms` for HEC-HMS) |

`--json` gives the findings to another program. `openeap doctor project.yaml --fix step_long --run` takes the first way out of one problem and runs again without
questions, and `--keep road_holds="Both culverts were seen blocked in 2024"` keeps something as it is.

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

OpenEAP knows the messages of both programs from breaking models on purpose, in more than 140 ways, and reading what came back. Where a message only follows from
another one, it tells you the first. Some reasons stand nowhere on the screen: HEC-RAS 6.6 writes why it refuses a road in the 2D area only into its result file, and OpenEAP reads it there.

It also knows what comes from the computer and not from the model:

- HEC-RAS waits at its terms of use (read and accept them yourself, OpenEAP does not do it for you) or at a window that wants a click;
- the Windows settings have a comma as the decimal sign, and HEC-RAS then reads 914.4 as 9144;
- the project's folder has an accent or another letter outside plain English in its path, or the path is very long. OpenEAP then makes the model in a plain folder,
  `C:\Users\Public\OpenEAP`, and a note in the project says where;
- the result file is open in another program, or the disk is full.

A run that makes no progress is stopped and explained instead of waiting for ever.

## Before a program runs

A value you type is held against the one that OpenEAP works out. It asks when yours is

- the same value in other units: a lag time in minutes where the list wants hours, a drainage area in acres instead of square miles, a dimension in meters;
- the same elevation on the other datum: NAVD88 where the list wants the project's own;
- more than 2.5 times the value from the dam's data, or less than 1/2.5 of it;
- a culvert, bridge or gate that does not fit under its road.

HEC-RAS does not start with a flood from HEC-HMS that cannot be right.

## In a run that finished

Every run is measured, and the numbers are held against physics, against HEC's guidance, against the dam's record and against the other runs of the same dam. It asks about:

| | What it looks for |
|---|---|
| Breach | too narrow, wide, slow or fast for the dam; stops above the streambed; goes deeper than the ground beside the dam; negative bottom width; starts long before the pool is highest; never opens; does not open the way the plan says; weir coefficient out of range |
| Reservoir | starts too low or too high; storage curve in other units, on another datum, off the dam's record, or ending below the highest water |
| Dam | top too low or too high; spillway missing; a flow over it that is not what its own formula gives; ground below it lower or higher than on the dam's papers; dam and ground on different datums |
| Floods | into the reservoir another one than HEC-HMS's, in other units, with the wrong time step, or held back twice; side streams missing or counted twice; peak outside what dams of this size have done; a flood that travels at a speed that does not fit its depth; the dam failing giving *less* water than the dam holding |
| Ground | meters in a model in feet; holes and spikes; one cross section far above or below its neighbours; Manning's n too low, too high, or with the decimal point in the wrong place |
| Mesh and sections | cells too large; the flood at the edge of the mesh or at the end of a section; sections too far apart; one section with far more flow than its neighbours; a wide plain that 1D cannot follow, or a stream too steep for it |
| Roads | a blocked road that holds the flood back by 2 ft or more; HEC-RAS's own table for a road too short or with a wrong level in it |
| Ends | no way out for the water; a slope that is too steep or too flat; the model ends while the flood is still dangerous; the run ends before the flood has passed |
| Solution | interval too long for the cells; diffusion wave used for a dam failure; results written too seldom to catch the peak; loose tolerances; cells that never settle; water made or lost; a flow that swings; a flood at the start that is not real |
| Storm model (HEC-HMS) | see below |
| Files | results that are older than the plan, flow or geometry beside them: somebody changed the model and did not run it again |
| Version | a problem that HEC itself lists for the version of HEC-RAS that made the run, where the model uses that feature |

A model that OpenEAP did not make gets the checks that need only the run itself. They were tried on HEC's own example projects ([what came out](training_record.md#models-that-openeap-did-not-make)). With `--project` and `--flood` the model is also compared
with what is known about the dam. Steady flow runs are not looked at: a dam's failure needs a flood that comes and goes. In a model with several rivers the checks follow the flood from the dam through every junction below it, and where the river is in 1D with
2D areas behind its levees they follow the river. What they did not look at, they name.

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

Rules see what their writer thought of. Beside them stands a part that was trained: it knows the numbers of 8,300 storm models of 293 real dams, sound ones and ones with a mistake planted in them.

- It **backs a finding**, or says that the numbers look more like another cause.
- It **asks where the rules are silent**, when a run looks like those that had a mistake. It names the most likely cause and the two numbers that gave it away.
- It **says when something is unlike every sound run** it has seen, also when it cannot tell what it is.

It never closes a gate by itself, and it never hides what a rule found. At 62 dams that nobody had looked at before, rules and trained part together asked about 99.1% of the wrong storm models and 2.0% of the sound ones.
The same for HEC-RAS is being trained now. The [training record](training_record.md) has the data, the scores, also the weak ones, and the limits.

## What it cannot do

- A flood that passes every check can still be wrong. The checks see what leaves a trace in the numbers. A curve number of 70 that should be 78 leaves none.
- A storm model of a place that OpenEAP knows nothing about is hard to judge. About half of the mistakes then leave no trace. Give it the project (`--project`) and it knows the place.
- Its limits come from HEC's and FEMA's guides and from runs of real embankment dams. They fit dam failure studies, not bridge scour, sediment or water quality.
- It does not replace the review of the model by an engineer. The hydraulics gate always asks for that.
