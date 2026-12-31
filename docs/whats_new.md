# What is new in OpenEAP 0.14.2

A small version that mends sixteen mistakes of 0.14.1 ([the list](training_record.md#after-version-0141-december-31-2026)). Most came to light in whole trials at dams on FEMA's rivers, when the finished plans were read from the first line to the last with the maps beside them.

- **A flood could stop at a blocked road, and every place below that road looked dry.** This concerns 1D models on FEMA's cross sections with blocked roads. FEMA's model can keep the ground beside a road without flow up to a level that is higher than the lowest place of the road. HEC-RAS then lets next to nothing over that road, however high the water stands.
  Below a dam in Lexington, Kentucky, 25,400 cfs came down the valley on the sunny day, the water stood 21 ft over the lowest point of a highway, and 260 cfs went on. A 2D model of that valley has 13,500 cfs there, and OpenEAP now has 17,300. 0.14.1 told you that the highway stops the flood, but it took that for what a blocked road does. A new check looks at HEC-RAS's table for every road and says so where the table is the reason. If your model stands on FEMA's cross sections and a road is blocked, run HEC-RAS again.
- **Where a dam above yours fails first on the sunny day, the flood below your dam came out too small.** The flood from above fills your reservoir, and your dam then fails with far more water behind it than on a normal day. HEC-RAS had that water. But the breach that it
  let grow was worked out for the normal pool. At a dam in Michigan it was 36 ft wide and is 70 ft now. HEC-RAS's flood there went from 5,500 to 6,232 cfs, and OpenEAP's quick estimate from 2,501 to 6,786. If you said yes to a dam above yours, run the breach stage and HEC-RAS again.
- **On FEMA's cross sections the water above a blocked road could stand feet too high.** HEC-RAS lets water over a road only where the road stands over the ground of the cross sections right above and below it. FEMA's sections can stand hundreds of feet from a road that its model lacks, turned another way, and then a part of the road's length was lost. At 33 roads below seven dams HEC-RAS found 76% of the room on average, and 13% at one.
  OpenEAP now gives every road its whole length there, and HEC-RAS finds 97 to 108% of the room. Above one road in Kentucky the design flood stands almost 10 ft lower with that, and within 0.8 ft of a 2D model of the same valley. Too high is the safe side above a road, but less of the flood gets over it: right below that one the water had stood 0.8 ft too low.
- **HEC-RAS could refuse a 1D model with open roads.** It said "The GUI sent the station/elevation points out of order" before the first flood. That happened where the line of a road passed a point of the ground beside it at almost exactly its level.
- **HEC-RAS could give up in 1D where a second dam below yours holds.** The lidar shows the lake behind it as flat ground, and in Ohio HEC-RAS's 1D solver broke off over the film of water on it, long before the storm came. The lake has a floor now, as deep as its storage on record asks for.
- **The plan could call a place "not reached" that the flood does reach.** One was a bridge whose point on the map lies on the bank: the plan now gives the depth over the bed of the stream under it, and says so. One lay past the end of the model, where nobody had computed anything: it has no depth now, and the plan says why. And one lay in a seam a few feet wide between two parts of the 1D map, which is closed.
- On the maps the line "HEC-RAS model ends here" is the model's last cross section. It could run through the middle of the flood. And in a bend the line of a cross section no longer runs on down the next stretch of the valley or up a side valley.
- Where the model ends on the plain of a larger river, the edges of the flood beside the last cross section are drawn as what they are, "The model ends here, the flood goes on", and no longer as shores.
- A volume that OpenEAP has guessed itself is told as its own guess, and no longer as one on record. And where a dam's storage on a normal day is not known, its room for a flood from above is told as not known, and no longer as 0 acre-feet.
- Where you let OpenEAP look over a finished sunny-day run without its project, it no longer takes the stream's everyday flow for a storm.
- After an update OpenEAP says so where an older version has made the floods of a project and the new one builds the model in another way. 0.14.1 took the floods of 0.14.0 for up to date without a word. And the new run takes the finished floods whose model comes out as it was. The news of 0.14.1 had promised that already, but it computed all of them again.
- A full disk is told as a full disk, with how much is free, and no longer as a mistake of OpenEAP's own. OpenEAP looks before HEC-RAS starts, and warns where less than 3 GB is free.

**What to run again**: HEC-RAS, in 1D and in 2D. The page and the terminal ask for it at every project that an older version has finished. OpenEAP builds the model once more and takes every finished flood whose model comes out as it was. It computes only the others. After 0.14 these are mostly 1D floods with blocked roads on FEMA's cross sections or with a second dam below that you take to hold, and after 0.13 as a rule all 1D floods, because 0.14 brought another 1D model. Where you have taken OpenEAP's guess for the storage at normal pool, HEC-HMS has to run again, too. The depths at your places and bridges it reads anew in any case. Where FEMA's or your own HEC-RAS model is part of a 1D model and had been compared with FEMA's levels, OpenEAP makes that comparison again by itself after the floods. Then make the draft plan and its maps again.

What 0.14.1 brought:

# What is new in OpenEAP 0.14.1

A small version that mends nine mistakes of 0.14.0 ([the list](training_record.md#after-version-0140-december-30-2026)). Six came to light in longer trials, on rivers of FEMA's with many bridges and on made-up ones, and three in a check of HEC-RAS 7.

- **OpenEAP could stop with "OpenEAP stopped at a mistake of its own (StopIteration)"** in the middle of the 1D floods. That needs a model on FEMA's cross sections, a blocked road at one of FEMA's crossings, and a flood whose flow jumps beside it.
- **The water above a bridge could stand feet too high, and the flood below it come out too small.** HEC-RAS works out a table for every bridge before the run, and some tables hold a wrong level. Where a flood comes right up to the wrong part and no further, 0.14.0 did not notice. Now OpenEAP does, and it has two more ways to put such a table right. The last one is to give HEC-RAS its own table back without the wrong
  part. Above a highway bridge in Tennessee the design flood stands 6 ft lower with that. Below it, over the last 5 miles of the model, the water is about 1 ft higher, because the wrong table had held the flood back. The notes of the run name every bridge with such a table, and say by how many feet the water is still too high where nothing helps.
- **In 1D, HEC-RAS 7 can lose a dam failure, and OpenEAP did not know it.** The design floods of two of five dams broke off in 7.0.1, where 6.6 had gone through the same files. Much shorter steps, which OpenEAP then tries, take longer and can leave levels feet off. Where a version 6 stands beside version 7, OpenEAP now takes the 6 for 1D. Where it finds version 7 only, it warns you before a 1D run. [Keep HEC-RAS 6.6 for 1D](hec_models.md#hec-ras-7-in-1d). In 2D both versions gave the same floods in the valley of OpenEAP's self-test.
- Two more mistakes concern blocked roads that stand close to a low dam or to each other on FEMA's cross sections.
- Whoever gives OpenEAP the wrong HEC-RAS file as a model of the river now reads what is wrong with it. A run that broke off names its reason, without a harmless note of HEC-RAS before it. And `openeap selftest` knows the floods of HEC-RAS 7.

**What to run again**: your 1D floods. 2D floods are not concerned.

What 0.14.0 brought:

# What is new in OpenEAP 0.14.0

OpenEAP looks for FEMA's own HEC-RAS model of the river below your dam, builds on it where it gives FEMA's published flood levels, and says after every run whether an official source confirms your model.

## FEMA's own model of the river

- Before the first HEC-RAS run of a project OpenEAP looks through FEMA's Engineering Library for HEC-RAS files of your river, sends FEMA's 100-year flow through them, and takes the one that gives the levels on FEMA's flood map. Where the river runs on into the next county, it looks there, too. Nobody has to know that such a model exists. It takes 3 to 10 minutes,
  once, and "A HEC-RAS model of this river that exists already" on the HEC-RAS list turns it off.
- From FEMA's first cross section on, your model then has FEMA's sections, bridges and roughness. OpenEAP makes the sections longer for the higher flood of a dam failure, fits their lengths beside the channel to the ground so that they hold no more water than the valley does, carries FEMA's roughness over to the solver that a dam failure runs on, repairs the tables that HEC-RAS works out wrong at some bridges, closes the roads that you call blocked, and goes on with its own
  sections where FEMA's model ends too soon. Where HEC-RAS does not get through a dam failure with FEMA's own settings, OpenEAP changes how it computes there, says so, and compares the model with FEMA's levels once more. [What FEMA's model was not made for](hec_models.md#hold-the-river-against-femas-levels) has the details.
- The comparison with FEMA's levels runs on the model and in the solver of your dam failure, not only in the steady flow that FEMA used. That solver counts friction and changes of speed in another way, and on the same cross sections FEMA's own flood stood up to several feet off in it. At 79 dams FEMA's model gives FEMA's levels in steady flow.
  In the solver of a dam failure 74 of these 79 meet the 80% rule, too, and 2,296 of 2,467 cross sections are within 0.5 ft there (HEC-RAS 6.6; with 6.2 it was 223 of 225 at three of the dams). Where a model misses, the report says at how many sections, and where it misses most.
- All of these numbers are for 1D. A 2D model takes only the channel and the bridges from FEMA's model, and at the one dam compared in both so far it did not pass: 7 of 41 sections were within 0.5 ft in 2D, 40 of 41 in 1D. Where FEMA has a model of your river, 1D is the way to a validated one.
- Most rivers have none. The search went through FEMA's files for 4,714 earth dams of high or significant hazard, 18 to 135 ft high. At 84 of them, about 2 in 100, there was a model that gives FEMA's levels. Of the 1,178 counties with such dams 383 have files that everybody can download, and many studies are not in digital form.
- `openeap fema-check project.yaml`, or **Compare with FEMA** on the page *Run and review*, holds any model against FEMA's levels, also one from lidar alone or your own.

## Three levels of model

- **Validated**: at least 80% of FEMA's cross sections, and no fewer than five, are within 0.5 ft of FEMA's published level. In 0.13 it had to be all of them. The report always names the largest difference and its place, and from which mile to which mile this holds.
- **On your own data**: your surveyed cross sections (a table with section, x, y and elevation), your own HEC-RAS model, or your terrain. It is held against FEMA's levels in the same way.
- **Screening**: OpenEAP made it from lidar and public bridge records. None of 74 such models reached the 80%: 423 of 2,222 sections (19%) were within 0.5 ft. That has not changed since 0.13, and OpenEAP says so.
- The level stands in the gate report, at the engineer's sign-off, in the draft EAP and in the title block of the maps. Appendix A of the draft lists the comparison section by section.

## Which input matters most

- `openeap input-tests project.yaml`, or **Test the inputs** on the page *Run and review*, moves one input at a time to a low and a high value, runs the breach floods again and ranks them by how far they move the water. You see where better data is worth the work.

## The troubleshooter

- Two new checks. One notices that the bed of the stream is gone from FEMA's cross sections, as happens when somebody takes their ground from the lidar again in RAS Mapper. The other says when water leaves the model over a levee and no map shows where it goes. There are 123 checks for HEC-RAS now, and 56 for HEC-HMS.
- On FEMA's cross sections it holds the roughness, the reach lengths and the bed against FEMA's own file, and no longer against what OpenEAP would take.
- It sat an exam on rivers whose HEC-RAS model FEMA's levels confirm: it asked about 142 of 143 planted mistakes that change the flood, and at 49 of 166 floods without a planted mistake. Most of those 49 questions name something that HEC-RAS really did there ([the scores](training_record.md#scores-on-rivers-that-fema-confirms-december-29-and-30-2026)).
- The part of it that was trained has learned from 109 dams instead of 65, 46 of them on such rivers. It names the cause of a mistake more often there: its first guess is right in 88% of the cases at 17 dams it had not learned from, instead of 73%.
- 123 more mistakes of OpenEAP's are mended ([the list](training_record.md#what-femas-own-models-showed-december-28-to-30-2026)).

## If you used 0.13

- Do you compute with a HEC-RAS older than 6.6? Then run your 1D floods again. HEC-RAS 6.2 keeps the tables of the cross sections under another name than 6.6, and 0.13 did not find them there (6.3 to 6.5 were not tried). For that reason alone it called finished floods "not stable", and what it then tried could make them worse. At a dam in Iowa the design flood with the failure came out 2.4% too small at the dam, and at one in South Carolina the water stood 5 ft too high above a steep fall of the stream.
- The government's lidar service sometimes answers with empty ground while it is busy, without an error. OpenEAP then built on a terrain with a hole. It asks again now. Look an older project up again if its maps have a hole.
- South Carolina's dams have new IDs in the national inventory with a third letter, such as SCD00549, and OpenEAP refused them.
- The first gate asked about a name in the project file that OpenEAP itself had written, at most dams with a road bridge below them.
- The page *Run and review* worked everything out again at every visit, and drew map sheets again on which nothing had changed.
- The river's channel cut through the beach at a river's mouth, which let the flood out too low there.
- Where another dam stands further down the valley and other streams join on the way, 0.13 began every flood with the lake behind it full to the top of that dam, and in 1D the dam could stand in the model without its spillway. The water came out too high there. Run HEC-RAS again for such a dam.
- In 1D the design flood with the failure and the one without could run on two different HEC-RAS tables for the same road or bridge. Right above it the failure could then seem to lower the flood, or to raise it by too much. Both run on the same tables now.
- In 1D HEC-RAS can switch ground beside the stream on and off within seconds while the water stands at its rim, and the flood jumps there. OpenEAP missed that at some places. It lets only the water above the rim flow there now.
- In the draft plan's tables of places a road or railroad without a bank of its own in the lidar could stand with the depth of water over another road up to 250 ft away. It has the depth over the ground now, with a star. Compare it with the road's own level.
- 1D: where the lidar shows a river wider than the nationwide rule says, the channel now reaches out to the water's edge, to at most twice that rule's width on each side. The strip with the channel's lower roughness is wider there, so the levels change a little.
- Older projects work as they are. Run HEC-RAS again, so that OpenEAP looks for FEMA's model of your river, and make the draft EAP again. In 0.13 a closed road that holds back the whole flood was marked on the maps as the end of the HEC-RAS model, a road under water could stand in the tables without a time of arrival, a time before the breach could be an hour off, and below a dam in a narrow valley the map set could lack a close-up of the first mile.

## The EAP writer (optional, its model is not published)

- OpenEAP can let a small open language model on your own computer write the running text of the plan: the purpose, the description of the dam, what a failure does downstream, two phone calls, and the steps at each problem. A program checks every text against the project, and OpenEAP's own wording stays where it finds something.
- Its model file is not published. Without it nothing changes. [What it does and how well](eap_writer.md)

# What is new in OpenEAP 0.13.0

More than 200 mistakes of OpenEAP mended, a troubleshooter for HEC-HMS and HEC-RAS, and a draft EAP that is easier to use.

## Read this first: the floods are not validated

- No official source has confirmed a model that OpenEAP makes, also not at the dams where it was tried. The models are set up by HEC's and FEMA's guides, run to the end and are looked over for known mistakes. That is all.
- OpenEAP now says so itself: after every run, in the gate report (hydraulics.validated), at the engineer's sign-off, in the draft EAP and on the map sheets, with what can confirm a model: FEMA's published model or flood profile of
  the river at the same flow, a stream gauge, or high water marks of a real flood.
- A river counts as validated only where the model's levels are within 0.5 ft of FEMA's at every FEMA cross section, at the same flow. It was 1 ft before.
- The mistakes below were found with real runs of HEC-RAS at 134 dams, of HEC-HMS at 291, and with the trials beside them. That they are mended does not make the floods right.
- Held against FEMA's levels of the 100-year flood, OpenEAP's own 1D models of 64 dams are within 0.5 ft at 356 of 1,921 cross sections, and none of them is at all of its sections (December 28, 2026). The reasons found so far are
  in [the training record](training_record.md#which-of-these-models-an-official-source-confirms). A way to compute a dam failure on FEMA's own cross sections and bridges is being built and comes with a later version.

## If you used 0.12: run HEC-RAS again

- 1D let 1.7 to 1.8 times too much water past a blocked road that floods from its lower side: 39,000 cfs became 69,000 below the railroad at Lake Needwood. Version 0.13 agrees with 2D there within 8%.
- 1D filled side valleys behind a low ridge to the river's level at once, which took too much out of the flood: 29% of the design flood at a dam in Kansas, where 1D and 2D now agree within 4%.
- The ground could come from an old survey. The government's lidar service holds several surveys of the same ground and picks one by the size of the cells that it is asked for, whatever its age. For cells of about 11 to 34 ft it
  takes flights up to about 2012, also where there is newer lidar. OpenEAP used such cells for the terrain of longer HEC-RAS models (15 ft or more, in the north 10 ft), for finding the dam and for the reservoir's volume. Below a dam in
  West Virginia a third of the ground lies more than 5 ft apart in the two surveys, below one in Ohio 4%. OpenEAP now asks for the newest one, downloads older ground again and looks older projects up again.
- Roads left open: a narrow opening passed 1.3 to 1.8 times what fits, in 1D and in 2D. OpenEAP now computes it as a weir with the shape of the opening.
- 2D let 7 to 14% too little water out of a wide breach.
- 2D: the downstream table had the water level and depth of a place up to 300 ft further down the valley than the mile it named. In a flat valley that makes no difference. At three steep dams in California and Nevada 57 of 134
  levels were more than 2 ft too low, one of them 17 ft. The maps and the flows were right.
- Where the dam's stream runs into a larger river, the channel kept the small stream's width, in 1D and in 2D. There is such a place within 15 miles below 248 of 288 trial dams. At the Naugatuck River in Connecticut the channel
  was 47 ft wide, where the river is 134 ft wide on an ordinary day. The rest of the river had the roughness of its banks, so the flood stood too high there and came too late. Below a dam in Pennsylvania whose stream runs into
  the Lackawaxen River after a mile the design flood stands up to 4 ft lower now, and the sunny-day flood is 11 minutes earlier three miles down.
- Dams on small streams: the national stream map leaves many of them out, and 15% of the high hazard dams between New York and Virginia stand more than 1,200 ft from every stream on it. OpenEAP took the next larger stream for
  the dam's own, with a watershed many times too large, and the homes between the dam and that stream were missing. The numbers were too low: at a dam in West Virginia the design storm brings twice as much water into the lake
  as OpenEAP had, and the flood of a failure is 23% larger. OpenEAP now finds the dam's own stream and its watershed in the lidar and asks you to look at them. On mapped streams, too, it measures the watershed at the dam
  instead of taking the map's, which goes down to the next confluence.
- Acres instead of square miles: the national dam inventory gives the drainage area in square miles, but for most dams in Missouri and Georgia, some 1,650 of them of high hazard, and for a few in other states it holds acres.
  OpenEAP took 580 acres at a dam in Georgia for 580 square miles and came to a design flood of 3.3 million cfs. It now notices such a number, measures the watershed in the lidar, puts the square miles in and asks you to confirm.
- Where the inventory's point of a dam lies on the land of a side stream, OpenEAP followed that one. It now takes the mapped stream near the point that has the drainage area on record: at Navarro Mills Lake in Texas Richland
  Creek with 320 square miles, not a brook with 11.5. At Glendale Dam in Pennsylvania two streams meet right at the dam, and OpenEAP had counted only one of them. Where no stream near the point fits, it names the next one that does.
- Dams near the sea or one of the Great Lakes: the national stream map draws the shore as if it were a stream, and OpenEAP followed it. It now ends the river at its mouth (409 of 5,148 dams that need a plan in the river
  regions with a coast), and finds a creek that the map lacks in the lidar. At Lower Shaker Lake Dam in Cleveland it had taken 3,485 square miles for the 5 that drain to it.
- Dams that OpenEAP did not recognize in the lidar, 92 of 350: their crest bends, or the length, the height or the drainage area on record is off. The model then stood at the inventory's point, sometimes in the middle of the
  lake. OpenEAP looks again in other ways now and finds 55 of them. When the measured watershed and the one on record are far apart it asks which one is right: at a dam in Indiana the record has ten times too much.
- Larger rivers: OpenEAP lets one even storm fall on the whole watershed, and the NRCS suggests no more than 20 square miles for that. One in five dams with a high or significant hazard has more. At Lake Delhi Dam in Iowa its
  largest flood is within 11% of the state's report, but at Edenville Dam in Michigan it is 1.8 to 3.4 times as large as in four studies. Setup now asks for the peak that a study gives, and OpenEAP brings its flood to it, in
  HEC-HMS too. Without a study it asks you to confirm its own peak and says where to look. West of 105 degrees no PMP is needed when you have such a peak.
- How far the water runs in the watershed sets how fast the design flood rises and how high it gets. OpenEAP took that length from the main stem of the national stream map, which is less than half as long as usual at about 1 dam
  in 20, and at one dam in Texas 582 miles for 9.5 square miles. It now follows the water over the lidar's ground. At a dam in Pennsylvania the design flood was 14,200 cfs and is 6,050 now; at 104 dams drawn at random it comes
  out 5% lower in the middle. A new check asks when the length does not go with the size of the watershed, so look an older project up again.
- The lag time in sandy and wooded country: the NRCS says not to use its lag equation with a curve number under 50, and OpenEAP did, at 23 of 350 dams. Their design floods were too small, by 18% in the middle and by 29% at a dam
  in Connecticut. A smaller curve number now counts as 50 in the lag, and as itself in the runoff.
- 1D began the design storm when the lake was already spilling a little, and HEC-RAS then fills the ground above every closed road before the storm comes. Below a closed road in New Hampshire the design flood was 5,350 cfs and
  is 110 now. The old maps were too large in such places.
- Above cities and in dry country the stream on the national map can end a mile or two below the dam, in a storm drain or in the ground. OpenEAP ended the flood there too, with a note only. It now goes on along the lowest
  ground to the next stream, lake or hollow, and asks you to look at that way. That is so at 121 of 22,815 dams in the country, 34 of them of high hazard.
- 2D: the model's area ended at a straight line beside the dam, also where the flood backs up into another valley there. At a dam in Iowa it cut off an arm of a lake, and the design flood below the lake came out twice as
  large: 27,300 cfs, and 13,000 now. At 12 of 64 dams a flood had stood against that line.
- Where nobody had entered the level of the normal pool, it could stand far too low, and the sunny-day flood came out too small: 11.5 ft above the streambed at Lake Needwood, where the lidar shows 23.9. OpenEAP now has a
  better rule, checked against the lidar at 243 dams, and asks you to confirm the level.
- At 1 dam in 15 the lidar was flown on a day when the reservoir stood low. OpenEAP asked about that level but computed with it until you answered. It now takes the level that the dam's record points to on the ground above
  the lake, and asks with both: at a water supply dam in Pennsylvania the sunny-day flood is 159,000 cfs with it instead of 106,000, and at one in Utah 167,000 instead of 77,000. Where the lidar shows a way out of the
  reservoir below that level, setup shows it as well, because one of the two must be off. Whoever then takes that lower
  spillway is asked for the pool once more.
- Dams that bend: OpenEAP took each dam for a straight line, which ran through the lake at 1 dam in 6. It now follows the crest in the lidar. At Benbrook Lake in Texas the lowest way out of the reservoir seemed to lie in the lake
  itself, and is the spillway now.
- Low places in the rim of the reservoir, away from the dam, where a large flood would leave into the next valley: OpenEAP looks for them in the lidar, says where the water goes and asks. The plan says that its maps leave
  that water out. On the finest public lidar 1 of 25 dams has one, at Hancock Brook in Connecticut, where a railroad passes the end of a dike.
- Several dams or dikes at one reservoir: OpenEAP knew the second one from the national inventory and left it out without a word. At Yards Creek in New Jersey it is a dike 35 ft high with a valley of its own below it. It is
  named now, with its height, distance and direction. The plan says that it covers one dam only, and OpenEAP asks whether the other one has a plan of its own. 329 reservoirs with a high hazard dam have several structures on record.
- Dams in Virginia: their national IDs have six digits, those of all other states five. OpenEAP cut the last digit off, took dams near by for the dam itself and never asked whether they would fail too. 337 of the 356 high hazard
  dams there have such a neighbor within 10 miles.
- Spillways beside the dam: their walls are thinner than the cells that OpenEAP measured the reservoir on, and water leaked through them. It now looks at the whole way from the lake to the valley on cells of 3.5 ft and takes the
  spillway's width at its narrowest place. On the finest public lidar that is within a quarter of the width on record at 12 of 16 dams, and within one and a half times at all of them.
- 1 dam in 4 of those over 15 ft holds back floods, and its normal pool holds only a small part of the water that it can hold. OpenEAP let such a dam fail on a sunny day from the normal pool and did not say so. It now shows
  the flood from the crest of the spillway beside it, FEMA's other level, and asks which one your plan is made for: 5,700 or 175,000 cfs at a dam in Connecticut.
- The volume on record at the top of the dam sets the size of the breach flood, and at 1 dam in 6 it is more than 1.5 times off. OpenEAP now measures it in the lidar, level by level, and fills in the storage table for
  you to approve. At Lake Needwood: 6,980 acre-feet, 7,023 on record.
- Where the lake stands close below the top of the dam and the volumes on record don't go with that, OpenEAP computed with a reservoir that no valley can hold, and it swallowed the design storm: at a dam in Pennsylvania 6,600 cfs
  left it, and about 90,000 should have. The curve of the volumes was steeper than any real reservoir's at about 1 dam in 4 of 281. The lake's area now gives the volume there, and OpenEAP asks you about the one on record.
- Where the river runs over the whole wall that the lidar shows, OpenEAP took that wall for the top of the dam, so the whole dam stood too low on the ground: 15 ft at the same dam. The lake now ties the levels there.
- Where no record gives the spillway's width (2 dams in 3), OpenEAP put its crest at the normal pool, so the storm's water ran off too early and the design flood could come out too low. It now takes the way out of the
  reservoir that the lidar shows, around the dam's ends or through an opening in its crest, if that fits the discharge on record, and asks about it on an aerial photo if not. The lidar shows one at 245 of 271 dams. One dam
  in four has no spillway on record: setup can offer one there at 63 of 70 dams, and at a dam in Pennsylvania, 38 ft high, the design flood then stands 7 ft lower. At 5 of 34 dams where the crest moved, the design flood
  goes over the top of the dam now and did not before.
  Without such a channel it takes the usual level, 88% of the dam's height, checked against 14,600 dams on record. Together that makes the design breach more than 15% larger at 35 of 271 dams, and nearly twice as large at two of them.
- 1D maps up side valleys and behind banks: OpenEAP filled all lower ground near the ends of the cross sections up to the river's level, and in some valleys the larger flood came out smaller than the smaller one. It now
  follows the water from the stream over each ridge and bank and counts how much gets over it. Against 2D at 55 dams it draws 181 acres too much on a sunny day, 612 before.
- 1D cross sections could end at the shoulder of a road's bank, which passed for the ridge to the next valley. At a dam in Iowa the design flood stood 7 ft too high above such a road.
- OpenEAP says so when results on disk come from an older version, and does not show old maps as new ones. The setup page looks an older project up again by itself. In a terminal do that first: openeap research project.yaml, then openeap
  models project.yaml --run all. That run brings the values that the older version had filled in up to date and names them.

## HEC-RAS models, 1D and 2D

- How far down the river: FEMA lets a study end where the dam's failure raises the design flood by 2 ft or less, and by 1 ft or less near towns or where people can't be warned in time. OpenEAP names this incremental rise now, shows
  it down the river in a chart and in the plan, and takes 1 or 2 ft by what lies below. Where a model ends too early, "Run and review" offers the longer one right there, with the new length filled in, and looks further down the
  river first where that is needed. Nothing runs before you say so. In trials at real dams about 9 of 10 such lengths were enough the first time. In a terminal: openeap models project.yaml --to-mile 21.
- Dams of concrete, masonry and timber can fail too. Before, OpenEAP stopped at them: 1 dam in 10 on record in New York, 1 in 3 in Connecticut. The breach comes from FERC's, HEC's and FEMA's ranges, and you approve how much
  of the dam goes, with what less would give beside it.
- 302 mistakes of OpenEAP found and mended by computing real dams in both ways and comparing. The list is in [the training record](training_record.md#what-the-unaltered-models-showed-about-openeap-itself).
- A project that holds the results of another HEC-RAS model, as the example of Lake Needwood does, takes the plan and the maps from those, also after OpenEAP has computed floods of its own. It says so now, at the end of the run, on the
  page and in the checks, and a button (openeap models project.yaml --own) lets the plan go by OpenEAP's own floods.
- Steps that HEC-RAS had not solved: HEC-RAS tries each step up to 20 times and then goes on with what it has. The "Maximum WSEL Error" that it reports leaves out the cells of a 2D area, and OpenEAP went by it. In HEC's own exercise on
  a 2D model that goes wrong 89% of the steps were left like that, and OpenEAP had no word for it. It now goes through the steps one by one, says how many were left and where, and in 1D tries another way of computing first.
- Steep falls of the ground, as at an old mill dam or a waterfall: in 1D HEC-RAS 6.6 can hold the water above such an edge feet too high, 15 ft at a dam in Pennsylvania, and a small flood can stop there. It says nothing about it. OpenEAP
  sets a low weir at the edge now, in a geometry file of its own for each flood that needs one, raises it until HEC-RAS gets through, and tells you how much is left.
- Water out of nothing: where the water jumps right below a closed road, HEC-RAS in 1D can empty a short stretch and make up water there. At a dam in Indiana 3,400 cfs came to such a place and 4,400 went on. OpenEAP now looks for the
  place when a run makes or loses more than half a percent of its water, puts the cross sections closer together there and runs the floods again.
- Roads that you set to open: a road could stay shut without a word, in 1D and in 2D. OpenEAP cut its opening from the low ground above the road to the low ground below it, and at a narrow bank it could take both from the same
  side, in a bend it could miss the bank, and at a highway with two roadways it ended between them. In Lancaster, Ohio, the river stood 8 to 10 ft too high above a street. The opening follows the stream's own way in the lidar now, and
  goes on through the other roadway, as far as the road's fill reaches. Below 131 dams 52 of 551 open roads held the stream back by more than 2.5 ft before, and 4 do now. Blocked roads, which OpenEAP suggests, were not touched by this.
- Open roads whose width nobody knows: where no public record has the bridge, OpenEAP makes the opening as wide as the stream. If that guess holds the flood back by 2 ft or more, it now names the road, says by how much, and asks for
  the real width. Before, it blamed "a closed road" there, also with every road open.
- Blocked roads over a steep fall, such as a bank with an old mill dam: how much water they hold back is measured from the streambed above them now, in the plan's table as well. Before, it could come out as nothing.
- 1D on level water: where the lidar shows a river, a pond or a marsh as level water, the model's channel stood at the left edge of the water. It stands at the stream now. Below 65 dams that moved it by more than a quarter of its
  width at one cross section in five. In Iowa, where a stream runs into the Mississippi, the old one held the river 4 ft too high for two miles and let less than half of the design flood on.
- 1D right below the dam: where the lidar shows the stream's water, OpenEAP cut the channel down to the streambed on record for half a mile. At 15 of 136 dams the valley does not come down to that level so soon, and the channel became a
  trench up to 35 ft deep. It carried too much water: against FEMA's levels at 40 cross sections there the model stood 2.8 ft too low in the middle. OpenEAP cuts only as deep as water can leave now, and it is 0.4 ft. A note tells you
  where that is so, because the dam's height on record may count a part below the ground.
- Bridges that you enter in a 2D model: the lidar often shows the road as if it went on across the stream, and then next to nothing flows under the bridge, whatever you entered. OpenEAP cuts the opening free now. Above Interstate 470
  in Kansas the water stood 6.7 ft over FEMA's level and stands 1.0 ft over it now. That dam still doesn't pass FEMA's half foot in 2D. A new check finds such a bridge in models that other people made.
- Another dam downstream that fails too stands in the same HEC-RAS run, with its own breach, in 1D and in 2D. A dam above that fails first sends its flood.
- A lake that runs over the whole top of its dam all the time, as at old mill dams: OpenEAP now sees it in the lidar. It had missed such a lake at 15 of 133 other dams downstream, and at 4 of them the dam too.
- Before a sunny-day failure the lake keeps its level now while HEC-RAS lets the river below it settle. In small lakes it had risen, by 1.8 ft at one in New York, where 75 acre-feet ran out of a lake that holds 51.
- Rivers that end in the sea, in a tidal river like the Hudson or in one of the Great Lakes: the model goes down to the river's mouth and holds the water there at one level: high tide at the nearest NOAA tide station, or the lake's ordinary high water mark from
  the Corps of Engineers. You can enter another level, such as that of a coastal storm or of another lake. Before, the model ended a little short of the shore on the river's own slope, and OpenEAP asked for more river where there
  is none. At a dam in Connecticut the design flood stood 4.6 ft too high there. A beach in front of the river's mouth belongs to the model, in 1D and in 2D, and the maps end at the shore.
- 2D: when a flood reaches the edge of the mesh, the larger mesh now holds the ground of all floods, and that of a spillway that empties into the next valley. Before, it was drawn around one of them. When it has to grow
  twice, the ground of the first time stays, also in 1D, and finished floods stay when no more terrain comes.
- Closed roads in 2D: OpenEAP measures what runs through a bank, over it and around its end. Before, it could say that a flood runs through the bank of a highway when it only went around it, and it missed a leak where the
  flood also ran over the road. The plan's table of roads says where a flood flows around a road. How much water a road holds back is read right above and below its bank: before, the valley's own fall over 1,000 ft counted too,
  37 ft at a road in Reno where it is 9.
- HEC-RAS refused every 2D model with a long railroad or road whose crest took more than 500 points. OpenEAP keeps to 450.
- The size of the 2D cells goes by the stretch that the model covers, not by a large river far below it. At 12 of 288 dams the cells were 1.5 to 2 times too large.
- A terrain file of your own (Step 2, "Your own terrain file") is held against the official lidar before anything runs. Before, OpenEAP took it as it came: in meters, on another datum or on the wrong map projection it changed
  the flood without a word, and a file that ended too early cut the model short. Now meters are turned into feet, the lidar goes on where the file ends, and OpenEAP asks about the rest.
- If you change OpenEAP's model by hand in HEC-RAS or HEC-HMS, OpenEAP lists every change, number by number, and asks which run the plan should rest on. Before, it wrote over your change without a word.
- You can move or rename the folder of a dam, or copy it to another computer.
- Storm runs begin when the flood in the valley does and end when it has passed. Unstable or swinging 1D runs are tried in other ways before OpenEAP gives up.
- 1D floods whose flow jumps up and down because ground beside the stream begins and stops carrying it all at once are calmed the way HEC advises: only the water above the rim of that ground flows there. At a dam in Ohio the highest water had come out 6 to 17 ft too high over a quarter of a mile. The check for such jumps now looks at every cross section, not at 25 places along the river.
- Blocked roads under which the stream falls steeply, in 1D: HEC-RAS writes a level right above such a road that can lie up to 11 ft under the pond that stands there. OpenEAP took it for the pond's, so eight flooded roads at 5 of 61 dams would
  have been listed as dry. It reads the pond's own level now. Where HEC-RAS also holds that pond too high (3.4 ft at a dam in South Carolina, 4.5 ft at one in New York), OpenEAP puts the road into the model as a weir across the river and runs the
  floods again. A check tells about such roads in models made by others.
- Ground in front of a blocked road no longer hides a part of the road from HEC-RAS in 1D. At a dam in Arkansas 350 of a road's 670 ft let nothing over, and up to 31% of the flood was missing further down.
- Finished floods are kept. A run that was cut off goes on where it stopped, and after a change only the floods that it touches are computed again. A slow flood that moves on is no longer stopped after six hours if it will be through
  within a day. The computer stays awake while it computes. HEC-RAS ends when OpenEAP is closed (before, it went on alone and blocked the next start).
- The ground files that OpenEAP keeps for a model take a third of the room on the disk.
- OpenEAP takes less memory while HEC-RAS computes a long valley in 2D (2.5 GB before at the longest one tried): a finished flood takes a quarter less, and those of an area that was too small are let go.
- Tried with HEC-RAS 7.0.1 too: the same floods as 6.6 at the dam of the self-test, within 0.05% in 2D and 2% in 1D. HEC-RAS 2025 is another program and OpenEAP does not use it.
- Windows 11 without wmic: HEC says that HEC-RAS 6 stops there with "forrtl: severe (24)" when you start it by hand. OpenEAP's own runs go on, and the helper explains the error and the way out (version 7).
- Runs are faster: laying out the cross sections of Lake Needwood took 131 seconds in 1D and takes a fraction of that now. The time that OpenEAP promises is honest.

## Troubleshooter

- 121 checks for HEC-RAS (84 before) and 56 for HEC-HMS. New ones find a breach that drowns, a culvert or gate that begins under the ground of its cell, a crest that HEC-RAS raised by itself, steps that were never solved, water that piles up below a breach, narrow places that pass more than fits, runs that begin in the middle of the storm,
  blocked road banks that leak in 2D, and ground that switches on all at once, also in models that other people made.
- Twenty-four things that HEC-RAS 6.6 does wrong without a word are written down with the numbers that show them. Five of them were tried again in 7.0.1 and are still there.
- The trained part for HEC-HMS learned again: at 116 dams it had not seen it asks about 99.2% of the storm models with a planted mistake and 3.0% of those without one. Version 0.12 asked needlessly at about 4 of 10 models with a
  frequency storm. The trained part for HEC-RAS is new: at 39 dams it had not seen,
  checks and trained part together ask about 98% of the 1D runs with a planted mistake and 96% of the 2D ones, but also about 13 in 100 1D runs and 9 in 100 2D runs without one.
- That is for kinds of mistakes that somebody had thought of. In an extra exam with 12 kinds that nobody had written a check for, they asked about two of three. Nine checks for those kinds have been added since. So a run without
  a question can still be wrong, and the engineer still has to look at it.
- HEC-HMS and HEC-RAS models of others can be checked on the page "Check a model made elsewhere".

## The draft EAP

- Word file: maps are no longer cut off, flowcharts have large phone numbers and the order of the calls, there are contents, a page for the signatures, and revision and date on every page.
- Emergency Level 1 no longer begins when the normal spillway runs, and Level 2 no longer below the lake's everyday level, where that one stands close below the top of the dam. The reservoir levels are a decision of the engineer.
- The lake's area stands there as the lidar shows it, beside the one on record where the two differ. At a dam in West Virginia the record has four times too much.
- A table says when each road goes under. Peaks come from HEC-RAS, not from the quick estimate.
- A draft that somebody changed is kept.

## Starting OpenEAP

- On Windows a double click on "Start OpenEAP" is enough. It finds a fitting Python (or offers to install one with Windows' own installer), installs the packages the first time and opens the page. A second click finds the page that
  runs already. Nobody has to type a command.
- Python 3.10 to 3.14. Not yet 3.15: a package that OpenEAP needs has no version for it.
- The page lists your dams, begins a new one without a typed path, and offers to try HEC-HMS and HEC-RAS at a small dam whose floods are known (about 10 to 25 minutes).

## Web page

- Fixed: what was typed, read from a document or drafted for one dam could go along when you opened another dam on the page. If you worked on several dams in one window with 0.12, look over the typed values of the second one.
- Says in plain words what is left to do and what the engineer decides. An approval can be taken back.
- Looking a dam up in the official sources takes longer than in 0.12, three to ten minutes at eleven dams in trials, because OpenEAP now measures the dam, its reservoir, its stream and its watershed in the lidar. The page says so beforehand
  and shows a bar that names each step. It goes on when you click elsewhere meanwhile.
- Fixed: setup offered to read the PMP rain from the maps of HMR-51 also for dams west of the 105th meridian, where they end, and then counted that question as answered.
- Fixed: the approval of a breach could go on counting after its flood had changed. Now an approval holds for every number that it names, for that run of HEC-RAS and for the draft as it stands, and
  the page says what has changed since. In a project from 0.12 you are asked once more for the breaches, the HEC-RAS model and the draft.
- Fixed: two questions of the same kind at one time, such as two typed values that look wrong, broke the page with an error, and approving the one took back the approval of the other.
- Errors, a full disk or an open file are told in plain words, with the name of the program that has the file open. Where the network that the computer is on blocks one of the official sources, OpenEAP names the address that somebody has
  to allow, and goes on without it.
- The interactive map opens on the flood and needs no foreign server.
- The QGIS project that comes with the maps lines up now. Before, QGIS showed the flood and the aerial photo in different places.

## Oregon, Washington, Alaska, Hawaii and Puerto Rico

- Oregon and Washington: NOAA Atlas 14 does not cover them. OpenEAP now asks for the rain there and says where to find it.
- Alaska, Hawaii and Puerto Rico: the national stream map covers the 48 contiguous states only, so OpenEAP can't build the HEC-RAS model there. It now says so at the start, with what still works.
