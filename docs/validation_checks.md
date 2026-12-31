# Validation checks

These checks hold inputs and results against published limits and against each other. They find mistakes, and they do not validate a flood: that takes an official source, such as FEMA's published model of the river. The line `hydraulics.validated` says whether one has confirmed the model.

Statuses: **PASS**, **WARN** (needs a sign-off), **FAIL** (blocks the stage), **SIGNOFF** (engineering judgment, needs a named engineer), **INFO** (context only). Numeric limits live in `src/openeap/config/gate_limits.yaml` with their sources; pass your own file with `--limits`.

A sign-off records the value it approved. If that value changes later (new input, new method), the approval no longer counts and the item is blocking again. A height above the sea counts as changed from 0.05 ft on, everything else from a thousandth. An approval that stands for several numbers, such as the one of a breach (width, side slope, time, the level from which the dam fails, the peak), needs all of them to stay the same. The one of the HEC-RAS model holds for that run, and the one of the draft for the draft as it stands, apart from its dates and its list of decisions. The page and `openeap review` say who had approved it and what has changed since, and Appendix B of the draft lists it as open.

You find all of them, in words and stage by stage, on the page Run and review of `openeap ui`: first what has to be mended, then what needs your decision, each with its reference and with buttons to approve or reject it. `openeap review project.yaml` walks through the same list in a terminal, and `openeap signoff project.yaml <check> --engineer "Jane Doe, PE"` signs one of them off.

## Research

Facts live in `research/facts.json`. Each has a source, a link, a retrieval date and either a method (official services) or a verbatim quote (web pages, checked against the text of the page Claude fetched).

| Check | Status | What it catches |
|---|---|---|
| `research.not_run` | WARN | No research log; inputs are unverified (sign off to proceed on manual data) |
| `research.provenance` | FAIL | A fact without a link and date |
| `research.gaps` | WARN | A step of the look-up found nothing, because a service failed or did not answer. Says why, and what the plan lacks for it. What it would have told counts as not known, never as "none" |
| `research.drainage_area` | WARN / SIGNOFF | Project drainage area vs the NID and the watershed that OpenEAP measured, in the lidar or on the national map, more than 10% apart. SIGNOFF: 1.5 times apart or more, and nobody has decided in guided setup. The design flood is off by about as much |
| `research.area_in_acres` | FAIL / SIGNOFF / INFO | The drainage area on record must be in acres: the full reservoir would hold less than half an inch of the runoff from so many square miles, and no mapped stream near the dam drains them ([acres on record](guided_setup.md#acres-where-square-miles-belong)). FAIL: the project still has that number, and the watershed that OpenEAP measured bears the acres out. SIGNOFF: confirm the area in square miles, or your own decision for the number on record. INFO: the project has another area |
| `research.mapped_stream` | SIGNOFF / INFO | The dam's point lies on the land of another mapped stream than the one that has the area on record. OpenEAP follows the second. INFO when the lidar shows the dam across it |
| `research.own_stream` | SIGNOFF | The national stream map does not have the stream on which the dam stands. OpenEAP took it from the lidar, down to the first mapped stream or to the shore ([the dam's own stream](guided_setup.md#the-dams-own-stream-and-its-watershed)). Look at the way on the satellite map: the lidar shows neither storm drains nor culverts |
| `research.which_stream` | SIGNOFF | The dam's point lies more than 500 ft from the stream that OpenEAP follows, the area that drains to that one is not the one on record, and the lidar shows no better stream. Names the next stream within three miles that has the area on record. Check the dam's place |
| `research.watershed` | SIGNOFF | No record has the area that drains to the dam, and the map's watershed is at least 1.5 times as large as the one that OpenEAP measured in the lidar. Compare them, for example with USGS StreamStats |
| `research.height` | WARN | Project height vs NID, more than 5 ft apart |
| `research.lidar_crest` | WARN | Lidar samples at the NID point do not look like a dam (a slope, a 'crest' below the toe or the pool, a bank much higher or lower than the dam): no lidar crest or low point. Where the lidar shows the lake, that ties the levels to NAVD88, and the check says so |
| `research.height_lower_bound` | WARN | The crest stands higher over the foot of the dam's downstream face in the lidar than the project's dam is high (over the lowest surface within 600 ft where no face shows), or its height over that surface falls short of it by more than 30% and 6 ft (the height on paper may count the part below the ground). Lidar sees the tailwater water surface, not the streambed or foundation, so this is only a lower bound; lidar never sets the height |
| `research.auto.<input>` | SIGNOFF / INFO | An input the guided setup filled in automatically from official data (datum offset, normal pool, storage table, curve number and [a dam's length that no record gives](guided_setup.md#numbers-that-the-record-lacks) are sign-offs; the length of the stream, slope and downstream dams are listed), or a default for one of those. Reviewed here instead of being asked in setup |
| `research.normal_pool` | WARN | Project normal pool (or, if none is given, the pool that the volumes on record point to) vs the lidar pool on the flight date, tied to the project datum through the dam crest, more than 3 ft apart; often a wrong storage curve. INFO: that level can't be counted on, and why; where nobody gave the pool, `intake.normal_pool_assumed` says it ([the question](guided_setup.md#pool-level-and-storage)) |
| `research.upstream_dams` | INFO | Dams upstream on the mainstem; each is screened below (SIGNOFF with research from before v0.10) |
| `research.cascade.<NID ID>` | WARN / SIGNOFF / INFO | Another sizeable dam on the river. WARN: the breach flood would likely overtop it (or its reservoir would swell the flood) and nobody has decided yet whether it fails too; or it has no usable NID record. SIGNOFF: the engineer's yes or no. INFO: it passes the flood and is taken to hold |
| `research.same_reservoir` | SIGNOFF / WARN | Other dams and dikes that hold the same reservoir, by the inventory: records with this dam's ID, or with its volume within 1.5 miles (a dike: 5). This project computes the failure of one dam, and the failure of another one sends the water down from there. WARN: the dam's record counts one more structure and none is found near by |
| `research.cascade_small` | INFO | Dams under 25 ft and 50 ac-ft, left out of the screen (33 CFR 222.6, App. D, Table 1) |
| `research.cascade_together` | WARN | Dams upstream that are taken to hold because each one alone holds less than 10% of the water behind this dam, but together they hold 10% or more. One storm falls on all of them, so several can fail at about the same time |
| `research.cascade_corridor` | WARN | The screening corridor was computed with other cascade decisions than the project has now |
| `research.downstream_dams` | WARN | Dams on the downstream flow path differ from the project list |
| `research.stream_into_hill` | SIGNOFF | The stream on the national map runs into a hill: it sinks into a cave, goes through a tunnel, or was moved after the map was made. The flood's way ends at the foot of the hill, and the valley above it fills like a lake. Look on a topographic map whether the valley has another way out ([where the model ends](hec_models.md)) |
| `research.overland` | SIGNOFF | The stream on the national map ends on dry land, in a storm drain or where it sinks into the ground. OpenEAP went on along the lowest ground in the lidar to the next stream, lake or hollow, and names how far that is and which banks the water has to rise over. Look at the way on the satellite map ([where the model ends](hec_models.md)) |
| `research.fema_study` | PASS / WARN | FEMA effective study and lettered cross sections found, or none (validate with gages instead) |
| `research.storage_survey` | SIGNOFF / WARN | A reservoir survey was found (update the curve?), or none for an old dam |
| `research.pmp_study` | INFO | No state or site-specific PMP study recorded for a dam whose design flood is PMF-based (HMR-51 is used) |
| `research.web_facts` | SIGNOFF | Review the facts Claude found on the web before they are used |
| `research.update.*` | SIGNOFF | A proposed change to project.yaml; `openeap apply-research` applies approved ones |

## Intake

| Check | Status when it trips | What it catches |
|---|---|---|
| `intake.dam_name` | WARN | The inventory has only a stand-in for a name, such as SCNONAME 39005 |
| `intake.hazard_class` | SIGNOFF (FAIL if Undetermined) | Hazard classification is always a PE decision (FEMA P-333) |
| `intake.coordinates` | FAIL | Location outside the U.S. (usually a missing minus sign on longitude) |
| `intake.beyond_the_map` | WARN | The dam is in Alaska, Hawaii, Puerto Rico or on another island. The stream map that OpenEAP follows covers the 48 contiguous states only, so it can't build the HEC-RAS model there |
| `intake.dam_place` | PASS / INFO / WARN | Where the dam stands against the crest that the lidar shows ([which place is the dam](guided_setup.md#which-place-is-the-dam)). WARN: the point lies more than 150 ft from it and nobody has decided, or the research looked everything up at another place than the project has now. INFO: the engineer keeps the point given, or the lidar shows no crest, or one that is not clear along the whole dam |
| `intake.normal_pool_assumed` | SIGNOFF | Nothing gives the level of the normal pool. If the lidar shows a way out of the reservoir below the level taken, it says so. With two volumes on record it is taken where the normal storage stands when storage grows with the third power of the depth (at half of 243 dams within 7% of the dam's height of the lake's level in the lidar, at one in five more than 15% off), but no higher than the crest of an open spillway; with a storage table, where that holds the normal storage, or, if the record is more than 1.25 times off that table at the top of the dam, in the middle between the level with the same share of the water below it and the one with the lake's area on record. If the lidar's level is not taken, it says why. Without a normal storage, or with one number for the normal and the maximum storage, it is assumed at the crest of the lowest spillway. The sunny-day failure starts from it |
| `intake.unknown_names` | WARN | Names in `project.yaml` that OpenEAP doesn't know, usually a typing mistake (`crest_width` for `crest_width_ft`). Nothing uses their values ([a file edited by hand](guided_setup.md#editing-the-project-file-by-hand)) |
| `intake.demo_data` | WARN | The project is flagged as a demonstration: some inputs are assumed |
| `intake.drainage_area` | WARN | Before any research: the full reservoir would hold less than a tenth of an inch of the runoff from the project's square miles. The dam stands on a large river, or the area is in acres ([acres on record](guided_setup.md#acres-where-square-miles-belong)) |
| `intake.storage_order` | FAIL | Normal storage greater than max storage |
| `intake.pool_and_volumes` | SIGNOFF (INFO once you decided) | The normal pool on record cannot be right together with the normal and maximum storage: the lake would have to be deeper than its volume allows, or get narrower upward. A level from the lidar that fails this is not filled in. The sunny-day flood starts from that level ([the question](guided_setup.md#pool-level-and-storage)) |
| `intake.same_volumes` | SIGNOFF (INFO once you decided) | One number is on record for the normal and the maximum storage. Until you enter the real one OpenEAP works out the volume at the top of the dam from the lake's area |
| `intake.top_volume` | SIGNOFF (INFO once you decided) | The volume on record for the top of the dam cannot be right together with the normal pool: storage would have to grow with more than the 4.5th power of the depth, and no valley is that shape. Until you enter the real one the flood is computed with the volume that the lake's area gives ([the question](guided_setup.md#pool-level-and-storage)) |
| `intake.pool_and_spillway` | SIGNOFF (INFO once you decided) | The normal pool stands more than 1 ft above the crest of an open spillway, which cannot hold it there ([the question](guided_setup.md#pool-level-and-storage)) |
| `intake.mean_depth` | WARN | Storage and surface area that cannot both be right (unit errors) |
| `intake.stage_storage` / `_area` | WARN | No surveyed stage-storage curve; power-law fit used (through the normal pool and the top of the dam; with the usual third power when nobody gives the pool's level), and the lake's area that follows from it is more than 25% off the record |
| `intake.normal_pool_storage` | WARN | A supplied stage-storage table disagrees with the NID normal storage at the normal pool by more than 20%. Only noted where the table is the lidar's: its own sign-off says why |
| `intake.volume_at_top` | PASS / INFO / WARN | The water behind the dam with the pool at its top, against what the lidar shows ([how it is measured](guided_setup.md#the-reservoirs-volume-and-its-spillway-in-the-lidar)). WARN: the flood is computed with volumes more than 1.25 times off, or the dam's record is more than 1.5 times off while the flood is computed with the lidar's. INFO also where no record gives a volume to hold it against |
| `intake.way_out` | PASS / INFO / WARN | The project's spillways against the lowest way out of the reservoir in the lidar, around the dam's ends or through an opening in its crest, with a link to the place on an aerial photo. WARN: they all begin higher than it, or the channel there would let out more than three times what they do: the record often has only the pipe's discharge, and the design flood then stands too high behind the dam. INFO once you decided |
| `intake.outlet.*`, `intake.outlet_elev.*` | WARN / FAIL | Spillway data that were assumed or back-calculated ([where the crest comes from](guided_setup.md#the-reservoirs-volume-and-its-spillway-in-the-lidar)); crest outside streambed-to-crest |
| `intake.spillway_gates` | SIGNOFF (INFO once you decided) | Gates with their crest below the normal pool: that is their sill, and the models would let the lake run out over it before the flood comes ([pipes and gates](guided_setup.md#pool-level-and-storage)) |
| `intake.spillway_pipe` | SIGNOFF (INFO once you decided) | A spillway that is a pipe by its name and is entered by its length. As an open weir it lets out many times too much |
| `intake.spillway_vs_nid` | WARN | Modeled spillway capacity at the crest vs the NID max discharge |
| `intake.downstream_dams` | SIGNOFF | The other dams on the stream below, from research and from what you entered. Whether the list is right and complete needs a look at a map. Says so when their look-up failed |
| `intake.downstream_structures` | WARN / SIGNOFF / PASS | None listed; found automatically in the screening corridor (review them on a map and add what public data misses); or listed by the engineer |

## Hydrology

| Check | Status | What it catches |
|---|---|---|
| `hydrology.sdf_requirement` | SIGNOFF | SDF by hazard class (and size, where the state rule uses it) from a profile (the state's, e.g. NYSDEC, or the FEMA P-94 default) |
| `hydrology.atlas14` | FAIL | No table of rain depths for a design storm that needs one. It says what helps: NOAA's table as a file, or in Oregon and Washington, which the atlas does not cover, an NRCS storm type and the 24-hour rain |
| `hydrology.atlas14_monotonic` | FAIL | Corrupt or mis-parsed NOAA Atlas 14 table |
| `hydrology.atlas14_place` | WARN | The table of rain depths in the project is for a point more than 10 miles from the dam (further for a watershed over 25 square miles): the folder was copied, the dam's point changed, or NOAA's page was saved at the point where it opens |
| `hydrology.storm_depth` | SIGNOFF | A 24-hour rain that was typed in and that no table can check |
| `hydrology.curve_number` | WARN | CN outside 40 to 95 |
| `hydrology.pmp` / `pmp_vs_atlas14` / `pmp_source` | FAIL / WARN / SIGNOFF | No PMP and none readable from HMR-51 (west of 105°W, over 20,000 sq mi; INFO where a study gives the design flood's peak), PMP not above the 1000-yr depth, PMP/1000-yr ratio outside 1.5 to 5 (over 10 sq mi the PMP of 10 sq mi is held against the table, because the table has the rain at one place), no table to hold the PMP against, PMP source confirmation (the HMR-51 figures when OpenEAP read it) |
| `hydrology.sdf_peak` | SIGNOFF | The design flood's peak comes from a study. It names the flood that the rule asks for and OpenEAP's own peak, and points out when the two are more than 5 times apart |
| `hydrology.sdf_peak_reached` | WARN | The flood that the plan goes by is more than 3% off the study's peak, because of a ratio set by hand or another method in HEC-HMS. It names the ratio that would fit |
| `hydrology.large_watershed` | SIGNOFF | Over 20 sq mi without a study's peak: [one storm over the whole watershed](guided_setup.md#larger-rivers-the-peak-of-the-design-flood-from-a-study) is too simple there |
| `hydrology.pmp_caveat_*` | WARN | HMR-51 read in or at the edge of a stippled region (Sec 1.4.2, terrain effects not evaluated), beyond the last isohyet, or for a basin under 10 sq mi |
| `hydrology.pmp_vs_hmr51` | WARN | An entered PMP differs from HMR-51 at the dam by more than 10% |
| `hydrology.uh_volume` | WARN | Discretized unit hydrograph more than 2% off 1 inch |
| `hydrology.hms` | PASS / WARN | HEC-HMS results against OpenEAP's own SCS and level-pool calculation: WARN if the peak outflow differs by more than 10% or the pool by more than 1 ft, if HEC-HMS has not run, or if an input changed after the run |
| `hydrology.runoff_le_rain` | FAIL | Runoff greater than rainfall, before the ratio applied to the flood |
| `hydrology.mass_balance` | FAIL | Routing volume error over 1% |
| `hydrology.attenuation` | FAIL | Routed outflow peak above inflow peak (unstable routing) |
| `hydrology.overtopping` | WARN | The SDF overtops the dam; sets the hydrologic breach mode to overtopping |
| `hydrology.other_ways_out` | SIGNOFF | By the lidar the design flood also leaves the reservoir over a low place in its rim more than 500 ft from the dam, and that water doesn't come back to the stream near by. The models keep it behind the dam, and the ground on the other side is on no map |
| `hydrology.side_streams` | SIGNOFF / PASS / INFO, WARN when their look-up failed | Side streams below the dam (NHDPlus) given the design storm at the same time as the dam's watershed, scaled by the ratio of the design flood rule. PMF-based: each gets the HMR-51 PMP for the combined drainage area at its confluence, or the dam's own PMP where those maps do not reach; frequency-based: the dam's Atlas 14 point depth. Asks for design-flood runs with and without the breach, same side-stream inflows, to show what the breach adds. PASS if none found; INFO if research has not run |
| `hydrology.receiving_river.*` | WARN | The dam's stream joins a larger river. Up to 100 sq mi it gets the design storm like the other side streams, but its backwater can control depths at the confluence (carry it as its own reach or a stage boundary); over 100 sq mi it gets no flow, because the lidar already shows its water, and a flood on it at the same time would raise the water at its mouth |
| `hydrology.side_streams_lag_range` | WARN | Side streams over 19 sq mi: the NRCS lag equation was developed on watersheds up to 9.2 sq mi (upper limit perhaps 19 sq mi); check the lag with the velocity method or a calibrated HMS model |
| `hydrology.side_streams_short_length` | WARN | Side streams whose flow length is under half the NEH 630 eq. 15-5 length for their area (l = 209 A^0.6): short lag, high peak; check the longest flow path |
| `hydrology.flow_length` | PASS / WARN / SIGNOFF | The longest way of water in the dam's watershed, which sets the lag time, against what NEH 630 eq. 15-5 gives for its area (l = 209 A^0.6). WARN below half or above twice of that, SIGNOFF beyond three times. It says what the design flood would be with the usual length, and asks whether miles were typed instead of feet |
| `hydrology.lag_range` | WARN | The dam's lag comes from the NRCS lag equation on a basin over 19 sq mi |
| `hydrology.lag_curve_number` | INFO | The curve number lies under 50 or over 95, outside the range of the NRCS lag equation (NEH 630 Ch. 15, p. 15-6): the lag is worked out with 50 or 95, the runoff with the watershed's own number |
| `expert.*` | FAIL / WARN / SIGNOFF / INFO | What the [troubleshooter](troubleshooter.md) found in the HEC-HMS run: a flood that cannot be right although HEC-HMS finished. FAIL: wrong, until it is changed or kept for a reason. SIGNOFF: kept, with your reason. WARN: look at this |
| `hydrology.side_streams_not_modeled` | INFO | Side streams listed but not given a storm (under 0.1 sq mi, over 100 sq mi, beyond the largest 12, or basin data missing) |

## Breach

Per scenario (`sunny_day`, `sdf`) and per method: Froehlich 2008, Froehlich 1995, MacDonald & Langridge-Monopolis 1984 and Von Thun & Gillette 1990 for banks of earth and rock. They were made from failed embankments,
so a dam of concrete, masonry or timber gets the ranges of FERC and HEC instead (`agency_ranges`, [how](hec_models.md#dams-of-concrete-masonry-and-timber)):

| Check | Status | Limits (default) |
|---|---|---|
| `breach.*.width` | WARN | average width / dam height outside 2 to 4. Outside 1 to 5 (FERC 1987 via Wahl 1998) the message gives both widths, the formula's and the guide's, and asks for a reason |
| `breach.*.width`, dam of concrete or masonry | WARN / FAIL | average width / length of the dam over 0.5; an arch under 0.8; FAIL over 1. A timber crib dam: width / height outside 2 to 4 |
| `breach.*.z` | WARN | side slope 0.25 to 1.0 H:1V for engineered embankments; anything but upright sides at a dam of concrete, masonry or timber, except an arch |
| `breach.*.tf` | WARN | formation time outside 0.1 to 1.0 hr; over 4 hr no agency's guide covers it. Concrete and masonry 0.1 to 0.3 hr (FERC; HEC up to 0.5), an arch up to 0.1 hr, a timber crib 0.1 to 0.5 hr (FERC up to 1) |
| `breach.*.shape` | WARN | the formula's breach does not fit on the dam. Wider at the top than the dam is long: held to the dam's length. Narrower than its side slopes alone (a small reservoir behind a high dam): steeper sides, so that the bottom is a third of the average width |
| `breach.*.data` | WARN | the dam's height or the water behind it lies outside the failed dams the formula was made from (ranges from the HEC-RAS Hydraulic Reference Manual) |
| `breach.*.own.*` | FAIL / WARN | the same checks on the breach you entered on the HEC-RAS list, which then stands in for the formula's. FAIL if it is wider at the top than the dam is long |
| `breach.*.width_spread`, `tf_spread` | WARN | methods disagree by more than 2.5x (width) or 4x (time) |
| `breach.*.peak_vs_regression` | WARN | simulated peak (DAMBRK breach weir + level pool) vs median of Froehlich 1995a, MacDonald 1984 and USBR 1982 outside 0.5 to 2x. Outside 0.1 to 10x, the scatter of the formulas (Wahl 2004), it asks for a reason. A small reservoir behind a high dam falls below, because the formulas hardly see how little water there is |
| `breach.*.peak_vs_smpdbk` | WARN | in its place for a dam of concrete, masonry or timber: the simulated peak vs the National Weather Service's simplified dam break equation, outside 0.6 to 1.4x |
| `breach.*.selection` | SIGNOFF | PE approves the breach parameters used in HEC-RAS. For a dam of concrete, masonry or timber it also says what a narrower and a slower breach would give |
| `breach.sunny_day.level` | SIGNOFF / PASS | The level from which the dam fails on a sunny day, where the crest of the spillway would give more than 1.5 times the flood that comes from the normal pool. SIGNOFF until somebody has decided, PASS with both floods after that |
| `breach.dam_type` | FAIL | the dam is of an unusual kind (`other`): choose the kind that comes closest |
| `breach.cascade.<NID ID>` | SIGNOFF / FAIL | Breach parameters of another dam that fails too (Froehlich 2008, or the ranges of FERC and HEC for concrete, masonry and timber). FAIL: its height or storage is missing |

Range checks on methods that were not selected, or that your own values replace, are reported as INFO.

## Hydraulics (HEC-RAS results, from OpenEAP's runs or your own)

| Check | Status | What it catches |
|---|---|---|
| `hydraulics.results` | FAIL | HEC-RAS has not run, an input changed after the run, or results of your own can't be read. The file, the line and the column are named |
| `hydraulics.stale` | WARN | The results are older than a change in the inputs |
| `hydraulics.two_results` | WARN | The project takes its floods from a folder of yours (`ras_results_dir`), and OpenEAP has computed floods of its own too. The plan and the maps go by the folder. `openeap models project.yaml --own`, or the button on the page of HEC models, lets them go by OpenEAP's own |
| `hydraulics.volume_error` | PASS / WARN | Volume error over 1% in a run. For a 1D run with finite volumes OpenEAP adds up the water in the solver's own cells, because HEC-RAS's account names an error there that is none |
| `hydraulics.ws_error` | PASS / WARN | HEC-RAS went on to the next step while a water level was still more than 0.5 ft off: in over 2% of the steps in 1D (or by over 1 ft in any), and in 2D in over 2% of them without the three cells that stay off most often, because one or two at a steep bank can jump for hours while the flood around them stays the same. Read step by step, because the "Maximum WSEL Error" in HEC-RAS's summary leaves these cells out |
| `hydraulics.peak_twice` | PASS / INFO | The peak flow at the dam a second time, without HEC-RAS: from the reservoir's storage, the breach as HEC-RAS lets it grow, and the weir equation. Nothing holds the water back in it, so HEC-RAS may have less where the water below the dam stands high, but not more |
| `hydraulics.run_notes` | INFO | What OpenEAP adjusted: a wider mesh, a lower breach trigger |
| `hydraulics.crossings` | SIGNOFF / INFO | What stood at each road and railroad in the model and who gave its size. SIGNOFF where a size is a guess ("assumed") |
| `hydraulics.map_rule` | SIGNOFF / INFO | Which flood limits the EAP has to map for the dam's state and hazard class. SIGNOFF where the project lists its own |
| `expert.*` | FAIL / WARN / SIGNOFF / INFO | What the [troubleshooter](troubleshooter.md) found in the finished runs, one line for each problem with its numbers, HEC's page and the first way out. Its name says what it is about where there can be more than one of a kind, as in `expert.dam_overtopped.old_mill`. FAIL: the results are wrong, until that is changed or kept for a reason. SIGNOFF: kept, with your reason. `expert.checks` PASS: nothing is open |
| `hydraulics.synthetic` | WARN | Results flagged as synthetic |
| `hydraulics.scenario.*` | FAIL / WARN | Missing sunny-day or SDF breach run (FAIL) or no-breach run (WARN) |
| `hydraulics.*.arrival_order` | FAIL / WARN | The flood gets to a place more than 5 minutes sooner than to the one above it. WARN up to half an hour, which a pond above a closed road can explain, and in OpenEAP's own runs, which can't have a wrong clock |
| `hydraulics.*.attenuation` | WARN | Peak flow increasing more than 5% downstream, and by at least 1% of the flow at the dam, where no side stream of the model comes in and no other dam fails |
| `hydraulics.*.peak_vs_screening` | FAIL / WARN | RAS peak at the dam vs OpenEAP screening peak: FAIL outside 0.33 to 3x, WARN outside 0.7 to 1.3x. A low peak is never a FAIL where the water right below the dam rises to 60% of the reservoir's depth over the breach or more: it holds the flow back in HEC-RAS, and OpenEAP's own calculation lets it fall freely |
| `hydraulics.*.volume` | FAIL | Breach outflow volume more than storage plus inflow |
| `hydraulics.*.inundation_map` | FAIL | No inundation boundary |
| `hydraulics.structures_covered` | PASS / WARN | WARN for downstream locations without results |
| `hydraulics.structures_past_the_end` | INFO / WARN | Locations further down than the HEC-RAS model goes. INFO where `hydraulics.model_end` finds that it may end there, WARN where the flood goes on. The draft says so beside them |
| `hydraulics.incremental_consequence` | WARN | 2 ft or more incremental depth at a structure for a Low hazard dam |
| `hydraulics.bank_openings` | PASS / WARN | OpenEAP's own runs: the flow through the opening of each road and railroad bank against what an opening of its size can pass at critical flow, with the levels HEC-RAS gives above and below it. WARN over 1.2 times that, with how much higher the water above the bank would have to stand. HEC-RAS's 2D equations send much more through an opening that is narrower than two mesh cells. OpenEAP builds such an opening as a weir of its shape, unless “Water over a road” says otherwise |
| `hydraulics.model_end` | PASS / WARN | WARN if, at the last cross section of the model, the dam's failure still raises the design flood by more than 2 ft (1 ft near towns, where the flood is there within an hour, and where nobody knows who lives further down; `end_rise_ft` in project.yaml sets your own number), or if the sunny-day flood still raises the river by 1 ft or more. The page *Run and review* offers the longer run there with its length filled in, and looks further down the river first where that is needed (`openeap models <project file> --to-mile 21`). See [how far is far enough](hec_models.md). PASS where the model ends at a large river (more than 100 sq mi) and the failure brings at most 2.5 times that river's mean flow there, and where the river reaches the sea, one of the Great Lakes, or a lake or low ground that takes in the whole flood. Where the stream comes out into a tidal river: PASS if the failure brings at most 10 cfs there for every foot of the water's width, else WARN. WARN where the river ends on the national map in another way: a flood goes on from there, so look up the official sources again. INFO where the model holds its lower end at a level that you gave: the results can't show there whether the flood still matters |
| `hydraulics.flood_goes_on` | PASS / WARN | Only where a drawn flood ends beside the river although lower ground lies past the line, because the model ends there. The depth there and what the dam's failure adds (in a sunny-day failure all of it). WARN over 2 ft: people past that line are not on the maps |
| `hydraulics.fema_validation` | FAIL / WARN | FEMA's 100-yr flood in the model, dam intact, vs FEMA's levels. OpenEAP's own comparison (`openeap fema-check`): PASS where at least 80% of the sections are within 0.5 ft, else WARN; the text always names the largest difference and its place. WARN too where fewer than 5 of FEMA's sections say anything, or where the river in the model has changed since. An imported run, at lettered cross sections: the same, but FAIL where fewer than 80% match and one is off by more than 3 ft. WARN if FEMA data exist and nothing was compared |
| `hydraulics.validated` | INFO / PASS | Which [level](hec_models.md#the-three-levels-of-a-model) the model has (validated, on your own data, or screening), and whether an official source confirms the floods, in plain words, also at the sign-off of the model, in the draft EAP and on the maps. PASS only where the 100-yr no-breach run is within 0.5 ft of FEMA's 1% level at 80% or more of FEMA's cross sections in the model, at least five, and then for the river without a failure of the dam |
| `hydraulics.model_review` | SIGNOFF | PE confirms the RAS model was reviewed. It says how far OpenEAP's own models were from FEMA's levels so far. Another run, or other results of a model made elsewhere, ask again |
| `hydraulics.cascade` | PASS / WARN | Whether the runs include the cascade failures the engineer decided on (`cascade_dams` in `model.yaml`) |
| `hydraulics.cascade.<NID ID>` | INFO / WARN | What another dam did in OpenEAP's own HEC-RAS runs. WARN: it is taken to hold and the flood runs more than 0.5 ft over it; it is set to fail and no flood brings the water high enough; or it is set to fail and is not in the model (the lidar does not show it, no room, below the model's end) |

## EAP

| Check | Status | What it catches |
|---|---|---|
| `eap.contact.*` | FAIL / WARN | Missing or invalid phone (FAIL); placeholder 555-01xx number (WARN) |
| `eap.contact_link.*` | FAIL | Flowchart arrow to an unknown role |
| `eap.levels` | SIGNOFF | The reservoir levels at which each emergency level begins. Level 1 begins with the flow in an emergency spillway whose crest stands above the normal pool; where OpenEAP knows of none, halfway between the normal pool and Level 2 |
| `eap.flowchart.level*` | FAIL | A level with no contacts; Level 3 without 911 |
| `eap.provenance.*` | FAIL | Narrative with a number not found in the calculation record or inputs |
| `eap.sections` | FAIL | Missing FEMA P-64 basic element |
| `eap.map.*` | FAIL | No inundation map for a breach scenario |
| `eap.impacted_properties` | SIGNOFF / INFO, WARN when the look-up of the homes failed | The numbered list of properties the breach reaches, and dry homes that lose road access ([how they are judged](maps.md#impacted-properties-and-homes-that-lose-their-road)). INFO before HEC-RAS results (screening corridor), or when research has not fetched footprints and roads |
| `eap.access_roads` | WARN | No road network was fetched, so cut-off homes are not identified |
| `eap.parcels` | WARN / INFO | No tax parcels, so properties are grouped by address only: the state's service did not answer (asked again at each map build), or there is none and no county file was given |
| `eap.access_check` | WARN | Dry buildings on long driveways whose nearest road is flooded or cut off, dry buildings whose way out only touches the drawn edge of the flood, and those whose only dry way out crosses a small gap in the road data: check them on the imagery and record it in `mapping.access_checks` |
| `eap.impact_coverage` | WARN | The HEC-RAS limit runs outside the area where buildings were fetched, and fetching them again did not work |
| `eap.bridge_decks` | INFO | Footprints in the building data left out because they are the deck of a bridge, with their coordinates |
| `eap.impacts_vs_hazard_class` | WARN | The breach reaches homes below a dam classified Low hazard |
| `eap.cascade_contact.<NID ID>` | WARN | A dam mapped as failing too is not named in the notification contacts |
| `eap.upstream.*` | FAIL | Any upstream gate still closed |
| `eap.writer` | WARN | Only where the optional [EAP writer](eap_writer.md) has written texts: how many of them are in the plan, and which were left out because a check found something or their facts have changed. Each has to be read before the plan is approved |
| `eap.pe_approval` | SIGNOFF | PE approval of the complete draft. It ends when anything in the plan changes: a number, a phone number, a word |
