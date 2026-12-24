# Validation checks

Statuses: **PASS**, **WARN** (needs a sign-off), **FAIL** (blocks the stage), **SIGNOFF** (engineering judgment, needs a named engineer), **INFO** (context only). Numeric limits live in `src/openeap/config/gate_limits.yaml` with their sources; pass your own file with `--limits`.

A sign-off records the value it approved. If that value changes later (new input, new method), the approval no longer counts and the item is blocking again.

## Research

Facts live in `research/facts.json`. Each has a source, a link, a retrieval date and either a method (official services) or a verbatim quote (web pages, checked against the text of the page Claude fetched).

| Check | Status | What it catches |
|---|---|---|
| `research.not_run` | WARN | No research log; inputs are unverified (sign off to proceed on manual data) |
| `research.provenance` | FAIL | A fact without a link and date |
| `research.gaps` | WARN | An official service failed; the gap is listed |
| `research.drainage_area` | WARN | Project drainage area vs NID and NHDPlus basin, more than 10% apart |
| `research.height` | WARN | Project height vs NID, more than 5 ft apart |
| `research.lidar_crest` | WARN | Lidar samples at the NID point do not look like a dam (a slope, a 'crest' below the toe or the pool): no lidar crest, low point or datum offset |
| `research.height_lower_bound` | WARN | Lidar crest minus the lowest surface downstream exceeds the project height, or falls short of it by more than 30% and 6 ft (the height on paper may count the part below the ground). Lidar sees the tailwater water surface, not the streambed or foundation, so this is only a lower bound; lidar never sets the height |
| `research.auto.<input>` | SIGNOFF / INFO | An input the guided setup filled in automatically from official data (datum offset, normal pool and curve number are sign-offs; length, slope and downstream dams are listed), or a default for one of those. Reviewed here instead of being asked in setup |
| `research.normal_pool` | WARN | Project normal pool (or, if none is given, the pool implied by the storage curve) vs the lidar pool on the flight date, tied to the project datum through the dam crest, more than 3 ft apart; often a wrong storage curve |
| `research.crest_low_point` | WARN | Lidar crest profile has a point more than 1 ft below the crest: a spillway or a low spot where overtopping starts |
| `research.upstream_dams` | INFO | Dams upstream on the mainstem; each is screened below (SIGNOFF with research from before v0.10) |
| `research.cascade.<NID ID>` | WARN / SIGNOFF / INFO | Another sizeable dam on the river. WARN: the breach flood would likely overtop it (or its reservoir would swell the flood) and nobody has decided yet whether it fails too; or it has no usable NID record. SIGNOFF: the engineer's yes or no. INFO: it passes the flood and is taken to hold |
| `research.cascade_small` | INFO | Dams under 25 ft and 50 ac-ft, left out of the screen (33 CFR 222.6, App. D, Table 1) |
| `research.cascade_corridor` | WARN | The screening corridor was computed with other cascade decisions than the project has now |
| `research.downstream_dams` | WARN | Dams on the downstream flow path differ from the project list |
| `research.stream_into_hill` | SIGNOFF | The stream on the national map runs into a hill: it sinks into a cave, goes through a tunnel, or was moved after the map was made. The flood's way ends at the foot of the hill, and the valley above it fills like a lake. Look on a topographic map whether the valley has another way out ([where the model ends](hec_models.md)) |
| `research.fema_study` | PASS / WARN | FEMA effective study and lettered cross sections found, or none (validate with gages instead) |
| `research.storage_survey` | SIGNOFF / WARN | A reservoir survey was found (update the curve?), or none for an old dam |
| `research.pmp_study` | INFO | No state or site-specific PMP study recorded for a dam whose design flood is PMF-based (HMR-51 is used) |
| `research.web_facts` | SIGNOFF | Review the facts Claude found on the web before they are used |
| `research.update.*` | SIGNOFF | A proposed change to project.yaml; `openeap apply-research` applies approved ones |

## Intake

| Check | Status when it trips | What it catches |
|---|---|---|
| `intake.hazard_class` | SIGNOFF (FAIL if Undetermined) | Hazard classification is always a PE decision (FEMA P-333) |
| `intake.coordinates` | FAIL | Location outside the U.S. (usually a missing minus sign on longitude) |
| `intake.dam_place` | PASS / INFO / WARN | Where the dam stands against the crest that the lidar shows ([which place is the dam](guided_setup.md#which-place-is-the-dam)). WARN: the point lies more than 150 ft from it and nobody has decided, or the research looked everything up at another place than the project has now. INFO: the engineer keeps the point given, or the lidar shows no clear crest |
| `intake.normal_pool_assumed` | SIGNOFF | Nothing gives the normal pool or the normal storage, or the record gives one number for the normal and the maximum storage, so the pool is assumed at the crest of the lowest spillway. The sunny-day failure starts from it |
| `intake.demo_data` | WARN | The project is flagged as a demonstration: some inputs are assumed |
| `intake.storage_order` | FAIL | Normal storage greater than max storage |
| `intake.pool_and_volumes` | SIGNOFF (INFO once you decided) | The normal pool on record cannot be right together with the normal and maximum storage: the lake would have to be deeper than its volume allows, or get narrower upward. The sunny-day flood starts from that level ([the question](guided_setup.md#pool-level-and-storage)) |
| `intake.same_volumes` | SIGNOFF (INFO once you decided) | One number is on record for the normal and the maximum storage. Until you enter the real one OpenEAP works out the volume at the top of the dam from the lake's area |
| `intake.pool_and_spillway` | SIGNOFF (INFO once you decided) | The normal pool stands more than 1 ft above the crest of an open spillway, which cannot hold it there ([the question](guided_setup.md#pool-level-and-storage)) |
| `intake.mean_depth` | WARN | Storage and surface area that cannot both be right (unit errors) |
| `intake.stage_storage` / `_area` | WARN | No surveyed stage-storage curve; power-law fit used (through the normal pool and top of dam when the normal pool is known), and its implied surface area is more than 25% off |
| `intake.normal_pool_storage` | WARN | A supplied stage-storage table disagrees with the NID normal storage at the normal pool by more than 20% |
| `intake.outlet.*`, `intake.outlet_elev.*` | WARN / FAIL | Spillway data that were assumed or back-calculated; crest outside streambed-to-crest |
| `intake.spillway_vs_nid` | WARN | Modeled spillway capacity at the crest vs the NID max discharge |
| `intake.downstream_dams` | SIGNOFF | Which nearby NID dams are actually downstream needs a map review |
| `intake.downstream_structures` | WARN / SIGNOFF / PASS | None listed; found automatically in the screening corridor (review them on a map and add what public data misses); or listed by the engineer |

## Hydrology

| Check | Status | What it catches |
|---|---|---|
| `hydrology.sdf_requirement` | SIGNOFF | SDF by hazard class (and size, where the state rule uses it) from a profile (the state's, e.g. NYSDEC, or the FEMA P-94 default) |
| `hydrology.atlas14_monotonic` | FAIL | Corrupt or mis-parsed NOAA Atlas 14 table |
| `hydrology.curve_number` | WARN | CN outside 40 to 95 |
| `hydrology.pmp` / `pmp_vs_atlas14` / `pmp_source` | FAIL / WARN / SIGNOFF | No PMP and none readable from HMR-51 (west of 105°W, over 20,000 sq mi), PMP not above the 1000-yr depth, PMP/1000-yr ratio outside 1.5 to 5, PMP source confirmation (the HMR-51 figures when OpenEAP read it) |
| `hydrology.pmp_caveat_*` | WARN | HMR-51 read in or at the edge of a stippled region (Sec 1.4.2, terrain effects not evaluated), beyond the last isohyet, or for a basin under 10 sq mi |
| `hydrology.pmp_vs_hmr51` | WARN | An entered PMP differs from HMR-51 at the dam by more than 10% |
| `hydrology.uh_volume` | WARN | Discretized unit hydrograph more than 2% off 1 inch |
| `hydrology.hms` | PASS / WARN | HEC-HMS results against OpenEAP's own SCS and level-pool calculation: WARN if the peak outflow differs by more than 10% or the pool by more than 1 ft, if HEC-HMS has not run, or if an input changed after the run |
| `hydrology.runoff_le_rain` | FAIL | Runoff greater than rainfall |
| `hydrology.mass_balance` | FAIL | Routing volume error over 1% |
| `hydrology.attenuation` | FAIL | Routed outflow peak above inflow peak (unstable routing) |
| `hydrology.overtopping` | WARN | The SDF overtops the dam; sets the hydrologic breach mode to overtopping |
| `hydrology.side_streams` | SIGNOFF / PASS / INFO | Side streams below the dam (NHDPlus) given the design storm at the same time as the dam's watershed, scaled by the same ratio. PMF-based: each gets the HMR-51 PMP for the combined drainage area at its confluence; frequency-based: the dam's Atlas 14 point depth. Asks for design-flood runs with and without the breach, same side-stream inflows, to show what the breach adds. PASS if none found; INFO if research has not run |
| `hydrology.receiving_river.*` | WARN | The dam's stream joins a larger river. Up to 100 sq mi it gets the design storm like the other side streams, but its backwater can control depths at the confluence (carry it as its own reach or a stage boundary); over 100 sq mi it gets no flow, because the lidar already shows its water, and a flood on it at the same time would raise the water at its mouth |
| `hydrology.side_streams_lag_range` | WARN | Side streams over 19 sq mi: the NRCS lag equation was developed on watersheds up to 9.2 sq mi (upper limit perhaps 19 sq mi); check the lag with the velocity method or a calibrated HMS model |
| `hydrology.side_streams_short_length` | WARN | Side streams whose flow length is under half the NEH 630 eq. 15-5 length for their area (l = 209 A^0.6): short lag, high peak; check the longest flow path |
| `hydrology.lag_range` | WARN | The dam's lag comes from the NRCS lag equation on a basin over 19 sq mi |
| `expert.*` | FAIL / WARN / SIGNOFF / INFO | What the [troubleshooter](troubleshooter.md) found in the HEC-HMS run: a flood that cannot be right although HEC-HMS finished. FAIL: wrong, until it is changed or kept for a reason. SIGNOFF: kept, with your reason. WARN: look at this |
| `hydrology.side_streams_not_modeled` | INFO | Side streams listed but not given a storm (under 0.1 sq mi, over 100 sq mi, beyond the largest 12, or basin data missing) |

## Breach

Embankment dams only: `breach.dam_type` stops with FAIL for a concrete, masonry or timber dam, because the four methods below were made from failed embankments.

Per scenario (`sunny_day`, `sdf`) and per method (Froehlich 2008, Froehlich 1995, MacDonald & Langridge-Monopolis 1984, Von Thun & Gillette 1990):

| Check | Status | Limits (default) |
|---|---|---|
| `breach.*.width` | WARN | average width / dam height outside 2 to 4. Outside 1 to 5 (FERC 1987 via Wahl 1998) the message gives both widths, the formula's and the guide's, and asks for a reason |
| `breach.*.z` | WARN | side slope 0.25 to 1.0 H:1V for engineered embankments |
| `breach.*.tf` | WARN | formation time outside 0.1 to 1.0 hr; over 4 hr no agency's guide covers it |
| `breach.*.shape` | WARN | the formula's breach does not fit on the dam. Wider at the top than the dam is long: held to the dam's length. Narrower than its side slopes alone (a small reservoir behind a high dam): steeper sides, so that the bottom is a third of the average width |
| `breach.*.data` | WARN | the dam's height or the water behind it lies outside the failed dams the formula was made from (ranges from the HEC-RAS Hydraulic Reference Manual) |
| `breach.*.own.*` | FAIL / WARN | the same checks on the breach you entered on the HEC-RAS list, which then stands in for the formula's. FAIL if it is wider at the top than the dam is long |
| `breach.*.width_spread`, `tf_spread` | WARN | methods disagree by more than 2.5x (width) or 4x (time) |
| `breach.*.peak_vs_regression` | WARN | simulated peak (DAMBRK breach weir + level pool) vs median of Froehlich 1995a, MacDonald 1984 and USBR 1982 outside 0.5 to 2x. Outside 0.1 to 10x, the scatter of the formulas (Wahl 2004), it asks for a reason. A small reservoir behind a high dam falls below, because the formulas hardly see how little water there is |
| `breach.*.selection` | SIGNOFF | PE approves the breach parameters used in HEC-RAS |
| `breach.cascade.<NID ID>` | SIGNOFF / FAIL | Breach parameters of another dam that fails too (Froehlich 2008, or FERC Ch. 2 App. II-A Table 1 for concrete, masonry and timber). FAIL: its height or storage is missing |

Range checks on methods that were not selected, or that your own values replace, are reported as INFO.

## Hydraulics (HEC-RAS results, from OpenEAP's runs or your own)

| Check | Status | What it catches |
|---|---|---|
| `hydraulics.results` | FAIL | HEC-RAS has not run, or an input changed after the run |
| `hydraulics.stale` | WARN | The results are older than a change in the inputs |
| `hydraulics.volume_error` | PASS / WARN | Volume error over 1% in a run. For a 1D run with finite volumes OpenEAP adds up the water in the solver's own cells, because HEC-RAS's account names an error there that is none |
| `hydraulics.ws_error` | PASS / WARN | Largest water surface error at a time step over 0.5 ft |
| `hydraulics.peak_twice` | PASS / INFO | The peak flow at the dam a second time, without HEC-RAS: from the reservoir's storage, the breach as HEC-RAS lets it grow, and the weir equation. Nothing holds the water back in it, so HEC-RAS may have less where the water below the dam stands high, but not more |
| `hydraulics.run_notes` | INFO | What OpenEAP adjusted: a wider mesh, a lower breach trigger |
| `hydraulics.crossings` | SIGNOFF / INFO | What stood at each road and railroad in the model and who gave its size. SIGNOFF where a size is a guess ("assumed") |
| `hydraulics.map_rule` | SIGNOFF / INFO | Which flood limits the EAP has to map for the dam's state and hazard class. SIGNOFF where the project lists its own |
| `expert.*` | FAIL / WARN / SIGNOFF / INFO | What the [troubleshooter](troubleshooter.md) found in the finished runs, one line for each problem with its numbers, HEC's page and the first way out. FAIL: the results are wrong, until that is changed or kept for a reason. SIGNOFF: kept, with your reason. `expert.checks` PASS: nothing is open |
| `hydraulics.synthetic` | WARN | Results flagged as synthetic |
| `hydraulics.scenario.*` | FAIL / WARN | Missing sunny-day or SDF breach run (FAIL) or no-breach run (WARN) |
| `hydraulics.*.arrival_order` | FAIL | Arrival time decreasing downstream |
| `hydraulics.*.attenuation` | WARN | Peak flow increasing more than 5% downstream where no side stream of the model comes in |
| `hydraulics.*.peak_vs_screening` | FAIL / WARN | RAS peak at the dam vs OpenEAP screening peak: FAIL outside 0.33 to 3x, WARN outside 0.7 to 1.3x |
| `hydraulics.*.volume` | FAIL | Breach outflow volume more than storage plus inflow |
| `hydraulics.*.inundation_map` | FAIL | No inundation boundary |
| `hydraulics.structures_covered` | WARN | Downstream locations without results |
| `hydraulics.incremental_consequence` | WARN | 2 ft or more incremental depth at a structure for a Low hazard dam |
| `hydraulics.bank_openings` | PASS / WARN | OpenEAP's own runs: the flow through the opening of each road and railroad bank against what an opening of its size can pass at critical flow, with the levels HEC-RAS gives above and below it. WARN over 1.2 times that, with how much higher the water above the bank would have to stand. A 2D mesh with cells wider than the opening can send much more through |
| `hydraulics.model_end` | PASS / WARN | WARN if, at the downstream end of the model, the breach still raises the design flood by more than 2 ft or the sunny-day flood still raises the river by 1 ft: model more of the river (`reach_mi` in project.yaml). PASS where the model ends at a large river (more than 100 sq mi) and the failure brings at most 2.5 times that river's mean flow there |
| `hydraulics.flood_goes_on` | PASS / WARN | Only where a drawn flood ends beside the river although lower ground lies past the line, because the model ends there. The depth there and what the dam's failure adds (in a sunny-day failure all of it). WARN over 2 ft: people past that line are not on the maps |
| `hydraulics.fema_validation` | FAIL / WARN | 100-yr no-breach run vs FEMA effective 1% WSEL at lettered cross sections: WARN over 1 ft, FAIL over 3 ft; WARN if FEMA data exist but no 100-yr run was imported |
| `hydraulics.model_review` | SIGNOFF | PE confirms the RAS model was reviewed |
| `hydraulics.cascade` | PASS / WARN | Whether the imported runs include the cascade failures the engineer decided on (`cascade_dams` in `model.yaml`) |

## EAP

| Check | Status | What it catches |
|---|---|---|
| `eap.contact.*` | FAIL / WARN | Missing or invalid phone (FAIL); placeholder 555-01xx number (WARN) |
| `eap.contact_link.*` | FAIL | Flowchart arrow to an unknown role |
| `eap.flowchart.level*` | FAIL | A level with no contacts; Level 3 without 911 |
| `eap.provenance.*` | FAIL | Narrative with a number not found in the calculation record or inputs |
| `eap.sections` | FAIL | Missing FEMA P-64 basic element |
| `eap.map.*` | FAIL | No inundation map for a breach scenario |
| `eap.impacted_properties` | SIGNOFF / INFO | The numbered list of properties the breach reaches, and dry homes that lose road access ([how they are judged](maps.md#impacted-properties-and-homes-that-lose-their-road)). INFO before HEC-RAS results (screening corridor), or when research has not fetched footprints and roads |
| `eap.access_roads` | WARN | No road network was fetched, so cut-off homes are not identified |
| `eap.parcels` | WARN / INFO | No tax parcels, so properties are grouped by address only: the state's service did not answer (asked again at each map build), or there is none and no county file was given |
| `eap.access_check` | WARN | Dry buildings on long driveways whose nearest road is flooded or cut off, dry buildings whose way out only touches the drawn edge of the flood, and those whose only dry way out crosses a small gap in the road data: check them on the imagery and record it in `mapping.access_checks` |
| `eap.impact_coverage` | WARN | The HEC-RAS limit runs outside the area where buildings were fetched, and fetching them again did not work |
| `eap.bridge_decks` | INFO | Footprints in the building data left out because they are the deck of a bridge, with their coordinates |
| `eap.impacts_vs_hazard_class` | WARN | The breach reaches homes below a dam classified Low hazard |
| `eap.cascade_contact.<NID ID>` | WARN | A dam mapped as failing too is not named in the notification contacts |
| `eap.upstream.*` | FAIL | Any upstream gate still closed |
| `eap.pe_approval` | SIGNOFF | PE approval of the complete draft |
