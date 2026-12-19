# Validation checks

Statuses: **PASS**, **WARN** (needs a sign-off), **FAIL** (blocks the stage), **SIGNOFF** (engineering judgment, needs a named engineer), **INFO** (context only). Numeric limits live in `src/openeap/config/gate_limits.yaml` with their sources; pass your own file with `--limits`.

A sign-off records the value it approved. If that value changes later (new input, new method), the approval no longer counts and the item is blocking again.

## Intake

| Check | Status when it trips | What it catches |
|---|---|---|
| `intake.hazard_class` | SIGNOFF (FAIL if Undetermined) | Hazard classification is always a PE decision (FEMA P-333) |
| `intake.coordinates` | FAIL | Location outside the U.S. (usually a missing minus sign on longitude) |
| `intake.storage_order` | FAIL | Normal storage greater than max storage |
| `intake.mean_depth` | WARN | Storage and surface area that cannot both be right (unit errors) |
| `intake.stage_storage` / `_area` | WARN | No surveyed stage-storage curve; power-law fit used |
| `intake.outlet.*` | WARN / FAIL | Spillway data that were assumed or back-calculated; crest outside streambed-to-crest |
| `intake.spillway_vs_nid` | WARN | Modeled spillway capacity at the crest vs the NID max discharge |
| `intake.downstream_dams` | SIGNOFF | Which nearby NID dams are actually downstream needs a map review |
| `intake.downstream_structures` | WARN | No downstream locations to report arrival times for |

## Hydrology

| Check | Status | What it catches |
|---|---|---|
| `hydrology.sdf_requirement` | SIGNOFF | SDF by hazard class from a profile (FEMA P-94 default or your state's) |
| `hydrology.atlas14_monotonic` | FAIL | Corrupt or mis-parsed NOAA Atlas 14 table |
| `hydrology.curve_number` | WARN | CN outside 40 to 95 |
| `hydrology.pmp` / `pmp_vs_atlas14` / `pmp_source` | FAIL / WARN / SIGNOFF | Missing PMP, PMP not above the 1000-yr depth, PMP/1000-yr ratio outside 1.5 to 5, PMP source confirmation |
| `hydrology.uh_volume` | WARN | Discretized unit hydrograph more than 2% off 1 inch |
| `hydrology.runoff_le_rain` | FAIL | Runoff greater than rainfall |
| `hydrology.mass_balance` | FAIL | Routing volume error over 1% |
| `hydrology.attenuation` | FAIL | Routed outflow peak above inflow peak (unstable routing) |
| `hydrology.overtopping` | WARN | The SDF overtops the dam; sets the hydrologic breach mode to overtopping |

## Breach

Per scenario (`sunny_day`, `sdf`) and per method (Froehlich 2008, Froehlich 1995, MacDonald & Langridge-Monopolis 1984, Von Thun & Gillette 1990):

| Check | Status | Limits (default) |
|---|---|---|
| `breach.*.width` | FAIL / WARN | average width / dam height: FAIL < 1 or > 5, WARN outside 2 to 4 (FERC 1987 via Wahl 1998) |
| `breach.*.z` | WARN | side slope 0.25 to 1.0 H:1V for engineered embankments |
| `breach.*.tf` | FAIL / WARN | formation time: FAIL < 0.05 or > 4 hr, WARN outside 0.1 to 1.0 hr |
| `breach.*.width_vs_crest` | FAIL | breach wider than the dam |
| `breach.*.bottom_width` | FAIL | negative bottom width |
| `breach.*.width_spread`, `tf_spread` | WARN | methods disagree by more than 2.5x (width) or 4x (time) |
| `breach.*.peak_vs_regression` | FAIL / WARN | simulated peak (DAMBRK breach weir + level pool) vs median of Froehlich 1995a, MacDonald 1984 and USBR 1982: FAIL outside 0.2 to 5x, WARN outside 0.5 to 2x |
| `breach.*.selection` | SIGNOFF | PE approves the breach parameters used in HEC-RAS |

Range checks on methods that were not selected are reported as INFO.

## Hydraulics (imported HEC-RAS results)

| Check | Status | What it catches |
|---|---|---|
| `hydraulics.results` | FAIL | No results imported |
| `hydraulics.synthetic` | WARN | Results flagged as synthetic |
| `hydraulics.scenario.*` | FAIL / WARN | Missing sunny-day or SDF breach run (FAIL) or no-breach run (WARN) |
| `hydraulics.*.arrival_order` | FAIL | Arrival time decreasing downstream |
| `hydraulics.*.attenuation` | WARN | Peak flow increasing more than 5% downstream |
| `hydraulics.*.peak_vs_screening` | FAIL / WARN | RAS peak at the dam vs OpenEAP screening peak: FAIL outside 0.33 to 3x, WARN outside 0.7 to 1.3x |
| `hydraulics.*.volume` | FAIL | Breach outflow volume more than storage plus inflow |
| `hydraulics.*.inundation_map` | FAIL | No inundation boundary |
| `hydraulics.structures_covered` | WARN | Downstream locations without results |
| `hydraulics.incremental_consequence` | WARN | 2 ft or more incremental depth at a structure for a Low hazard dam |
| `hydraulics.model_review` | SIGNOFF | PE confirms the RAS model was reviewed |

## EAP

| Check | Status | What it catches |
|---|---|---|
| `eap.contact.*` | FAIL / WARN | Missing or invalid phone (FAIL); placeholder 555-01xx number (WARN) |
| `eap.contact_link.*` | FAIL | Flowchart arrow to an unknown role |
| `eap.flowchart.level*` | FAIL | A level with no contacts; Level 3 without 911 |
| `eap.provenance.*` | FAIL | Narrative with a number not found in the calculation record or inputs |
| `eap.sections` | FAIL | Missing FEMA P-64 basic element |
| `eap.map.*` | FAIL | No inundation map for a breach scenario |
| `eap.upstream.*` | FAIL | Any upstream gate still closed |
| `eap.pe_approval` | SIGNOFF | PE approval of the complete draft |
