# HEC-RAS results format

OpenEAP does not run HEC-RAS. After you run the breach plans, export these files into one folder and set `ras_results_dir` in `project.yaml`. The hydraulics gate reads and checks them.

Scenario ids: `sunny_day` (fair-weather breach), `sdf` (breach during the spillway design flood), `sdf_no_breach` (same flood, no breach; used for incremental consequences), and `q100_no_breach` (100-yr flood with no breach, compared with FEMA's effective 1% profile when the research stage found one; set `datum_offset_ft` so model elevations convert to NAVD88).

| File | Required | Columns / content |
|---|---|---|
| `model.yaml` | yes | `software` (e.g. `HEC-RAS 6.6`), `synthetic` (true/false), `notes` |
| `profiles.csv` | yes | `scenario, xs, river_mile, peak_flow_cfs, peak_wse_ft, max_depth_ft, arrival_hr, peak_hr` (one row per cross section per scenario; river mile 0 at the dam) |
| `structures.csv` | recommended | `structure, scenario, river_mile, max_depth_ft, arrival_hr, peak_hr` (names must match `downstream` in the project; `hec/ras_downstream_locations.geojson` has them as points to load as RAS Mapper reference points) |
| `hydrograph_<scenario>.csv` | recommended | `time_hr, flow_cfs` at the dam (enables the volume check) |
| `inundation_<scenario>.geojson` | yes for `sunny_day` and `sdf` | Inundation boundary from RAS Mapper, exported as WGS84 GeoJSON polygons |

Time convention: `arrival_hr` and `peak_hr` are hours after breach initiation. Arrival is when the flood wave first raises the water surface (OpenEAP does not impose a threshold; use your agency's, often 1 ft).

Checks applied (see `docs/validation_checks.md`): required scenarios present, arrival times increase downstream, peak flow does not grow downstream without a reason, RAS peak at the dam within a factor of the OpenEAP screening peak, breach outflow volume not more than storage plus inflow, inundation boundary present, every listed downstream location has results, incremental depth vs hazard class, and a PE sign-off on the model review.
