# HEC-RAS results format

OpenEAP builds and runs HEC-RAS itself and writes these files to `out/hec/ras/results` (see [HEC-HMS and HEC-RAS](hec_models.md)). You need this page only to use a HEC-RAS model of your own: run the breach plans, export these files into one folder and set `ras_results_dir` in `project.yaml`. The hydraulics gate reads and checks them the same way.

Scenario ids: `sunny_day` (fair-weather breach), `sdf` (breach during the spillway design flood), `sdf_no_breach` (same flood, dam intact; the arrival-time reference and the incremental consequences), and `q100_no_breach` (100-yr flood with no breach, compared with FEMA's effective 1% profile when the research stage found one; set `datum_offset_ft` so model elevations convert to NAVD88).

| File | Required | Columns / content |
|---|---|---|
| `model.yaml` | yes | `software` (e.g. `HEC-RAS 6.6`), `synthetic` (true/false), `notes`; `cascade_dams` (list of NID IDs) when the runs include the failure of other dams |
| `profiles.csv` | yes | `scenario, xs, river_mile, peak_flow_cfs, peak_wse_ft, max_depth_ft, arrival_hr, peak_hr` (one row per cross section per scenario; river mile 0 at the dam); optional `duration_hr`, how long the water stays 1 ft up |
| `structures.csv` | recommended | `structure, scenario, river_mile, max_depth_ft, arrival_hr, peak_hr` (names must match `downstream` in the project; `hec/ras_downstream_locations.geojson` has them as points to load as RAS Mapper reference points) |
| `hydrograph_<scenario>.csv` | recommended | `time_hr, flow_cfs` at the dam (enables the volume check) |
| `inundation_<scenario>.geojson` | yes for every limit the regulator's rule requires (`hec/ras_plans.md` lists them; NY Class C: `sdf`, `sunny_day` and `sdf_no_breach`) | The limit: the ground where RAS Mapper's Depth (Max) is over 0.1 ft, exported as WGS84 GeoJSON polygons. OpenEAP draws it as one clear line and says in the map notes what it added and left out (docs/maps.md, "A clean flood line") |
| `goes_on_<scenario>.geojson` | no | Lines along the limit where the model ends and the flood goes on past it: `depth_ft`, `rise_ft` (what the dam's failure adds, empty for a fair-weather breach), `length_ft`, `river_mile`. OpenEAP writes it for its own runs; the maps dash the limit there |

Time convention: `arrival_hr` and `peak_hr` are hours after breach initiation. Arrival is when the water is 1 ft above the dam-intact run's water surface (FEMA P-946, Section 11.3.2.5), or your agency's threshold. The maps round both to 5 minutes (h:mm).

Checks applied (see `docs/validation_checks.md`): required scenarios present, arrival times increase downstream, peak flow does not grow downstream without a reason, RAS peak at the dam within a factor of the OpenEAP screening peak, breach outflow volume not more than storage plus inflow, inundation boundary present, every listed downstream location has results, incremental depth vs hazard class, and a PE sign-off on the model review.
