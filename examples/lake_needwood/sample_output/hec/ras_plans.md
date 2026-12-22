# HEC-RAS plans for Lake Needwood Dam (OpenEAP setup sheet)

Limits the EAP must map: Maryland Department of the Environment, Dam Safety Permits Division, high hazard (MDE Dam Safety, Instructions and Helpful Tips for Preparation of Emergency Action Plans).
Step 2b (p. 4): maps show the areas inundated in the "sunny day" and design storm events, with travel times of the leading edge and peak, peak water surface, incremental rise, peak discharge and duration at selected cross sections.


| Plan (scenario id) | Required on the maps | What to run |
|---|---|---|
| SDF breach (`sdf`) | yes | Dam breach during the spillway design flood: the SDF inflow hydrograph routed through the reservoir, the breach (OpenEAP breach stage) triggered at the peak pool, side streams at their coincident inflows. |
| Sunny-day breach (`sunny_day`) | yes | Fair-weather (sunny-day) piping breach at normal pool with base flow downstream; no storm. |
| SDF, dam intact (`sdf_no_breach`) | no (GIS files, arrival reference) | The same spillway design flood and side-stream inflows with the dam intact: spillway outflow only (hec/ras_sdf_outflow_dam_intact.csv, from out/sdf_routing.csv). Also the reference for arrival times (1 ft above this run's water surface, FEMA P-946 Section 11.3.2.5) and the incremental effect of the breach. |

Export for each plan (docs/ras_results_format.md):
- `inundation_<scenario id>.geojson`: the limit, the ground where the maximum depth is over 0.1 ft
  (RAS Mapper Depth (Max), exported as polygons in WGS84). OpenEAP drops separate ponds, closes dry gaps
  under 25 ft and fills small dry islands, and says so on the maps.
- `profiles.csv` and `structures.csv` rows for the plan. Arrival time is when the water is 1 ft above the
  dam-intact run's water surface (FEMA P-946 Section 11.3.2.5), measured from the start of the breach;
  OpenEAP rounds arrival and peak times to 5 minutes on the maps.
