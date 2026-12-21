# HEC-HMS setup for Lake Needwood Dam (OpenEAP)

## Basin model

| Element | Field | Value |
|---|---|---|
| Subbasin | Area | 12.8 sq mi |
| Subbasin | Loss Method | SCS Curve Number |
| Subbasin | Curve Number | 75 |
| Subbasin | Initial Abstraction | 0.67 in (0.2 S) |
| Subbasin | Transform Method | SCS Unit Hydrograph, Standard (PRF 484) |
| Subbasin | Lag Time | 120.0 min |
| Reservoir | Method | Outflow Structures, or Outflow Curve: Elevation-Storage-Discharge (table below) |
| Reservoir | Initial Condition | Elevation 11.54 ft |
| Reservoir | Dam Top | Elevation 65 ft, length 426 ft, coefficient 2.6 |

## Meteorologic model

Design storm: PMP 34.7 in, Atlas 14 balanced shape. Enter `hms_hyetograph.csv` as a precipitation gage (5-minute incremental depths) and use the Specified Hyetograph method.
Ratio applied to the flood hydrograph: 1 (PMF). Enter it as the Ratio in the Simulation Run when it is not 1; the regulator's percentages apply to the flow, not to the rainfall.

## Control specifications

Time interval 5 minutes; duration at least 48 hours.

## Expected results (OpenEAP screening)

- Peak inflow: 42,655 cfs
- Peak outflow: 39,631 cfs
- Peak pool: 67.82 ft (dam crest 65 ft)

Differences larger than about 10% in peak outflow usually mean a different lag, storage curve, or outlet rating.