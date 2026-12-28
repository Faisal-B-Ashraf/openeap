# HEC-RAS breach data for Lake Needwood Dam (OpenEAP setup sheet)

Enter these in Plan Data > Dam Breach > Breach Data (User Entered Data, Linear progression).
Elevations are on the project datum; convert to the RAS terrain datum before entry.

## Scenario: Sunny-day (fair weather) piping failure at normal pool

| RAS field | Value |
|---|---|
| Breach Method | User Entered Data |
| Center Station | (dam centerline at the maximum section; set from geometry) |
| Final Bottom Width | 34.6 ft |
| Final Bottom Elevation | 0 ft |
| Left Side Slope | 0.7 |
| Right Side Slope | 0.7 |
| Breach Weir Coef | 2.6 (overtopping) / 3.0 (piping), adjust per RAS manual |
| Full Formation Time | 0.24 hr |
| Failure Mode | Piping |
| Piping Coefficient | 0.5 |
| Initial Piping Elev | 14.3 ft |
| Trigger | WS Elev = 28.63 ft |
| Breach Progression | Linear |

Method: Froehlich (2008). Screening peak outflow 19,275 cfs at 0.24 hr after breach initiation (use to check the RAS result).

## Scenario: Hydrologic overtopping failure during the SDF

| RAS field | Value |
|---|---|
| Breach Method | User Entered Data |
| Center Station | (dam centerline at the maximum section; set from geometry) |
| Final Bottom Width | 178.3 ft |
| Final Bottom Elevation | 0 ft |
| Left Side Slope | 1.0 |
| Right Side Slope | 1.0 |
| Breach Weir Coef | 2.6 (overtopping) / 3.0 (piping), adjust per RAS manual |
| Full Formation Time | 0.87 hr |
| Failure Mode | Overtop |
| Trigger | WS Elev = 66.86 ft |
| Breach Progression | Linear |

Method: Froehlich (2008). Screening peak outflow 223,828 cfs at 0.87 hr after breach initiation (use to check the RAS result).
