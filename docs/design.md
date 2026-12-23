# Design

## Why a pipeline and not a free-form agent

An EAP carries life-safety numbers: breach outflows, arrival times, inundation limits. A language model that is free to compute or restate those numbers is a liability. OpenEAP therefore splits the work:

| Layer | Does | Does not |
|---|---|---|
| Claude research agent (`research/agent.py`) | Searches and reads official and authoritative sources, records facts with links and verbatim quotes, proposes project updates | Cite a page it did not open, change project.yaml, or pick between conflicting sources |
| Deterministic Python (`research/collect.py`, `hydrology.py`, `breach.py`, `pipeline.py`) | All calculations, each written to the calculation record with method and reference | Make judgment calls |
| Validation gates (`gates/`) | Compare every key value to published ranges and internal consistency checks; block the next stage on FAIL | Approve anything |
| Engineer (CLI `review`, web UI) | Sign off WARN and SIGNOFF items by name; sign-offs are stored in `signoffs.yaml` | |
| Claude agent (`agent.py`) | Drives the stages, explains findings and evidence, asks for sign-offs, writes plain-language narrative | Record sign-offs, skip a closed gate, or introduce a number (the provenance check fails the EAP gate) |

## Data flow

```mermaid
flowchart LR
  WEB[Web: state records, reports, surveys] --> R[Research gate]
  OFF[NID, USGS NLDI, 3DEP, FEMA NFHL] --> R
  R --> I[Intake gate]
  NID[NID API] --> I
  A14[NOAA Atlas 14] --> H[Hydrology gate]
  PMP[HMR-51 maps, bundled; or state PMP study] --> H
  I --> H --> B[Breach gate]
  H --> HMS[HEC-HMS, run by OpenEAP]
  HMS --> B
  B --> RAS[HEC-RAS, run by OpenEAP with the HMS flows]
  PE2((Engineer reviews every variable)) --> HMS & RAS
  RAS --> Y[Hydraulics gate]
  B --> Y --> E[EAP gate]
  E --> DOCX[Draft EAP .docx/.md]
  PE((PE sign-offs)) --> I & H & B & Y & E
```

## Claude integration

- Messages API, manual tool loop (`client.beta.messages.create`) so each sign-off is a real human pause.
- Default model `claude-opus-5-5` with adaptive thinking and `effort: high`; server-side refusal fallback (`fallbacks: "default"`) is on, and a `refusal` stop reason ends the run cleanly.
- Tools are strict JSON schemas. The system prompt and tools are cached (`cache_control`).
- Credentials: `ant auth login`, or set `ANTHROPIC_API_KEY`.

## Screening hydraulics

`breach.simulate_breach` is a level-pool reservoir draining through a linearly growing trapezoidal breach (NWS DAMBRK breach weir equation). It gives an independent peak outflow for the breach gate and for checking HEC-RAS. It is not a substitute for unsteady routing.

## HEC-HMS and HEC-RAS

`hec/settings.py` and `hec/ras_settings.py` list every variable with a suggested value and the reason; what the engineer changes is kept in `project.yaml` under `models:`. `hec/hms_model.py` and `hec/ras_model.py` write the native files, run the installed program and read its results. Each run stores a fingerprint of its inputs, so results that no longer match the project are reported as out of date. See [HEC-HMS and HEC-RAS](hec_models.md).

## Extending

- State rules: copy `state_template` in `config/hazard_profiles.yaml`, list the state under `states:` so the guided setup picks it, and use `size:` with `small`/`large` entries where the rule depends on dam size (see `new_york`).
- Agency breach limits: copy `config/gate_limits.yaml` and pass `--limits`.
- Map imagery for a state: add its ArcGIS ImageServer or MapServer to `config/imagery.yaml`; parcels: add its
  parcel layer and download page to `config/parcels.yaml` (see [maps](maps.md)).
- New checks: add to the stage function in `pipeline.py`; every check needs an id, a status, a plain-language message and a reference.
