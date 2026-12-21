# Guided setup

`openeap setup` (terminal) and the **Guided setup** page of `openeap ui` walk an engineer through
every input OpenEAP needs. You don't have to know the program's file format or which inputs matter.
It works the way an experienced reviewer would: it says what it needs, why, where it goes, where
engineers usually find it, and what it will do if you don't have it.

No AI is needed for any of this. The list of inputs, the order, the checks and the fallbacks are
data in [`src/openeap/config/requirements.yaml`](../src/openeap/config/requirements.yaml), which you can
edit (add a state-specific input, tighten a range, change a fallback).

## How it decides what to ask

For each input in the catalog, OpenEAP works out a status:

| Status | Meaning | Asked? |
|---|---|---|
| ✅ done | Provided, with a recorded source | No |
| 💡 suggested | Not provided, but the official-source research found it | Yes: use it, type another value, or skip |
| ⚠️ conflict | An official source disagrees with your value (beyond a tolerance) | Yes: choose which governs |
| ❔ confirm | OpenEAP filled it in (a default, or a value with no recorded source) | Yes: keep or replace |
| ❔ pending | Not provided; OpenEAP can assume a value you confirm once | Yes |
| ❌ missing | Not provided and nothing can stand in for it | Yes; a required one blocks the run |
| 🟡 assumed | You accepted OpenEAP's assumption; the gate report flags it | No |
| 🧮 will compute | OpenEAP calculates it from other inputs | No |
| 🌐 will fetch | OpenEAP downloads it from an official source on the first run | No |

Required and recommended inputs are asked in order (dam, reservoir, spillways, watershed and rainfall,
breach, downstream, contacts, hydraulic results, cover page). The page shows which stage the pipeline
would stop at and what is still blocking it.

## For each input, four ways to answer

1. **From official sources**: values the research found (NID, USGS NLDI, 3DEP lidar, FEMA NFHL), each
   with its link. Lidar only offers what it can see: dry ground and water surfaces. It never offers a dam height
   (the streambed under the tailwater and the foundation are invisible to it); it ties the project datum to NAVD88
   through the dam crest and gives the pool on the flight date. Run research from the page or `openeap research`.
2. **Type it**: with a plausible-range check and a place to say where it came from.
3. **Upload a file**: the readers recognise common column names and units:

   | File | What OpenEAP does with it |
   |---|---|
   | Stage-storage table (CSV/Excel) | Reads elevation and storage; converts m, m³, ft³, million gallons |
   | Stage-area table | Integrates storage with the conic method `dV = dh/3 (A1 + A2 + sqrt(A1 A2))` |
   | Spillways | Name, crest, length, C (3.0 if missing, with a note) |
   | Downstream locations | Name, type, latitude, longitude (fixes a missing minus sign), river mile |
   | Contacts | Role, organization, phone, levels (e.g. `1;2;3`), who they notify |
   | NOAA Atlas 14 CSV | Checks it parses, saves it in `inputs/` |
   | HEC-RAS results (zip) | Checks the OpenEAP results format, saves it in `ras_results/` |

4. **I don't have it**: shows exactly what OpenEAP will assume, calculate or download instead, and
   which gate check will flag it, e.g. "CN 75, flagged in the hydrology gate", or "lag time from the
   SCS lag equation using the hydraulic length (USGS NLDI) and land slope (3DEP lidar)".

Every answer is saved in `project.yaml` under `input_sources`, and the draft EAP lists them in Appendix E.

## Optional AI helper

An AI helper adds two things: it **reads documents** (inspection reports, design reports, drawing notes,
state letters) and pulls out input values, and it **answers questions** ("where do I find the PMP?")
and picks values out of what you type. Choose one:

- **A local open-source model through [Ollama](https://ollama.com)**: install Ollama, `ollama pull qwen3`
  (or any model you prefer), then pick it in the UI or run `openeap setup --ai ollama`. Nothing leaves
  your computer. Set `OLLAMA_HOST` if it runs elsewhere and `OPENEAP_OLLAMA_MODEL` to choose a model.
- **Claude**: `pip install "openeap[agent]"`, `ant auth login` (or set `ANTHROPIC_API_KEY`), then pick
  Claude or run `openeap setup --ai claude`.

Whichever you use, the helper cannot put a value in your project by itself:

- each value must come with a quote, and the quote must be found word for word in the document (or in
  your message), with the same number in it; anything else is rejected and counted;
- you accept each value, and its source (document, page, quote) is recorded.

Small local models miss more values than large ones, but the quote check keeps what they do return honest.

## Terminal example

```text
$ openeap setup mydam/project.yaml --nid MD00046
Started from the National Inventory of Dams record MD00046.
Look the dam up in official sources now (NID, USGS, FEMA)? [Y/n]: y
  ✓ NID inventory
  ✓ USGS NLDI flow path
  ...
[14/27 settled]  Reservoir: Normal pool elevation (project datum) (ft)
  Needed: recommended.  Why: Starting pool for the design flood and the pool at failure for the sunny-day breach.
  Goes in: project.yaml -> dam.normal_pool_elev_ft; used by: hydrology, breach
  Where to find it: Record drawings (principal spillway crest), owner's operating records, or the lidar pool on the flight date (research).
  💡 USGS 3DEP lidar (bare earth) gives 23.9. Use it?
   u1) Use 23.9 from USGS 3DEP lidar (bare earth)
   e) Enter it
   a) I don't have it: Taken from the storage curve at the normal storage.
   s) Skip for now
   q) Save and quit
```
