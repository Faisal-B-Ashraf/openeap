# Inundation maps

The EAP stage draws the inundation maps itself, in Python, from the HEC-RAS flood boundary (or, before
there are RAS results, the research stage's screening corridor). For each breach scenario you get:

| Output | Where | Use |
|---|---|---|
| Map set on 11 x 17 paper: an index sheet and detail sheets down the river, on aerial imagery | `out/maps/inundation_<scenario>.pdf`, and each sheet in the draft EAP | the EAP's maps |
| GIS layers: flood boundary, flow path, dam, downstream locations, buildings, parcels, sheet frames | `out/maps/layers/*.geojson` (WGS84) | any GIS |
| QGIS project with those layers styled and USGS imagery underneath | `out/maps/openeap_maps.qgs` | hand edits in QGIS (free) |
| Interactive map (zoom, pan, click a location for its depth and arrival time) | `out/maps/interactive_map.html`, and the Maps tab of `openeap ui` | review, briefings |

## How each sheet's scale is chosen

A sheet is printed at a standard engineering scale (1 in = 100, 200, 300, 400, 500, 600, 800, 1,000, 1,500,
2,000 ft, and coarser for the index). Different reaches need different scales, so each detail sheet gets
its own:

1. The sheets walk down the river from the dam. For each one, both page orientations and every scale are
   tried, and the reach of river that fits is measured: the flood's full width, plus a margin, has to fit
   on the page across that reach.
2. The sheet takes the **most zoomed-in scale that still holds a mile of river** (`min_cover_ft`). A narrow
   gorge gets 1 in = 400 ft; a wide valley gets 1 in = 800 or 1,000 ft.
3. **Busy reaches zoom in.** If more than 18 labeled places (`label_limit`: crossings, critical facilities,
   locations from your list) fall on that mile, the sheet zooms in until they fit, holding at least 1,000 ft
   of river. A town gets more, smaller-area sheets; open farmland gets fewer.
4. If even 1 in = 2,000 ft (`max_detail_scale`) cannot hold a mile of a very wide flood, the sheet takes the
   scale that holds the most river.
5. Each sheet overlaps the next by 400 ft. The match line between two sheets is drawn square to the river in
   the middle of the overlap, the same line on both sheets ("MATCH LINE: SEE SHEET 3"). The **index sheet**
   shows the whole flood at the most zoomed-in scale that holds it, with every sheet's frame numbered; it
   marks the downstream places and leaves their names to the detail sheets.

The sheet table in the EAP lists each sheet's river miles, scale and the reason for it ("most zoomed-in
scale that holds a mile of river", "zoomed in for 24 labeled places", "scale set in project.yaml"). Labels
that would collide are numbered and listed in the title block instead.

The sheets label the downstream locations in `project.yaml` and, until you have reviewed research's list,
the road and rail crossings, critical facilities and building groups research found (in the interactive
map they are marked "reviewed: false").

You can set any stretch by hand in `project.yaml`:

```yaml
mapping:
  overrides:
    - {from_rm: 2.0, to_rm: 3.5, scale: 300}   # the village: 1 in = 300 ft
  min_cover_ft: 5280      # river per sheet, unless crowded
  label_limit: 18         # labeled places per sheet before it zooms in
  max_detail_scale: 2000  # coarsest detail sheet, ft per inch
  imagery: auto           # auto | naip | none
```

## Imagery

Every sheet has aerial imagery underneath, fetched for that sheet's exact extent and resolution from open
ArcGIS REST services. The state's own imagery comes first when it is sharper, then the national one:

| Where | Source | Pixel |
|---|---|---|
| Maryland | Maryland six-inch orthoimagery 2023-2025 (MD iMAP) | 6 in |
| New York | NYS orthoimagery, latest (NYS ITS) | about 12 in |
| Everywhere else, and the fallback | USDA NAIP via USGS The National Map (public domain) | about 1 m |

Each sheet's photo is requested in Web Mercator with the sheet's own ground shape, so it lines up with the
markers to the edge of the sheet. Where the state's imagery stops (at the state line), the next source
fills the gap. The state is matched by name or code ("Maryland" or "MD"). If a service is busy it is asked once more, and
if it is down the next one is used; each sheet credits the source it used. The sheets' imagery is
downloaded four at a time and cached in `out/maps/cache`. The PDF keeps text and lines as vectors and
stores the imagery as JPEG, which keeps it a fraction of the size. `imagery: naip` skips the state services, and `imagery: none` draws without imagery.
Another state's imagery is one entry in `src/openeap/config/imagery.yaml`.

## Roads, buildings and tax parcels in every state

Roads (Census TIGER/Line), bridges (FHWA NBI), buildings (FEMA USA Structures) and critical facilities
(USGS National Structures Dataset) are national, so they work for a dam in any state.

Tax parcels are not: there is no free national parcel layer, and each state, often each county, publishes
its own. OpenEAP keeps a registry, `src/openeap/config/parcels.yaml`:

- **Maryland**: statewide service (Maryland Department of Planning). Pulled automatically.
- **New York**: the state's public service covers 38 of the 62 counties. Those are pulled automatically.
  Columbia, Dutchess, Saratoga, Monroe, Nassau and the other counties publish their own files.

If the state's service is down when research runs, nothing is asked: the next research run pulls the
parcels. When the dam's county is not covered, guided setup asks one question: it names the county, links the
state's parcel page, and takes the file you download (a zipped shapefile with its `.prj`, a GeoPackage or
GeoJSON, in any coordinate system). The question can be skipped; the maps then show building footprints
without parcel lines. Only parcel ids and addresses are kept on the map layer, never owner names.

Adding a state is one entry in `parcels.yaml`: the state's ArcGIS REST parcel layer, its download page and
the fields to keep.

## Before the HEC-RAS results

Research draws a screening corridor (see [guided setup](guided_setup.md#how-downstream-locations-are-found))
so you can look at the downstream locations on a map before modeling. Those maps show the corridor dashed
in orange, labeled as a screening corridor that is not an inundation boundary, and the EAP gate keeps
them out of a final EAP until RAS boundaries are loaded.
