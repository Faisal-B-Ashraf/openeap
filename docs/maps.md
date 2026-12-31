# Inundation maps

The EAP stage draws the inundation maps itself, in Python, from the HEC-RAS flood boundary (or, before
there are RAS results, the research stage's screening corridor). For each breach scenario you get:

| Output | Where | Use |
|---|---|---|
| Map set on 11 x 17 paper: an index sheet and detail sheets down the river, on aerial imagery, with every required limit | `out/maps/inundation_maps.pdf` (before HEC-RAS results: `inundation_screening.pdf`), and each sheet in the draft EAP | the EAP's maps |
| The limits as shapefiles, in the regulator's projection | `out/maps/gis/<scenario>_limit.shp` | the state's GIS submittal |
| GIS layers: flood boundary, flow path, dam, downstream locations, impacted and cut-off properties, closed roads, buildings, parcels, sheet frames | `out/maps/layers/*.geojson` (WGS84) | any GIS |
| QGIS project with those layers styled and USGS imagery underneath | `out/maps/openeap_maps.qgs` | hand edits in QGIS (free) |
| Interactive map (zoom, pan, click a location for its depth and arrival time) | `out/maps/interactive_map.html`, and the Maps tab of `openeap ui` | review, briefings |

## Which limits are drawn

The limits come from the regulator's EAP rules for the dam's state and hazard class
(`src/openeap/config/map_scenarios.yaml`), each with its citation. All of them go on one map set, each as its
own line (the largest with a faint tint inside), with the legend wording EAP maps use:

| Regulator | Hazard class | Limits on the maps | Source |
|---|---|---|---|
| NYSDEC | Class C (high) | SDF breach, sunny-day breach, SDF with the dam intact | TOGS 3.1.3 (2012), Attachment EAP-C, Section VII, pp. C-10 and C-11 |
| NYSDEC | Class B (intermediate) | Breach during 150% of the 100-year flood (the Class B SDF) | TOGS 3.1.3, Attachment EAP-B, Section II |
| MDE (Maryland) | all | SDF (design storm) breach, sunny-day breach | MDE EAP instructions, Step 2b |
| FERC (licensed hydropower; set `mapping.rule: ferc`) | all | Inflow design flood breach, fair-weather breach | FERC Engineering Guidelines Ch. 6 (2015), Section 6-3.2.2 H |
| Federal default (other states) | all | SDF breach, sunny-day breach | FEMA P-946 (2013), Section 6.1 |

A rule's optional limits (the SDF with the dam intact, outside New York Class C) go into the GIS files and the
interactive map; `mapping.print_optional: true` prints them too. Where a rule allows it (NYSDEC, FERC), two
limits that differ by under 2% of their area are drawn as one line with a combined legend and a note.
`mapping.scenarios: [sdf, sunny_day]` lists the limits directly, recorded as a sign-off item.

The hydraulics stage writes `hec/ras_plans.md`, the HEC-RAS plans to run for those limits, and the gate fails if
a required limit has no results. On the sheets:

- **Limits**: the ground where the HEC-RAS maximum depth is over 0.1 ft, drawn as one clear line (see
  "A clean flood line" below). What was added and left out is in the map notes.
- **Arrival times** at each labeled place, for each breach: "SDF breach 1:10, 8.1 ft", in h:mm from the start
  of the breach, rounded to 5 minutes. Arrival is 1 ft above the dam-intact water surface (FEMA P-946,
  Section 11.3.2.5), or for the sunny-day failure 1 ft above the river's level before it. Further down, where the storm's own flood only comes
  a few minutes sooner because of the failure, there is no arrival, and the label has the depth alone. The EAP lists each scenario's critical locations with depth, arrival and peak time.
- **Cross sections**: one to three black lines across the flood on each detail sheet, each with a box giving the
  arrival and peak times, the highest water (NAVD88 when the project datum is tied to it), the depth, the rise
  above the same flood with the dam intact, the peak flow, and how many hours the water stays 1 ft up, for each breach. The EAP has a table of them at
  every river mile, and all of them are in `out/maps/layers/cross_sections.geojson`.
- **Impacted and cut-off properties**, each with a coloured, numbered outline (next section).
- **The end of the model**: a dark dashed line across the flood where the HEC-RAS model ends. The limits stop there, the flood
  does not; the gate `hydraulics.model_end` says whether the breach still matters at that point, and offers a longer run where it does. At a large river with room for the flood, and
  at the sea, the line names what it ends at.
- **Where a limit is no shore**: the same dashed line along the limit, with *The model ends here, the flood goes on*, wherever the
  model ends beside the river although lower ground lies past it. A 1D model follows a flood up a side valley for 5,000 ft, and where it ends on the plain of a larger river the
  flood stops beside its last cross section, too; a 2D mesh or the terrain can end too soon. The gate `hydraulics.flood_goes_on` says how much of the water there comes from the dam's failure. The lines are in
  `out/maps/layers/model_ends.geojson`.
- **Notes**: limits and times are approximate, road crossings within the limits are assumed impassable, and
  structures are to be field verified. With OpenEAP's own runs the sheets also say that limits and times are not
  validated, until FEMA's published flood profile of the river confirms them.
- **GIS deliverable**: each limit as a shapefile in `out/maps/gis/`, in the projection the regulator asks
  for (NYSDEC Class C: UTM zone 18, NAD83, meters), else the dam's UTM zone.

## A clean flood line

HEC-RAS results are depths on a grid, and their raw edge steps from pixel to pixel, rings every knoll and runs up
every ditch. At 1 in = 500 ft that prints as a smear. OpenEAP draws the line in two steps:

1. **From the model** (`hec/ras_read.py`): the line runs where the depth passes 0.1 ft between the grid points, and
   its corners are rounded over two pixels of the terrain (about 10 ft). It stays within about a pixel of the
   computed edge, and no wet strip is lost.
2. **On the maps** (`eap/limits.py`), also for limits exported from RAS Mapper:

| What | Setting in `project.yaml`, under `mapping` | Default |
|---|---|---|
| Dry islands are filled. Whoever is on one has water all around and is counted as impacted | `island_ac`: the largest one filled | all |
| Dry gaps are closed, such as a road crown between two flooded ditches | `gap_ft` | under 25 ft |
| Wet strips are left out, such as a ditch | `gap_ft` | under 25 ft wide |
| Separate wet patches are left out | `patch_ac` | under 0.25 ac |
| Ponds away from the flow path are left out, but not those the river's flood feeds (known for OpenEAP's own runs) | | over 150 ft from it |

Wet strips, patches and ponds stay where they touch a building or a street, and strips stay where they follow the
stream or join two wet areas. OpenEAP then checks that the buildings inside the line are the ones the model reaches
or surrounds, no more and no fewer; if they are not, it draws the model's own line and says so. Every piece added or
left out is in `out/maps/layers/limit_changes.geojson`, also in the QGIS project (switched off), so that you can lay
it over the imagery.

## Impacted properties and homes that lose their road

Every building near the flood is tested against each breach limit (`src/openeap/eap/impacts.py`):

1. **Impacted** (magenta): the building's footprint touches the limit, or stands on dry ground the flood
   surrounds. There is no depth threshold; the limit is already the ground over 0.1 ft deep. The limit with
   the dam intact is not used.
2. **Dry, but access cut off** (green): no open road comes within 150 ft of the building, the fire apparatus
   access distance of the International Fire Code (Section 503.1.1). A road is closed where it lies inside
   the limit (orange on the sheets). A dry road counts as open only if it still connects to a road that leaves
   the mapped area, 2 miles around the flood. A dry street whose only way out is under water is drawn dashed
   green, and the homes on it are cut off.

The outline goes around the **property**, not each building:

- Buildings on one tax parcel are one property, and so are adjoining parcels with the same address. Where there
  are no parcels, buildings with the same street address are.
- The outline stands 20 ft off the buildings, closer where a neighbour is near, and stays inside the lot line,
  so two properties' outlines never cross. Buildings of one property over 100 ft apart get separate pieces,
  and pieces half an inch or more apart on the sheet each carry the number.
- A property with any impacted building is impacted, and takes the worst case of its buildings.
- Properties are numbered down the river. The number is beside the outline on the sheet and in the EAP table,
  with the address, parcel id, river mile, how many of its buildings are affected, by which breach, and the sheet.

| Output | Where |
|---|---|
| Table in the draft EAP, Section 7 (the first 200) and all of them as a CSV | `out/maps/impacted_properties.csv` |
| Layers in the interactive map and QGIS: properties, buildings, closed roads, cut-off roads, dry buildings to check | `out/maps/layers/` |
| Shapefiles in the regulator's projection | `out/maps/gis/impacted_properties.shp`, `impacted_structures.shp` |

What the data cannot tell, and how to correct it:

- **Bridges** inside the limit count as closed, and so do culverts. If a bridge deck stays above the water, say so.
- **Long driveways**: a dry building more than 150 ft from any road is not counted as cut off. If its nearest road
  is flooded or cut off, or lies across the water, it goes on a list to check on the imagery (`eap.access_check`).
- **Roads that only touch the edge of the flood**: neither the flood edge nor the road lines are exact (Census reports
  errors of 4.5 to 7.3 m RMSE for TIGER roads). So each home is tested twice: with the flood as drawn, and with its
  edge pulled back 25 ft (225 ft for the screening corridor, which is drawn with a 200 ft margin). Only homes cut off
  both times are green. The others go on the same list. Side streams narrower than twice that distance, and the
  river itself, are never pulled back, so a road across them stays closed.
- **Gaps in the road data**: a road line can stop a few feet short of the road it joins, or end there at a gate or a
  barrier. Where a dead end is within 50 ft of another road (twice the tolerance above), the homes are tested with the
  gap closed as well. If that gives them a way out they are not green: the list says where the gap is, and one check
  there (`road_joins` or `road_ends`) settles every home behind it.
- A road that crosses another on an overpass looks like a junction in the road data. Interstates and other
  limited-access highways are handled (they connect only through their ramps, and a home beside one still needs a
  street); other overpasses are not.

```yaml
mapping:
  access_checks:
    - {latitude: 42.2101, longitude: -73.7402, finding: bridge_open, note: "deck 6 ft above the SDF breach"}
    - {latitude: 42.2090, longitude: -73.7391, finding: cut_off, note: "driveway fords the creek"}
    - {latitude: 42.2113, longitude: -73.7355, finding: road_joins, note: "paved through on the imagery"}
    - {latitude: 42.2075, longitude: -73.7310, finding: not_cut_off, note: "second drive to the north"}
```

Buildings are FEMA USA Structures footprints and roads are Census TIGER/Line, both national, so this works in any
state. Research fetches them and keeps them in `research/footprints.geojson` and `research/roads.geojson`. Before
HEC-RAS results the same test runs on the screening corridor and is labeled that way: it shows where to look,
not who floods. The corridor is a band with a margin, so lidar ground decides inside it: a home above the screening
water surface is dry, and only its access is tested, and a stretch of road above it stays open
(`research/roads_high.geojson`). Bridges have no deck in bare-earth lidar, so they stay closed. Once there are HEC-RAS results, OpenEAP fetches the
buildings and roads again by itself where the limit runs outside the area it had looked at (`eap.impact_coverage` says so
when it could not). A footprint that is really the deck of a bridge (a road runs along it from end to end over the river, and the data give it no
address and no people; where they name a use, it must also be long and narrow) is left out and listed (`eap.bridge_decks`). Sign off the list (`eap.impacted_properties`). Owner names are never kept.

## Other dams on the river

Sizeable dams up- and downstream are marked with a triangle: orange for a dam that fails too in the mapped flood, gray for
one that is taken to hold or not decided yet. The title block then says which cascade failures the limits include: from
`cascade_dams` in the results' `model.yaml`, or from the screening corridor before there are results. They are the
`other_dams` layer of the interactive map and the QGIS project. How OpenEAP finds them and when it asks:
[guided setup](guided_setup.md#cascade-failure-one-yes-or-no-per-dam).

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
   of river. A town gets more, smaller-area sheets; open farmland gets fewer. More than 120 numbered properties
   (`home_limit`) zoom it in the same way, as far as the width of the flood lets it, and only where the finer
   page does not end up on top of its neighbour.
4. If even 1 in = 2,000 ft (`max_detail_scale`) cannot hold a mile of a very wide flood, the sheet takes the
   scale that holds the most river.
5. **Neighbouring sheets barely overlap.** Each sheet shows only what the sheets before it do not: the
   next one starts where the previous page ends, repeating just a half-inch strip along its edge
   (`overlap_in`), and slides downstream so its spare room goes to new river (unless that would crowd it
   with more labels). When only a sliver of the flood would be left for one more page, the sheet takes it:
   at the same scale if it can, else one scale step out if the flood fills that bigger page at least 60% as
   well; otherwise the last page zooms in on what is left. Overlap is a few percent of a page where the river runs north-south or
   east-west; where it runs diagonally, north-up pages share a corner triangle (up to about 20%). On tight
   bends a page can still land on its neighbour, so once the river is covered, each page that shares more than
   20% with another is moved (or zoomed in) to where it shares least, keeping what only it shows, the strip,
   and the join to the sheets before and after it. A page that shows only the tip of a side valley is left out when a
   neighbour can take it in by moving over (or, for next to nothing, by zooming out one step). A page left mostly empty
   after all this zooms in on the flood that only it shows. **A close-up stays**, though, where the page that shows its
   ground too is more than 1.5 times as coarse: where the valley opens into a very wide one, the sheet of the wide part
   can cover the first miles below the dam once more, and they are the ones that matter most.
6. The match line runs across that strip, between the two points where the sheet edges cross, so it divides
   what only one sheet shows from what only the other does. It is the same line on both sheets ("MATCH
   LINE: SEE SHEET 3"), with its tag beside the flood (or a short "SEE SHEET 3" where the line is short). The scale bar moves to
   another corner when a match line runs through its usual one. Between a close-up and the coarse sheet around it, the line
   runs across the close-up where the river leaves it. A place in the strip is labeled on the sheet that has
   room. The **index sheet** shows the whole flood and every sheet's frame, whole, at the most zoomed-in scale
   that holds them, each frame numbered; it marks the downstream places and leaves their names to the detail sheets.

7. **Cut-off homes outside the flood get their own sheets.** Three or more homes close together that stay dry
   but lose their road, and that no sheet of the flood shows, get a sheet after the river sheets ("Homes that
   lose road access, near river mile 5.4 to 5.7"), at 1 in = 300 to 1,000 ft. It has no match lines; its frame
   is on the index. One or two such homes on their own are marked on the index and listed in the table.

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
  home_limit: 120         # numbered properties per sheet before it zooms in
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
