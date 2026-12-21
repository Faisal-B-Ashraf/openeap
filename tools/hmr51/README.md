# HMR-51 24-hour PMP maps as a grid

`src/openeap/config/hmr51_24hr.csv` holds the six 24-hour all-season PMP maps of NOAA Hydrometeorological
Report No. 51 (Schreiner and Riedel, 1978) on a 0.25-degree grid, so OpenEAP can read the PMP at a dam for
its drainage area. No official service publishes these depths as data (NOAA's modernized PMP is not expected
before 2027), so the maps were digitized once, here, and checked against the printed figures.

| Map | Storm area | Report page | PDF page |
|---|---|---|---|
| Fig 20 | 10 sq mi | 50 | 58 |
| Fig 25 | 200 sq mi | 55 | 63 |
| Fig 30 | 1,000 sq mi | 60 | 68 |
| Fig 35 | 5,000 sq mi | 65 | 73 |
| Fig 40 | 10,000 sq mi | 70 | 78 |
| Fig 45 | 20,000 sq mi | 75 | 83 |

Source PDF: https://www.weather.gov/media/owp/hdsc_documents/PMP/HMR51.pdf (100 pages, SHA-256
`00cc7e53271695b4c76d7daac50d803c2a7252714ace1d922d04521ffdfd9a7a`).

## Method

1. **Scans.** Each figure page is a 1-bit, 300 dpi scan. Extract it unchanged:
   `pdfimages -png -f 58 -l 58 HMR51.pdf pages/p58` (and 63, 68, 73, 78, 83).
2. **Georeference.** The maps use a conic projection: straight meridians that meet at an apex, and parallels
   that are circles around it. `frame58.py` fits that model to the labeled meridian and parallel ticks on
   the frame of Fig 20 (`georef.py`). `page.py <page>` moves it to each page (the scans are offset by a few
   pixels), finds points on every 2-degree meridian and parallel drawn on the map, and fits a cubic
   polynomial from pixel to longitude and latitude (`refine.py`), dropping points more than 3 standard
   deviations off. Residuals are about 0.05 degree (2 pixels) on every page. The fits are in `fits/`.
3. **Isohyets.** `iso.py` keeps the bold lines: a 4 x 4 pixel opening removes the thin state lines, rivers,
   graticule and stipple dots, and connected pieces at least 60 pixels long are kept. Each piece gets an id.
4. **Values.** Each piece was given its isohyet value by reading the labels printed at the line ends on the
   scan (`table.py` lists where each piece runs and where it crosses chosen meridians, `ends.py` marks the
   ids on a crop next to the printed labels). Pieces of one line broken by the opening get the same value;
   the scale bar is left out. The assignments are in `values/` (piece id -> inches) and are ordered: every
   map's lines decrease monotonically away from the Gulf coast.
5. **Grid.** `grid.py` reads each grid point between the two nearest isohyets of adjacent values, by
   distance to each. Where both nearest lines are on the same side (beyond the last isohyet: offshore,
   Canada, Mexico, the far north of Maine), it holds the nearest value and sets the `beyond` flag. Stippled
   regions (HMR-51 Sec 1.4.2: terrain effects were not evaluated and the estimates might be deficient) are
   found from the dot density and flagged.
6. **Bundle.** `bundle.py` writes the six grids into one file with the source, figures and flags in its header.

## Checks

* `overlay.py` draws contours of each grid in red on its scan. On all six figures they lie on the printed
  isohyets over the land east of 105°W.
* At every grid point that is not beyond an isohyet (5,429 points), the depth decreases from the 10 sq mi map
  to the 20,000 sq mi map, as it must.
* Rebuilding Fig 25 from the committed fits and values reproduces the bundled grid byte for byte.
* An engineer's read of the printed maps, made without the grid (placing the dam on the printed graticule and
  interpolating between the isohyets either side), agrees to 0.2 in: Lake Needwood, MD 35.5 / 26.7 in
  (grid 35.48 / 26.70) on Figs 20 / 25; Churchtown, NY 22.8 in on Fig 25 (grid 22.81) and 31.2 in on Fig 20
  (grid 31.01; that read was not blind). The same read placed Lake Needwood just east of the stippled dots,
  which the lookup reports as the edge of a stippled region (`tests/test_pmp.py`).
* `tests/test_pmp.py` checks the lookup, the area interpolation, the flags and the domain limits.

## How OpenEAP uses it

`openeap.pmp.hmr51_24hr(lat, lon, area_sqmi)` interpolates bilinearly between the four surrounding grid
points on each map, then straight-line in log(depth) against log(area) between the two maps that bracket the
drainage area. Basins up to 10 sq mi take the 10 sq mi depth (the smallest HMR-51 storm area). The result
names the figures and report pages, and the hydrology gate asks the PE to sign off on it. A state or
site-specific PMP study, where one exists, governs: enter its depth and source instead.

Not included: the 6, 12, 48 and 72-hour maps, the HMR-52 storm pattern and orientation adjustment, and the
western reports (HMR-55A, 57, 59).
