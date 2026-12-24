"""An interactive web map of the map set (Leaflet), one self-contained HTML file: USGS aerial imagery and
topo backgrounds, the flood for each scenario, the flow path, labeled places with their details, buildings,
parcels and the sheet frames. Opens in any browser and in the OpenEAP web UI."""

from __future__ import annotations

import html
import json
from pathlib import Path

LEAFLET = "https://unpkg.com/leaflet@1.9.4/dist"
TILES = {
    "USGS aerial imagery": "https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer/tile/{z}/{y}/{x}",
    "USGS topo": "https://basemap.nationalmap.gov/arcgis/rest/services/USGSTopo/MapServer/tile/{z}/{y}/{x}",
}

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>__TITLE__</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="__LEAFLET__/leaflet.css">
<script src="__LEAFLET__/leaflet.js"></script>
<style>html,body,#map{height:100%;margin:0}
.box{background:#fff;padding:6px 9px;border-radius:4px;font:13px/1.35 system-ui,sans-serif;box-shadow:0 1px 4px #0004}
.warn{color:#b71c1c;font-weight:600}</style></head>
<body><div id="map"></div>
<script>
const DATA = __DATA__;
const map = L.map('map', {preferCanvas: true});
const bases = {};
for (const [name, url] of Object.entries(DATA.tiles)) {
  bases[name] = L.tileLayer(url, {maxZoom: 19, maxNativeZoom: 16, attribution: 'USGS The National Map'});
}
bases[Object.keys(bases)[0]].addTo(map);
function esc(v) { const d = document.createElement('div'); d.textContent = v == null ? '' : String(v); return d.innerHTML; }
function table(p, keys) {
  return '<table>' + keys.filter(k => p[k] != null && p[k] !== '').map(k =>
    '<tr><th style="text-align:left;padding-right:8px">' + esc(k.replace(/_/g, ' ')) + '</th><td>' + esc(p[k]) + '</td></tr>').join('') + '</table>';
}
const over = {};
const style = {...DATA.limit_styles,
               flood_screening: {color: '#e65100', fillColor: '#ffb300', fillOpacity: 0.25, weight: 1.5, dashArray: '6 4'},
               roads_closed: {color: '#ff6d00', weight: 4}, roads_cut_off: {color: '#00e676', weight: 4, dashArray: '8 5'},
               flow_path: {color: '#4fc3f7', weight: 2}, cross_sections: {color: '#000', weight: 3}, model_ends: {color: '#212121', weight: 4, dashArray: '8 5'}, parcels: {color: '#fff176', weight: 0.6, fill: false},
               sheets: {color: '#f50057', weight: 1.5, fill: false, dashArray: '4 4'}};
const names = {...DATA.limit_names,
               flood_screening: 'Screening corridor (not an inundation map)', flow_path: 'Flow path (NHDPlus)', cross_sections: 'Cross sections (click for times and depths)',
               model_ends: 'The model ends here, the flood goes on',
               properties: DATA.screening ? 'Properties in the corridor (numbered; green: may lose access)'
                                          : 'Impacted (magenta) and cut-off (green) properties',
               structures: 'Buildings impacted (red) or cut off (dark green)',
               roads_closed: DATA.screening ? 'Roads in the corridor' : 'Roads under water',
               roads_cut_off: 'Dry roads with no way out',
               access_check: 'Dry buildings whose access is to be checked',
               locations: 'Downstream locations', buildings: 'Buildings (FEMA USA Structures)', parcels: 'Tax parcels',
               sheets: 'Map sheets', dam: 'Dam', other_dams: 'Other dams (orange: fails too)'};
const colors = {'road crossing': '#fdd835', 'railroad crossing': '#fbc02d', 'buildings': '#ff7043'};
let bounds = null;
for (const [key, fc] of Object.entries(DATA.layers)) {
  let lyr;
  if (key === 'locations' || key === 'dam' || key === 'other_dams' || key === 'buildings' || key === 'access_check') {
    lyr = L.geoJSON(fc, {pointToLayer: (f, ll) => L.circleMarker(ll, {
        radius: key === 'dam' ? 9 : key === 'other_dams' ? 8 : key === 'buildings' ? 3 : key === 'access_check' ? 5 : 6, weight: 1, color: '#000',
        fillColor: key === 'dam' ? '#d50000' : key === 'other_dams' ? (f.properties.in_this_flood === 'fails too' ? '#ff9100' : '#e0e0e0') : key === 'buildings' ? (f.properties.impacted ? '#d50000' : '#ff7043') : key === 'access_check' ? '#ffee58'
          : (colors[f.properties.kind] || '#ec407a'),
        fillOpacity: 0.95}),
      onEachFeature: (f, l) => l.bindPopup('<b>' + esc(f.properties.name || f.properties.addr || f.properties.occ || '') + '</b>' +
        table(f.properties, Object.keys(f.properties).filter(k => k !== 'name')))});
  } else if (key === 'properties' || key === 'structures') {
    const cut = f => key === 'properties' ? !f.properties.buildings_impacted : f.properties.status === 'access';
    lyr = L.geoJSON(fc, {style: f => key === 'properties'
        ? {color: cut(f) ? '#00e676' : '#ff00e5', weight: 2.5, fillOpacity: 0.2}
        : {color: '#fff', weight: 0.5, fillColor: cut(f) ? '#1b5e20' : '#d50000', fillOpacity: 0.9},
      onEachFeature: (f, l) => l.bindPopup((key === 'properties' ? '<b>No. ' + esc(f.properties.number) + '</b>' : '') +
        table(f.properties, Object.keys(f.properties).filter(k => k !== 'number')))});
  } else {
    lyr = L.geoJSON(fc, {style: style[key] || {}, onEachFeature: (f, l) => {
      if (key === 'sheets') l.bindTooltip('Sheet ' + esc(f.properties.sheet) + ': 1 in = ' + esc(f.properties.scale_ft_per_in) + ' ft');
      else if (f.properties && Object.keys(f.properties).length) l.bindPopup(table(f.properties, Object.keys(f.properties)));
    }});
  }
  over[names[key] || key] = lyr;
  if (key !== 'parcels' && key !== 'sheets' && !(key === 'buildings' && DATA.layers.structures)) lyr.addTo(map);
  if (key.startsWith('flood') || key === 'flow_path') { const b = lyr.getBounds(); if (b.isValid()) bounds = bounds ? bounds.extend(b) : b; }
}
L.control.layers(bases, over, {collapsed: false}).addTo(map);
L.control.scale({imperial: true, metric: false}).addTo(map);
map.fitBounds(bounds || [[DATA.dam[1] - 0.02, DATA.dam[0] - 0.02], [DATA.dam[1] + 0.02, DATA.dam[0] + 0.02]]);
const info = L.control({position: 'bottomleft'});
info.onAdd = () => { const d = L.DomUtil.create('div', 'box');
  d.innerHTML = '<b>' + esc(DATA.title) + '</b><br>' + (DATA.screening ?
    '<span class="warn">Screening corridor: HEC-RAS results not yet imported</span>' : 'Flood from HEC-RAS results') +
    '<br>Draft for PE review'; return d; };
info.addTo(map);
</script></body></html>
"""


def write(path: Path, layers: dict[str, Path], dam, screening: bool) -> Path:
    from .scenarios import scenario

    floods = sorted(k for k in layers if k.startswith("flood_") and k != "flood_screening")
    order = ["parcels", "flood_screening", *floods, "flow_path", "cross_sections", "model_ends", "roads_closed", "roads_cut_off",
             "buildings", "properties", "structures", "access_check", "locations", "sheets", "other_dams", "dam"]
    dash = {"solid": None, "dashed": "8 5", "dotted": "2 4", "dashdot": "8 4 2 4"}
    sty, nam = {}, {}
    for k in floods:
        sc = scenario(k.removeprefix("flood_"))
        sty[k] = {"color": sc["color"], "weight": 3, "fillColor": sc["color"], "fillOpacity": 0.08,
                  "dashArray": dash.get(sc["style"])}
        nam[k] = f"{sc['label']} limit"
    data = {"title": f"{dam.name} EAP map", "dam": [dam.longitude, dam.latitude], "screening": screening, "tiles": TILES,
            "limit_styles": sty, "limit_names": nam,
            "layers": {k: json.loads(layers[k].read_text(encoding="utf-8")) for k in order if k in layers}}
    blob = json.dumps(data).replace("</", "<\\/")
    page = (PAGE.replace("__TITLE__", html.escape(data["title"])).replace("__LEAFLET__", LEAFLET)
            .replace("__DATA__", blob))
    path.write_text(page, encoding="utf-8")
    return path
