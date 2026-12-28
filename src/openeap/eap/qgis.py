"""A QGIS 3 project (.qgs) that opens the map set's GeoJSON layers styled like the sheets, over the USGS
aerial imagery tiles, so an engineer can adjust anything by hand. Paths are relative to the project file,
so the maps folder can be moved or zipped. The same GeoJSON layers open in ArcGIS Pro."""

from __future__ import annotations

import json
import math
import uuid
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

from ..plain import write_text
from .impacts import STATUS_LABEL

IMAGERY = ("type=xyz&url=https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer/tile/"
           "%7Bz%7D/%7By%7D/%7Bx%7D&zmax=16&zmin=0")

#  layer key: (display name, geometry, symbol kind, properties, label field)
STYLES = {
    "parcels": ("Tax parcels", "Polygon", "fill", {"color": "0,0,0,0", "outline_color": "255,241,118,255",
                                                    "outline_width": "0.2", "style": "no"}, None),
    "flood_screening": ("Screening corridor (not an inundation map)", "Polygon", "fill",
                        {"color": "255,179,0,70", "outline_color": "230,81,0,255", "outline_width": "0.5",
                         "outline_style": "dash"}, None),
    "limit_changes": ("What the clean-up of the flood line added and left out", "Polygon", "fill",
                      {"color": "255,255,255,120", "outline_color": "255,23,68,255", "outline_width": "0.3"}, None),
    "flow_path": ("Flow path (NHDPlus)", "Line", "line", {"line_color": "79,195,247,255", "line_width": "0.5"}, None),
    "cross_sections": ("Cross sections: times, depths and flows", "Line", "line", {"line_color": "0,0,0,255", "line_width": "0.6"}, "river_mile"),
    "model_ends": ("The model ends here, the flood goes on", "Line", "line", {"line_color": "33,33,33,255", "line_width": "0.8", "line_style": "dash"}, None),
    "roads_closed": ("Roads inside the limit (closed)", "Line", "line", {"line_color": "255,109,0,255", "line_width": "0.8"}, None),
    "roads_cut_off": ("Dry roads with no way out", "Line", "line",
                      {"line_color": "0,230,118,255", "line_width": "0.8", "line_style": "dash"}, None),
    "properties": ("Impacted and cut-off properties", "Polygon", "fill",
                   {"impacted": {"color": "255,0,229,50", "outline_color": "255,0,229,255", "outline_width": "0.6"},
                    "access": {"color": "0,230,118,50", "outline_color": "0,230,118,255", "outline_width": "0.6"}}, "number"),
    "structures": ("Buildings impacted or cut off", "Polygon", "fill",
                   {"impacted": {"color": "213,0,0,230", "outline_color": "255,255,255,255", "outline_width": "0.1"},
                    "access": {"color": "27,94,32,230", "outline_color": "255,255,255,255", "outline_width": "0.1"}}, None),
    "buildings": ("Buildings (FEMA USA Structures)", "Point", "marker",
                  {"name": "square", "color": "255,112,67,255", "outline_color": "191,54,12,255", "size": "1.6"}, None),
    "locations": ("Downstream locations", "Point", "marker",
                  {"name": "circle", "color": "253,216,53,255", "outline_color": "0,0,0,255", "size": "2.6"}, "name"),
    "access_check": ("Dry buildings whose access is to be checked", "Point", "marker",
                     {"name": "circle", "color": "255,238,88,255", "outline_color": "0,0,0,255", "size": "2.2"}, None),
    "sheets": ("Map sheets", "Polygon", "fill", {"color": "0,0,0,0", "outline_color": "245,0,87,255",
                                                  "outline_width": "0.5", "outline_style": "dash", "style": "no"},
               "sheet"),
    "other_dams": ("Other dams on the river", "Point", "marker",
                   {"name": "triangle", "color": "255,145,0,255", "outline_color": "0,0,0,255", "size": "3.6"}, "name"),
    "dam": ("Dam", "Point", "marker", {"name": "triangle", "color": "213,0,0,255", "outline_color": "255,255,255,255",
                                       "size": "4"}, "name"),
}
LAYER_CLASS = {"fill": "SimpleFill", "line": "SimpleLine", "marker": "SimpleMarker"}


def _crs(epsg: int) -> str:
    import warnings

    from pyproj import CRS

    c = CRS.from_epsg(epsg)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        proj4 = c.to_proj4() or ""
    return (f"<spatialrefsys><wkt>{escape(c.to_wkt())}</wkt><proj4>{escape(proj4)}</proj4>"
            f"<srid>{epsg}</srid><authid>EPSG:{epsg}</authid><description>{escape(c.name)}</description>"
            f"<geographicflag>{'true' if c.is_geographic else 'false'}</geographicflag></spatialrefsys>")


def _symbol(kind: str, props: dict) -> str:
    opts = "".join(f'<Option type="QString" name={quoteattr(k)} value={quoteattr(v)}/>' for k, v in props.items())
    return (f'<symbols><symbol type="{kind}" name="0" alpha="1" clip_to_extent="1" force_rhr="0">'
            f'<layer class="{LAYER_CLASS[kind]}" enabled="1" locked="0" pass="0"><Option type="Map">{opts}</Option>'
            f"</layer></symbol></symbols>")


def _renderer(key: str, kind: str, props: dict) -> str:
    """One symbol for the layer, or one for impacted and one for cut off."""
    if "impacted" not in props:
        return ('<renderer-v2 type="singleSymbol" forceraster="0" symbollevels="0" enableorderby="0">'
                + _symbol(kind, props) + "</renderer-v2>")
    value = STATUS_LABEL if key == "properties" else {"impacted": "impacted", "access": "access"}
    syms, cats = "", ""
    for i, st in enumerate(("impacted", "access")):
        syms += _symbol(kind, props[st]).removeprefix("<symbols>").removesuffix("</symbols>").replace(
            'name="0"', f'name="{i}"', 1)
        cats += f'<category render="true" symbol="{i}" value={quoteattr(value[st])} label={quoteattr(STATUS_LABEL[st])}/>'
    return (f'<renderer-v2 type="categorizedSymbol" attr="status" forceraster="0" symbollevels="0" enableorderby="0">'
            f"<categories>{cats}</categories><symbols>{syms}</symbols></renderer-v2>")


def _labels(field: str) -> str:
    return (f'<labeling type="simple"><settings calloutType="simple"><text-style fieldName={quoteattr(field)} '
            f'fontSize="8" textColor="0,0,0,255" isExpression="0"><text-buffer bufferDraw="1" bufferSize="1" '
            f'bufferColor="255,255,255,255"/></text-style><placement placement="0" dist="1"/>'
            f"<rendering obstacle=\"1\"/></settings></labeling>")


def _limit_style(sid: str) -> tuple:
    """A required limit as a line (outline only), in its map_scenarios.yaml colour and dash."""
    from .scenarios import scenario

    sc = scenario(sid)
    h = sc["color"].lstrip("#")
    rgb = ",".join(str(int(h[i:i + 2], 16)) for i in (0, 2, 4))
    pen = {"solid": "solid", "dashed": "dash", "dotted": "dot", "dashdot": "dash dot"}.get(sc["style"], "solid")
    return (f"{sc['label']} limit", "Polygon", "fill",
            {"color": f"{rgb},20", "outline_color": f"{rgb},255", "outline_width": "0.8", "outline_style": pen}, None)


def _canvas(layers: dict[str, Path], dam) -> str:
    """What QGIS shows when it opens the project: the dam and the floods, in the web Mercator meters of the project."""
    from .webmap import frame

    (south, west), (north, east) = frame({k: json.loads(p.read_text(encoding="utf-8")) for k, p in layers.items() if k.startswith("flood_") or k == "flow_path"}, dam)
    x = [6378137.0 * math.radians(a) for a in (west, east)]
    y = [6378137.0 * math.asinh(math.tan(math.radians(a))) for a in (south, north)]
    room = 0.05 * max(x[1] - x[0], y[1] - y[0])
    ends = zip(("xmin", "ymin", "xmax", "ymax"), (x[0] - room, y[0] - room, x[1] + room, y[1] + room))
    return (f'<mapcanvas name="theMapCanvas" annotationsVisible="1"><units>meters</units><extent>{"".join(f"<{k}>{v:.1f}</{k}>" for k, v in ends)}</extent><rotation>0</rotation>'
            f"<destinationsrs>{_crs(3857)}</destinationsrs></mapcanvas>\n")


def write(path: Path, layers: dict[str, Path], dam) -> Path:
    floods = sorted(k for k in layers if k.startswith("flood_") and k != "flood_screening")
    order = ["dam", "other_dams", "locations", "access_check", "structures", "properties", "buildings", "sheets", "roads_cut_off",
             "roads_closed", "model_ends", "cross_sections", "flow_path", *floods, "flood_screening", "limit_changes", "parcels"]  # top of the layer list first
    present = [k for k in order if k in layers]
    ids = {k: f"{k}_{uuid.uuid4().hex[:12]}" for k in present}
    img_id = f"usgs_imagery_{uuid.uuid4().hex[:12]}"
    tree, maplayers = [], []
    for k in present:
        name, geom, kind, props, label = STYLES[k] if k in STYLES else _limit_style(k.removeprefix("flood_"))
        src = "./" + layers[k].relative_to(path.parent).as_posix()
        tree.append(f'<layer-tree-layer id="{ids[k]}" name={quoteattr(name)} source={quoteattr(src)} '
                    f'providerKey="ogr" checked="{"Qt::Unchecked" if k in ("sheets", "parcels", "limit_changes") or (k == "buildings" and "structures" in layers) else "Qt::Checked"}" '
                    f'expanded="0"><customproperties/></layer-tree-layer>')
        maplayers.append(
            f'<maplayer type="vector" geometry="{geom}" autoRefreshEnabled="0" labelsEnabled="{1 if label else 0}">'
            f"<id>{ids[k]}</id><datasource>{escape(src)}</datasource><layername>{escape(name)}</layername>"
            f"<srs>{_crs(4326)}</srs><provider encoding=\"UTF-8\">ogr</provider>"
            f"{_renderer(k, kind, props)}{_labels(label) if label else ''}</maplayer>")
    tree.append(f'<layer-tree-layer id="{img_id}" name="USGS aerial imagery (NAIP)" source={quoteattr(IMAGERY)} '
                f'providerKey="wms" checked="Qt::Checked" expanded="0"><customproperties/></layer-tree-layer>')
    maplayers.append(f'<maplayer type="raster" autoRefreshEnabled="0"><id>{img_id}</id>'
                     f"<datasource>{escape(IMAGERY)}</datasource><layername>USGS aerial imagery (NAIP)</layername>"
                     f"<srs>{_crs(3857)}</srs><provider>wms</provider></maplayer>")
    xml = ("<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>\n"
           f'<qgis projectname={quoteattr(dam.name + " EAP maps")} version="3.34.0-Prizren">\n'
           f"<homePath path=\"\"/><title>{escape(dam.name)} EAP maps (OpenEAP)</title>\n"
           f"<projectCrs>{_crs(3857)}</projectCrs>\n"
           "<layer-tree-group><customproperties/>" + "".join(tree) + "</layer-tree-group>\n"
           + _canvas(layers, dam) +
           "<projectlayers>" + "".join(maplayers) + "</projectlayers>\n"
           '<properties><Paths><Absolute type="bool">false</Absolute></Paths>'
           '<SpatialRefSys><ProjectionsEnabled type="int">1</ProjectionsEnabled></SpatialRefSys></properties>\n'  # else QGIS passes over projectCrs: layers in degrees, imagery in meters
           "</qgis>\n")
    write_text(path, xml)
    return path
