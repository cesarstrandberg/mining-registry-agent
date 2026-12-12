"""
Step 4: Draw a map of the results.

Open map.html in a browser. The layers can be toggled in the top right corner:
  - Yellow: cells where OUR model thinks there is a mine (>90 %)
  - Purple: Earth Index Quick Search (what I did in the app)
  - Blue:   active mining concessions according to the registry

Input:  data/cells.parquet (from step 3), concessions.geojson (from step 1)
Output: map.html
"""
import sys

import folium
import geopandas as gpd
import pandas as pd

from mining_model import CELLS_FILE, MINE_THRESHOLD

CONCESSIONS_FILE = "concessions.geojson"
MAP_FILE = "map.html"
ACTIVE_CONCESSION_TYPES = ["TITULADO", "TRAMITE"]

MAP_CENTER = [-12.75, -69.7]
START_ZOOM = 10
# Simplifying the polygons keeps map.html small enough to open quickly.
SIMPLIFY_TOLERANCE_DEGREES = 0.0005
MARKER_RADIUS = 3

SATELLITE_TILES = ("https://server.arcgisonline.com/ArcGIS/rest/services/"
                   "World_Imagery/MapServer/tile/{z}/{y}/{x}")
CONCESSION_COLOR = "#3b82f6"
EARTH_INDEX_COLOR = "#a855f7"
MODEL_COLOR = "#facc15"


def add_point_layer(map_view, cells, layer_name, color):
    """
    Add one dot per cell as a layer that can be toggled.

    Args:
        map_view: the folium map to draw on.
        cells: DataFrame with lon and lat columns.
        layer_name: name shown in the layer control.
        color: hex color of the dots.
    """
    layer = folium.FeatureGroup(name=layer_name)
    for cell in cells.itertuples():
        folium.CircleMarker([cell.lat, cell.lon], radius=MARKER_RADIUS, color=color,
                            fill=True, fill_opacity=0.9, weight=0).add_to(layer)
    layer.add_to(map_view)


def main():
    sys.stdout.reconfigure(encoding="utf-8")

    cells = pd.read_parquet(CELLS_FILE)
    concessions = gpd.read_file(CONCESSIONS_FILE)
    active_concessions = concessions[concessions.LEYENDA.isin(ACTIVE_CONCESSION_TYPES)].copy()
    active_concessions["geometry"] = active_concessions.geometry.simplify(SIMPLIFY_TOLERANCE_DEGREES)

    map_view = folium.Map(location=MAP_CENTER, zoom_start=START_ZOOM, tiles=None)
    folium.TileLayer(SATELLITE_TILES, attr="Esri World Imagery", name="Satellite").add_to(map_view)

    folium.GeoJson(
        active_concessions[["CONCESION", "LEYENDA", "geometry"]],
        name="Registry: active concessions",
        style_function=lambda feature: {"color": CONCESSION_COLOR, "weight": 1, "fillOpacity": 0.08},
        tooltip=folium.GeoJsonTooltip(["CONCESION", "LEYENDA"])).add_to(map_view)

    add_point_layer(map_view, cells[cells.is_earth_index_hit], "Earth Index Quick Search",
                    EARTH_INDEX_COLOR)
    add_point_layer(map_view, cells[cells.mine_probability > MINE_THRESHOLD],
                    f"Our model (>{MINE_THRESHOLD:.0%})", MODEL_COLOR)

    folium.LayerControl(collapsed=False).add_to(map_view)
    map_view.save(MAP_FILE)
    print(f"Saved: {MAP_FILE} - open it in a browser")


if __name__ == "__main__":
    main()
