"""
Step 4: Draw a map of the results.

Open map.html in a browser. The layers can be toggled in the top right corner:
  - Purple: Earth Index Quick Search (what I did in the app)
  - Yellow: the first model from step 3 (>90 %), hidden by default
  - Orange: the latest model, retrained on my hand reviews (>90 %), once step 7 has run
  - Green/red/grey: the cells I reviewed by hand (mine / not a mine / unsure)
  - Blue:   active mining concessions according to the registry

Input:  data/cells.parquet (steps 3 and 7), concessions.geojson (step 1), review rounds in data/
Output: map.html
"""
import os
import re
import sys

import folium
import geopandas as gpd
import pandas as pd

from mining_model import (BASELINE_PROBABILITY_COLUMN, CELLS_FILE, MINE_THRESHOLD, labels_file,
                          sample_file)

CONCESSIONS_FILE = "concessions.geojson"
MAP_FILE = "map.html"
ACTIVE_CONCESSION_TYPES = ["TITULADO", "TRAMITE"]
RETRAINED_COLUMN_PATTERN = re.compile(r"mine_probability_after_round(\d+)")

MAP_CENTER = [-12.75, -69.7]
START_ZOOM = 10
# Simplifying the polygons keeps map.html small enough to open quickly.
SIMPLIFY_TOLERANCE_DEGREES = 0.0005
MARKER_RADIUS = 3
REVIEW_MARKER_RADIUS = 5

SATELLITE_TILES = ("https://server.arcgisonline.com/ArcGIS/rest/services/"
                   "World_Imagery/MapServer/tile/{z}/{y}/{x}")
CONCESSION_COLOR = "#3b82f6"
EARTH_INDEX_COLOR = "#a855f7"
BASELINE_MODEL_COLOR = "#facc15"
LATEST_MODEL_COLOR = "#f97316"
ANSWER_COLORS = {"mine": "#22c55e", "not_mine": "#ef4444", "unsure": "#a3a3a3"}


def add_point_layer(map_view, cells, layer_name, color, radius=MARKER_RADIUS, is_shown=True):
    """
    Add one dot per cell as a layer that can be toggled.

    Args:
        map_view: the folium map to draw on.
        cells: DataFrame with lon and lat columns.
        layer_name: name shown in the layer control.
        color: hex color of the dots.
        radius: dot size in pixels.
        is_shown: whether the layer is switched on when the map opens.
    """
    layer = folium.FeatureGroup(name=layer_name, show=is_shown)
    for cell in cells.itertuples():
        folium.CircleMarker([cell.lat, cell.lon], radius=radius, color=color,
                            fill=True, fill_opacity=0.9, weight=0).add_to(layer)
    layer.add_to(map_view)


def find_latest_retrained_column(cells):
    """
    Find the probability column of the most recently retrained model.

    Args:
        cells: DataFrame from data/cells.parquet.

    Returns:
        (column name, round number), or (None, 0) if step 7 has not run yet.
    """
    rounds = [int(match.group(1)) for column in cells.columns
              if (match := RETRAINED_COLUMN_PATTERN.fullmatch(column))]
    if not rounds:
        return None, 0
    latest_round = max(rounds)

    return f"mine_probability_after_round{latest_round}", latest_round


def load_reviewed_cells(cells):
    """
    Collect every cell I reviewed, with its position and my answer.

    Args:
        cells: DataFrame with id, lon and lat.

    Returns:
        DataFrame with id, lon, lat and answer; empty if no round has answers yet.
    """
    rounds = []
    round_number = 1
    while os.path.exists(labels_file(round_number)):
        answers = pd.read_csv(labels_file(round_number))
        rounds.append(pd.read_csv(sample_file(round_number))[["id"]].merge(answers, on="id"))
        round_number += 1
    if not rounds:
        return pd.DataFrame(columns=["id", "lon", "lat", "answer"])

    return pd.concat(rounds).merge(cells[["id", "lon", "lat"]], on="id")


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
        tooltip=folium.GeoJsonTooltip(["CONCESION", "LEYENDA"]),
        show=False).add_to(map_view)

    add_point_layer(map_view, cells[cells.is_earth_index_hit], "Earth Index Quick Search",
                    EARTH_INDEX_COLOR)

    latest_column, latest_round = find_latest_retrained_column(cells)
    # With a retrained model on the map, the first model is only there for comparison.
    add_point_layer(map_view, cells[cells[BASELINE_PROBABILITY_COLUMN] > MINE_THRESHOLD],
                    f"First model (>{MINE_THRESHOLD:.0%})", BASELINE_MODEL_COLOR,
                    is_shown=latest_column is None)
    if latest_column is not None:
        add_point_layer(map_view, cells[cells[latest_column] > MINE_THRESHOLD],
                        f"Model after {latest_round} review rounds (>{MINE_THRESHOLD:.0%})",
                        LATEST_MODEL_COLOR)

    reviewed = load_reviewed_cells(cells)
    for answer, color in ANSWER_COLORS.items():
        add_point_layer(map_view, reviewed[reviewed.answer == answer],
                        f"My review: {answer.replace('_', ' ')}", color, radius=REVIEW_MARKER_RADIUS)

    folium.LayerControl(collapsed=False).add_to(map_view)
    map_view.save(MAP_FILE)
    print(f"Saved: {MAP_FILE} - open it in a browser")


if __name__ == "__main__":
    main()
