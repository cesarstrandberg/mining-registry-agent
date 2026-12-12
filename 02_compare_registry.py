"""
Step 2: Does the registry match reality?

The area is split into Earth Index cells (about 320 x 320 m). For each cell we check:
  - Is it inside a mining concession according to the registry (step 1)?
  - Did Earth Index find a mine there (the Quick Search in the app)?
  - Did I label it myself as positive or negative?

Then we compare: how well does the registry agree with what the satellite sees?
This is the "data sources must agree" problem from the project description.

Input:  earth_index_*.geojson, concessions.geojson, data/1*.parquet (Earth Index embeddings)
Output: data/cells.parquet, data/embeddings.npy
"""
import glob
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

EARTH_INDEX_EXPORT_PATTERN = "earth_index_*.geojson"
EMBEDDING_TILE_PATTERN = "data/1*.parquet"
CONCESSIONS_FILE = "concessions.geojson"
CELLS_FILE = "data/cells.parquet"
EMBEDDINGS_FILE = "data/embeddings.npy"

# Granted (TITULADO) or being processed (TRAMITE). Expired and blocked ones are not active.
ACTIVE_CONCESSION_TYPES = ["TITULADO", "TRAMITE"]


def load_cells(project_area):
    """
    Read the Earth Index embeddings for every cell inside the project area.

    Args:
        project_area: shapely geometry of the area of interest.

    Returns:
        (cells, embeddings): a GeoDataFrame with one point per cell, and a float32
        array of shape (number of cells, 384) in the same row order.
    """
    ids, points, embeddings = [], [], []
    for tile_file in sorted(glob.glob(EMBEDDING_TILE_PATTERN)):
        table = pq.read_table(tile_file)
        tile_points = gpd.GeoSeries.from_wkb(
            table.column("geometry").to_numpy(zero_copy_only=False), crs=4326)
        is_inside = tile_points.within(project_area).to_numpy()
        tile_embeddings = table.column("embedding").to_numpy(zero_copy_only=False)[is_inside]

        ids.append(table.column("id").to_numpy()[is_inside])
        points.append(tile_points[is_inside].reset_index(drop=True))
        embeddings.append(np.stack(tile_embeddings).astype(np.float32))

    all_ids = np.concatenate(ids)
    all_points = pd.concat(points, ignore_index=True)
    all_embeddings = np.concatenate(embeddings)

    # Cells along a tile border appear in both tiles; keep one copy of each.
    _, unique_rows = np.unique(all_ids, return_index=True)
    cells = gpd.GeoDataFrame(
        {"id": all_ids[unique_rows]},
        geometry=all_points.iloc[unique_rows].values,
        crs=4326)

    return cells, all_embeddings[unique_rows]


def flag_cells_within(cells, layer):
    """
    Mark which cells fall inside any geometry of a layer.

    Args:
        cells: GeoDataFrame of cell points.
        layer: GeoDataFrame of polygons (concessions, predictions or labels).

    Returns:
        Boolean numpy array, True where the cell lies inside the layer.
    """
    joined = gpd.sjoin(cells[["geometry"]], layer[["geometry"]], predicate="within", how="inner")
    return cells.index.isin(joined.index)


def print_comparison(cells):
    """
    Print how well the registry agrees with the mines seen from the satellite.

    Args:
        cells: GeoDataFrame with the flag columns added in main().
    """
    mine_cells = cells[cells.is_earth_index_hit | cells.is_own_positive]
    active_concession_cells = cells[cells.is_in_active_concession]

    print("\n=== DOES THE REGISTRY MATCH? ===")
    print(f"Share of the area that is an active concession: {cells.is_in_active_concession.mean():.0%}")
    print(f"\nMine cells from Earth Index + my labels: {len(mine_cells)}")
    print(f"  ...in an ACTIVE concession:                     {mine_cells.is_in_active_concession.mean():.0%}")
    print(f"  ...in ANY concession (incl. expired/blocked):   {mine_cells.is_in_concession.mean():.0%}")
    print(f"  ...completely outside the registry:             {(~mine_cells.is_in_concession).mean():.0%}")
    print(f"\nActive concession cells: {len(active_concession_cells):,}")
    print(f"  ...where Earth Index sees a mine: {active_concession_cells.is_earth_index_hit.mean():.1%}")

    print("\nConclusion: the registry shows where mining is ALLOWED, not where it ACTUALLY happens.")
    print("Training directly on the registry would give very noisy labels.")


def main():
    sys.stdout.reconfigure(encoding="utf-8")

    export = gpd.read_file(glob.glob(EARTH_INDEX_EXPORT_PATTERN)[0])
    project_area = export[export.featureType == "aoi"].geometry.iloc[0]

    concessions = gpd.read_file(CONCESSIONS_FILE)
    active_concessions = concessions[concessions["LEYENDA"].isin(ACTIVE_CONCESSION_TYPES)]

    print("Reading Earth Index embeddings...")
    cells, embeddings = load_cells(project_area)
    print(f"Cells in the area: {len(cells):,}")

    cells["is_in_concession"] = flag_cells_within(cells, concessions)
    cells["is_in_active_concession"] = flag_cells_within(cells, active_concessions)
    cells["is_earth_index_hit"] = flag_cells_within(cells, export[export.featureType == "prediction"])
    cells["is_own_positive"] = flag_cells_within(cells, export[export.featureType == "positive_label"])
    cells["is_own_negative"] = flag_cells_within(cells, export[export.featureType == "negative_label"])

    print_comparison(cells)

    cells["lon"] = cells.geometry.x
    cells["lat"] = cells.geometry.y
    pd.DataFrame(cells.drop(columns="geometry")).to_parquet(CELLS_FILE)
    np.save(EMBEDDINGS_FILE, embeddings)
    print(f"\nSaved: {CELLS_FILE} and {EMBEDDINGS_FILE}")


if __name__ == "__main__":
    main()
