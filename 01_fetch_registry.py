"""
Step 1: Fetch the government mining registry.

Downloads Peru's official registry of mining concessions (INGEMMET, "Catastro Minero")
for the project area in Madre de Dios. In the fellowship, this is the job the LLM agents
are meant to do at scale: find registries, fetch them and turn them into training data.

Note: a CONCESSION is a permit to mine, not proof that a mine actually exists.
That is why the registry is checked against the satellite data in step 2.

Output: concessions.geojson
"""
import sys

import geopandas as gpd
import requests
import truststore

REGISTRY_URL = (
    "https://geocatmin.ingemmet.gob.pe/arcgis/rest/services/"
    "SERV_CATASTRO_MINERO_WGS84/MapServer/0/query"
)

# Same area as the Earth Index project: west, south, east, north.
PROJECT_BBOX = "-70.39,-13.13,-68.83,-12.24"

# Holder names are deliberately left out: they are personal data and the model does not need them.
# Field names are INGEMMET's own and are kept exactly as supplied.
REGISTRY_FIELDS = "CODIGOU,CONCESION,ESTADO,D_ESTADO,LEYENDA,SUSTANCIA,HECTAGIS,FEC_DENU,DISTRI"

OUTPUT_FILE = "concessions.geojson"
REQUEST_TIMEOUT_SECONDS = 120
TOP_VALUES_SHOWN = 10


def fetch_concessions():
    """
    Download all concessions that intersect the project area.

    Returns:
        GeoDataFrame with one row per concession, in WGS84 (EPSG:4326).
    """
    params = {
        "where": "1=1",
        "geometry": PROJECT_BBOX,
        "geometryType": "esriGeometryEnvelope",
        "inSR": 4326,
        "outSR": 4326,
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": REGISTRY_FIELDS,
        "returnGeometry": "true",
        "f": "geojson",
    }
    response = requests.get(REGISTRY_URL, params=params, timeout=REQUEST_TIMEOUT_SECONDS)
    response.raise_for_status()

    return gpd.GeoDataFrame.from_features(response.json()["features"], crs="EPSG:4326")


def print_summary(concessions):
    """
    Print what kinds of concessions the registry contains.

    Args:
        concessions: GeoDataFrame from fetch_concessions().
    """
    print(f"Number of concessions: {len(concessions)}")
    for column, label in [("D_ESTADO", "Status"), ("LEYENDA", "Type"), ("SUSTANCIA", "Mineral")]:
        print(f"\n{label} ({column}):")
        print(concessions[column].value_counts().head(TOP_VALUES_SHOWN).to_string())
    print(f"\nTotal area: {concessions['HECTAGIS'].sum():,.0f} hectares")


def main():
    # The INGEMMET server's certificate chain is only trusted via the Windows certificate store.
    truststore.inject_into_ssl()
    sys.stdout.reconfigure(encoding="utf-8")

    print("Fetching the registry from INGEMMET...")
    concessions = fetch_concessions()
    concessions.to_file(OUTPUT_FILE, driver="GeoJSON")

    print_summary(concessions)
    print(f"Saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
