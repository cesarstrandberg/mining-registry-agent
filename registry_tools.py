"""
Tools for the registry agent: inspect, fetch and validate government mining registries.

The agent (.claude/agents/registry-finder.md) decides WHICH registry to use and HOW its
fields translate; these tools do the mechanical work in plain Python, so thousands of
rows never pass through the language model. That keeps runs cheap and the data exact.

Every registry is converted to one common schema, so data from different countries
can be compared and used as training labels in the same way:

    source_id   the registry's own id for the concession
    name        the concession's name
    status      granted | pending | expired | other
    raw_status  the registry's own status text, kept for checking the translation
    mineral     what may be mined, as written in the registry
    area_ha     area in hectares
    date        application or grant date, as written in the registry
    country     ISO 3166 alpha-3 code, e.g. PER
    source_url  the layer the row came from

Holder names are never stored: they are personal data and the model does not need them.

Usage:
    python registry_tools.py inspect <service or layer url>
    python registry_tools.py fetch <layer url> --mapping <mapping.json> --out <file.geojson>
    python registry_tools.py merge <a.geojson> <b.geojson> ... --out <file.geojson>
    python registry_tools.py validate <file.geojson>
"""
import argparse
import json
import re
import sys

import geopandas as gpd
import pandas as pd
import requests
import truststore

COMMON_FIELDS = ["source_id", "name", "status", "raw_status", "mineral", "area_ha", "date",
                 "country", "source_url"]
ALLOWED_STATUSES = {"granted", "pending", "expired", "other"}

# Field names or aliases that usually hold people's names, companies or addresses;
# masked in samples and never fetched.
PERSONAL_FIELD_PATTERN = re.compile(
    r"titular|holder|owner|propiet|empresa|socio|cpf|cnpj|\brut\b|dni|direcc|address|endere",
    re.IGNORECASE)

REQUEST_TIMEOUT_SECONDS = 120
SAMPLE_ROW_COUNT = 3
PAGE_SIZE = 1000
MAX_FEATURES = 50000
TOP_VALUES_SHOWN = 10


def get_json(url, params=None, use_post=False):
    """
    Request a URL and parse the JSON reply, raising on HTTP or ArcGIS errors.

    Args:
        url: address to request.
        params: query parameters.
        use_post: send the parameters as a POST form instead of in the URL. Needed for long
                  lists of object ids: some servers (e.g. Colombia's ANM) reject long URLs.

    Returns:
        The parsed JSON as a dict.
    """
    if use_post:
        response = requests.post(url, data=params, timeout=REQUEST_TIMEOUT_SECONDS)
    else:
        response = requests.get(url, params=params, timeout=REQUEST_TIMEOUT_SECONDS)
    response.raise_for_status()
    data = response.json()
    # ArcGIS reports errors with HTTP 200 and an "error" object in the body.
    if isinstance(data, dict) and "error" in data:
        raise RuntimeError(f"Server error from {url}: {data['error']}")

    return data


def is_personal_field(field):
    """
    Tell whether an ArcGIS field probably holds personal data.

    Args:
        field: field description from the layer's JSON, with "name" and maybe "alias".

    Returns:
        True if the name or the alias matches PERSONAL_FIELD_PATTERN.
    """
    # Checking the alias too matters: e.g. Peru's holder field is TIT_CONCES, alias "Titular".
    return bool(PERSONAL_FIELD_PATTERN.search(field["name"])
                or PERSONAL_FIELD_PATTERN.search(field.get("alias") or ""))


def fetch_object_ids(url, query):
    """
    List the object ids matching a query. Works on every ArcGIS server, unlike paging.

    Args:
        url: layer url.
        query: query parameters (where, geometry filter...).

    Returns:
        Sorted list of object ids.
    """
    reply = get_json(f"{url}/query", {**query, "returnIdsOnly": "true", "f": "json"})
    return sorted(reply.get("objectIds") or [])


def inspect_service(url):
    """
    Print what an ArcGIS REST service or layer contains, for the agent to decide on a mapping.

    For a service: its layers. For a layer: geometry type, feature count, fields, the most
    common values of status-like fields, and a few sample rows with personal data hidden.

    Args:
        url: a MapServer/FeatureServer url, or one of its layers (ending in /<number>).
    """
    info = get_json(url, {"f": "json"})

    if "layers" in info and "fields" not in info:
        print(f"Service: {info.get('mapName') or info.get('serviceDescription', '')[:100]}")
        for layer in info["layers"]:
            print(f"  layer {layer['id']}: {layer['name']}  ->  {url.rstrip('/')}/{layer['id']}")
        return

    print(f"Layer: {info.get('name')}   geometry: {info.get('geometryType')}")
    count = get_json(f"{url}/query", {"where": "1=1", "returnCountOnly": "true", "f": "json"})
    print(f"Features: {count.get('count')}   max per request: {info.get('maxRecordCount')}")

    fields = info.get("fields", [])
    print("\nFields:")
    for field in fields:
        marker = "  (personal - never fetched)" if is_personal_field(field) else ""
        print(f"  {field['name']:<20} {field['type']:<22} {field.get('alias', '')}{marker}")

    # Ask only for non-personal fields, so personal data never even leaves the server.
    safe_fields = [field["name"] for field in fields
                   if not is_personal_field(field) and field["type"] != "esriFieldTypeGeometry"]
    sample_ids = fetch_object_ids(url, {"where": "1=1"})[:SAMPLE_ROW_COUNT]
    sample = get_json(f"{url}/query", {"objectIds": ",".join(map(str, sample_ids)),
                                       "outFields": ",".join(safe_fields),
                                       "returnGeometry": "false", "f": "json"})
    print("\nSample rows:")
    for feature in sample.get("features", []):
        print("  " + json.dumps(feature["attributes"], ensure_ascii=False))


def fetch_layer(url, mapping):
    """
    Download every feature of a layer and convert it to the common schema.

    Args:
        url: layer url, ending in /<number>.
        mapping: dict with "country", "fields" (common field -> source field, or null),
                 "status_values" (source status -> granted/pending/expired/other)
                 and optionally "where" (a SQL filter), "bbox" ([west, south, east, north]
                 in degrees, to fetch one area only) and "area_unit" ("ha" or "m2").

    Returns:
        GeoDataFrame in the common schema, WGS84.
    """
    layer_fields = get_json(url, {"f": "json"}).get("fields", [])
    personal_names = {field["name"] for field in layer_fields if is_personal_field(field)}
    source_fields = sorted({field for field in mapping["fields"].values() if field})
    requested_personal = [field for field in source_fields if field in personal_names
                          or PERSONAL_FIELD_PATTERN.search(field)]
    if requested_personal:
        raise ValueError(f"The mapping asks for personal-data fields, which are never fetched: "
                         f"{requested_personal}")

    filter_query = {"where": mapping.get("where", "1=1")}
    if "bbox" in mapping:
        filter_query.update({"geometry": ",".join(str(value) for value in mapping["bbox"]),
                             "geometryType": "esriGeometryEnvelope", "inSR": 4326,
                             "spatialRel": "esriSpatialRelIntersects"})

    object_ids = fetch_object_ids(url, filter_query)
    if not object_ids:
        raise RuntimeError(f"No features match the query on {url}")
    if len(object_ids) > MAX_FEATURES:
        raise RuntimeError(f"{len(object_ids):,} features is more than the {MAX_FEATURES:,} limit; "
                           "narrow the request with 'bbox' or 'where'")

    pages = []
    for start in range(0, len(object_ids), PAGE_SIZE):
        chunk = object_ids[start:start + PAGE_SIZE]
        page = get_json(f"{url}/query", {"objectIds": ",".join(map(str, chunk)),
                                         "outFields": ",".join(source_fields),
                                         "returnGeometry": "true", "outSR": 4326, "f": "geojson"},
                        use_post=True)
        pages.append(gpd.GeoDataFrame.from_features(page.get("features", []), crs="EPSG:4326"))
        print(f"  fetched {min(start + PAGE_SIZE, len(object_ids)):,} of {len(object_ids):,}...",
              file=sys.stderr)

    raw = pd.concat(pages, ignore_index=True)
    return convert_to_common_schema(raw, mapping, url)


def convert_to_common_schema(raw, mapping, url):
    """
    Rename and translate the source fields into the common schema.

    Args:
        raw: GeoDataFrame with the source fields.
        mapping: see fetch_layer().
        url: the layer url, stored as source_url.

    Returns:
        GeoDataFrame with exactly the COMMON_FIELDS plus geometry.
    """
    fields = mapping["fields"]
    converted = gpd.GeoDataFrame(geometry=raw.geometry, crs="EPSG:4326")

    for common_field in ["source_id", "name", "mineral", "date"]:
        source_field = fields.get(common_field)
        converted[common_field] = raw[source_field].astype(str) if source_field else None

    date_field = fields.get("date")
    if date_field and pd.api.types.is_numeric_dtype(raw[date_field]):
        # ArcGIS sends dates as milliseconds since 1970; store them as readable YYYY-MM-DD.
        converted["date"] = pd.to_datetime(raw[date_field], unit="ms", errors="coerce").dt.strftime("%Y-%m-%d")

    status_field = fields.get("status")
    raw_status = raw[status_field].astype(str) if status_field else pd.Series("unknown", index=raw.index)
    converted["raw_status"] = raw_status
    converted["status"] = raw_status.map(mapping.get("status_values", {})).fillna("other")

    area_field = fields.get("area_ha")
    if area_field:
        area = pd.to_numeric(raw[area_field], errors="coerce")
        converted["area_ha"] = area / 10000 if mapping.get("area_unit") == "m2" else area
    else:
        # Compute the area from the shape in an equal-area projection when the registry has none.
        converted["area_ha"] = raw.geometry.to_crs("ESRI:54009").area / 10000

    converted["country"] = mapping["country"]
    converted["source_url"] = url

    return converted[COMMON_FIELDS + ["geometry"]]


def merge_files(paths):
    """
    Join several files in the common schema, e.g. one per layer of the same registry.

    Args:
        paths: GeoJSON files written by fetch.

    Returns:
        GeoDataFrame with the rows of every file, WGS84.
    """
    parts = [gpd.read_file(path) for path in paths]
    merged = pd.concat(parts, ignore_index=True)
    return gpd.GeoDataFrame(merged[COMMON_FIELDS + ["geometry"]], crs="EPSG:4326")


def validate_file(path):
    """
    Check that a file follows the common schema and print a summary.

    Args:
        path: GeoJSON file written by fetch.

    Returns:
        True if every check passed.
    """
    data = gpd.read_file(path)
    problems = []

    missing = [field for field in COMMON_FIELDS if field not in data.columns]
    if missing:
        problems.append(f"missing fields: {missing}")
    if "status" in data.columns:
        unknown = set(data.status.unique()) - ALLOWED_STATUSES
        if unknown:
            problems.append(f"status values outside {sorted(ALLOWED_STATUSES)}: {sorted(unknown)}")
    personal = [column for column in data.columns if PERSONAL_FIELD_PATTERN.search(column)]
    if personal:
        problems.append(f"personal-data fields present: {personal}")
    invalid_shapes = int((~data.geometry.is_valid).sum())
    empty_shapes = int(data.geometry.is_empty.sum())
    if empty_shapes:
        problems.append(f"{empty_shapes} empty geometries")

    print(f"Rows: {len(data):,}   countries: {sorted(data.country.unique()) if 'country' in data else '?'}")
    if "status" in data.columns:
        print("\nStatus (common -> share):")
        print(data.status.value_counts(normalize=True).round(3).to_string())
        print("\nHow raw statuses were translated (most common):")
        translation = data.groupby(["raw_status", "status"]).size().sort_values(ascending=False)
        print(translation.head(TOP_VALUES_SHOWN).to_string())
    if "area_ha" in data.columns:
        print(f"\nTotal area: {data.area_ha.sum():,.0f} ha   median concession: {data.area_ha.median():,.1f} ha")
    print(f"Bounding box: {[round(value, 2) for value in data.total_bounds]}")
    print(f"Invalid shapes (often fixable, not fatal): {invalid_shapes}")

    if problems:
        print("\nPROBLEMS:")
        for problem in problems:
            print(f"  - {problem}")
        return False

    print("\nAll checks passed.")
    return True


def main():
    # Some government servers are only trusted through the operating system's certificate store.
    truststore.inject_into_ssl()
    sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Inspect, fetch and validate mining registries.")
    commands = parser.add_subparsers(dest="command", required=True)

    inspect_parser = commands.add_parser("inspect", help="show the layers or fields of an ArcGIS service")
    inspect_parser.add_argument("url")

    fetch_parser = commands.add_parser("fetch", help="download a layer into the common schema")
    fetch_parser.add_argument("url")
    fetch_parser.add_argument("--mapping", required=True, help="JSON file describing the field mapping")
    fetch_parser.add_argument("--out", required=True, help="output GeoJSON file")

    merge_parser = commands.add_parser("merge", help="join files from several layers into one")
    merge_parser.add_argument("paths", nargs="+")
    merge_parser.add_argument("--out", required=True, help="output GeoJSON file")

    validate_parser = commands.add_parser("validate", help="check a file against the common schema")
    validate_parser.add_argument("path")

    arguments = parser.parse_args()
    if arguments.command == "inspect":
        inspect_service(arguments.url)
    elif arguments.command == "fetch":
        with open(arguments.mapping, encoding="utf-8") as mapping_file:
            mapping = json.load(mapping_file)
        result = fetch_layer(arguments.url, mapping)
        result.to_file(arguments.out, driver="GeoJSON")
        print(f"Saved {len(result):,} concessions to {arguments.out}")
    elif arguments.command == "merge":
        result = merge_files(arguments.paths)
        result.to_file(arguments.out, driver="GeoJSON")
        print(f"Saved {len(result):,} concessions to {arguments.out}")
    elif arguments.command == "validate":
        if not validate_file(arguments.path):
            sys.exit(1)


if __name__ == "__main__":
    main()
