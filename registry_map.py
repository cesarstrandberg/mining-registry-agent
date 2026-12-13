"""
Draw one country's registry, as fetched by the registry agent, on a satellite map.

Each status (granted, pending, expired, other) is its own layer that can be toggled in the
top right corner. Hover a polygon to see the registry's own status text, the minerals and
the date. A box in the bottom left sums up what the agent fetched.

Usage:  python registry_map.py <ISO3>          e.g.  python registry_map.py COL
Input:  registries/<ISO3>/concessions.geojson (from registry_tools.py fetch)
Output: registries/<ISO3>/map.html
"""
import sys

import folium
import geopandas as gpd

REGISTRY_FOLDER = "registries"
# Simplifying the polygons keeps the page small enough to open quickly.
SIMPLIFY_TOLERANCE_DEGREES = 0.0005
START_ZOOM = 8
GOLD_PATTERN = r"\bORO\b|\bOURO\b|\bGOLD\b|\bAU\b"

SATELLITE_TILES = ("https://server.arcgisonline.com/ArcGIS/rest/services/"
                   "World_Imagery/MapServer/tile/{z}/{y}/{x}")
# Drawn in this order, so the rarer layers end up on top.
STATUS_STYLES = {
    "pending": {"color": "#facc15", "label": "Pending (application)"},
    "granted": {"color": "#22c55e", "label": "Granted (title in force)"},
    "other": {"color": "#a855f7", "label": "Other (e.g. suspended)"},
    "expired": {"color": "#ef4444", "label": "Expired"},
}
TOOLTIP_FIELDS = ["source_id", "raw_status", "mineral", "date", "area_ha"]
TOOLTIP_ALIASES = ["Id", "Registry status", "Minerals", "Date", "Area (ha)"]


def build_summary_html(concessions, country):
    """
    Build the summary box: row counts per status and how many mention gold.

    Args:
        concessions: GeoDataFrame in the common schema.
        country: ISO3 code.

    Returns:
        HTML for a fixed box in the bottom left corner.
    """
    mentions_gold = concessions.mineral.fillna("").str.upper().str.contains(GOLD_PATTERN)
    rows = ""
    for status, style in STATUS_STYLES.items():
        count = int((concessions.status == status).sum())
        gold = int((mentions_gold & (concessions.status == status)).sum())
        rows += (f"<tr><td><span style='color:{style['color']}'>&#9632;</span> {style['label']}</td>"
                 f"<td align='right'>{count:,}</td><td align='right'>{gold:,}</td></tr>")

    return (f"<div style='position:fixed;bottom:20px;left:20px;z-index:9999;background:white;"
            f"padding:10px 12px;border-radius:6px;font:13px sans-serif;box-shadow:0 1px 4px #0004'>"
            f"<b>{country}: {len(concessions):,} areas in the registry</b><br>"
            f"<span style='color:#666'>{concessions.source_url.iloc[0].split('/rest/')[0]}</span>"
            f"<table style='margin-top:6px'><tr><th align='left'>Status</th><th>Rows</th>"
            f"<th>Gold</th></tr>{rows}</table>"
            f"<span style='color:#666'>Gold = the title lists gold, not proof that it is mined.</span>"
            f"</div>")


def draw_registry_map(country):
    """
    Draw the registry of one country and save it as registries/<country>/map.html.

    Args:
        country: ISO3 code, e.g. COL.

    Returns:
        Path of the saved map.
    """
    concessions = gpd.read_file(f"{REGISTRY_FOLDER}/{country}/concessions.geojson")
    concessions["geometry"] = concessions.geometry.simplify(SIMPLIFY_TOLERANCE_DEGREES)
    concessions["area_ha"] = concessions.area_ha.round(1)
    # geopandas reads YYYY-MM-DD as timestamps, which the map cannot store; keep them as text.
    concessions["date"] = concessions.date.astype(str).str[:10]

    west, south, east, north = concessions.total_bounds
    map_view = folium.Map(location=[(south + north) / 2, (west + east) / 2],
                          zoom_start=START_ZOOM, tiles=None)
    folium.TileLayer(SATELLITE_TILES, attr="Esri World Imagery", name="Satellite").add_to(map_view)

    for status, style in STATUS_STYLES.items():
        subset = concessions[concessions.status == status]
        if subset.empty:
            continue
        folium.GeoJson(
            subset[TOOLTIP_FIELDS + ["geometry"]],
            name=f"{style['label']} ({len(subset):,})",
            # Bind the color now; a plain lambda would see the last loop value.
            style_function=lambda feature, color=style["color"]: {
                "color": color, "weight": 1, "fillOpacity": 0.15},
            tooltip=folium.GeoJsonTooltip(TOOLTIP_FIELDS, aliases=TOOLTIP_ALIASES)).add_to(map_view)

    map_view.get_root().html.add_child(folium.Element(build_summary_html(concessions, country)))
    folium.LayerControl(collapsed=False).add_to(map_view)
    map_view.fit_bounds([[south, west], [north, east]])

    path = f"{REGISTRY_FOLDER}/{country}/map.html"
    map_view.save(path)
    return path


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) != 2:
        sys.exit("Usage: python registry_map.py <ISO3>")

    path = draw_registry_map(sys.argv[1].upper())
    print(f"Saved: {path} - open it in a browser")


if __name__ == "__main__":
    main()
