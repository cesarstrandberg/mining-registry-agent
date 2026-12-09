"""
Steg 6: Rita en karta med resultatet.

Öppna karta.html i webbläsaren. Lagren går att slå av och på uppe till höger:
  - Gult:  rutor där VÅR modell tror att det finns en gruva (>90 %)
  - Lila:  Earth Index Quick Search (det du gjorde i appen)
  - Blått: aktiva gruvkoncessioner enligt registret
"""
import sys
import pandas as pd
import geopandas as gpd
import folium

sys.stdout.reconfigure(encoding="utf-8")

celler = pd.read_parquet("data/celler.parquet")
register = gpd.read_file("register_koncessioner.geojson")
aktiva = register[register.LEYENDA.isin(["TITULADO", "TRAMITE"])].copy()
aktiva["geometry"] = aktiva.geometry.simplify(0.0005)

karta = folium.Map(location=[-12.75, -69.7], zoom_start=10, tiles=None)
folium.TileLayer(
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    attr="Esri World Imagery", name="Satellit").add_to(karta)

folium.GeoJson(
    aktiva[["CONCESION", "LEYENDA", "geometry"]], name="Registret: aktiva koncessioner",
    style_function=lambda f: {"color": "#3b82f6", "weight": 1, "fillOpacity": 0.08},
    tooltip=folium.GeoJsonTooltip(["CONCESION", "LEYENDA"])).add_to(karta)

def punkter(urval, namn, farg):
    lager = folium.FeatureGroup(name=namn)
    for r in urval.itertuples():
        folium.CircleMarker([r.lat, r.lon], radius=3, color=farg, fill=True,
                            fill_opacity=0.9, weight=0).add_to(lager)
    lager.add_to(karta)

punkter(celler[celler.earth_index_gruva], "Earth Index Quick Search", "#a855f7")
punkter(celler[celler.sannolikhet > 0.9], "Vår modell (>90 %)", "#facc15")

folium.LayerControl(collapsed=False).add_to(karta)
karta.save("karta.html")
print("Sparat: karta.html - öppna den i webbläsaren")
