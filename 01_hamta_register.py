"""
Steg 1: Hämta myndighetsregistret.

Vi hämtar Perus officiella register över gruvkoncessioner (INGEMMET, "Catastro Minero")
för projektområdet i Madre de Dios. I fellowshipen är det här jobbet som LLM-agenterna
ska göra i stor skala: hitta register, hämta dem och göra om dem till träningsdata.

Obs: en KONCESSION är ett tillstånd att få bryta, inte bevis på att det faktiskt finns en gruva.
Därför måste vi kontrollera registret mot satellitdatan (steg 2).
"""
import sys
import requests
import geopandas as gpd
import truststore

# Använd Windows egna certifikat (INGEMMET-servern kräver det).
truststore.inject_into_ssl()
sys.stdout.reconfigure(encoding="utf-8")

URL = ("https://geocatmin.ingemmet.gob.pe/arcgis/rest/services/"
       "SERV_CATASTRO_MINERO_WGS84/MapServer/0/query")

# Projektområdet (samma som i Earth Index): väst, syd, öst, norr
BBOX = "-70.39,-13.13,-68.83,-12.24"

# Vi tar inte med innehavarnas namn (personuppgifter) - de behövs inte.
FALT = "CODIGOU,CONCESION,ESTADO,D_ESTADO,LEYENDA,SUSTANCIA,HECTAGIS,FEC_DENU,DISTRI"

params = {
    "where": "1=1",
    "geometry": BBOX,
    "geometryType": "esriGeometryEnvelope",
    "inSR": 4326,
    "outSR": 4326,
    "spatialRel": "esriSpatialRelIntersects",
    "outFields": FALT,
    "returnGeometry": "true",
    "f": "geojson",
}

print("Hämtar registret från INGEMMET...")
svar = requests.get(URL, params=params, timeout=120)
svar.raise_for_status()
data = svar.json()

reg = gpd.GeoDataFrame.from_features(data["features"], crs="EPSG:4326")
reg.to_file("register_koncessioner.geojson", driver="GeoJSON")

print(f"Antal koncessioner: {len(reg)}")
print("\nStatus (D_ESTADO):")
print(reg["D_ESTADO"].value_counts().head(10).to_string())
print("\nTyp (LEYENDA):")
print(reg["LEYENDA"].value_counts().head(10).to_string())
print("\nMineral (SUSTANCIA):")
print(reg["SUSTANCIA"].value_counts().head(10).to_string())
print(f"\nTotal yta: {reg['HECTAGIS'].sum():,.0f} hektar")
print("Sparat: register_koncessioner.geojson")
