"""
Steg 2: Stämmer registret med verkligheten?

Vi delar in området i Earth Index-rutor (ca 320 x 320 m) och kollar för varje ruta:
  - Ligger den i en gruvkoncession enligt registret (steg 1)?
  - Hittade Earth Index en gruva där (din Quick Search)?
  - Har du själv märkt den som positiv eller negativ?

Sedan jämför vi: hur väl stämmer registret med det som syns från satelliten?
Det är problemet "datakällorna måste stämma överens" från projektbeskrivningen.
"""
import sys
import glob
import numpy as np
import pandas as pd
import geopandas as gpd
import pyarrow.parquet as pq

sys.stdout.reconfigure(encoding="utf-8")

# --- Ladda data -------------------------------------------------------------
export = gpd.read_file(glob.glob("earth_index_*.geojson")[0])
omrade = export[export.featureType == "aoi"].geometry.iloc[0]

register = gpd.read_file("register_koncessioner.geojson")
# Aktiva koncessioner = beviljade (TITULADO) eller under handläggning (TRAMITE)
register["aktiv"] = register["LEYENDA"].isin(["TITULADO", "TRAMITE"])

print("Läser Earth Index-embeddings...")
delar = []
for fil in sorted(glob.glob("data/1*.parquet")):
    t = pq.read_table(fil)
    punkter = gpd.GeoSeries.from_wkb(t.column("geometry").to_numpy(zero_copy_only=False), crs=4326)
    inne = punkter.within(omrade).to_numpy()
    emb = np.stack(t.column("embedding").to_numpy(zero_copy_only=False)[inne]).astype(np.float32)
    delar.append((t.column("id").to_numpy()[inne], punkter[inne].reset_index(drop=True), emb))

ids = np.concatenate([d[0] for d in delar])
geom = pd.concat([d[1] for d in delar], ignore_index=True)
emb = np.concatenate([d[2] for d in delar])
_, unika = np.unique(ids, return_index=True)  # rutor kan finnas i två tiles
ids, geom, emb = ids[unika], geom.iloc[unika].reset_index(drop=True), emb[unika]

celler = gpd.GeoDataFrame({"id": ids}, geometry=geom.values, crs=4326)
print(f"Rutor i området: {len(celler):,}")

# --- Koppla ihop rutorna med registret, Earth Index och dina etiketter -------
def traffar(lager):
    j = gpd.sjoin(celler[["geometry"]], lager[["geometry"]], predicate="within", how="inner")
    return celler.index.isin(j.index)

celler["i_koncession"] = traffar(register)
celler["i_aktiv_koncession"] = traffar(register[register.aktiv])
celler["earth_index_gruva"] = traffar(export[export.featureType == "prediction"])
celler["din_positiv"] = traffar(export[export.featureType == "positive_label"])
celler["din_negativ"] = traffar(export[export.featureType == "negative_label"])

# --- Jämförelsen --------------------------------------------------------------
n = len(celler)
gruvor = celler[celler.earth_index_gruva | celler.din_positiv]
kons = celler[celler.i_aktiv_koncession]

print("\n=== HUR STÄMMER REGISTRET? ===")
print(f"Andel av området som är aktiv koncession: {celler.i_aktiv_koncession.mean():.0%}")
print(f"\nGruvrutor från Earth Index + dina etiketter: {len(gruvor)}")
print(f"  ...i en AKTIV koncession:      {gruvor.i_aktiv_koncession.mean():.0%}")
print(f"  ...i NÅGON koncession (även utgången/blockerad): {gruvor.i_koncession.mean():.0%}")
print(f"  ...helt utanför registret:     {(~gruvor.i_koncession).mean():.0%}")
print(f"\nAktiva koncessionsrutor: {len(kons):,}")
print(f"  ...där Earth Index ser en gruva: {kons.earth_index_gruva.mean():.1%}")

print("\nSlutsats: registret säger var man FÅR bryta, inte var det FAKTISKT bryts.")
print("Att träna direkt på registret skulle ge väldigt brusiga etiketter.")

# --- Spara till nästa steg -----------------------------------------------------
celler["lon"], celler["lat"] = celler.geometry.x, celler.geometry.y
pd.DataFrame(celler.drop(columns="geometry")).to_parquet("data/celler.parquet")
np.save("data/embeddings.npy", emb)
print("\nSparat: data/celler.parquet och data/embeddings.npy")
