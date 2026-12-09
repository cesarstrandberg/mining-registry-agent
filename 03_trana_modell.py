"""
Steg 3-5: Träna en baseline-modell på Earth Index-embeddings och utvärdera den.

Modell: logistisk regression - den enklaste klassificeraren som finns.
Den får 384 tal per ruta (embeddingen) och lär sig svara "gruva" eller "inte gruva".

Vi gör tre experiment:
  A) Etiketter från Earth Index + dig, slumpmässig uppdelning av test-data
  B) Samma etiketter, men GEOGRAFISK uppdelning (testar i områden modellen aldrig sett)
  C) Etiketter direkt från REGISTRET - vad händer om man litar blint på myndighetsdatan?
"""
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, GroupKFold
from sklearn.metrics import precision_score, recall_score

sys.stdout.reconfigure(encoding="utf-8")
rng = np.random.default_rng(42)

celler = pd.read_parquet("data/celler.parquet")
emb = np.load("data/embeddings.npy")

# --- Etiketter ---------------------------------------------------------------
# Positiva: rutor som Earth Index hittade eller som du märkte som gruva.
pos = (celler.earth_index_gruva | celler.din_positiv).to_numpy()
# Negativa: dina negativa + 5000 slumpade rutor (nästan allt är skog, precis som
# Earth Index "random negatives"). Några slumpade kan råka vara gruvor = brus.
kandidater = np.where(~pos)[0]
slump = rng.choice(kandidater, 5000, replace=False)
neg = celler.din_negativ.to_numpy().copy()
neg[slump] = True

idx = np.where(pos | neg)[0]
X, y = emb[idx], pos[idx].astype(int)
print(f"Träningsdata: {y.sum()} gruvor, {(1 - y).sum()} inte-gruvor\n")

def modell():
    return LogisticRegression(max_iter=2000, class_weight="balanced")

def visa(namn, y_sant, y_gissat):
    p = precision_score(y_sant, y_gissat, zero_division=0)
    r = recall_score(y_sant, y_gissat, zero_division=0)
    print(f"{namn:<45} precision {p:5.0%}   recall {r:5.0%}")

# --- A) Slumpmässig uppdelning ---------------------------------------------------
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
visa("A) Slumpmässig uppdelning", yte, modell().fit(Xtr, ytr).predict(Xte))

# --- B) Geografisk uppdelning -----------------------------------------------------
# Dela kartan i block på ca 11 x 11 km. Testa alltid på block modellen inte tränat på.
block = (np.floor(celler.lon.to_numpy()[idx] / 0.1).astype(int) * 1000
         + np.floor(celler.lat.to_numpy()[idx] / 0.1).astype(int))
y_gissat = np.zeros_like(y)
for tr, te in GroupKFold(n_splits=5).split(X, y, block):
    y_gissat[te] = modell().fit(X[tr], y[tr]).predict(X[te])
visa("B) Geografisk uppdelning (ärligare)", y, y_gissat)

# --- C) Träna på registret ----------------------------------------------------------
# Positiva = rutor i aktiv koncession. Utvärdera mot de "riktiga" gruvetiketterna.
y_reg = celler.i_aktiv_koncession.to_numpy()[idx].astype(int)
y_gissat = np.zeros_like(y)
for tr, te in GroupKFold(n_splits=5).split(X, y, block):
    y_gissat[te] = modell().fit(X[tr], y_reg[tr]).predict(X[te])
visa("C) Tränad på registret som etiketter", y, y_gissat)

# --- Slutlig modell: träna på allt, kör på hela området ----------------------------
slutlig = modell().fit(X, y)
celler["sannolikhet"] = slutlig.predict_proba(emb)[:, 1]
celler.to_parquet("data/celler.parquet")
hittade = (celler.sannolikhet > 0.9).sum()
print(f"\nSlutlig modell: {hittade:,} rutor med >90 % sannolikhet för gruva "
      f"(Earth Index Quick Search gav {int(celler.earth_index_gruva.sum())})")
print("Sparat sannolikheter i data/celler.parquet")
