# BRA (Brazil, Tapajos bbox [-57.5,-7.5,-55.0,-4.0]) - NOT FETCHED

**Result: no data was downloaded. concessions.geojson does not exist.**

## What I found
- Official registry: ANM (Agencia Nacional de Mineracao) SIGMINE. The ANM open-data page
  (https://dadosabertos.anm.gov.br/SIGMINE, moved from https://app.anm.gov.br/dadosabertos/SIGMINE,
  old address active until 2026-06-30) is the official shapefile download.
- ArcGIS REST root listed by a directory (open-geodata.readthedocs.io): https://geo.anm.gov.br/arcgis/rest/
  I could not confirm the SIGMINE service path. My recollection (unverified) is
  .../services/SIGMINE/dados_anm/MapServer/0 (hosted at https://geo.anm.gov.br).

## Why it stopped
- geo.anm.gov.br:443 times out from this machine (curl, python and the web fetch tool all fail;
  ECONNREFUSED/timeout). Likely geo-blocking of non-Brazilian IPs or the server being down.
- dadosabertos.anm.gov.br returned HTTP 403 to curl; app.anm.gov.br connection reset.
- The SGB geoportal copy (geoportal.sgb.gov.br ... recursos_minerais_terras_indigenas_areasANM) needs a token.
- So `inspect` never ran; field names are NOT verified.

## Draft mapping (registries/BRA/mapping.json) - UNVERIFIED
Field names are from memory of the SIGMINE schema (PROCESSO, NOME, FASE, SUBS, AREA_HA, ANO; also ULTEVENTO, USO, UF).
Re-check with `inspect` and filter to gold (SUBS contains OURO) if wanted. Status choices by FASE:
- granted: CONCESSAO DE LAVRA, PERMISSAO DE LAVRA GARIMPEIRA (PLG, the artisanal gold permit; the
  key class for the classifier), LAVRA GARIMPEIRA, LICENCIAMENTO, REGISTRO DE EXTRACAO (active titles).
- pending: AUTORIZACAO DE PESQUISA (exploration alvara, not yet mining), all REQUERIMENTO DE ... phases.
- expired: DISPONIBILIDADE, APTO PARA DISPONIBILIDADE (area released/forfeited).
- other: DIREITO DE REQUERER A LAVRA (exploration finished, mining not yet requested); anything unlisted.
Caveats: status_values keys must match the real FASE text exactly, including accents; the tool may
need accent/case checking. Many Tapajos garimpos are illegal and have NO record; also PLG polygons are
often old and a permit does not prove current mining. Pesquisa areas often hold active wildcat mining.

## Needed to finish
Run from a Brazilian IP/VPN (or a machine that can reach geo.anm.gov.br), then:
  python registry_tools.py inspect https://geo.anm.gov.br/arcgis/rest/services
  fetch <layer> --mapping registries/BRA/mapping.json --out registries/BRA/concessions.geojson
Alternative needing new code: download the SIGMINE shapefile for PA from dadosabertos.anm.gov.br in a
browser and convert it with a local shapefile-to-common-schema script (not an ArcGIS REST fetch).
Trust as training labels: nothing assessed, no data.
