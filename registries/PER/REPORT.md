# Peru: mining concession registry

- **Source:** INGEMMET (Instituto Geológico, Minero y Metalúrgico), Catastro Minero
- **Layer:** https://geocatmin.ingemmet.gob.pe/arcgis/rest/services/SERV_CATASTRO_MINERO_WGS84/MapServer/0
- **Area:** Madre de Dios project area, bbox -70.39, -13.13, -68.83, -12.24
- **Rows:** 1,983 concessions (country-wide layer: 68,763)
- **Written by hand** as the reference example for the registry-finder agent.

## Status translation (field LEYENDA)
| Raw | Common | Why |
|---|---|---|
| TITULADO | granted | Title issued |
| TRAMITE | pending | Application in progress |
| EXTINGUIDO | expired | Concession ended |
| BLOQUEADO, OTROS | other | Blocked or unclear; 62 % of rows |

## Caveats
- A concession is a permit, not a mine: in step 2, 86 % of mines seen from the satellite
  lay outside the registry, and only 0.3 % of active concession cells showed a mine.
- Concession names can contain people's names; holder and address fields are not fetched.
- The registry is live and changes between fetches (1,984 rows on 2026-12-09).
