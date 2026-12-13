# COL - Colombia (Agencia Nacional de Minería, ANM)

- Source: ANM geographic services (AnnA Minería), ArcGIS REST MapServer
  `https://geo.anm.gov.co/webgis/rest/services/ANM/ServiciosGeograficosANM/MapServer`
  (the path is `/webgis/rest/`, not `/arcgis/rest/`). Official government service.
- Layers fetched: 1 "Titulo Minero" (6,236 titles nationwide) and 2 "Solicitud Minera" (8,436 applications nationwide).
  Layer 0 is a group layer with no geometry. Other layers (ethnic zones, strategic areas, etc.) were not used.
- Fetched: 2026-12-13, bbox [-77.5, 5.0, -74.5, 8.5]. Rows: 4,962 (1,653 titles + 3,309 applications). Validation: all checks passed (33 invalid shapes, 0.7%).
- Files: `mapping.json` (titles), `mapping_solicitudes.json` (applications), `concessions.geojson` (both merged, polygons, WGS84).
- How to refetch (POST paging, fixed in registry_tools.py on 2026-12-13; this server returns HTTP 404 for long GET urls):
  `fetch <MapServer>/1 --mapping registries/COL/mapping.json --out titles.geojson`,
  `fetch <MapServer>/2 --mapping registries/COL/mapping_solicitudes.json --out applications.geojson`,
  then `merge titles.geojson applications.geojson --out registries/COL/concessions.geojson`. Same 4,962 rows as the first run.
- Fields: source_id=CODIGO_EXPEDIENTE, status=ESTADO, mineral=MINERALES, area_ha=AREA_HA, date=FECHA_DE_INSCRIPCION (titles) or
  FECHA_DE_SOLICITUD (applications). `name` is empty: the layers have no concession name. Holder/applicant fields
  (NOMBRE_DE_TITULAR, NOMBRE_SOLICITANTE, ID numbers) were not fetched. You can tell titles from applications by raw_status.

## Status translation (raw value -> common, rows in bbox)
- Activo -> granted (1559)
- Suspendido -> other (87): a title still exists but is suspended; I did not count it as granted
- Terminado -> expired (5); Titulo terminado-en proceso de liquidacion -> expired (2)
- Solicitud en evaluación -> pending (3235); Radicación documentos -> pending (24)
- Solicitud en evaluación con prerrogativa de explotación -> pending (10); ... sin prerrogativa ... -> pending (1)
- Solicitud archivada -> expired (2): an application closed without a title (a guess; "expired" fits loosely)
- Solicitud Suspendida -> other (26); Solicitud suspendida con prerrogativa de explotación -> other (2)
- Declarada -> other (9): meaning unclear (possibly a declared special area); not guessed

## Gold
Mineral text is present on every row. Rows mentioning ORO (whole word, includes "MINERALES DE ORO Y SUS CONCENTRADOS"): 3,696 of 4,962
(granted 926, pending 2,651, other 114, expired 5). The field lists every mineral the title covers, so ORO does not mean gold is mined there.

## Caveats and trust
- The bbox is a rectangle that also takes in parts of the Antioquia and Chocó departments and much of the Andean region.
  The area is about 4.2 million ha in total, with median 149 ha.
- Titles layer holds mostly "Activo" titles (1,559 of 1,653 in the area). Historic terminated titles are nearly absent, so there are
  few "expired" labels (9), and the layer cannot be used for "former" mining areas.
- Applications are 66% of the rows. Pending applications are not proof of mining, and many may be overlaps with other titles.
- The layer is the legal registry. Most small-scale gold mining in Bajo Cauca/Chocó is informal or illegal and lies outside these
  polygons, so absence of a polygon does not mean absence of mining.
- Trust: good for "legal title/application exists here"; weak as a mining-activity label. Use the granted + ORO + Explotación stage
  subset with care (the ETAPA field was not fetched; adding it would help).
