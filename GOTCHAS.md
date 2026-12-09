# Upstream API & Data Gotchas

Known quirks discovered while building the `powjh-water-map` data pipelines:

1. **Water Quality Portal (WQP) `zip=yes` for Result downloads**
   - Uncompressed `Result/search` CSV downloads (`zip=no`) are slow and prone to mid-stream timeouts/truncation on large bounding-box queries. Always request `zip=yes` for `Result/search` and extract the CSV from the archive in memory or cache.
   - Arsenic lives under WQP characteristic type `"Inorganics, Minor, Non-metals"` (not `"Inorganics, Minor, Metals"`), so both minor metals and minor non-metals must be queried.

2. **WSEO Permitted Wells PII Exclusion & `-1` Null Sentinels**
   - The WSGS/WSEO Groundwater Atlas ArcGIS service exposes personal owner fields (`FirstName`, `LastName`, `Company`, `CreatedBy`, `FacilityName`). `scripts/fetch_wells.py` strictly omits them from `outFields` and strips them before serialization; `tests/smoke_test.py` enforces zero PII keys across every well feature.
   - WSEO encodes missing depths and static water levels as `-1` (and occasionally `-999`/`-9999`), which must be converted to `null` rather than treated as real measurements.

3. **WSGS 1:100k Surficial Geology Coverage Gap on ArcGIS REST**
   - WSGS only publishes 1:100k surficial geology as live ArcGIS REST services for the northern quads (`WestJacksonLake` OFR-2021-3 and `EastJacksonLake` OFR-2022-4, north of `43.50°N`).
   - Everything south of `43.50°N` (Wilson, Fall Creek Road, Teton Pass, Jackson, South Park, Hoback) is missing from REST. `scripts/fetch_geology.py` closes this gap by downloading the official WSGS OFR-2016-6 shapefile archive (`gis-2016-ofr-16-6.zip`, NAD27 UTM Zone 12N) and reprojecting it to WGS84 before merging.
   - West of `-111.00°W` is a thin sliver of Idaho across Teton Pass; WSGS layers stop at the Wyoming state line while USGS QFaults extends across the border.

4. **Defunct WYDEQ Endpoints**
   - Older Wyoming DEQ water-quality and 303(d) REST URLs are retired or broken. Use EPA ATTAINS (`gispub.epa.gov` / ATTAINS web services) for 303(d) impaired stream reaches and the federal Water Quality Portal (`waterqualitydata.us`) for WYDEQ/TCD/USGS/NPS monitoring results.

5. **IDEQ `9999` Specific Conductance Sentinel & USGS Missing Sentinels**
   - Idaho DEQ records in WQP use `9999` as a missing-value sentinel for specific conductance. `scripts/fetch_wq.py` filters out values `>= 9999.0` while preserving real high-conductance thermal springs (~3,200 µS/cm).
   - USGS OGC continuous telemetry occasionally reports `-999999` for sensor outages; filter out non-finite values and values `<= -99999`.

6. **GeoJSON `[lon, lat]` vs Leaflet `[lat, lon]`**
   - `data/briefing.json` focus-area `center` coordinates follow GeoJSON `[lon, lat]` order (e.g., `[-110.875, 43.475]`), whereas Leaflet `flyTo` expects `[lat, lon]`. `static/map.js` normalizes either order automatically in `flyToArea`.

7. **CARTO Basemap `API KEY REQUIRED` Placeholder Tiles**
   - `basemaps.cartocdn.com` returns HTTP `200 OK` PNG tiles reading `"API KEY REQUIRED"` rather than an HTTP error, which silently breaks tile fallbacks. The `light` basemap was switched to Esri `Canvas/World_Light_Gray_Base` + `Canvas/World_Light_Gray_Reference` (zero API key required, native zoom up to 16 with overzoom to 18).

8. **USGS National Map `USGSTopo` Native Zoom Ceiling**
   - `basemap.nationalmap.gov/.../USGSTopo/MapServer/tile/{z}/{y}/{x}` returns HTTP 404 above zoom 16. Always set `maxNativeZoom: 16, maxZoom: 18` on the Leaflet `TileLayer` so zooming into z17–18 cleanly overzooms existing z16 tiles.

9. **USGS NGMDB Scanned Geologic Map Tile Caches (`mvCache24K` / `mvCache63K`)**
   - `https://ngmdb.usgs.gov/imagery/rest/services/mvCaches/mvCache24K/ImageServer/tile/{z}/{y}/{x}` (1:24,000 quads) and `mvCache63K` (1:62,500 Grand Teton `I-2031`) do **not** emit CORS headers. Never set `crossOrigin` on their Leaflet `TileLayer` options, or browsers will refuse to render the tiles.
   - Native tile caches stop at zoom 15 (`mvCache24K`) and zoom 14 (`mvCache63K`); configure `maxNativeZoom: 15` / `maxNativeZoom: 14` with `maxZoom: 18` for clean overzooming.
   - Unmapped extents return transparent PNGs, so stacking the raster sheets on `geolRasterPane` lets the underlying basemap show through cleanly where no quad exists.
