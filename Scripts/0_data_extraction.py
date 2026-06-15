import os
import time
import numpy as np
import geopandas as gpd
import rasterio
import atlite
from rasterio.features import shapes
from shapely.geometry import shape, Polygon, Point
import requests

import dask.array as da
from dask.diagnostics import ProgressBar


# ====================================================
# General helpers
# ====================================================

def safe_union(gdf):
    """
    Compatible replacement for deprecated unary_union.
    """
    try:
        return gdf.geometry.union_all()
    except Exception:
        return gdf.unary_union


def write_empty_geoparquet(output_path, crs="EPSG:4326", columns=None):
    """
    Write an empty GeoDataFrame safely.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    if columns is None:
        columns = {}

    gdf = gpd.GeoDataFrame(
        columns,
        geometry=[],
        crs=crs,
    )

    gdf.to_parquet(output_path, index=False)
    print(f"[EMPTY] Wrote empty file: {output_path}")


# ====================================================
# EV helper
# ====================================================

def build_ev_query(minx, miny, maxx, maxy, include_ways=False):
    """
    Build Overpass query for EV charging stations.

    For stability, node-only is used by default.
    Large country-level node+way+relation queries often trigger 406 errors.
    """

    if include_ways:
        query = f"""
        [out:json][timeout:300];
        (
          node["amenity"="charging_station"]({miny},{minx},{maxy},{maxx});
          way["amenity"="charging_station"]({miny},{minx},{maxy},{maxx});
        );
        out center;
        """
    else:
        query = f"""
        [out:json][timeout:300];
        (
          node["amenity"="charging_station"]({miny},{minx},{maxy},{maxx});
        );
        out body;
        """

    return query


def request_overpass(query, timeout=300):
    """
    Query Overpass API using POST and fallback mirrors.
    """

    urls = [
        "https://overpass-api.de/api/interpreter",
        "https://overpass.kumi.systems/api/interpreter",
        "https://overpass.openstreetmap.ru/api/interpreter",
    ]

    headers = {
        "User-Agent": "H2Optima research workflow / Snakemake EV extraction"
    }

    last_error = None

    for url in urls:
        print(f"[EV] Trying Overpass endpoint: {url}")

        try:
            response = requests.post(
                url,
                data={"data": query},
                headers=headers,
                timeout=timeout,
            )

            if response.status_code == 200:
                print(f"[EV] Overpass request successful: {url}")
                return response.json()

            print(
                f"[EV] Overpass endpoint failed with status "
                f"{response.status_code}: {url}"
            )
            last_error = response.text[:500]

        except Exception as e:
            print(f"[EV] Overpass request failed at {url}: {e}")
            last_error = e

        time.sleep(5)

    raise RuntimeError(f"[EV] All Overpass endpoints failed. Last error: {last_error}")


def parse_ev_elements(elements):
    """
    Convert Overpass elements to GeoDataFrame records.
    """

    records = []

    for element in elements:
        etype = element.get("type")

        if etype == "node":
            lon = element.get("lon")
            lat = element.get("lat")

            if lon is None or lat is None:
                continue

            record = {
                "osm_id": element.get("id"),
                "osm_type": etype,
                "geometry": Point(lon, lat),
            }
            record.update(element.get("tags", {}))
            records.append(record)

        elif etype == "way" and "center" in element:
            lon = element["center"].get("lon")
            lat = element["center"].get("lat")

            if lon is None or lat is None:
                continue

            record = {
                "osm_id": element.get("id"),
                "osm_type": etype,
                "geometry": Point(lon, lat),
            }
            record.update(element.get("tags", {}))
            records.append(record)

    if not records:
        return gpd.GeoDataFrame(
            {"osm_id": [], "osm_type": []},
            geometry=[],
            crs="EPSG:4326",
        )

    return gpd.GeoDataFrame(records, geometry="geometry", crs="EPSG:4326")


def run_ev(snakemake_obj):
    """
    Entry point for rule get_ev_stations.

    Reads country shapes, builds a bounding box for the selected country,
    queries Overpass for EV charging stations, clips them to country geometry,
    and saves them as GeoParquet.
    """

    shapes_path = str(snakemake_obj.input.shapes)
    output_path = str(snakemake_obj.output.ev)
    country_iso = str(snakemake_obj.wildcards.country)

    print(f"[EV] Running EV query for country: {country_iso}")
    print(f"[EV] Using country shapes: {shapes_path}")
    print(f"[EV] Output file: {output_path}")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    countries = gpd.read_parquet(shapes_path)
    country = countries[countries["iso_a2"] == country_iso].copy()

    if country.empty:
        raise ValueError(
            f"[EV] No country with iso_a2 = '{country_iso}' "
            f"found in {shapes_path}"
        )

    country = country.to_crs("EPSG:4326")
    minx, miny, maxx, maxy = country.total_bounds

    print(f"[EV] BBOX for {country_iso}: {minx}, {miny}, {maxx}, {maxy}")

    query = build_ev_query(
        minx=minx,
        miny=miny,
        maxx=maxx,
        maxy=maxy,
        include_ways=False,
    )

    try:
        print("[EV] Sending Overpass API request...")
        data = request_overpass(query, timeout=300)
    except Exception as e:
        print(f"[EV] WARNING: Overpass failed for {country_iso}: {e}")
        print("[EV] Writing empty EV file so workflow can continue.")
        write_empty_geoparquet(
            output_path,
            crs="EPSG:4326",
            columns={"osm_id": [], "osm_type": []},
        )
        return

    elements = data.get("elements", [])
    print(f"[EV] Raw OSM elements received: {len(elements)}")

    gdf = parse_ev_elements(elements)

    if gdf.empty:
        print(f"[EV] No EV charging stations found for {country_iso}.")
        write_empty_geoparquet(
            output_path,
            crs="EPSG:4326",
            columns={"osm_id": [], "osm_type": []},
        )
        return

    try:
        country_geom = safe_union(country)
        gdf = gdf[gdf.geometry.within(country_geom)].copy()
    except Exception as e:
        print(f"[EV] WARNING: Country clipping failed: {e}")

    if gdf.empty:
        print(f"[EV] No EV stations inside country boundary for {country_iso}.")
        write_empty_geoparquet(
            output_path,
            crs="EPSG:4326",
            columns={"osm_id": [], "osm_type": []},
        )
        return

    preferred_cols = [
        "osm_id",
        "osm_type",
        "name",
        "operator",
        "capacity",
        "socket:type2",
        "socket:chademo",
        "socket:tesla_supercharger",
        "geometry",
    ]

    keep_cols = [col for col in preferred_cols if col in gdf.columns]
    if "geometry" not in keep_cols:
        keep_cols.append("geometry")

    gdf = gdf[keep_cols].copy()

    print(f"[EV] EV charging stations saved: {len(gdf)}")
    gdf.to_parquet(output_path, index=False)
    print(f"[EV] Done. File written to: {output_path}")


# ====================================================
# DEM helper
# ====================================================

def read_dem(
    path_to_dem,
    lower_threshold=0.0,
    upper_threshold=2000.0,
    chunks=(2048, 2048),
):
    """
    Read the full DEM and apply a mask for specified elevation thresholds.

    Returns a global GeoDataFrame of polygons where elevation is
    outside [lower_threshold, upper_threshold].
    """

    with rasterio.open(path_to_dem) as src:
        data = da.from_array(src.read(1), chunks=chunks)

        mask = (data < lower_threshold) | (data > upper_threshold)

        print("[DEM] Computing Dask mask...")
        with ProgressBar():
            mask_computed = mask.compute()

        polygon_shapes = shapes(
            mask_computed.astype("uint8"),
            transform=src.transform,
        )

        polygons = []

        for geom, value in polygon_shapes:
            if value == 1:
                try:
                    poly = shape(geom)

                    if isinstance(poly, Polygon):
                        polygons.append(poly)

                except Exception as exc:
                    print(f"[DEM] Error creating polygon: {exc}")

        gdf = gpd.GeoDataFrame({"geometry": polygons}, crs=src.crs)
        print(f"[DEM] Global DEM polygons: {len(gdf)}")

        return gdf


def run_dem(snakemake_obj):
    """
    Entry point for rule get_DEM.
    """

    path_to_dem = str(snakemake_obj.input.raster)
    shapes_path = str(snakemake_obj.input.shapes)
    dem_cfg = snakemake_obj.params.dem_cfg

    lower_threshold = float(dem_cfg["min"])
    upper_threshold = float(dem_cfg["max"])

    output_path = str(snakemake_obj.output.dem)
    country_iso = str(snakemake_obj.wildcards.country)

    print(f"[DEM] Running DEM mask for {country_iso}")
    print(f"[DEM] DEM file: {path_to_dem}")
    print(f"[DEM] Thresholds: min={lower_threshold}, max={upper_threshold}")
    print(f"[DEM] Output file: {output_path}")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    gdf = read_dem(
        path_to_dem=path_to_dem,
        lower_threshold=lower_threshold,
        upper_threshold=upper_threshold,
    )

    if gdf.empty:
        print("[DEM] Global DEM mask is empty. Writing empty country DEM file.")
        write_empty_geoparquet(output_path, crs="EPSG:4326")
        return

    countries_gdf = gpd.read_parquet(shapes_path)
    country = countries_gdf[countries_gdf["iso_a2"] == country_iso].copy()

    if country.empty:
        raise ValueError(
            f"[DEM] No country with iso_a2 = '{country_iso}' "
            f"found in {shapes_path}"
        )

    country = country.to_crs(gdf.crs)

    print(f"[DEM] Clipping DEM mask to {country_iso}...")

    try:
        clipped_gdf = gdf.clip(country)
    except Exception:
        clipped_gdf = gpd.clip(gdf, country)

    if clipped_gdf.empty:
        print(f"[DEM] No DEM polygons within {country_iso}. Writing empty file.")
        write_empty_geoparquet(output_path, crs=gdf.crs)
        return

    print(f"[DEM] Clipped DEM polygons for {country_iso}: {len(clipped_gdf)}")

    clipped_gdf.to_parquet(output_path, index=False)
    print(f"[DEM] Finished DEM extraction for {country_iso}.")


# ====================================================
# OCEAN helper
# ====================================================

def run_ocean(snakemake_obj):
    """
    Entry point for rule get_ocean.

    Clips global ocean polygons to the given country buffered boundary
    and writes them to GeoParquet.
    """

    ocean_path = str(snakemake_obj.input.ocean_raw)
    shapes_path = str(snakemake_obj.input.shapes)
    output_path = str(snakemake_obj.output.ocean)
    country_iso = str(snakemake_obj.wildcards.country)

    print(f"[OCEAN] Clipping ocean for {country_iso}")
    print(f"[OCEAN] Ocean file: {ocean_path}")
    print(f"[OCEAN] Country shapes: {shapes_path}")
    print(f"[OCEAN] Output file: {output_path}")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    ocean = gpd.read_parquet(ocean_path)
    ocean = ocean[ocean.geometry.notna() & ~ocean.geometry.is_empty].copy()
    ocean = ocean[ocean.is_valid].copy()
    ocean = ocean.to_crs("EPSG:4326")

    countries_gdf = gpd.read_parquet(shapes_path)
    countries_gdf = countries_gdf.to_crs("EPSG:4326")

    country = countries_gdf[countries_gdf["iso_a2"] == country_iso].copy()

    if country.empty:
        raise ValueError(
            f"[OCEAN] No country with iso_a2 = '{country_iso}' "
            f"found in {shapes_path}"
        )

    geom = safe_union(country)
    buffered_geom = geom.buffer(2.0)

    try:
        clipped = ocean.clip(buffered_geom)
    except Exception:
        clipped = gpd.clip(ocean, buffered_geom)

    if clipped.empty:
        print(f"[OCEAN] No ocean polygons for {country_iso}. Writing empty file.")
        write_empty_geoparquet(output_path, crs="EPSG:4326")
        return

    print(f"[OCEAN] Ocean polygons for {country_iso}: {len(clipped)}")

    clipped.to_parquet(output_path, index=False)
    print(f"[OCEAN] Done for {country_iso}.")


# ====================================================
# GRID helper
# ====================================================

def run_grid(snakemake_obj):
    """
    Entry point for rule get_grid.
    """

    grid_path = str(snakemake_obj.input.grid_raw)
    shapes_path = str(snakemake_obj.input.shapes)
    output_path = str(snakemake_obj.output.grid)
    country_iso = str(snakemake_obj.wildcards.country)

    print(f"[GRID] Clipping transmission for {country_iso}")
    print(f"[GRID] Grid file: {grid_path}")
    print(f"[GRID] Country shapes: {shapes_path}")
    print(f"[GRID] Output file: {output_path}")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    grid = gpd.read_file(grid_path)

    countries_gdf = gpd.read_parquet(shapes_path)
    country = countries_gdf[countries_gdf["iso_a2"] == country_iso].copy()

    if country.empty:
        raise ValueError(
            f"[GRID] No country with iso_a2 = '{country_iso}' "
            f"found in {shapes_path}"
        )

    grid = grid.to_crs(country.crs)

    try:
        clipped = grid.clip(country)
    except Exception:
        clipped = gpd.clip(grid, country)

    if clipped.empty:
        print(f"[GRID] No grid segments for {country_iso}. Writing empty file.")
        write_empty_geoparquet(output_path, crs=country.crs)
        return

    print(f"[GRID] Grid segments for {country_iso}: {len(clipped)}")

    clipped.to_parquet(output_path, index=False)
    print(f"[GRID] Done for {country_iso}.")


# ====================================================
# DISASTER helper
# ====================================================

def run_disasters(snakemake_obj):
    """
    Steps:
        1. Read global disaster locations.
        2. Clip to country.
        3. Compute Poisson probability over project lifetime.
        4. Save probability output.
    """

    disasters_path = str(snakemake_obj.input.disasters_raw)
    shapes_path = str(snakemake_obj.input.shapes)
    output_prob = str(snakemake_obj.output.disasters_prob)
    country_iso = str(snakemake_obj.wildcards.country)
    project_lifetime = int(snakemake_obj.params.project_lifetime)

    print(f"[DISASTER] Processing disasters for {country_iso}")
    print(f"[DISASTER] Input file: {disasters_path}")
    print(f"[DISASTER] Prob output: {output_prob}")
    print(f"[DISASTER] Project lifetime = {project_lifetime} years")

    os.makedirs(os.path.dirname(output_prob), exist_ok=True)

    disaster_gdf = gpd.read_file(disasters_path)

    required_cols = ["country", "disastertype", "disasterno", "geometry"]
    available_cols = [col for col in required_cols if col in disaster_gdf.columns]
    disaster_gdf = disaster_gdf[available_cols].copy()

    if "geometry" not in disaster_gdf.columns:
        print("[DISASTER] No geometry column in disaster file. Writing empty file.")
        write_empty_geoparquet(
            output_prob,
            crs="EPSG:4326",
            columns={"probability": []},
        )
        return

    countries_gdf = gpd.read_parquet(shapes_path)
    country = countries_gdf[countries_gdf["iso_a2"] == country_iso].copy()

    if country.empty:
        raise ValueError(f"[DISASTER] No country iso_a2 = {country_iso}")

    disaster_gdf = disaster_gdf.to_crs(country.crs)

    geom = safe_union(country)

    try:
        clipped = disaster_gdf.clip(geom)
    except Exception:
        clipped = gpd.clip(disaster_gdf, geom)

    if clipped.empty:
        print(f"[DISASTER] No disaster records for {country_iso}.")
        write_empty_geoparquet(
            output_prob,
            crs=country.crs,
            columns={"probability": []},
        )
        return

    if "disasterno" not in clipped.columns:
        print("[DISASTER] Missing disasterno column. Writing empty file.")
        write_empty_geoparquet(
            output_prob,
            crs=country.crs,
            columns={"probability": []},
        )
        return

    clipped["year"] = clipped["disasterno"].astype(str).str[:4]

    clipped["year"] = clipped["year"].replace("", np.nan)
    clipped["year"] = clipped["year"].astype(float)

    clipped = clipped[np.isfinite(clipped["year"])].copy()

    if clipped.empty:
        print("[DISASTER] No valid disaster years. Writing empty file.")
        write_empty_geoparquet(
            output_prob,
            crs=country.crs,
            columns={"probability": []},
        )
        return

    clipped["year"] = clipped["year"].astype(int)

    start_year = clipped["year"].min()
    end_year = clipped["year"].max()
    years_of_data = end_year - start_year

    if years_of_data <= 0:
        print(f"[DISASTER] Not enough historical years for {country_iso}.")
        write_empty_geoparquet(
            output_prob,
            crs=country.crs,
            columns={"probability": []},
        )
        return

    freq = (
        clipped.groupby("geometry")
        .size()
        .reset_index(name="count")
    )

    freq["lambda"] = freq["count"] / float(years_of_data)

    freq["probability"] = 1.0 - np.exp(
        -freq["lambda"] * float(project_lifetime)
    )

    final_gdf = gpd.GeoDataFrame(
        freq[["probability", "geometry"]],
        geometry="geometry",
        crs=country.crs,
    )

    final_gdf.to_parquet(output_prob, index=False)

    print(f"[DISASTER] Saved final probability file → {output_prob}")


# ====================================================
# WEATHER / ERA5 CUTOUT helper
# ====================================================

def run_weather_cutout(snakemake_obj):
    """
    Entry point for rule get_weather_cutout.

    Creates monthly ERA5 cutouts using Atlite, merges them,
    and writes one final country-level NetCDF file:

        Data/weather/{country}.nc

    Monthly temporary files:

        Data/weather/{country}-01.nc
        ...
        Data/weather/{country}-12.nc
    """

    shapes_path = str(snakemake_obj.input.shapes)
    output_path = str(snakemake_obj.output.weather)
    country_iso = str(snakemake_obj.wildcards.country)

    weather_year = str(
        getattr(snakemake_obj.params, "weather_year", "2023")
    )

    pad_deg = float(
        getattr(snakemake_obj.params, "pad_deg", 1.0)
    )

    weather_dir = os.path.dirname(output_path)
    os.makedirs(weather_dir, exist_ok=True)

    print("========================================")
    print(f"[WEATHER] Creating ERA5 cutout for {country_iso}")
    print(f"[WEATHER] Country shapes : {shapes_path}")
    print(f"[WEATHER] Output         : {output_path}")
    print(f"[WEATHER] Year           : {weather_year}")
    print(f"[WEATHER] Padding deg    : {pad_deg}")
    print("========================================")

    world = gpd.read_parquet(shapes_path)

    country_gdf = world[world["iso_a2"] == country_iso].copy()

    if country_gdf.empty:
        raise ValueError(
            f"[WEATHER] {country_iso}: not found in {shapes_path}"
        )

    country_gdf = country_gdf.to_crs("EPSG:4326")

    minx, miny, maxx, maxy = country_gdf.total_bounds

    minx -= pad_deg
    maxx += pad_deg
    miny -= pad_deg
    maxy += pad_deg

    print(
        f"[WEATHER] Padded bbox for {country_iso}: "
        f"minx={minx}, miny={miny}, maxx={maxx}, maxy={maxy}"
    )

    monthly_paths = []
    full_cutout = None

    for month in range(1, 13):
        month_str = f"{month:02d}"
        month_path = os.path.join(
            weather_dir,
            f"{country_iso}-{month_str}.nc",
        )

        monthly_paths.append(month_path)

        print("----------------------------------------")
        print(f"[WEATHER] Working for {country_iso}: {weather_year}-{month_str}")
        print(f"[WEATHER] Monthly cutout: {month_path}")

        cutout = atlite.Cutout(
            path=month_path,
            module="era5",
            x=slice(minx, maxx),
            y=slice(miny, maxy),
            time=f"{weather_year}-{month_str}",
        )

        cutout.prepare()

        if full_cutout is None:
            full_cutout = cutout
        else:
            full_cutout = full_cutout.merge(other=cutout)

    if full_cutout is None:
        raise RuntimeError(f"[WEATHER] No monthly cutouts created for {country_iso}")

    if os.path.exists(output_path):
        print(f"[WEATHER] Removing existing output: {output_path}")
        os.remove(output_path)

    print("----------------------------------------")
    print(f"[WEATHER] Saving full cutout for {country_iso}: {output_path}")

    full_cutout.data.load()
    full_cutout.to_file(output_path)

    if not os.path.exists(output_path):
        raise FileNotFoundError(
            f"[WEATHER] Output was not created: {output_path}"
        )

    print(f"[WEATHER] Saved final cutout: {output_path}")

    for file_path in monthly_paths:
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
                print(f"[WEATHER] Deleted monthly file: {file_path}")
            except Exception as e:
                print(f"[WEATHER] WARNING: Could not delete {file_path}: {e}")
        else:
            print(f"[WEATHER] Monthly file not found, skip delete: {file_path}")

    print(f"[WEATHER] Done for {country_iso}.")


# ====================================================
# Dispatcher
# ====================================================

snakemake_obj = globals().get("snakemake", None)

if snakemake_obj is not None:
    rule_name = snakemake_obj.rule

    if rule_name == "get_DEM":
        run_dem(snakemake_obj)

    elif rule_name == "get_ev_stations":
        run_ev(snakemake_obj)

    elif rule_name == "get_ocean":
        run_ocean(snakemake_obj)

    elif rule_name == "get_grid":
        run_grid(snakemake_obj)

    elif rule_name == "get_disasters":
        run_disasters(snakemake_obj)

    elif rule_name == "get_weather_cutout":
        run_weather_cutout(snakemake_obj)

    else:
        print(f"[0_data_extraction] No matching function for rule: {rule_name}")

else:
    if __name__ == "__main__":
        print(
            "This script is designed to be executed via Snakemake, "
            "which provides the 'snakemake' object."
        )