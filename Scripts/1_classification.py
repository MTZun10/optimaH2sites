import os
import gc
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import geopandas as gpd
import dask_geopandas as dgpd  # type: ignore
import dask.dataframe as dd
from dask.diagnostics import ProgressBar
from pyproj import Geod
from rasterstats import zonal_stats
from shapely.geometry import box
from sklearn.preprocessing import MinMaxScaler
from tqdm import tqdm

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


# ============================================================
# Global settings / bins
# ============================================================

TARGET_CRS = "EPSG:4326"
GEOD = Geod(ellps="WGS84")

RAW_COLS = {
    "bws": "bws_raw",
    "drr": "drr_raw",
    "rfr": "rfr_raw",
    "cfr": "cfr_raw",
}

BWS_BINS = [-np.inf, 0.10, 0.20, 0.40, 0.80, np.inf]
BWS_LABELS = ["Very Low", "Low", "Medium", "High", "Very High"]

DRR_BINS = [0.0, 1.0, 2.0, 3.0, 4.0, 5.000000001]
DRR_LABELS = ["Very Low", "Low", "Medium", "High", "Very High"]

RFR_BINS = [-np.inf, 0.001, 0.002, 0.006, 0.01, np.inf]
RFR_LABELS = ["Very Low", "Low", "Medium", "High", "Very High"]

CFR_BINS = [-np.inf, 9e-6, 7e-5, 3e-4, 2e-3, np.inf]
CFR_LABELS = ["Very Low", "Low", "Medium", "High", "Very High"]

PGA_BINS = [0.00, 0.03, 0.08, 0.20, 0.55, np.inf]
PGA_LABELS = ["Very Low", "Low", "Medium", "High", "Very High"]


# ============================================================
# Shared helpers
# ============================================================

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def infer_step(vals):
    vals = np.asarray(vals)
    u = np.unique(vals)
    u = np.sort(u)
    diffs = np.diff(u)
    diffs = diffs[diffs > 0]
    if len(diffs) == 0:
        raise ValueError("Could not infer grid step because all coordinates are identical.")
    return float(np.median(diffs))


try:
    from shapely.validation import make_valid as _make_valid
except Exception:
    _make_valid = None


def _fix_geom(geom):
    if geom is None or geom.is_empty:
        return None

    if _make_valid is not None:
        try:
            fixed = _make_valid(geom)
            if fixed is not None and not fixed.is_empty:
                geom = fixed
        except Exception:
            pass

    try:
        fixed = geom.buffer(0)
        if fixed is not None and not fixed.is_empty:
            geom = fixed
    except Exception:
        pass

    try:
        if hasattr(geom, "is_valid") and not geom.is_valid:
            return None
    except Exception:
        return None

    return geom


def clean_geoms(gdf):
    gdf = gdf[gdf.geometry.notnull() & ~gdf.geometry.is_empty].copy()
    if gdf.empty:
        return gdf

    bounds = gdf.bounds
    gdf = gdf.loc[np.isfinite(bounds).all(axis=1)].copy()
    gdf["geometry"] = gdf.geometry.apply(_fix_geom)
    gdf = gdf[gdf.geometry.notnull() & ~gdf.geometry.is_empty].copy()
    return gdf


def repair_geometries(gdf, name):
    gdf = gdf.copy()
    try:
        gdf["geometry"] = gdf.geometry.buffer(0)
        log(f"Geometry repair finished for {name}")
    except Exception as e:
        log(f"Geometry repair skipped for {name}: {e}")
    return gdf


def geodesic_area_km2(geom):
    if geom is None or geom.is_empty:
        return 0.0
    if geom.geom_type not in ("Polygon", "MultiPolygon"):
        return 0.0
    try:
        area_m2, _ = GEOD.geometry_area_perimeter(geom)
        return abs(area_m2) / 1e6
    except Exception:
        return 0.0


def compute_intersection_areas_chunked(left_series, right_series, chunk_size=20000):
    n = len(left_series)
    out = np.empty(n, dtype="float64")

    for start in tqdm(
        range(0, n, chunk_size),
        desc="[CONFLICT] Computing intersection areas",
        unit="chunk",
    ):
        end = min(start + chunk_size, n)
        left_chunk = left_series.iloc[start:end]
        right_chunk = right_series.iloc[start:end]
        out[start:end] = left_chunk.intersection(right_chunk, align=False).area.to_numpy()

    return out


def clean_indicator_values(key, values):
    values = values.astype(float)
    if key == "bws":
        values = np.where(values < 0, np.nan, values)
    elif key == "drr":
        values = np.where((values < 0) | (values > 5), np.nan, values)
    elif key in ("rfr", "cfr"):
        values = np.where(values < 0, np.nan, values)
    return values


def categorize_series(series, bins, labels, right=True, include_lowest=True):
    label = pd.cut(series, bins=bins, labels=labels, right=right, include_lowest=include_lowest)
    cat = pd.cut(series, bins=bins, labels=False, right=right, include_lowest=include_lowest)
    return cat, label


# ============================================================
# 1) Constraint builder
# ============================================================

class Constraint:
    """Build usable land polygons for a given country."""

    def __init__(self, country_gdf, district_name, buffer_sizes, data_paths, plant_area):
        self.district_name = district_name
        self.country_gdf = country_gdf
        self.district_gdf = self.country_gdf[self.country_gdf["name"] == self.district_name]
        self.country_name = self.district_gdf["iso_a2"].iloc[0]
        self.crs = int(self.district_gdf["epsg"].iloc[0])
        self.buffer_sizes = buffer_sizes
        self.data_paths = data_paths
        self.plant_area = float(plant_area)

    @staticmethod
    def get_classes(key):
        class_filters = {
            "landuse": [
                "forest", "residential", "industrial", "park", "military",
                "commercial", "farmyard", "retail", "nature_reserve",
                "recreation_ground", "allotments", "orchard",
            ],
            "water": ["river", "stream", "canal", "lake", "reservoir", "pond", "basin", "lagoon"],
            "roads": [
                "residential", "tertiary", "service", "motorway", "trunk", "road",
                "busway", "secondary", "primary", "unclassified",
            ],
            "rails": ["subway", "monorail", "light_rail", "rail", "tram"],
        }
        return class_filters.get(key, None)

    def read_data(self):
        dgdfs = {}
        district_geom = self.district_gdf.to_crs(epsg=self.crs).geometry

        for key in ["landuse", "water", "roads", "rails"]:
            path = self.data_paths.get(key)
            if path is None or not os.path.exists(path):
                print(f"[Constraint] Warning: File not found for {key}: {path}")
                continue

            gdf = gpd.read_file(path)
            if gdf.empty:
                print(f"[Constraint] {key} file is empty: {path}")
                continue

            gdf = gdf.to_crs(epsg=self.crs)
            class_filter = self.get_classes(key)
            if class_filter is not None and "fclass" in gdf.columns:
                gdf = gdf[gdf["fclass"].isin(class_filter)]

            if not gdf.empty:
                dgdfs[key] = dgpd.from_geopandas(gdf, npartitions=10)

        dem_path = self.data_paths.get("dem")
        if dem_path is not None and os.path.exists(dem_path):
            dem_dgdf = dgpd.read_parquet(dem_path, gather_spatial_partitions=False)
            dem_dgdf = dem_dgdf.to_crs(epsg=self.crs)
            dgdfs["dem"] = dem_dgdf
        else:
            print(f"[Constraint] Warning: DEM file not found: {dem_path}")

        district_gdf = gpd.GeoDataFrame(geometry=district_geom, crs=f"EPSG:{self.crs}")
        return dgdfs, district_gdf

    def const1_LULC_DEM(self):
        dgdfs, district_gdf = self.read_data()

        if not dgdfs:
            print(f"[Constraint] No constraint layers for district {self.district_name}; returning district geometry.")
            return district_gdf.copy()

        for key, dgdf in dgdfs.items():
            buf = float(self.buffer_sizes.get(key, 0))
            if buf != 0:
                dgdfs[key] = dgdf.map_partitions(
                    lambda part, distance: part.set_geometry(part.geometry.buffer(distance=distance, resolution=16)),
                    buf,
                )

        combined_dgdfs = dd.concat(list(dgdfs.values()))
        dissolved = combined_dgdfs.dissolve().repartition(npartitions=1)
        country_dgdf = dgpd.from_geopandas(district_gdf, npartitions=1)
        diff_geometry = country_dgdf.geometry.difference(dissolved.geometry, align=False)

        with ProgressBar():
            diff_geometry = diff_geometry.compute()

        lulc_gdf = gpd.GeoDataFrame(geometry=diff_geometry, crs=district_gdf.crs)
        del combined_dgdfs, dissolved, country_dgdf, diff_geometry
        gc.collect()
        return lulc_gdf

    def const2_area(self):
        lulc_gdf = self.const1_LULC_DEM()
        area_gdf = lulc_gdf.explode(index_parts=False)
        area_gdf = area_gdf[area_gdf.geometry.notnull() & ~area_gdf.geometry.is_empty].copy()
        area_gdf["area_km2"] = area_gdf.geometry.area / 1e6
        area_gdf = area_gdf[area_gdf["area_km2"] > self.plant_area].copy()
        return area_gdf

    @classmethod
    def process_all_districts(cls, country_name, country_shapes_path, buffer_sizes, data_paths, plant_area):
        countries_gdf = gpd.read_parquet(country_shapes_path)
        country_gdf = countries_gdf[countries_gdf["iso_a2"] == country_name].copy()

        results = []
        for _, row in country_gdf.iterrows():
            district_name = row["name"]
            print(f"[Constraint] Processing district: {district_name}")
            constraint = cls(country_gdf, district_name, buffer_sizes, data_paths, plant_area)
            result = constraint.const2_area()
            if not result.empty:
                results.append(result)

        if not results:
            print(f"[Constraint] No usable polygons for {country_name}.")
            return gpd.GeoDataFrame({"ID": [], "geometry": []}, geometry="geometry", crs=TARGET_CRS)

        out = gpd.GeoDataFrame(
                pd.concat(results, ignore_index=True),
                geometry="geometry",
                crs=results[0].crs,
            )
        out.insert(0, "ID", f"{country_name}-" + out.index.astype(str))
        return out


# ============================================================
# 2) Raster + environmental risk attributes
# ============================================================

class ClassificationRaster:
    def __init__(self, gdf, raster_cfg, aqueduct_path, ccvi_path, conflict_cfg, country_iso=None):
        self.country_iso = country_iso
        self.gdf = gdf.copy()
        self.raster_cfg = raster_cfg
        self.aqueduct_path = aqueduct_path
        self.ccvi_path = ccvi_path
        self.conflict_cfg = conflict_cfg or {}

        if self.gdf.crs is None:
            raise ValueError("[RASTER] Input GeoDataFrame has no CRS.")

        self.gdf = self.gdf.to_crs(TARGET_CRS)

    def calculate_raster(self, ras_path, stat_type="mean", nodata=None, all_touched=False, fill_value=0):
        if not os.path.exists(ras_path):
            print(f"[RASTER] WARNING: Raster not found: {ras_path}; filling with {fill_value}.")
            return [fill_value] * len(self.gdf)

        results = []
        for idx, row in tqdm(
            self.gdf.iterrows(),
            total=len(self.gdf),
            desc=f"[RASTER] {os.path.basename(ras_path)}",
            unit="features",
        ):
            try:
                zs = zonal_stats(
                    [row.geometry], ras_path, stats=[stat_type], nodata=nodata,
                    all_touched=all_touched, geojson_out=False,
                )[0]
                value = zs.get(stat_type, None)
                if value is None or pd.isna(value):
                    value = fill_value
            except Exception as e:
                feature_id = row.get("ID", idx)
                print(f"[RASTER] ERROR on feature id={feature_id}: {e}")
                value = fill_value
            results.append(value)
        return results

    def add_raster_metrics(self):
        raster_paths = {}
        for metric, cfg in self.raster_cfg.items():
            if isinstance(cfg, dict):
                raster_paths[metric] = {
                    "path": cfg.get("path"),
                    "stat": cfg.get("stat", "mean"),
                    "nodata": cfg.get("nodata", None),
                    "all_touched": cfg.get("all_touched", False),
                }
            else:
                raster_paths[metric] = {"path": cfg, "stat": "mean", "nodata": None, "all_touched": False}

        if "pga" not in raster_paths:
            raster_paths["pga"] = {
                "path": "Data/v2023_1_pga_475_rock_3min.tif",
                "stat": "mean",
                "nodata": None,
                "all_touched": False,
            }

        for metric, cfg in raster_paths.items():
            print("----------------------------------------")
            print(f"[RASTER] Calculating metric: {metric}")
            print(f"[RASTER] Path: {cfg['path']}")
            self.gdf[metric] = self.calculate_raster(
                ras_path=cfg["path"],
                stat_type=cfg.get("stat", "mean"),
                nodata=cfg.get("nodata", None),
                all_touched=cfg.get("all_touched", False),
                fill_value=0,
            )

    def add_pga_label(self):
        if "pga" not in self.gdf.columns:
            print("[RASTER] WARNING: pga column not found. Skipping pga_label.")
            return
        self.gdf["pga"] = pd.to_numeric(self.gdf["pga"], errors="coerce").fillna(0.0)
        self.gdf["pga_label"] = pd.cut(
            self.gdf["pga"], bins=PGA_BINS, labels=PGA_LABELS,
            right=False, include_lowest=True,
        ).astype(str)

    def area_weighted_raw_means(self, aqueduct_gdf):
        base_gdf = clean_geoms(self.gdf).to_crs(TARGET_CRS)
        aqueduct_gdf = clean_geoms(aqueduct_gdf).to_crs(TARGET_CRS)

        missing_cols = [col for col in RAW_COLS.values() if col not in aqueduct_gdf.columns]
        if missing_cols:
            print(f"[WATER] WARNING: Missing Aqueduct columns: {missing_cols}")
            return pd.DataFrame({f"{key}_raw_mean": [np.nan] * len(base_gdf) for key in RAW_COLS}, index=base_gdf.index)

        for _, col in RAW_COLS.items():
            aqueduct_gdf[col] = pd.to_numeric(aqueduct_gdf[col], errors="coerce")

        aqueduct_gdf["geom_fixed"] = aqueduct_gdf.geometry.apply(_fix_geom)
        aqueduct_gdf = aqueduct_gdf[aqueduct_gdf["geom_fixed"].notnull()].copy().set_geometry("geom_fixed")
        sidx = aqueduct_gdf.sindex
        out_rows = []

        for _, grow in tqdm(base_gdf.iterrows(), total=len(base_gdf), desc="[WATER] Aqueduct intersect", unit="features"):
            geom = _fix_geom(grow.geometry)
            if geom is None:
                out_rows.append({f"{key}_raw_mean": np.nan for key in RAW_COLS})
                continue

            try:
                cand_idx = list(sidx.query(geom, predicate="intersects"))
            except Exception:
                cand_idx = []

            if not cand_idx:
                out_rows.append({f"{key}_raw_mean": np.nan for key in RAW_COLS})
                continue

            aq_cand = aqueduct_gdf.iloc[cand_idx]
            areas_km2 = []
            vals_by_key = {key: [] for key in RAW_COLS}

            for _, aqrow in aq_cand.iterrows():
                aqgeom = aqrow.geometry
                if aqgeom is None or aqgeom.is_empty:
                    continue
                try:
                    inter = geom.intersection(aqgeom)
                except Exception:
                    try:
                        inter = _fix_geom(geom).intersection(_fix_geom(aqgeom))
                    except Exception:
                        continue
                if inter is None or inter.is_empty:
                    continue
                area_km2 = geodesic_area_km2(inter)
                if not np.isfinite(area_km2) or area_km2 <= 0:
                    continue
                areas_km2.append(area_km2)
                for key, col in RAW_COLS.items():
                    vals_by_key[key].append(aqrow.get(col, np.nan))

            if len(areas_km2) == 0:
                out_rows.append({f"{key}_raw_mean": np.nan for key in RAW_COLS})
                continue

            weights = np.asarray(areas_km2, dtype=float)
            row_out = {}
            for key in RAW_COLS:
                values = np.asarray(vals_by_key[key], dtype=float)
                values = clean_indicator_values(key, values)
                mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
                row_out[f"{key}_raw_mean"] = np.average(values[mask], weights=weights[mask]) if mask.any() else np.nan
            out_rows.append(row_out)

        return pd.DataFrame(out_rows, index=base_gdf.index)

    def add_water_stress(self):
        if not self.aqueduct_path or not os.path.exists(self.aqueduct_path):
            print(f"[WATER] WARNING: Aqueduct file not found: {self.aqueduct_path}")
            for key in RAW_COLS:
                self.gdf[f"{key}_raw_mean"] = np.nan
                self.gdf[f"{key}_cat"] = np.nan
                self.gdf[f"{key}_label"] = np.nan
            return

        print(f"[WATER] Reading Aqueduct file: {self.aqueduct_path}")
        aqueduct_gdf = gpd.read_file(self.aqueduct_path).to_crs(TARGET_CRS)
        raw_means = self.area_weighted_raw_means(aqueduct_gdf)
        self.gdf = self.gdf.join(raw_means)

        self.gdf["bws_cat"], self.gdf["bws_label"] = categorize_series(self.gdf["bws_raw_mean"], BWS_BINS, BWS_LABELS, right=True)
        self.gdf["drr_cat"], self.gdf["drr_label"] = categorize_series(self.gdf["drr_raw_mean"], DRR_BINS, DRR_LABELS, right=False)
        self.gdf["rfr_cat"], self.gdf["rfr_label"] = categorize_series(self.gdf["rfr_raw_mean"], RFR_BINS, RFR_LABELS, right=True)
        self.gdf["cfr_cat"], self.gdf["cfr_label"] = categorize_series(self.gdf["cfr_raw_mean"], CFR_BINS, CFR_LABELS, right=True)

        for col in ["bws_label", "drr_label", "rfr_label", "cfr_label"]:
            self.gdf[col] = self.gdf[col].astype(str)

    def add_conflict_risk(self):
        year_use = int(self.conflict_cfg.get("year", 2025))
        risk_col = str(self.conflict_cfg.get("risk_col", "CON_risk"))
        area_crs = str(self.conflict_cfg.get("area_crs", "EPSG:6933"))
        chunk_size = int(self.conflict_cfg.get("chunk_size", 20000))
        out_col = f"{risk_col}_aw_{year_use}"

        if not self.ccvi_path or not os.path.exists(self.ccvi_path):
            print(f"[CONFLICT] WARNING: CCVI file not found: {self.ccvi_path}")
            self.gdf[out_col] = 0.0
            self.gdf["CON_cat"] = 1.0
            self.gdf["CON_label"] = "Very Low"
            return

        print(f"[CONFLICT] Reading CCVI file: {self.ccvi_path}")
        base = repair_geometries(self.gdf[self.gdf.geometry.notnull()].copy().to_crs(TARGET_CRS), "base polygons")
        global_idx = base.reset_index(drop=False).reset_index().rename(columns={"index": "poly_id"})
        global_idx = gpd.GeoDataFrame(global_idx, geometry="geometry", crs=TARGET_CRS)

        ccvi_df = pd.read_parquet(self.ccvi_path)
        if isinstance(ccvi_df.index, pd.MultiIndex):
            ccvi_df = ccvi_df.reset_index()

        required = {"year", "lat", "lon", risk_col}
        missing = required - set(ccvi_df.columns)
        if missing:
            print(f"[CONFLICT] WARNING: Missing columns in CCVI file: {missing}")
            self.gdf[out_col] = 0.0
            self.gdf["CON_cat"] = 1.0
            self.gdf["CON_label"] = "Very Low"
            return

        ccvi_df["year"] = pd.to_numeric(ccvi_df["year"], errors="coerce")
        ccvi_year = ccvi_df.loc[ccvi_df["year"] == year_use, ["lat", "lon", risk_col]].dropna(subset=["lat", "lon", risk_col]).copy()

        if ccvi_year.empty:
            print(f"[CONFLICT] WARNING: No CCVI rows found for year={year_use}.")
            self.gdf[out_col] = 0.0
            self.gdf["CON_cat"] = 1.0
            self.gdf["CON_label"] = "Very Low"
            return

        dlat = infer_step(ccvi_year["lat"].to_numpy())
        dlon = infer_step(ccvi_year["lon"].to_numpy())
        half_lat, half_lon = dlat / 2.0, dlon / 2.0
        ccvi_year["geometry"] = [
            box(lon - half_lon, lat - half_lat, lon + half_lon, lat + half_lat)
            for lat, lon in zip(ccvi_year["lat"].to_numpy(), ccvi_year["lon"].to_numpy())
        ]
        ccvi_cells = gpd.GeoDataFrame(ccvi_year, geometry="geometry", crs=TARGET_CRS).reset_index(drop=True)
        ccvi_cells["cell_id"] = np.arange(len(ccvi_cells), dtype=np.int64)

        global_a = repair_geometries(global_idx.to_crs(area_crs), "global_a")
        cells_a = repair_geometries(ccvi_cells.to_crs(area_crs), "cells_a")
        pairs = gpd.sjoin(
            global_a[["poly_id", "geometry"]],
            cells_a[["cell_id", risk_col, "geometry"]],
            how="left",
            predicate="intersects",
        )

        global_idx[out_col] = 0.0
        matched = pairs.dropna(subset=[risk_col, "cell_id"]).copy()
        print(f"[CONFLICT] Matched pairs: {len(matched):,}")

        if len(matched) > 0:
            cells_geom_by_id = cells_a.set_index("cell_id")["geometry"]
            cell_ids = matched["cell_id"].astype(np.int64).to_numpy()
            left_series = matched.geometry.reset_index(drop=True)
            right_series = gpd.GeoSeries(cells_geom_by_id.loc[cell_ids].to_numpy(), crs=area_crs)
            matched["intersect_area"] = compute_intersection_areas_chunked(left_series, right_series, chunk_size=chunk_size)
            matched = matched[matched["intersect_area"] > 0].copy()

            if len(matched) > 0:
                matched["wx"] = matched[risk_col].to_numpy() * matched["intersect_area"].to_numpy()
                aw = (
                    matched.groupby("poly_id", sort=False)
                    .agg(sum_wx=("wx", "sum"), sum_w=("intersect_area", "sum"))
                    .assign(**{out_col: lambda d: np.where(d["sum_w"] > 0, d["sum_wx"] / d["sum_w"], 0.0)})
                    .reset_index()[["poly_id", out_col]]
                )
                global_idx = global_idx.drop(columns=[out_col]).merge(aw, on="poly_id", how="left")
                global_idx[out_col] = global_idx[out_col].fillna(0.0)

        self.gdf[out_col] = global_idx.set_index("poly_id")[out_col].values
        self.gdf[out_col] = pd.to_numeric(self.gdf[out_col], errors="coerce").fillna(0.0)
        values = self.gdf[[out_col]].to_numpy(dtype=float)

        if np.nanmin(values) == np.nanmax(values):
            self.gdf["CON_cat"] = 1.0
        else:
            scaler = MinMaxScaler(feature_range=(1, 10))
            self.gdf["CON_cat"] = scaler.fit_transform(values).ravel()

        self.gdf["CON_label"] = pd.cut(
            self.gdf["CON_cat"],
            bins=[1, 2.8, 4.6, 6.4, 8.2, 10.0001],
            labels=["Very Low", "Low", "Medium", "High", "Very High"],
            right=False,
            include_lowest=True,
        ).astype(str)
        print("[CONFLICT] Conflict label counts:")
        print(self.gdf["CON_label"].value_counts(dropna=False))

    def classify(self):
        print("========================================")
        print(f"[RASTER] Starting raster/spatial-risk classification for {self.country_iso}")
        print(f"[RASTER] Number of polygons: {len(self.gdf)}")
        print("========================================")
        self.add_raster_metrics()
        self.add_pga_label()
        self.add_water_stress()
        self.add_conflict_risk()
        self.gdf = self.gdf.to_crs(TARGET_CRS)
        return self.gdf


# ============================================================
# 3) Vector distances + disaster probability
# ============================================================

class ClassificationVector:
    def __init__(self, country_name, gdf, disaster_path, vector_paths, distance_crs="EPSG:6933", max_workers=4):
        self.country_name = str(country_name)
        self.gdf = gdf.copy()
        self.disaster_path = disaster_path
        self.vector_paths = vector_paths
        self.distance_crs = distance_crs
        self.max_workers = int(max_workers)

        if self.gdf.crs is None:
            raise ValueError("[Vector] Input GeoDataFrame has no CRS.")

        self.original_crs = self.gdf.crs
        self.gdf = self.gdf.to_crs(self.distance_crs)
        self.crs = self.gdf.crs

    @staticmethod
    def get_class_filters():
        return {
            "dist_road": ["motorway", "trunk", "primary", "secondary"],
            "dist_rail": ["rail", "light_rail", "subway", "tram"],
            "dist_water": ["river", "stream", "canal", "drain", "ditch"],
            "dist_industry": ["industrial", "commercial"],
            "dist_uni": ["school", "university", "college", "education"],
        }

    def _fallback_path(self, key, path):
        if key == "dist_ev" and not os.path.exists(path):
            fallback = f"Parameters/clean data/ev_{self.country_name}.parquet"
            if os.path.exists(fallback):
                print(f"[Vector] dist_ev configured path missing: {path}")
                print(f"[Vector] Using fallback EV file: {fallback}")
                return fallback
        return path

    def _read_vector_file(self, path, key):
        path_lower = path.lower()
        try:
            if path_lower.endswith(".parquet"):
                return dgpd.read_parquet(path, gather_spatial_partitions=False)
            return dgpd.read_file(path, npartitions=10)
        except Exception as e:
            print(f"[Vector] Dask read failed for {key}: {path}")
            print(f"[Vector] Reason: {e}")
            print("[Vector] Trying GeoPandas fallback...")
            try:
                return gpd.read_parquet(path) if path_lower.endswith(".parquet") else gpd.read_file(path)
            except Exception as e2:
                print(f"[Vector] GeoPandas read also failed for {key}: {path}")
                print(f"[Vector] Reason: {e2}")
                return None

    def read_vector_data(self):
        class_filters = self.get_class_filters()
        vector_gdfs = {}

        for key, path in self.vector_paths.items():
            if path is None:
                print(f"[Vector] WARNING: No path configured for {key}.")
                vector_gdfs[key] = None
                continue

            path = self._fallback_path(key, str(path))
            if not os.path.exists(path):
                print(f"[Vector] WARNING: Missing file for {key}: {path}")
                vector_gdfs[key] = None
                continue

            print("---------------------------------------")
            print(f"[Vector] Loading {key}: {path}")
            dgdf = self._read_vector_file(path, key)
            if dgdf is None:
                vector_gdfs[key] = None
                continue

            try:
                if dgdf.empty:
                    print(f"[Vector] Empty dataset: {key}")
                    vector_gdfs[key] = None
                    continue
            except Exception:
                pass

            try:
                if dgdf.crs is None:
                    print(f"[Vector] WARNING: {key} has no CRS. Assuming EPSG:4326.")
                    dgdf = dgdf.set_crs("EPSG:4326")
                dgdf = dgdf.to_crs(self.crs)
            except Exception as e:
                print(f"[Vector] WARNING: Failed to reproject {key}: {e}")
                vector_gdfs[key] = None
                continue

            if key in class_filters and "fclass" in dgdf.columns:
                try:
                    before = len(dgdf)
                    dgdf = dgdf[dgdf["fclass"].isin(class_filters[key])]
                    after = len(dgdf)
                    print(f"[Vector] {key}: fclass filter {before} -> {after}")
                except Exception as e:
                    print(f"[Vector] WARNING: fclass filtering failed for {key}: {e}")

            try:
                if dgdf.empty:
                    print(f"[Vector] Empty after filtering: {key}")
                    vector_gdfs[key] = None
                    continue
            except Exception:
                pass

            vector_gdfs[key] = dgdf

        return vector_gdfs

    @staticmethod
    def _clean_gdf(gdf):
        if gdf is None:
            return None
        gdf = gdf.copy()
        if gdf.empty:
            return gdf
        gdf = gdf[gdf.geometry.notna()].copy()
        gdf = gdf[~gdf.geometry.is_empty].copy()
        if gdf.empty:
            return gdf
        try:
            invalid = ~gdf.geometry.is_valid
            if invalid.any():
                print(f"[Vector] Fixing {invalid.sum()} invalid geometries.")
                gdf.loc[invalid, "geometry"] = gdf.loc[invalid, "geometry"].buffer(0)
        except Exception:
            pass
        gdf = gdf[gdf.geometry.notna()].copy()
        gdf = gdf[~gdf.geometry.is_empty].copy()
        return gdf

    @staticmethod
    def _union_geometry(gdf, key=None, dissolve=True):
        if gdf is None or gdf.empty:
            return None
        try:
            if dissolve:
                dissolved = gdf.dissolve()
                return dissolved.geometry.union_all()
            return gdf.geometry.union_all()
        except Exception:
            try:
                return gdf.unary_union
            except Exception as e:
                print(f"[Vector] WARNING: Failed to union geometry for {key}: {e}")
                return None

    def compute_distance(self, dgdf, locations, key=None, dissolve=True):
        if dgdf is None:
            print(f"[Vector] No vector data for {key}. Filling NaN.")
            return [np.nan] * len(locations)

        print(f"[Vector] Preparing vector layer for {key}, dissolve={dissolve}...")
        try:
            with ProgressBar():
                gdf_vec = dgdf.compute() if hasattr(dgdf, "compute") else dgdf
        except Exception as e:
            print(f"[Vector] WARNING: Failed to compute vector layer for {key}: {e}")
            return [np.nan] * len(locations)

        gdf_vec = self._clean_gdf(gdf_vec)
        if gdf_vec is None or gdf_vec.empty:
            print(f"[Vector] No valid geometries for {key}. Filling NaN.")
            return [np.nan] * len(locations)

        target_geom = self._union_geometry(gdf_vec, key=key, dissolve=dissolve)
        if target_geom is None or target_geom.is_empty:
            print(f"[Vector] Empty union geometry for {key}. Filling NaN.")
            return [np.nan] * len(locations)

        print(f"[Vector] Computing distances for {key}...")
        distances = locations.geometry.apply(lambda geom: np.nan if geom is None or geom.is_empty else geom.distance(target_geom))
        return distances.tolist()

    def compute_all_distances(self):
        vector_layers = self.read_vector_data()

        def run_layer(key, dgdf):
            print("---------------------------------------")
            print(f"[Vector] Computing {key}...")
            dissolve = key != "dist_ocean"
            self.gdf[key] = self.compute_distance(dgdf=dgdf, locations=self.gdf, key=key, dissolve=dissolve)
            print(f"[Vector] Finished {key}")

        max_workers = min(self.max_workers, max(1, len(vector_layers)))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(run_layer, key, dgdf) for key, dgdf in vector_layers.items()]
            for future in futures:
                future.result()

    def compute_disaster(self):
        if not self.disaster_path or not os.path.exists(self.disaster_path):
            print(f"[Vector] WARNING: No disaster file: {self.disaster_path}")
            self.gdf["disaster_probability"] = np.nan
            return

        print(f"[Vector] Reading disaster file: {self.disaster_path}")
        try:
            disaster_gdf = gpd.read_parquet(self.disaster_path)
        except Exception as e:
            print(f"[Vector] Failed to read disaster data: {e}")
            self.gdf["disaster_probability"] = np.nan
            return

        if disaster_gdf.empty or "probability" not in disaster_gdf.columns:
            print("[Vector] Disaster file empty or no 'probability' column.")
            self.gdf["disaster_probability"] = np.nan
            return

        if disaster_gdf.crs is None:
            print("[Vector] WARNING: disaster_gdf has no CRS. Assuming EPSG:4326.")
            disaster_gdf = disaster_gdf.set_crs("EPSG:4326")

        disaster_gdf = self._clean_gdf(disaster_gdf.to_crs(self.crs))
        if disaster_gdf is None or disaster_gdf.empty:
            self.gdf["disaster_probability"] = np.nan
            return

        gdf = self.gdf.copy().reset_index(drop=False).rename(columns={"index": "orig_index"})
        print("[Vector] Spatial join for disaster probability...")
        try:
            joined = gpd.sjoin(gdf, disaster_gdf[["geometry", "probability"]], how="left", predicate="intersects")
            agg = joined.groupby("orig_index")["probability"].mean()
            gdf["disaster_probability"] = gdf["orig_index"].map(agg)
            self.gdf["disaster_probability"] = gdf["disaster_probability"].values
        except Exception as e:
            print(f"[Vector] Disaster spatial join failed: {e}")
            self.gdf["disaster_probability"] = np.nan

    def classify(self):
        self.compute_all_distances()
        self.compute_disaster()
        return self.gdf.to_crs(self.original_crs)


# ============================================================
# 4) Ranking calculation
# ============================================================

SOLAR_MAPPING = {
    "area": "area_km2",
    "DEM": "elevation",
    "distance to main road": "dist_road",
    "distance to railway": "dist_rail",
    "distance to transmission grid": "dist_grid",
    "distance to water bodies": "dist_water",
    "natural disaster risk": "disaster_probability",
    "access to capable manpower": "dist_industry",
    "electricity demand": "dist_ev",
    "population": "population",
    "potential hydrogen demand": "dist_uni",
    "average daily precipitation": "precipitation",
    "resource potential": "GHI",
    "average air temperature": "temperature",
}

WIND_MAPPING = {
    "area": "area_km2",
    "DEM": "elevation",
    "distance to main road": "dist_road",
    "distance to railway": "dist_rail",
    "distance to transmission grid": "dist_grid",
    "distance to water bodies": "dist_water",
    "natural disaster risk": "disaster_probability",
    "access to capable manpower": "dist_industry",
    "electricity demand": "dist_ev",
    "population": "population",
    "potential hydrogen demand": "dist_uni",
    "average daily precipitation": "precipitation",
    "resource potential": "windspeed",
    "average air temperature": "temperature",
}

NEGATIVE_INDICATORS = [
    "dist_road",
    "dist_rail",
    "dist_grid",
    "dist_water",
    "disaster_probability",
    "dist_ev",
]

RANK_INDICATOR_COLS = [
    "area_km2",
    "elevation",
    "dist_road",
    "dist_rail",
    "dist_grid",
    "dist_water",
    "disaster_probability",
    "dist_industry",
    "dist_ev",
    "population",
    "dist_uni",
    "precipitation",
    "GHI",
    "windspeed",
    "temperature",
]


def calculate_rank(
    df,
    weights_path="Data/parameter.xlsx",
    weights_sheet="weights",
    weight_scenarios=("Scenario 2", "Scenario 3"),
    negative_indicators=NEGATIVE_INDICATORS,
):
    """
    Add suitability scores and rank classes.

    Output columns:
      s2_score, s2_rank
      s3_score, s3_rank

    Rank labels:
      1 = Excellent
      2 = Strong
      3 = Average
      4 = Weak
      5 = Poor
    """

    df = df.copy()

    if not os.path.exists(weights_path):
        print(f"[RANK] WARNING: weights file not found: {weights_path}")
        return df

    weights = pd.read_excel(weights_path, sheet_name=weights_sheet)

    required_cols = {"Indicator", *weight_scenarios}
    missing_cols = required_cols - set(weights.columns)

    if missing_cols:
        print(f"[RANK] WARNING: Missing columns in weights file: {missing_cols}")
        return df

    # Compatibility fallback: old files may use area instead of area_km2.
    if "area_km2" not in df.columns and "area" in df.columns:
        df["area_km2"] = df["area"]

    scale_columns = [c for c in RANK_INDICATOR_COLS if c in df.columns]

    if not scale_columns:
        print("[RANK] WARNING: No ranking indicator columns found.")
        return df

    df_temp = df.copy()

    print("[RANK] Scaling indicators...")

    for col in scale_columns:
        col_vals = pd.to_numeric(df_temp[col], errors="coerce")
        not_nan = col_vals.notna()

        if not_nan.sum() > 1:
            scaler = MinMaxScaler()
            df_temp.loc[not_nan, col] = scaler.fit_transform(
                col_vals.loc[not_nan].to_numpy().reshape(-1, 1)
            ).ravel()
        else:
            df_temp[col] = col_vals

        # Missing value handling
        if col == "disaster_probability":
            df_temp[col] = df_temp[col].fillna(0.0)
        elif col in negative_indicators:
            df_temp[col] = df_temp[col].fillna(1.0)
        else:
            df_temp[col] = df_temp[col].fillna(0.0)

    # Reverse negative indicators so higher = better.
    for col in negative_indicators:
        if col in df_temp.columns:
            df_temp[col] = 1.0 - df_temp[col]

    scenario_prefix = {
        "Scenario 2": "s2",
        "Scenario 3": "s3",
    }

    for scenario in weight_scenarios:
        prefix = scenario_prefix.get(
            scenario,
            scenario.lower().replace(" ", "_"),
        )

        combined_weights = pd.Series(
            0.0,
            index=scale_columns,
            dtype=float,
        )

        for indicator in weights["Indicator"].dropna().unique():
            row = weights.loc[weights["Indicator"] == indicator]

            if row.empty:
                continue

            weight_value = pd.to_numeric(
                row[scenario].iloc[0],
                errors="coerce",
            )

            if pd.isna(weight_value):
                continue

            # Split resource potential between solar and wind.
            if indicator == "resource potential":
                if "GHI" in combined_weights.index:
                    combined_weights["GHI"] += weight_value / 2.0
                if "windspeed" in combined_weights.index:
                    combined_weights["windspeed"] += weight_value / 2.0
            else:
                mapped_col = SOLAR_MAPPING.get(indicator)

                if mapped_col in combined_weights.index:
                    combined_weights[mapped_col] += weight_value

        score = df_temp[scale_columns].mul(combined_weights, axis=1).sum(axis=1)

        df[f"{prefix}_score"] = score

        # 1 = best, 5 = worst
        try:
            df[f"{prefix}_rank"] = pd.qcut(
                score.rank(method="first"),
                q=5,
                labels=[5, 4, 3, 2, 1],
            ).astype(int)
        except ValueError:
            # Fallback for small or duplicate-heavy datasets.
            df[f"{prefix}_rank"] = pd.cut(
                score.rank(method="first"),
                bins=5,
                labels=[5, 4, 3, 2, 1],
                include_lowest=True,
            ).astype(int)

        print(f"[RANK] Created {prefix}_score and {prefix}_rank")

    return df
# ============================================================
# 4) Combined country classification pipeline
# ============================================================

class CountryClassificationPipeline:
    def __init__(
        self,
        country_iso,
        paths,
        buffer_sizes,
        plant_area,
        raster_cfg,
        conflict_cfg,
        vector_paths,
        vector_cfg,
        ranking_cfg,
        batch_size,
        output_path,
    ):
        self.country_iso = country_iso
        self.paths = paths
        self.buffer_sizes = buffer_sizes
        self.plant_area = float(plant_area)
        self.raster_cfg = raster_cfg
        self.conflict_cfg = conflict_cfg or {}
        self.vector_paths = vector_paths
        self.vector_cfg = vector_cfg or {}
        self.ranking_cfg = ranking_cfg or {}
        self.batch_size = int(batch_size)
        self.output_path = output_path

    def run_constraints(self):
        data_paths = {
            "landuse": self.paths["landuse"],
            "water": self.paths["water"],
            "roads": self.paths["roads"],
            "rails": self.paths["rails"],
            "dem": self.paths["dem"],
        }

        print("========================================")
        print(f"[PIPELINE] 1/4 Building constraints for {self.country_iso}")
        print("========================================")

        return Constraint.process_all_districts(
            country_name=self.country_iso,
            country_shapes_path=self.paths["country_shapes"],
            buffer_sizes=self.buffer_sizes,
            data_paths=data_paths,
            plant_area=self.plant_area,
        )

    def run_raster(self, gdf):
        print("========================================")
        print(
            f"[PIPELINE] 2/4 Adding raster + environmental risk attributes "
            f"for {self.country_iso}"
        )
        print("========================================")

        classifier = ClassificationRaster(
            gdf=gdf,
            raster_cfg=self.raster_cfg,
            aqueduct_path=self.paths.get("aqueduct"),
            ccvi_path=self.paths.get("ccvi"),
            conflict_cfg=self.conflict_cfg,
            country_iso=self.country_iso,
        )

        return classifier.classify()

    def run_vector(self, gdf):
        print("========================================")
        print(
            f"[PIPELINE] 3/4 Adding vector distances + disaster probability "
            f"for {self.country_iso}"
        )
        print("========================================")

        total = len(gdf)
        results = []

        distance_crs = str(
            self.vector_cfg.get("distance_crs", "EPSG:6933")
        )
        max_workers = int(
            self.vector_cfg.get("max_workers", 4)
        )

        print(f"[Vector] Total polygons = {total}")
        print(f"[Vector] Batch size = {self.batch_size}")
        print(f"[Vector] Distance CRS = {distance_crs}")
        print(f"[Vector] Max workers = {max_workers}")

        for start in range(0, total, self.batch_size):
            end = min(start + self.batch_size, total)

            print("=======================================")
            print(f"[Vector] Processing batch {start}:{end}")
            print("=======================================")

            batch = gdf.iloc[start:end].copy()

            classifier = ClassificationVector(
                country_name=self.country_iso,
                gdf=batch,
                disaster_path=self.paths.get("disasters"),
                vector_paths=self.vector_paths,
                distance_crs=distance_crs,
                max_workers=max_workers,
            )

            out_batch = classifier.classify()

            # Convert distance columns from metres to kilometres.
            dist_cols = [
                c for c in out_batch.columns
                if c.startswith("dist_")
            ]

            for col in dist_cols:
                out_batch[col] = (
                    pd.to_numeric(out_batch[col], errors="coerce") / 1000.0
                )

            results.append(out_batch)

            del classifier, batch, out_batch
            gc.collect()

        if not results:
            return gdf

        combined = gpd.GeoDataFrame(
            pd.concat(results, ignore_index=True),
            geometry="geometry",
            crs=gdf.crs,
        )

        return combined

    def run_ranking(self, gdf):
        print("========================================")
        print(f"[PIPELINE] 4/4 Adding suitability ranking for {self.country_iso}")
        print("========================================")

        if not self.ranking_cfg.get("enabled", True):
            print("[RANK] Ranking disabled in config.")
            return gdf

        weights_path = self.ranking_cfg.get(
            "weights_path",
            "Data/parameter.xlsx",
        )

        weights_sheet = self.ranking_cfg.get(
            "weights_sheet",
            "weights",
        )

        scenarios = tuple(
            self.ranking_cfg.get(
                "scenarios",
                ["Scenario 2", "Scenario 3"],
            )
        )

        return calculate_rank(
            df=gdf,
            weights_path=weights_path,
            weights_sheet=weights_sheet,
            weight_scenarios=scenarios,
        )

    def save(self, gdf):
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)

        print("========================================")
        print(f"[PIPELINE] Saving final country output: {self.output_path}")
        print("========================================")

        gdf.to_parquet(self.output_path, index=False)

        if not os.path.exists(self.output_path):
            raise FileNotFoundError(
                f"[PIPELINE] Output was not created: {self.output_path}"
            )

        print(f"[PIPELINE] Saved: {self.output_path}")

    def run(self):
        gdf = self.run_constraints()

        if gdf.empty:
            print(
                f"[PIPELINE] Empty constraints output for {self.country_iso}; "
                "saving empty final file."
            )
            self.save(gdf)
            return gdf

        gdf = self.run_raster(gdf)
        gdf = self.run_vector(gdf)
        gdf = self.run_ranking(gdf)

        self.save(gdf)

        return gdf


# ============================================================
# Snakemake entry
# ============================================================

def run_classification(snakemake_obj):
    country = str(snakemake_obj.wildcards.country)

    vector_path_templates = dict(snakemake_obj.params.vector_paths)

    vector_paths = {
        key: (
            value.format(country=country)
            if isinstance(value, str)
            else value
        )
        for key, value in vector_path_templates.items()
    }

    paths = {
        "country_shapes": str(snakemake_obj.input.country_shapes),
        "landuse": str(snakemake_obj.input.landuse),
        "water": str(snakemake_obj.input.water),
        "roads": str(snakemake_obj.input.roads),
        "rails": str(snakemake_obj.input.rails),
        "dem": str(snakemake_obj.input.dem),
        "aqueduct": str(snakemake_obj.input.aqueduct),
        "ccvi": str(snakemake_obj.input.ccvi),
        "disasters": str(snakemake_obj.input.disasters_prob),
    }

    output_path = str(snakemake_obj.output.country_output)

    print("========================================")
    print(f"[PIPELINE] Running combined classification for {country}")
    print(f"[PIPELINE] Output: {output_path}")
    print("[PIPELINE] Vector paths:")

    for key, value in vector_paths.items():
        print(f"  - {key}: {value}")

    print("========================================")

    pipeline = CountryClassificationPipeline(
        country_iso=country,
        paths=paths,
        buffer_sizes=dict(snakemake_obj.params.buffer),
        plant_area=float(snakemake_obj.params.plant_area),
        raster_cfg=dict(snakemake_obj.params.rasters),
        conflict_cfg=dict(snakemake_obj.params.conflict),
        vector_paths=vector_paths,
        vector_cfg=dict(snakemake_obj.params.vector_cfg),
        ranking_cfg=dict(snakemake_obj.params.ranking_cfg),
        batch_size=int(snakemake_obj.params.batch_size),
        output_path=output_path,
    )

    pipeline.run()


_snakemake = globals().get("snakemake", None)

if _snakemake is not None:
    if _snakemake.rule == "classify_country":
        run_classification(_snakemake)
    else:
        print(
            f"[classification.py] Called by rule {_snakemake.rule}, "
            "but this script expects classify_country."
        )
else:
    if __name__ == "__main__":
        print("Run this script via Snakemake rule `classify_country`.")