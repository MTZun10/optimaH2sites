import gc
import math
import os
import sys
import time
import traceback
import warnings
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from threading import Lock

import atlite
from atlite.resource import get_windturbineconfig
import geopandas as gpd
import numpy as np
import pandas as pd
import pycountry
import xarray as xr
from dask.distributed import Client
from tqdm import tqdm

warnings.filterwarnings("ignore", category=FutureWarning)

TQDM_COMMON = dict(leave=True, mininterval=0.5, dynamic_ncols=True)
TQDM_DISABLE = not sys.stdout.isatty()


# ============================================================
# Basic helpers
# ============================================================

def get_alpha2_from_name(country_name):
    try:
        return pycountry.countries.lookup(country_name).alpha_2
    except LookupError:
        return None


def CRF(interest, lifetime):
    interest = np.asarray(interest, dtype=float)
    lifetime = np.asarray(lifetime, dtype=float)
    mask = (interest != 0) & (lifetime != 0)
    crf = np.zeros_like(interest, dtype=float)
    crf[mask] = (
        ((1 + interest[mask]) ** lifetime[mask] * interest[mask])
        / ((1 + interest[mask]) ** lifetime[mask] - 1)
    )
    crf[~mask] = 0
    return crf


def safe_divide(numerator, denominator):
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.true_divide(numerator, denominator)
        if np.isscalar(result):
            return np.nan if not np.isfinite(result) else result
        result[~np.isfinite(result)] = np.nan
        return result



def sample_triangular(low, mode, high, rng):
    low = float(low)
    mode = float(mode)
    high = float(high)
    if high == low:
        return low

    c = (mode - low) / (high - low)
    c = min(max(c, 0.0), 1.0)

    u = rng.uniform(0.0, 1.0)
    if u <= c:
        return low + math.sqrt(u * (high - low) * (mode - low))
    else:
        return high - math.sqrt((1.0 - u) * (high - low) * (high - mode))


def require_index_key(obj, key, obj_name):
    if key not in obj.index:
        sample = list(obj.index[:20]) if hasattr(obj.index, "__iter__") else []
        raise KeyError(f"{obj_name}: missing index key {key!r}. Sample index values: {sample}")
    return obj[key]


def require_column(df, col, df_name):
    if col not in df.columns:
        raise KeyError(f"{df_name}: missing column {col!r}. Available columns: {list(df.columns)}")
    return df[col]


def require_columns(df, cols, df_name):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"{df_name}: missing columns {missing!r}. Available columns: {list(df.columns)}")


def _save_parquet(df, path, index=False, crs=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if isinstance(df, gpd.GeoDataFrame):
        df.to_parquet(path, index=index)
        return
    if "geometry" in df.columns:
        gdf = gpd.GeoDataFrame(df, geometry="geometry", crs=crs)
        gdf.to_parquet(path, index=index)
    else:
        df.to_parquet(path, index=index)


def _read_parquet(path):
    try:
        return gpd.read_parquet(path)
    except Exception:
        return pd.read_parquet(path)


# ============================================================
# Cutout helpers
# ============================================================

def _open_cutouts_for_country(country_name, weather_path=None, chunks=None, allow_partial=False):
    """
    Return a single atlite.Cutout from weather_path, or search fallback paths.

    Snakemake expected weather path:
        Parameters/clean data/weather/{country}/{country}.nc

    Legacy fallback paths:
        Data/weather/{country}.nc
        Data/weather/{country}-01.nc ... Data/weather/{country}-12.nc
    """
    chunks = chunks or {"time": 50, "latitude": 100, "longitude": 100}

    def _make_cutout(path, tag):
        if not os.path.exists(path):
            raise FileNotFoundError(path)

        ds = xr.open_dataset(path, chunks=chunks, engine="netcdf4")
        store_dir = os.path.join("weather", "store")
        os.makedirs(store_dir, exist_ok=True)

        return atlite.Cutout(
            path=os.path.join(store_dir, f"{country_name}_cutout_{tag}.nc"),
            data=ds,
            module="era5",
        )

    if weather_path is not None and os.path.exists(weather_path):
        return _make_cutout(weather_path, "all")

    single_path = f"Data/weather/{country_name}.nc"
    monthly_paths = [f"Data/weather/{country_name}-{i:02d}.nc" for i in range(1, 13)]

    if all(os.path.exists(p) for p in monthly_paths):
        return [_make_cutout(p, f"{i:02d}") for i, p in enumerate(monthly_paths, start=1)]

    if os.path.exists(single_path):
        return _make_cutout(single_path, "all")

    if allow_partial:
        existing = [p for p in monthly_paths if os.path.exists(p)]
        if existing:
            existing.sort()

            def _tag_from_path(p):
                base = os.path.splitext(os.path.basename(p))[0]
                return base.split("-")[-1]

            return [_make_cutout(p, _tag_from_path(p)) for p in existing]

    raise FileNotFoundError(
        f"No weather files found for {country_name}. "
        f"Checked weather_path={weather_path}, {single_path}, and monthly files."
    )


def _iter_cutouts(cutout_obj):
    if cutout_obj is None:
        raise ValueError("cutout must be an atlite.Cutout or a list/dict of Cutouts.")
    if isinstance(cutout_obj, (list, tuple)):
        for i, co in enumerate(cutout_obj, start=1):
            yield f"{i:02d}", co
    elif isinstance(cutout_obj, dict):
        for k in sorted(cutout_obj.keys()):
            yield str(k), cutout_obj[k]
    else:
        yield "00", cutout_obj


def _first_cutout(cutout_obj):
    if isinstance(cutout_obj, (list, tuple)):
        return cutout_obj[0]
    if isinstance(cutout_obj, dict):
        return cutout_obj[sorted(cutout_obj.keys())[0]]
    return cutout_obj


# ============================================================
# Renewable profile helpers
# ============================================================

def _get_area_km2(locations, precomputed=None):
    if precomputed is not None and "area_km2" in precomputed:
        return precomputed["area_km2"].copy()
    if "area_km2" in locations.columns:
        return locations["area_km2"].astype(float)
    if "area" in locations.columns:
        return locations["area"].astype(float)
    return locations.to_crs(epsg=6933).geometry.area / 1e6


def _choose_wind_turbine_from_windspeed(ws):
    if pd.isna(ws):
        return "Vestas_V90_3MW"
    if ws < 7.0:
        return "Enercon_E101_3000kW"
    if ws < 8.5:
        return "Vestas_V112_3MW"
    return "Vestas_V90_3MW"


def _compute_wind_profiles_by_turbine(locs, co, layout, wind_hub_height=100):
    if "windspeed" not in locs.columns:
        raise ValueError("locations must contain a 'windspeed' column for turbine selection.")

    locs = locs.copy()
    locs["selected_turbine"] = locs["windspeed"].apply(_choose_wind_turbine_from_windspeed)
    wind_parts = []

    for turbine_name, batch in locs.groupby("selected_turbine"):
        turbine_cfg = get_windturbineconfig(turbine_name).copy()
        turbine_cfg["hub_height"] = wind_hub_height

        wind_prof = co.wind(
            turbine=turbine_cfg,
            layout=layout,
            shapes=batch,
            per_unit=True,
            add_cutout_windspeed=True,
        )
        wind_df = wind_prof.to_pandas().clip(lower=0, upper=1)
        wind_df.columns = wind_df.columns.astype(str)
        wind_parts.append(wind_df)

    if not wind_parts:
        return pd.DataFrame(index=[])

    wind_df = pd.concat(wind_parts, axis=1)
    wind_df = wind_df.loc[:, ~wind_df.columns.duplicated()]
    return wind_df


def _get_profiles(locations, cutout, layout, precomputed=None, wind_hub_height=100):
    if precomputed is not None and "solar_monthly_profiles" in precomputed and "wind_monthly_profiles" in precomputed:
        return precomputed["solar_monthly_profiles"], precomputed["wind_monthly_profiles"]

    solar_monthly_profiles = []
    wind_monthly_profiles = []

    for _, co in _iter_cutouts(cutout):
        locs = locations.copy()

        if locs.crs is None:
            raise ValueError("locations has no CRS. Set the correct CRS before calling _get_profiles.")
        if str(locs.crs) != str(co.crs):
            locs = locs.to_crs(co.crs)

        if not {"x", "y"}.issubset(set(layout.dims)):
            raise ValueError("layout must be an xarray.DataArray with dims ('y', 'x').")

        solar_prof = co.pv(
            panel="CSi",
            orientation="latitude_optimal",
            layout=layout,
            shapes=locs,
            per_unit=True,
        )
        solar_df = solar_prof.to_pandas().clip(lower=0, upper=1)
        solar_df.columns = solar_df.columns.astype(str)
        solar_monthly_profiles.append(solar_df)

        wind_df = _compute_wind_profiles_by_turbine(
            locs=locs,
            co=co,
            layout=layout,
            wind_hub_height=wind_hub_height,
        )
        wind_monthly_profiles.append(wind_df)

    return solar_monthly_profiles, wind_monthly_profiles


def _get_valid_ids(locations, solar_monthly_profiles, wind_monthly_profiles):
    valid_ids = set(locations.index.astype(str))
    for df in solar_monthly_profiles:
        valid_ids &= set(df.columns)
    for df in wind_monthly_profiles:
        valid_ids &= set(df.columns)
    return sorted(valid_ids)


def prepare_precomputed_inputs(batch, cutout_obj, layout, wind_hub_height=100):
    batch = batch.copy()
    batch.index = batch.index.astype(str)
    batch = batch[~batch.index.duplicated(keep="first")]

    if "area_km2" not in batch.columns:
        if "area" in batch.columns:
            batch["area_km2"] = batch["area"].astype(float)
        else:
            batch["area_km2"] = batch.to_crs("EPSG:6933").geometry.area / 1e6

    solar_monthly_profiles = []
    wind_monthly_profiles = []

    for _, co in _iter_cutouts(cutout_obj):
        locs = batch.copy()
        if locs.crs is None:
            raise ValueError("batch has no CRS.")
        if str(locs.crs) != str(co.crs):
            locs = locs.to_crs(co.crs)

        solar_prof = co.pv(
            panel="CSi",
            orientation="latitude_optimal",
            layout=layout,
            shapes=locs,
            per_unit=True,
        )
        solar_df = solar_prof.to_pandas().clip(lower=0, upper=1)
        solar_df.columns = solar_df.columns.astype(str)
        solar_monthly_profiles.append(solar_df)

        wind_df = _compute_wind_profiles_by_turbine(
            locs=locs,
            co=co,
            layout=layout,
            wind_hub_height=wind_hub_height,
        )
        wind_monthly_profiles.append(wind_df)

    return {
        "area_km2": batch["area_km2"].copy(),
        "solar_monthly_profiles": solar_monthly_profiles,
        "wind_monthly_profiles": wind_monthly_profiles,
    }


# ============================================================
# Cost model helpers
# ============================================================

def _power_to_h2_kg(mwh, eff, lhv_h2=33.33):
    return (mwh * 1000.0 * eff) / lhv_h2 if mwh > 0 else 0.0


def _calc_annual_power(monthly_profiles, loc_id, cap, electrolyzer_ratio=0.8):
    """
    Returns annual generation E_annual = P * sum(g * dt), the average capacity factor,
    and the energy the electrolyser can absorb
    E_cons = sum(min(P * g, P_ely) * dt), with P_ely = electrolyzer_ratio * P.
    """
    annual_power_mwh = 0.0
    annual_consumed_mwh = 0.0
    electrolyzer_capacity_mw = electrolyzer_ratio * cap
    hours_total = 0.0

    for i, df in enumerate(monthly_profiles):
        if loc_id not in df.columns:
            raise KeyError(
                f"_calc_annual_power: loc_id {loc_id!r} not found in monthly_profiles[{i}] columns. "
                f"Sample columns: {list(df.columns[:10])}"
            )

        re_ts = df[loc_id].astype(float)
        if len(re_ts.index) >= 2:
            dt_hours = float((re_ts.index[1] - re_ts.index[0]).total_seconds() / 3600.0)
        else:
            dt_hours = 1.0

        annual_power_mwh += float((re_ts * cap).sum() * dt_hours)
        annual_consumed_mwh += float((re_ts * cap).clip(upper=electrolyzer_capacity_mw).sum() * dt_hours)
        hours_total += len(re_ts) * dt_hours

    average_cf = annual_power_mwh / (cap * hours_total) if cap > 0 and hours_total > 0 else np.nan
    return annual_power_mwh, average_cf, annual_consumed_mwh



def _sample_re_unit_costs(country_parameters, CRF_func, country, re_type, rng):
    unit_capex = sample_triangular(
        country_parameters.at[country, f"{re_type} capital cost ($/MW) - low"],
        country_parameters.at[country, f"{re_type} capital cost ($/MW)"],
        country_parameters.at[country, f"{re_type} capital cost ($/MW) - high"],
        rng,
    )

    opex_frac = sample_triangular(
        country_parameters.at[country, f"{re_type} opex percent - low"],
        country_parameters.at[country, f"{re_type} opex percent"],
        country_parameters.at[country, f"{re_type} opex percent - high"],
        rng,
    )

    crf_re = CRF_func(
        country_parameters.at[country, f"{re_type} interest rate"],
        country_parameters.at[country, f"{re_type} lifetime (years)"],
    )
    return unit_capex, opex_frac, crf_re


def _sample_elec_unit_costs(country_parameters, CRF_func, country, rng):
    unit_capex = sample_triangular(
        country_parameters.at[country, "Electrolyzer capital cost ($/MW) - low"],
        country_parameters.at[country, "Electrolyzer capital cost ($/MW)"],
        country_parameters.at[country, "Electrolyzer capital cost ($/MW) - high"],
        rng,
    )

    opex_frac = sample_triangular(
        country_parameters.at[country, "Electrolyzer opex percent - low"],
        country_parameters.at[country, "Electrolyzer opex percent"],
        country_parameters.at[country, "Electrolyzer opex percent - high"],
        rng,
    )

    crf_elx = CRF_func(
        country_parameters.at[country, "Plant interest rate"],
        country_parameters.at[country, "Plant lifetime (years)"],
    )
    return unit_capex, opex_frac, crf_elx


def _compute_resource_row(
    resource_name,
    monthly_profiles,
    installed_capacity_mw,
    loc_id,
    eff,
    unit_capex,
    opex_frac,
    crf_re,
    elx_unit_capex,
    elx_opex_frac,
    crf_elx,
):
    """
    Unit costs (unit_capex, opex_frac, crf_re, elx_unit_capex,
    elx_opex_frac, crf_elx) are sampled once per country per
    simulation upstream and passed in here — see FIX note above
    _sample_re_unit_costs / _sample_elec_unit_costs.
    """
    cap = float(installed_capacity_mw.loc[loc_id])
    annual_power_mwh, average_cf, annual_clipped_mwh = _calc_annual_power(
        monthly_profiles, loc_id, cap, electrolyzer_ratio=0.8
    )
    electrolyzer_capacity_mw = cap * 0.8
    # hydrogen is produced only from the energy the electrolyser can absorb (E_cons)
    annual_h2_kg = _power_to_h2_kg(annual_clipped_mwh, eff)

    capex = unit_capex * cap
    opex = capex * opex_frac

    elx_capex = elx_unit_capex * electrolyzer_capacity_mw
    elx_opex = elx_capex * elx_opex_frac

    lcoe = safe_divide((crf_re * capex + opex), annual_power_mwh)
    production_cost = safe_divide(
        (crf_re * capex + opex) + (crf_elx * elx_capex + elx_opex),
        annual_h2_kg,
    )

    prefix = resource_name.lower()
    return {
        f"{prefix}_installed_capacity_mw": cap,
        f"{prefix}_annual_power_mwh": annual_power_mwh,
        f"{prefix}_annual_clipped_mwh": annual_clipped_mwh,
        f"{prefix}_electrolyzer_capacity_mw": electrolyzer_capacity_mw,
        f"{prefix}_annual_h2_kg": annual_h2_kg,
        f"{prefix}_lcoe": lcoe,
        f"{prefix}_production_cost": production_cost,
    }


def _apply_water_and_attach_columns(
    results,
    locations,
    country_name,
    country_parameters,
    water_data,
    uncertainty,
    rng,
    elec_price_uncertainty=0.1,
):
    required_water_keys = [
        "Freshwater treatment electricity demand (kWh/m3)",
        "Ocean water treatment electricity demand (kWh/m3)",
        "Water transport cost (USD/100 km/m3)",
        "Water specific cost (USD/m3)",
        "Desalinated water specific cost (USD/m3) - low",
        "Desalinated water specific cost (USD/m3)",
        "Desalinated water specific cost (USD/m3) - high",
        "Water demand  (L/kg H2)",
        "Seawater demand  (L/kg H2)",
    ]
    missing_water = [k for k in required_water_keys if k not in water_data.index]
    if missing_water:
        raise KeyError(f"water_data missing keys: {missing_water}. Available keys: {list(water_data.index)}")

    if country_name not in country_parameters.index:
        raise KeyError(
            f"country_parameters missing country {country_name!r}. "
            f"Sample index: {list(country_parameters.index[:20])}"
        )

    missing_ids = results.index.difference(locations.index)
    if len(missing_ids) > 0:
        raise KeyError(
            f"results index contains IDs not found in locations.index. "
            f"Missing sample: {missing_ids[:10].tolist()}"
        )

    elec_fresh = rng.normal(
        loc=water_data["Freshwater treatment electricity demand (kWh/m3)"],
        scale=uncertainty * water_data["Freshwater treatment electricity demand (kWh/m3)"],
    )
    elec_ocean = rng.normal(
        loc=water_data["Ocean water treatment electricity demand (kWh/m3)"],
        scale=uncertainty * water_data["Ocean water treatment electricity demand (kWh/m3)"],
    )
    trans_cost = rng.normal(
        loc=water_data["Water transport cost (USD/100 km/m3)"],
        scale=uncertainty * water_data["Water transport cost (USD/100 km/m3)"],
    )
    water_price = rng.normal(
        loc=water_data["Water specific cost (USD/m3)"],
        scale=uncertainty * water_data["Water specific cost (USD/m3)"],
    )
    desalinated_water_price = sample_triangular(
        water_data["Desalinated water specific cost (USD/m3) - low"],
        water_data["Desalinated water specific cost (USD/m3)"],
        water_data["Desalinated water specific cost (USD/m3) - high"],
        rng,
    )
    water_demand = water_data["Water demand  (L/kg H2)"]
    seawater_demand = water_data["Seawater demand  (L/kg H2)"]

    base = locations.loc[results.index].copy()

    elec_price_mean = float(country_parameters.at[country_name, "Electricity price (USD/kWh)"])
    elec_price_scalar = rng.normal(
        loc=elec_price_mean,
        scale=elec_price_uncertainty * elec_price_mean,
    )
    elec_price = np.full(len(base), elec_price_scalar)

    if "dist_water" in base.columns:
        costs_fresh = (
            (water_price + (trans_cost / 100.0) * base["dist_water"].values + elec_fresh * elec_price)
            * water_demand
            / 1000.0
        )
    else:
        costs_fresh = np.full(len(base), np.nan)

    if "dist_ocean" in base.columns:
        costs_ocean = (
            (desalinated_water_price + (trans_cost / 100.0) * base["dist_ocean"].values)
            * seawater_demand
            / 1000.0
        )
    else:
        costs_ocean = np.full(len(base), np.nan)

    results["Freshwater costs"] = costs_fresh
    results["Ocean water costs"] = costs_ocean
    results["solar_lcoh"] = results["solar_production_cost"] + results["Freshwater costs"]
    results["wind_lcoh"] = results["wind_production_cost"] + results["Freshwater costs"]

    extra_location_cols = [
        "dist_rail",
        "dist_grid",
        "dist_water",
        "dist_industry",
        "dist_road",
        "dist_uni",
        "dist_ocean",
        "dist_ev",
        "dist_pipeline",
        "disaster_probability",
        "elevation",
        "IEC1",
        "temperature",
        "precipitation",
        "windspeed",
        "population",
        "IEC2",
        "GHI",
        "IEC3",
        "pga",
        "pga_label",
        "bws_raw_mean",
        "drr_raw_mean",
        "rfr_raw_mean",
        "cfr_raw_mean",
        "bws_cat",
        "bws_label",
        "drr_cat",
        "drr_label",
        "rfr_cat",
        "rfr_label",
        "cfr_cat",
        "cfr_label",
        "CON_risk_aw_2025",
        "CON_cat",
        "CON_label",
        "s2_score",
        "s2_rank",
        "s3_score",
        "s3_rank",
    ]
    attach_cols = [c for c in extra_location_cols if c in base.columns]
    if attach_cols:
        results = results.join(base[attach_cols], how="left")

    output_cols = [
        "area_km2",
        "solar_installed_capacity_mw",
        "solar_annual_power_mwh",
        "solar_annual_clipped_mwh",
        "solar_electrolyzer_capacity_mw",
        "solar_annual_h2_kg",
        "solar_lcoe",
        "solar_production_cost",
        "solar_lcoh",
        "wind_installed_capacity_mw",
        "wind_annual_power_mwh",
        "wind_annual_clipped_mwh",
        "wind_electrolyzer_capacity_mw",
        "wind_annual_h2_kg",
        "wind_lcoe",
        "wind_production_cost",
        "wind_lcoh",
        "Ocean water costs",
        "Freshwater costs",
    ]
    output_cols += [c for c in extra_location_cols if c in results.columns]
    return results[output_cols]


# ============================================================
# Single Monte Carlo model
# ============================================================

def complete_hydrogen_cost_pipeline(
    locations,
    country_name,
    uncertainty=0.2,
    elec_price_uncertainty=0.1,
    country_parameters=None,
    water_data=None,
    CRF=None,
    cutout=None,
    layout=None,
    mc_idx=None,
    progress_callback=None,
    precomputed=None,
):
    rng = np.random.default_rng(42 + (mc_idx or 0))

    try:
        locations = locations.copy()
        locations.index = locations.index.astype(str)
        locations = locations[~locations.index.duplicated(keep="first")]

        if country_name not in country_parameters.index:
            raise KeyError(f"country_name {country_name!r} not found in country_parameters.index")

        required_country_cols = [
            "Electrolyzer efficiency (%) - low",
            "Electrolyzer efficiency (%)",
            "Electrolyzer efficiency (%) - high",
            "Electricity price (USD/kWh)",
        ]
        missing_country_cols = [c for c in required_country_cols if c not in country_parameters.columns]
        if missing_country_cols:
            raise KeyError(
                f"country_parameters missing columns: {missing_country_cols}. "
                f"Available columns sample: {list(country_parameters.columns[:30])}"
            )


        eff = sample_triangular(
            country_parameters.at[country_name, "Electrolyzer efficiency (%) - low"],
            country_parameters.at[country_name, "Electrolyzer efficiency (%)"],
            country_parameters.at[country_name, "Electrolyzer efficiency (%) - high"],
            rng,
        )

        solar_unit_capex, solar_opex_frac, crf_solar = _sample_re_unit_costs(
            country_parameters, CRF, country_name, "Solar", rng
        )
        wind_unit_capex, wind_opex_frac, crf_wind = _sample_re_unit_costs(
            country_parameters, CRF, country_name, "Wind", rng
        )
        elx_unit_capex, elx_opex_frac, crf_elx = _sample_elec_unit_costs(
            country_parameters, CRF, country_name, rng
        )

        solar_density_km2_per_mw = rng.normal(loc=0.0303514, scale=0.3 * 0.0303514)
        wind_density_km2_per_mw = rng.normal(loc=0.345, scale=0.3 * 0.345)

        if solar_density_km2_per_mw <= 0:
            solar_density_km2_per_mw = 0.0303514
        if wind_density_km2_per_mw <= 0:
            wind_density_km2_per_mw = 0.345

        area_km2 = _get_area_km2(locations, precomputed=precomputed)
        solar_installed_capacity_mw = area_km2 / solar_density_km2_per_mw
        wind_installed_capacity_mw = area_km2 / wind_density_km2_per_mw

        solar_monthly_profiles, wind_monthly_profiles = _get_profiles(
            locations,
            cutout,
            layout,
            precomputed=precomputed,
            wind_hub_height=100,
        )

        re_profile_locations = _get_valid_ids(locations, solar_monthly_profiles, wind_monthly_profiles)
        if len(re_profile_locations) == 0:
            raise KeyError(f"No valid profile IDs found for {country_name}. locations count={len(locations)}")

        rows = []
        total_locs = len(re_profile_locations)

        for idx, loc_id in enumerate(re_profile_locations, start=1):
            if loc_id not in area_km2.index:
                raise KeyError(
                    f"loc_id {loc_id!r} missing in area_km2.index. "
                    f"Sample area_km2 index: {list(area_km2.index[:10])}"
                )

            solar_row = _compute_resource_row(
                "Solar",
                solar_monthly_profiles,
                solar_installed_capacity_mw,
                loc_id,
                eff,
                solar_unit_capex,
                solar_opex_frac,
                crf_solar,
                elx_unit_capex,
                elx_opex_frac,
                crf_elx,
            )
            wind_row = _compute_resource_row(
                "Wind",
                wind_monthly_profiles,
                wind_installed_capacity_mw,
                loc_id,
                eff,
                wind_unit_capex,
                wind_opex_frac,
                crf_wind,
                elx_unit_capex,
                elx_opex_frac,
                crf_elx,
            )

            rows.append({"ID": loc_id, "area_km2": float(area_km2.loc[loc_id]), **solar_row, **wind_row})

            if progress_callback is not None and (idx == 1 or idx % 25 == 0 or idx == total_locs):
                progress_callback(mc_idx, idx, total_locs)

        results = pd.DataFrame(rows).set_index("ID")
        results = _apply_water_and_attach_columns(
            results,
            locations,
            country_name,
            country_parameters,
            water_data,
            uncertainty,
            rng,
            elec_price_uncertainty=elec_price_uncertainty,
        )
        return results

    except Exception as e:
        print(f"\n[PIPELINE DEBUG] country={country_name}, mc_idx={mc_idx}")
        print(f"locations shape: {locations.shape if hasattr(locations, 'shape') else 'NA'}")
        print(f"locations index sample: {list(locations.index[:5]) if hasattr(locations, 'index') else 'NA'}")
        print(f"country_parameters has country: {country_name in country_parameters.index}")
        print("Full traceback:")
        print("".join(traceback.format_exception(type(e), e, e.__traceback__)))
        raise


# ============================================================
# Monte Carlo wrapper
# ============================================================
def monte_carlo_lcoh_simulation_parallel(
    base_locations,
    n_simulations,
    uncertainty,
    country_name,
    function,
    cutout,
    layout=None,
    tmp_dir=None,
    n_jobs=4,
    keep_temp=False,
    precomputed=None,
):
    """
    Run Monte Carlo simulations in parallel.

    Progress bar logic:
      - Total = number of MC simulations, e.g. 100
      - Partial progress inside each simulation is converted into
        fractional simulation progress.
      - Example:
          10 simulations running, each 50% complete
          -> progress bar shows about 5 / 100 completed-equivalent simulations.
    """

    if tmp_dir is None:
        tmp_dir = f"output/constraints/{country_name}"

    os.makedirs(tmp_dir, exist_ok=True)

    total_locations = len(base_locations)
    temp_files = []

    progress_lock = Lock()
    progress_state = {}     
    finished_sims = set()    

    pbar = tqdm(
        total=float(n_simulations),
        desc=f"MC simulations {country_name}",
        unit="sim",
        dynamic_ncols=True,
        leave=True,
        smoothing=0.1,
    )

    def _refresh_progress():
        """
        Convert row-level progress into simulation-equivalent progress.
        This makes the bar total equal to n_simulations, not n_simulations * rows.
        """
        completed_equivalent = 0.0

        for sim_idx in range(int(n_simulations)):
            if sim_idx in finished_sims:
                completed_equivalent += 1.0
            else:
                done_rows = progress_state.get(sim_idx, 0)
                if total_locations > 0:
                    completed_equivalent += min(done_rows / total_locations, 1.0)

        # tqdm supports directly setting n, then refreshing.
        pbar.n = completed_equivalent
        pbar.refresh()

        running = len(progress_state) - len(finished_sims)
        pbar.set_postfix(
            {
                "finished": len(finished_sims),
                "running": max(running, 0),
            }
        )

    def _progress_callback(sim_idx, done, total):
        """
        Called inside complete_hydrogen_cost_pipeline().
        Updates the single MC simulation progress bar.
        """
        with progress_lock:
            progress_state[int(sim_idx)] = int(done)
            _refresh_progress()

    def _build_kwargs(sim_idx):
        return dict(
            locations=base_locations.copy(),
            country_name=country_name,
            uncertainty=uncertainty,
            cutout=cutout,
            layout=layout,
            mc_idx=sim_idx,
            progress_callback=_progress_callback,
            precomputed=precomputed,
        )

    def _mark_finished(sim_idx):
        with progress_lock:
            finished_sims.add(int(sim_idx))
            progress_state[int(sim_idx)] = total_locations
            _refresh_progress()

    def _run_one_sim(sim_idx):
        temp_file = os.path.join(tmp_dir, f"mc_sim_{sim_idx}.parquet")

        with progress_lock:
            progress_state[int(sim_idx)] = 0
            _refresh_progress()

        if os.path.exists(temp_file):
            _mark_finished(sim_idx)
            return sim_idx, temp_file, "loaded"

        try:
            res = function(**_build_kwargs(sim_idx))

            if res is None:
                _mark_finished(sim_idx)
                return sim_idx, None, "empty"

            res_df = (
                res.copy()
                if isinstance(res, (pd.DataFrame, gpd.GeoDataFrame))
                else pd.DataFrame(res)
            )

            if "geometry" in res_df.columns:
                res_df = res_df.drop(columns="geometry")

            res_df.to_parquet(temp_file, index=True)

            _mark_finished(sim_idx)
            return sim_idx, temp_file, "done"

        except Exception as e:
            err = "".join(
                traceback.format_exception(type(e), e, e.__traceback__)
            )
            print(f"\n[SIM ERROR] sim {sim_idx}:\n{err}")

            _mark_finished(sim_idx)
            return sim_idx, None, f"failed: {type(e).__name__}: {e}"

    next_sim = 0
    running = {}

    try:
        with ThreadPoolExecutor(max_workers=n_jobs) as executor:
            # Start initial simulations
            while next_sim < n_simulations and len(running) < n_jobs:
                fut = executor.submit(_run_one_sim, next_sim)
                running[fut] = next_sim
                next_sim += 1

            # Continue until all simulations finish
            while running:
                done, _ = wait(
                    running.keys(),
                    timeout=0.5,
                    return_when=FIRST_COMPLETED,
                )

                for fut in done:
                    sim_idx = running.pop(fut)
                    sim_idx, temp_file, status = fut.result()

                    if temp_file is not None:
                        temp_files.append(temp_file)

                    # Start next simulation if available
                    if next_sim < n_simulations:
                        new_fut = executor.submit(_run_one_sim, next_sim)
                        running[new_fut] = next_sim
                        next_sim += 1

                with progress_lock:
                    _refresh_progress()

    finally:
        with progress_lock:
            pbar.n = float(len(finished_sims))
            pbar.refresh()
        pbar.close()

    if not temp_files:
        raise RuntimeError("No simulation results found.")

    dfs = [pd.read_parquet(f) for f in temp_files]
    combined_df = pd.concat(dfs, axis=0)

    numeric_cols = combined_df.select_dtypes(include=["number"]).columns.tolist()
    mean_numeric = combined_df[numeric_cols].groupby(combined_df.index).mean()

    non_numeric_cols = [
        c for c in combined_df.columns
        if c not in numeric_cols
    ]

    if non_numeric_cols:
        mean_non_numeric = (
            combined_df[non_numeric_cols]
            .groupby(combined_df.index)
            .first()
        )
        mean_df = pd.concat([mean_numeric, mean_non_numeric], axis=1)
    else:
        mean_df = mean_numeric

    if "geometry" in base_locations.columns:
        geom_df = base_locations.copy()
        geom_df.index = geom_df.index.astype(str)
        geom_df = geom_df[~geom_df.index.duplicated(keep="first")]

        mean_df.index = mean_df.index.astype(str)
        mean_df = mean_df.join(geom_df[["geometry"]], how="left")
        mean_df = gpd.GeoDataFrame(
            mean_df,
            geometry="geometry",
            crs=geom_df.crs,
        )

    if not keep_temp:
        for f in temp_files:
            try:
                os.remove(f)
            except Exception as e:
                print(f"Warning: failed to delete temp file {f}: {e}")

    return mean_df


# ============================================================
# Snakemake-ready country runner
# ============================================================

def run_lcoh_for_country(
    country_name,
    locations_path,
    weather_path,
    output_path,
    country_parameters_path,
    technology_parameters_path,
    water_sheet="Water",
    country_parameters_sheet="baseline",
    batch_size=30000,
    n_simulations=100,
    uncertainty=0.2,
    n_jobs=15,
    keep_temp=False,
    input_distance_unit="km",
):
    print("========================================")
    print(f"[LCOH] Running LCOH model for {country_name}")
    print(f"[LCOH] Locations : {locations_path}")
    print(f"[LCOH] Weather   : {weather_path}")
    print(f"[LCOH] Output    : {output_path}")
    print("========================================")

    if not os.path.exists(locations_path):
        raise FileNotFoundError(f"[LCOH] Location file not found: {locations_path}")
    if not os.path.exists(weather_path):
        raise FileNotFoundError(f"[LCOH] Weather file not found: {weather_path}")
    if not os.path.exists(country_parameters_path):
        raise FileNotFoundError(f"[LCOH] Country parameter file not found: {country_parameters_path}")
    if not os.path.exists(technology_parameters_path):
        raise FileNotFoundError(f"[LCOH] Technology parameter file not found: {technology_parameters_path}")

    output_dir = os.path.dirname(output_path)
    os.makedirs(output_dir, exist_ok=True)
    tmp_dir = os.path.join(output_dir, "_tmp_mc")
    os.makedirs(tmp_dir, exist_ok=True)

    country_parameters = pd.read_excel(country_parameters_path, sheet_name=country_parameters_sheet, index_col="Country", keep_default_na=False)
    country_parameters.index = country_parameters.index.astype(str).str.strip()
    country_parameters.columns = country_parameters.columns.astype(str).str.strip()

    water_data = pd.read_excel(technology_parameters_path, sheet_name=water_sheet, index_col="Parameter").squeeze("columns")

    if country_name not in country_parameters.index:
        raise KeyError(
            f"[LCOH] {country_name!r} not found in country_parameters index. "
            f"Sample countries: {list(country_parameters.index[:20])}"
        )

    locations = _read_parquet(locations_path)
    if len(locations) == 0:
        print(f"[LCOH] No valid locations for {country_name}. Saving empty output.")
        _save_parquet(locations, output_path, index=False, crs=getattr(locations, "crs", None))
        return locations

    if not isinstance(locations, gpd.GeoDataFrame):
        if "geometry" not in locations.columns:
            raise ValueError("[LCOH] locations must have geometry column.")
        locations = gpd.GeoDataFrame(locations, geometry="geometry", crs="EPSG:4326")

    if locations.crs is None:
        locations = locations.set_crs("EPSG:4326")
    locations = locations.to_crs("EPSG:4326")
    locations["geometry"] = locations["geometry"].buffer(0)
    locations["country"] = country_name

    if "ID" in locations.columns:
        locations.index = locations["ID"].astype(str)
    else:
        locations.index = locations.index.astype(str)
    locations = locations[~locations.index.duplicated(keep="first")]

    locations["area_km2"] = locations.to_crs("EPSG:6933").geometry.area / 1e6

    dist_cols = [c for c in locations.columns if c.startswith("dist_")]
    if dist_cols and input_distance_unit.lower() in ["m", "meter", "metre", "meters", "metres"]:
        print("[LCOH] Converting dist_* columns from metres to kilometres.")
        locations[dist_cols] = locations[dist_cols] / 1000.0
    else:
        print("[LCOH] Keeping dist_* columns as kilometres.")

    pipeline_func = lambda **kwargs: complete_hydrogen_cost_pipeline(
        **kwargs,
        country_parameters=country_parameters,
        water_data=water_data,
        CRF=CRF,
    )

    cutout_obj = _open_cutouts_for_country(country_name=country_name, weather_path=weather_path, allow_partial=False)
    co0 = _first_cutout(cutout_obj)
    layout = co0.uniform_layout()
    if hasattr(layout, "persist"):
        layout = layout.persist()

    dfs = []
    batch_tmp_files = []
    current_index = 0

    while current_index < len(locations):
        batch = locations.iloc[current_index: current_index + int(batch_size)].copy()
        if batch.empty:
            break

        tmp_file = os.path.join(output_dir, f"tmp_combined_{current_index}.parquet")
        print("----------------------------------------")
        print(f"[LCOH] Batch {current_index}:{current_index + len(batch)}")
        print(f"[LCOH] Temporary output: {tmp_file}")

        if os.path.exists(tmp_file):
            print(f"[LCOH] Existing batch file found. Loading: {tmp_file}")

            batch_result = _read_parquet(tmp_file)
            dfs.append(batch_result)
            batch_tmp_files.append(tmp_file)

            # Save checkpoint from already completed batches
            checkpoint = pd.concat(dfs, axis=0)

            _save_parquet(
                checkpoint,
                output_path,
                index=True,
                crs=getattr(checkpoint, "crs", getattr(locations, "crs", None)),
            )

            print(f"[LCOH] Checkpoint saved from existing batch: {output_path}")

            del batch_result, checkpoint
            gc.collect()

            current_index += int(batch_size)
            continue

        try:
            precomputed = prepare_precomputed_inputs(batch, cutout_obj, layout, wind_hub_height=100)

            result = monte_carlo_lcoh_simulation_parallel(
                base_locations=batch,
                n_simulations=int(n_simulations),
                uncertainty=float(uncertainty),
                country_name=country_name,
                function=pipeline_func,
                cutout=cutout_obj,
                layout=layout,
                n_jobs=int(n_jobs),
                tmp_dir=tmp_dir,
                keep_temp=bool(keep_temp),
                precomputed=precomputed,
            )


            _save_parquet(
                result,
                tmp_file,
                index=True,
                crs=getattr(batch, "crs", None),
            )

            batch_result = _read_parquet(tmp_file)
            dfs.append(batch_result)
            batch_tmp_files.append(tmp_file)


            checkpoint = pd.concat(dfs, axis=0)

            _save_parquet(
                checkpoint,
                output_path,
                index=True,
                crs=getattr(checkpoint, "crs", getattr(locations, "crs", None)),
            )

            print(f"[LCOH] Checkpoint saved: {output_path}")

            del precomputed, result, batch_result, checkpoint
            gc.collect()

        except Exception as e:
            print(f"[LCOH] ERROR in batch {current_index} ({country_name}): {e}")
            print(traceback.format_exc())
            raise

        finally:
            gc.collect()

        current_index += int(batch_size)

    if not dfs:
        raise RuntimeError(f"[LCOH] No results generated for {country_name}.")

    final = pd.concat(dfs, axis=0)
    _save_parquet(final, output_path, index=True, crs=getattr(final, "crs", getattr(locations, "crs", None)))
    print(f"[LCOH] Saved final output: {output_path}")

    if not keep_temp:
        for f in batch_tmp_files:
            try:
                if os.path.exists(f):
                    os.remove(f)
                    print(f"[LCOH] Deleted batch temp file: {f}")
            except Exception as e:
                print(f"[LCOH] Warning: failed to delete batch temp file {f}: {e}")

    try:
        del cutout_obj, layout
    except Exception:
        pass
    gc.collect()

    return final


# ============================================================
# Snakemake entry
# ============================================================

def run_snakemake_lcoh(snakemake_obj):
    country = str(snakemake_obj.wildcards.country)

    run_lcoh_for_country(
        country_name=country,
        locations_path=str(snakemake_obj.input.locations),
        weather_path=str(snakemake_obj.input.weather),
        output_path=str(snakemake_obj.output.lcoh),
        country_parameters_path=str(snakemake_obj.params.country_parameters),
        technology_parameters_path=str(snakemake_obj.params.technology_parameters),
        water_sheet=str(snakemake_obj.params.water_sheet),
        batch_size=int(snakemake_obj.params.batch_size),
        n_simulations=int(snakemake_obj.params.n_simulations),
        uncertainty=float(snakemake_obj.params.uncertainty),
        n_jobs=int(snakemake_obj.params.n_jobs),
        keep_temp=bool(snakemake_obj.params.keep_temp),
        input_distance_unit=str(snakemake_obj.params.input_distance_unit),
    )


_snakemake = globals().get("snakemake", None)

if _snakemake is not None:
    if _snakemake.rule == "calculate_lcoh":
        run_snakemake_lcoh(_snakemake)
    else:
        print(f"[2_lcoh.py] Called by rule {_snakemake.rule}, but this script expects calculate_lcoh.")
else:
    if __name__ == "__main__":
        print("Run this script via Snakemake rule `calculate_lcoh`.")
