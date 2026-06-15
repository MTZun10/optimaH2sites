configfile: "config.yaml"


wildcard_constraints:
    country = "[A-Z]{2}",


# --------------------------------------------------
# MASTER RULE
# --------------------------------------------------
rule all:
    input:
        expand(
            config["paths"]["lcoh_output"],
            country=config["scenario"]["country"],
        ),

# --------------------------------------------------
# CLEAN RULE – run manually with `snakemake clean`
# --------------------------------------------------
rule clean:
    run:
        import glob
        import os
        import shutil

        print("Cleaning processed output...")

        clean_patterns = [
            "Parameters/clean data/ev_*.parquet",
            "Parameters/clean data/DEM_*.parquet",
            "Parameters/clean data/ocean_*.parquet",
            "Parameters/clean data/grid_*.parquet",
            "Parameters/clean data/disasters_prob_*.parquet",
        ]

        for pattern in clean_patterns:
            for f in glob.glob(pattern):
                os.remove(f)
                print("Removed:", f)

        if os.path.isdir("output/countries"):
            shutil.rmtree("output/countries", ignore_errors=True)
            print("Removed directory: output/countries")

        if os.path.isdir("output/constraints"):
            shutil.rmtree("output/constraints", ignore_errors=True)
            print("Removed old directory: output/constraints")


# --------------------------------------------------
# EV CHARGING STATIONS
# --------------------------------------------------
rule get_ev_stations:
    input:
        shapes = config["paths"]["country_shapes"]
    output:
        ev = config["paths"]["ev_clean"]
    script:
        "Scripts/0_data_extraction.py"


# --------------------------------------------------
# DIGITAL ELEVATION MODEL
# --------------------------------------------------
rule get_DEM:
    input:
        raster = config["paths"]["dem_raw"],
        shapes = config["paths"]["country_shapes"]
    output:
        dem = config["paths"]["dem_clean"]
    params:
        dem_cfg = config["DEM"]
    script:
        "Scripts/0_data_extraction.py"


# --------------------------------------------------
# OCEAN
# --------------------------------------------------
rule get_ocean:
    input:
        ocean_raw = config["paths"]["ocean_raw"],
        shapes    = config["paths"]["country_shapes"]
    output:
        ocean = config["paths"]["ocean_clean"]
    script:
        "Scripts/0_data_extraction.py"


# --------------------------------------------------
# GRID
# --------------------------------------------------
rule get_grid:
    input:
        grid_raw = config["paths"]["grid_raw"],
        shapes   = config["paths"]["country_shapes"]
    output:
        grid = config["paths"]["grid_clean"]
    script:
        "Scripts/0_data_extraction.py"


# --------------------------------------------------
# DISASTERS
# --------------------------------------------------
rule get_disasters:
    input:
        disasters_raw = config["paths"]["disasters_raw"],
        shapes        = config["paths"]["country_shapes"]
    output:
        disasters_prob = config["paths"]["disasters_clean"]
    params:
        project_lifetime = config.get("project_lifetime", 30)
    script:
        "Scripts/0_data_extraction.py"


# --------------------------------------------------
# COMBINED CLASSIFICATION
# --------------------------------------------------
rule classify_country:
    input:
        # Core country shape
        country_shapes = config["paths"]["country_shapes"],

        # Raw OSM inputs for constraint + vector distance
        landuse = config["paths"]["landuse"],
        water   = config["paths"]["water"],
        roads   = config["paths"]["roads"],
        rails   = config["paths"]["rails"],

        # Preprocessed files from 0_data_extraction.py
        dem            = config["paths"]["dem_clean"],
        ocean          = config["paths"]["ocean_clean"],
        grid           = config["paths"]["grid_clean"],
        ev             = config["paths"]["ev_clean"],
        disasters_prob = config["paths"]["disasters_clean"],

        # Environmental risk inputs
        aqueduct = config["paths"]["aqueduct_raw"],
        ccvi     = config["paths"]["ccvi_raw"]
    output:
        country_output = config["paths"]["country_output"]
    params:
        buffer       = config["buffer"],
        plant_area   = config["plant_area"],
        rasters      = config["rasters"],
        conflict     = config.get("conflict", {}),
        vector_paths = config["vector_paths"],
        vector_cfg   = config.get("vector", {}),
        ranking_cfg  = config.get("ranking", {}),
        batch_size   = config.get("batch_size", 500)
    script:
        "Scripts/1_classification.py"

# --------------------------------------------------
# WEATHER / ERA5 CUTOUT
# --------------------------------------------------
rule get_weather_cutout:
    input:
        shapes = config["paths"]["country_shapes"]
    output:
        weather = config["paths"]["weather_clean"]
    params:
        weather_year = lambda wildcards: str(config["scenario"]["weather_year"][0]),
        pad_deg      = config.get("weather", {}).get("pad_deg", 1.0)
    script:
        "Scripts/0_data_extraction.py"


# --------------------------------------------------
# LCOH / HYDROGEN COST MODEL
# --------------------------------------------------
rule calculate_lcoh:
    input:
        locations = config["paths"]["country_output"],
        weather   = config["paths"]["weather_clean"]
    output:
        lcoh = config["paths"]["lcoh_output"]
    params:
        country_parameters  = config["lcoh"]["country_parameters"],
        country_parameters_sheet = config["lcoh"].get("country_parameters_sheet", "baseline"),
        technology_parameters = config["lcoh"]["technology_parameters"],
        water_sheet = config["lcoh"].get("water_sheet", "Water"),
        batch_size  = config["lcoh"].get("batch_size", 30000),
        n_simulations = config["lcoh"].get("n_simulations", 100),
        uncertainty = config["lcoh"].get("uncertainty", 0.2),
        n_jobs = config["lcoh"].get("n_jobs", 15),
        keep_temp = config["lcoh"].get("keep_temp", False),
        input_distance_unit = config["lcoh"].get("input_distance_unit", "km")
    script:
        "Scripts/2_lcoh.py"