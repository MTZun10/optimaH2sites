# optimaH2sites

`optimaH2sites` is a Python/Snakemake workflow for identifying and evaluating potential green hydrogen production sites using spatial screening, multi-criteria decision analysis (MCDA), and levelized cost of hydrogen (LCOH) modelling.

The workflow combines geospatial constraints, renewable resource indicators, infrastructure proximity, water stress, hazard exposure, conflict risk, and techno-economic hydrogen production costs to support spatially explicit hydrogen site assessment.

## Workflow overview

The workflow is organized into three main stages:

1. **Data extraction and preprocessing**

   The script `Scripts/0_data_extraction.py` prepares selected spatial input layers, including:

   * EV charging stations
   * Digital elevation model constraints
   * Ocean proximity layers
   * Transmission grid data
   * Disaster probability data
   * Weather cutouts for renewable energy modelling

2. **Spatial classification and MCDA-based suitability screening**

   The script `Scripts/1_classification.py` identifies usable land areas and evaluates site suitability using multiple spatial, environmental, infrastructure, and risk indicators.

   This stage includes:

   * Land-use and land-cover exclusion
   * Elevation-based exclusion
   * Minimum plant-area screening
   * Raster-based indicator extraction
   * Infrastructure distance calculation
   * Water stress and hazard classification
   * Conflict risk assessment
   * MCDA-based suitability scoring and ranking

3. **LCOH calculation**

   The script `Scripts/2_lcoh.py` estimates green hydrogen production potential and costs for suitable sites.

   This stage calculates:

   * Solar and wind installed capacity
   * Annual electricity generation
   * Electrolyzer capacity
   * Annual hydrogen production
   * Renewable electricity cost
   * Hydrogen production cost
   * Freshwater and ocean-water cost components
   * Final solar and wind LCOH

## Installation

This workflow uses Conda for environment management.

Create the environment using:

```bash
conda env create -f environment.yml
```

Activate the environment:

```bash
conda activate H2Optima
```

## Configuration

All workflow paths and model parameters are controlled through:

```text
config.yaml
```

Before running the workflow, check and update the following sections in `config.yaml`:

* `scenario`: country or countries to process
* `paths`: input and output file locations
* `buffer`: exclusion buffer distances
* `plant_area`: minimum usable area threshold
* `rasters`: raster indicator paths
* `vector_paths`: infrastructure and vector input paths
* `ranking`: MCDA ranking settings
* `lcoh`: techno-economic and uncertainty settings

Example country setting:

```yaml
scenario:
  country:
    - TH
```

## Input data

The workflow requires geospatial and techno-economic input data. Some large input files are not included in this GitHub repository because of file size and data-sharing restrictions.

Required input categories include:
## Input data

The workflow requires several geospatial, environmental, renewable resource, risk, and techno-economic input datasets. Large raster, NetCDF, GeoPackage, and Parquet files are not included in this GitHub repository because of file size and licensing restrictions.

Users should download the required datasets separately and place them in the paths specified in `config.yaml`.

### Required input datasets
| Data explanation                                                                                                                        | Expected file name                                         | Download link                                                                                                                                                                                       |
| --------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| OpenStreetMap-derived land-use, road, railway, water, and infrastructure layers used for exclusion screening and distance calculations. | `TH/` or country-specific OSM folder                       | [Geofabrik OpenStreetMap downloads](https://download.geofabrik.de/)                                                                                                                                 |
| Conflict and climate vulnerability indicators used to estimate spatial conflict-risk exposure.                                          | `ccvi-full-2025-4/`                                        | [Climate Conflict Vulnerability Index data](https://climate-conflict.org/www/data-pages/CON_risk)                                                                                                   |
| Annual average precipitation raster used as a climate-related spatial classification indicator.                                         | `AnnualAverage.tif`                                        | [NOAA CMAP precipitation data](https://psl.noaa.gov/data/gridded/data.cmap.html)                                                                                                                    |
| Elevation raster used to exclude unsuitable high- or low-elevation areas.                                                               | `DEM.tif`                                                  | [GEBCO gridded bathymetry and elevation data](https://www.gebco.net/data-products/gridded-bathymetry-data#global)                                                                                   |
| Solar resource raster used to represent photovoltaic generation potential.                                                              | `GHI.tif`                                                  | [Global Solar Atlas GIS data](https://globalsolaratlas.info/download/world)                                                                                                                         |
| Transmission grid vector layer used to calculate distance to electricity infrastructure.                                                | `grid.gpkg`                                                | [World Bank global electricity transmission and distribution lines](https://datacatalog.worldbank.org/search/dataset/0038055/Derived-map-of-global-electricity-transmission-and-distribution-lines) |
| Global Wind Atlas wind-speed raster at 100 m height used to estimate wind resource potential.                                           | `gwa3_250_windspeed_100m.tif`                              | [Global Wind Atlas GIS files](https://globalwindatlas.info/en/download/gis-files)                                                                                                                   |
| Ocean/coastline geometry used to calculate distance to ocean water for desalination-based hydrogen production.                          | `ocean.parquet`                                            | [GEBCO gridded bathymetry and elevation data](https://www.gebco.net/data-products/gridded-bathymetry-data#global)                                                                                   |
| Historical disaster location dataset used to estimate disaster probability over the project lifetime.                                   | `pend-gdis-1960-2018-disasterlocations.gpkg`               | [NASA Geocoded Disasters dataset](https://data.nasa.gov/dataset/geocoded-disasters-gdis-dataset)                                                                                                    |
| Population raster used as a social and spatial suitability indicator.                                                                   | `ppp_2020_1km_Aggregated.tif`                              | [WorldPop population data](https://hub.worldpop.org/geodata/summary?id=24777)                                                                                                                       |
| Temperature raster used as an environmental and technical suitability indicator.                                                        | `TEMP.tif`                                                 | [NOAA gridded climate data](https://psl.noaa.gov/data/gridded/)                                                                                                                                     |
| Peak ground acceleration raster used to represent earthquake hazard exposure.                                                           | `v2023_1_pga_475_rock_3min.tif`                            | [Global Earthquake Model seismic hazard map](https://www.globalquakemodel.org/product/global-seismic-hazard-map)                                                                                    |
| Aqueduct water-risk dataset used to calculate baseline water stress and water-related risk indicators.                                  | `water_stress_aquaduct3.gpkg`                              | [WRI Aqueduct hazard maps](https://www.wri.org/data/aqueduct-floods-hazard-maps)                                                                                                                    |
| Atlite-compatible ERA5 weather cutouts used to calculate hourly solar and wind generation profiles.                                     | `weather/` or `Parameters/clean data/weather/`             | [Copernicus ERA5 single-levels data](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels-monthly-means?tab=download)                                                           |
| Country-specific cost, financing, electricity price, and electrolyzer assumptions.                                                      | `Parameters/clean data/country_parameters.xlsx`            | Included in repository                                                                                                                                                                              |
| Baseline country-level techno-economic assumptions.                                                                                     | `Parameters/clean data/country_parameters - baseline.xlsx` | Included in repository                                                                                                                                                                              |
| Technology cost and performance assumptions for hydrogen production.                                                                    | `Parameters/clean data/technology_parameters.xlsx`         | Included in repository                                                                                                                                                                              |
| Criteria weights used for MCDA-based spatial suitability ranking.                                                                       | `Parameters/clean data/weights.xlsx`                       | Included in repository                                                                                                                                                                              |


### Data placement

After downloading the datasets, place them in the folders expected by `config.yaml`. The exact file paths can be modified in the `paths`, `rasters`, `vector_paths`, `DEM`, `weather`, and `lcoh` sections of `config.yaml`.


## Running the workflow

To run the full workflow:

```bash
snakemake --cores 8
```

To run with more cores:

```bash
snakemake --cores 16
```

To preview the workflow without executing it:

```bash
snakemake -n
```

To print the commands and workflow steps:

```bash
snakemake -n -p
```

To create a workflow diagram:

```bash
snakemake --dag | dot -Tpng > workflow_dag.png
```

## Cleaning generated outputs

The Snakefile includes a manual clean rule.

To remove generated processed outputs:

```bash
snakemake clean
```

Use this carefully because it removes selected generated files and output folders.

## Main outputs

The final LCOH outputs are saved according to the path defined in `config.yaml`.

Typical output files include:

```text
output/
```

The output GeoParquet files contain site-level results such as:

* Site geometry
* Area
* Infrastructure distances
* Water stress indicators
* Hazard indicators
* Conflict-risk indicators
* Solar installed capacity
* Wind installed capacity
* Annual hydrogen production
* Solar LCOH
* Wind LCOH
* MCDA suitability scores and ranks

## Notes on ignored files
This is to avoid uploading large generated files, weather cutouts, raster data, and intermediate results to GitHub.

## Citation

- to be updated.

## License

This repository is licensed under the Creative Commons Attribution 4.0 International License (CC BY 4.0).

Users are free to share and adapt the material, provided that appropriate credit is given, a link to the license is provided, and changes are indicated.

See the `LICENSE` file for details.

## Author

Moethiri Zun  
Graduate School of Energy Science  
Kyoto University

