# Aerosol optical depth and surface direct radiative effects under CMIP7 emission scenarios

This repository reproduces Figures 1–3 and S1–S15 for the analysis of anthropogenic emission changes from 2030 to 2100. It includes the Python scripts, numerical tables and offline map boundaries. The processed GEOS-Chem-RRTMG diagnostics and evaluation inputs are available in [release v1.0.0](https://github.com/raymen677/cmip7-aerosol-aod-surface-dre/releases/tag/v1.0.0). Running the scripts generates the figures.

## Download the data

Clone this repository or extract the source archive. Download the three ZIP files below and extract each into the repository root, alongside this README. Each ZIP contains its own `data/` subdirectories. Merge them with the existing `data/` directory.

| Download | Contents | Files |
| --- | --- | ---: |
| [data_aod.zip](https://github.com/raymen677/cmip7-aerosol-aod-surface-dre/releases/download/v1.0.0/data_aod.zip) | Monthly aerosol optical depth (AOD) | 153 |
| [data_dre.zip](https://github.com/raymen677/cmip7-aerosol-aod-surface-dre/releases/download/v1.0.0/data_dre.zip) | Monthly direct radiative effects (DRE) | 153 |
| [evaluation.zip](https://github.com/raymen677/cmip7-aerosol-aod-surface-dre/releases/download/v1.0.0/evaluation.zip) | Model and observation inputs and matched fields | 10 |

To extract the downloads from a terminal, place all three files in the repository root and run

```sh
python -m zipfile -e data_aod.zip .
python -m zipfile -e data_dre.zip .
python -m zipfile -e evaluation.zip .
```

Before running the scripts, check that `data/data_aod/m/aod_m_2023.nc`, `data/data_dre/m/dre_m_2023.nc` and `data/evaluation/raw/DATA_MODIS_MONTHLY.nc` exist.

## Install and run

Use a clean Python 3.13 environment. The scripts were tested with Python 3.13.11. Install Arial for the original typography. Run these commands from the directory containing this file.

```sh
python -m pip install numpy==2.4.3 pandas==3.0.2 xarray==2026.2.0 matplotlib==3.10.8 netCDF4==1.7.4 scipy==1.17.1 cartopy==0.25.0 shapely==2.1.2 pyproj==3.7.2 Pillow==12.0.0
python codes/run_all.py --group main
python codes/run_all.py --group supplementary
```

To run everything in one command, use `python codes/run_all.py`. Individual scripts can run independently.

```sh
python codes/mian/fig2_surface_dre.py
python codes/supplementary/figs6_global_total_2050.py
```

Keep the directory structure intact, including `codes/mian` (the original folder name), `codes/_shared` and `figure_index.csv`. The index lists the script and default output stem for each figure. Outputs go to `figures/main` and `figures/supplementary`. Set the environment variable `GRL_OUTPUT_DIR` to redirect the output directory. The scripts write tables to the corresponding `derived` subdirectories.

## Data guide

| Figures | Data | Analysis |
| --- | --- | --- |
| 1 | `data/data_aod` | Global 550 nm AOD trajectories and component changes |
| 2 | `data/data_dre` | Global changes in all-sky surface shortwave and longwave direct radiative effects (DRE) |
| 3 | `data/data_aod`, `data/data_dre` | Global responses to independent regional and global emission changes |
| S1 | `data/evaluation/processed` | Matched observation and model points for the 2023 evaluation |
| S2-S5 | `data/evaluation/raw` | AERONET and MAN, MODIS, CERES and MERRA-2 comparisons, respectively. These scripts also regenerate the matched data. |
| S6-S15 | `data/data_aod`, `data/data_dre` | Global, eastern Asian, European, northern American and other-region experiments, each for 2050 and 2100 |

Figures S2, S3 and S5 use the same 2023 AOD baseline as Figure 1. Figure S4 uses the model surface fluxes in `data/evaluation/raw/base_used_dre_m_2023.nc` for comparison with CERES. This file is the input selected by the evaluation script. The scenario experiments use `data/data_dre`.

The archived AERONET tables include four CSVs regenerated with the packaged S2 script. Only the observational standard deviation columns differ from the original exports, by less than 3.1e-8. The monthly means, time means and evaluation metrics agree.

The main-figure tables in `data/derived` were regenerated with the included scripts. Figure 3 values are in native units before display scaling. Natural Earth vector boundaries in `data/geography` support offline mapping.

## Calculation conventions

All experiments use 2023 meteorology. The emission years from 2030 through 2100 are decadal snapshots. Changes are calculated relative to history (2023), using `data/data_aod/m/aod_m_2023.nc` and `data/data_dre/m/dre_m_2023.nc`. All scenario DRE analyses use the same DRE collection. Near-term means give equal weight to 2030, 2040 and 2050. Long-term means give equal weight to 2080, 2090 and 2100.

All annual AOD and surface DRE changes in Figures 1-3 and S6-S15 use the arithmetic mean of the 12 monthly experiment-minus-history differences. Each month has a weight of 1/12. Global means in Figures 1-3 weight grid cells by the cosine of their central latitude.

For the evaluation in Figures S1-S5, each valid matched month has equal weight within a grid cell. AERONET, MAN and MODIS can have fewer than 12 matched months. Their means use 1/N for N valid months. CERES and MERRA-2 require complete coverage over the common months. MODIS day counts describe data coverage only.

NI combines nitrate and ammonium. Total aerosol is taken from the independent PM diagnostic. The four regional experiments are independent. Their sum can differ from the global response.

## Reproduction checks

All 18 figure scripts ran successfully on 14 December 2026. Independent calculations from the monthly fields reproduced 1,270 main-figure values and all 114 spatial panels in Figures S6–S15. The 14 evaluation tables were also reproduced.
