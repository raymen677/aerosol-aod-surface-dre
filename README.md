Code and data for Figures 1–3 and S1–S15.

Download all three ZIP files from [Releases](https://github.com/raymen677/cmip7-aerosol-aod-surface-dre/releases/tag/v1.0.0) and extract them into the repository root, merging the `data/` folders. Skip this step if the NetCDF files are already present.

From the repository root, run these commands with Python 3.13.

```sh
python -m pip install numpy==2.4.3 pandas==3.0.2 xarray==2026.2.0 matplotlib==3.10.8 netCDF4==1.7.4 scipy==1.17.1 cartopy==0.25.0 shapely==2.1.2 pyproj==3.7.2 Pillow==12.0.0
python codes/run_all.py
```

See [figure_index.csv](figure_index.csv) to run individual figures. Outputs are saved in `figures/`.
