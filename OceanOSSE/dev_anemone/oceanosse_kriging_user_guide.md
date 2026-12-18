# OceanOSSE Kriging User Guide

This guide walks through the complete end-to-end workflow of an `OceanOSSE` run configured with `KrigingRegridder`, explaining what happens to the data, coordinates, masks, and time dimension at each stage.

---

## Workflow Overview

```mermaid
flowchart TD
    A["TOML Config + CLI (OceanOSSE run)"] --> B["1. Load Domain, Inputs & Climatology (pipeline.py)"]
    B --> C["Compute {var}_climatology & {var}_anom at input times"]
    C --> D["2. Sample Synthetic Profiles (ObsSampler)"]
    D --> E["Apply ErrorKernels & depth_max -> NaN"]
    E --> F["3a. Vertical Anomaly Taper (ds_obs)"]
    F --> G["3b. Precompute 3D Basin Labels (basin_mask + 4-CC)"]
    G --> H["3c. Per-(time, level, basin) pyinterp Simple Kriging"]
    H --> I["3d. Reconstruct {var}_regrid = {var}_anom_regrid + climatology"]
    I --> J["3e. Optional Convective Adjustment (SA, CT)"]
    J --> K["4. Write Analysis NetCDF (NetCDFDataWriter)"]
```

To validate a configuration without executing the pipeline, run:
```bash
pixi run -e dev OceanOSSE run path/to/config.toml --dry-run
```
To execute the full pipeline:
```bash
pixi run -e dev OceanOSSE run path/to/config.toml --log path/to/run.log
```

---

## Step 0: Configuration & Validation (`cli.py`, `validation.py`)
`load_config()` parses the `.toml` file and validates it against the Pydantic `AppConfig` schema (`DomainConfig`, `InputConfig`, `ClimatologyConfig`, `SamplingConfig`, `RegriddingConfig`, `OutputConfig`). All dimension and coordinate names from each section are standardized internally to:
- **Dimensions:** `time`, `lev`, `j`, `i` (and `month` for climatology)
- **Coordinates:** `time`, `depth`, `lon`, `lat`

---

## Step 1: Domain, Inputs & Climatology (`DataLoader`, `pipeline.py`)

### 1.1 Domain (`[domain]`)
`NetCDFDataLoader` loads the 3D land-sea mask (`mask`, e.g. `tmask`), grid cell thickness (`thkcello`, e.g. `e3t_0`), and any extra mask variables declared under `[domain.variables.*]` (such as `atlmsk` for `sampling_mask` or `basin_mask`).

### 1.2 Model Truth Inputs (`[inputs]`)
Loads the nature-run variables (e.g., `thetao_con`, `so_abs` from 5-day mean files `eORCA025_ERA5_5d_grid_T_2015*.nc` — **73 time steps/year**) and merges them with `ds_domain`.

### 1.3 Climatology & Anomalies (`[climatology]`)
- **`read_climatology = true`:** Loads a precomputed 12-month climatology (e.g., `1980–2009`).
- **`read_climatology = false`:** Computes the monthly climatology from `[inputs]` via `compute_monthly_climatology()` and writes it to disk using `DataWriter(output_type="climatology")`.

`pipeline.py` assigns `month = ds_mdl["time"].dt.month`, selects `ds_clim.sel(month=ds_mdl["month"])`, and attaches two variables per tracer to `ds_mdl` at all input time steps:
- `{var}_climatology`
- `{var}_anom = ds_mdl[var] - ds_clim[var]`

---

## Step 2: Synthetic Observation Sampling (`ObsSampler`)

### 2.1 Spatial & Temporal Sampling (`RandomSampler` / `NearestNeighbourSampler`)
For `name = "Random"`:
1. **Sampling Probability Map:**
   - `source = "argo"`: Downloads historical EN4.2.2 Argo profile locations (`2001–2026`), maps each profile to the nearest wet surface grid cell using a haversine `BallTree` (restricted by `sampling_mask` such as `atlmsk`, or `bbox`), and normalizes monthly occurrence probabilities.
   - `source = "idealised"`: Uses a uniform probability over wet surface grid cells.
2. **Handling the Time Dimension (73 5-day steps $\to$ 12 monthly analysis steps):**
   - `t_monthly` identifies the unique `YYYY-MM` analysis months (12 per year).
   - When the input frequency is finer than monthly (`73 > 12`), for each month `t`, `RandomSampler` finds the ~6 five-day input steps in that month and **uniformly samples one 5-day step per profile** alongside a random `(i, j)` location.
   - All `n_samples` (e.g. `3500`) profiles drawn in month `t` are extracted from their respective 5-day snapshots and tagged with the same `analysis_time` (`YYYY-MM-01`).
   - *Physical effect:* Intra-monthly variability across the ~6 five-day snapshots acts as realistic **temporal representation error** in the synthetic profiles.
3. **Specifying Sample Count (`n_samples` vs. `n_samplers`) & `sampling_mask` Scaling:**
   Under `[sampling.sampler_kwargs]`, you can specify the monthly sample count in either of two mutually exclusive ways:
   - **Platform / float count (recommended):**
     ```toml
     n_samplers = 3500              # e.g. global Argo floats
     sample_frequency = 10          # days between profiles (default 10 -> 3.0 profiles/month)
     # n_samples_per_month = 3.0    # optional alternative to sample_frequency
     use_sampling_mask = true
     scale_by_sampling_mask = true  # default: scales global count by EN4 basin fraction
     ```
     With `scale_by_sampling_mask = true` (default) and `use_sampling_mask = true`, `RandomSampler` automatically scales the global monthly profile count (`3500 × 3 = 10,500`) by `basin_fraction` (the exact fraction of historical EN4.2.2 profiles falling inside `sampling_mask`, e.g., `20.8%` $\to$ `~2,187` profiles/month for `atlmsk`). Set `scale_by_sampling_mask = false` if you want the full `n_samples` / `n_samplers` count drawn inside `sampling_mask`.
   - **Direct monthly profile count:**
     `n_samples = 3500` (also scaled by `basin_fraction` when `use_sampling_mask = true` and `scale_by_sampling_mask = true`).

   Based on the actual EN4.2.2 Argo profile distribution (`2,623,421` profiles over `2004–2026`, assuming 10-day cycles $\approx 3$ profiles/float/month), the table below gives the resulting monthly profiles per basin for global array sizes of **1,500**, **3,500**, and **5,500** Argo floats:

   | Basin (`eORCA025`) | EN4 Share | 1,500 Global Floats | 3,500 Global Floats | 5,500 Global Floats |
   | :--- | :---: | :---: | :---: | :---: |
   | **Global (`use_sampling_mask = false`)** | 100.0% | 4,500 | 10,500 | 16,500 |
   | **`atlmsk` (Atlantic)** | 20.8% | ~940 | ~2,190 | ~3,440 |
   | **`indmsk` (Indian)** | 11.4% | ~510 | ~1,190 | ~1,880 |
   | **`pacmsk` (Pacific)** | 39.8% | ~1,790 | ~4,180 | ~6,570 |
   | **`socmsk` (Southern)** | 24.3% | ~1,100 | ~2,560 | ~4,020 |
   | **Other (Arctic / Marginal Seas)** | 3.6% | ~160 | ~380 | ~600 |

### 2.2 Error Kernels (`[[sampling.error_kernels]]`)
Registered `ErrorKernel`s (e.g., `InstrumentPrecision`, `InstrumentCalibration`) are applied sequentially to the sampled profiles.

### 2.3 Platform Depth Horizon (`depth_max` in `[sampling.sampler_kwargs]`)
If `depth_max` is specified (e.g., `depth_max = 2000.0` for Core Argo), `ObsSampler._apply_depth_mask()` runs **after** `apply_errors()` and sets all `*_anom` and full-field values deeper than `depth_max` to **`NaN`** (matching real Argo profiles and ensuring `ErrorKernel`s do not inject noise into unobserved depths).

If `write_samples = true`, `ds_obs` is written to NetCDF before regridding.

---

## Step 3: Kriging Reconstruction (`KrigingRegridder`)

### 3.1 Vertical Anomaly Tapering (`vertical_taper`)
If `vertical_taper` is set (e.g., `{ lengthscale = 750.0, method = "cosine" }`), `apply_vertical_anomaly_taper()` runs on `ds_obs` for `[f"{var}_anom" for var in variables]`:
- For each profile, it finds the deepest finite, non-zero anomaly `z_deep` and spreads it downward across `(z_deep, z_deep + lengthscale]` into wet ocean cells (`ds_obs["mask"]` is `True`, whether `NaN` or `0.0`), tapering smoothly from `1` to `0` while preserving bathymetry `NaN`s.

### 3.2 WOA-Style Basin Masking (`basin_mask`, `connected_components`, `periodic_x`)
Once per `regrid()` call, `compute_basin_labels()` builds a 3D integer label array `(n_lev, ny, nx)` (`0` = land, `1..B` = active basins):
- **4-connected component labeling** per depth level `k` (with periodic `i=0`/`i=-1` seam merging when `periodic_x = true`), preventing cross-land and cross-ridge bleeding (e.g. Greenland-Scotland Ridge). It does not currently split basins connected circuitously at the same depth (e.g. separation of the Atlantic basin by the Mid Atlantic Ridge), and it does not yet cater for the North fold implementation in the Arctic.
- **Optional static `basin_mask`:**
  - String variable name (e.g. `basin_mask = "atlmsk"` or `"basin_mask"`): reads the mask from `ds_mdl`.
  - List of binary mask names (e.g. `basin_mask = ["atlmsk", "indmsk", "pacmsk", "socmsk"]`): combines them via `build_basin_mask()` (optionally saving to `basin_mask_output`), then splits each basin by depth-level connected components.

Profiles are mapped to `(j, i)` directly from `ds_obs["j"]`/`ds_obs["i"]` (or via a `BallTree` fallback if absent).

### 3.3 Per-Basin Simple Kriging (`interp_kwargs`, `pass2_interp_kwargs`, `persistence`, `output_obs_weight`)
`KrigingRegridder` loops over each `var`, each unique `analysis_time` (`n`), and **all** vertical levels (`k = 0..n_lev-1`):
1. **Optional Damped-Persistence Background (`persistence`, `persistence_restart_file`):**
   - When `persistence` is omitted, the background anomaly is `0.0` (pure climatology).
   - When `persistence` is configured (either `{ alpha = 0.85 }` or depth-dependent `{ tau_surface_days = 45.0, tau_deep_days = 180.0, transition_depth = 1000.0 }`):
     - At `n = 0`, it starts from pure climatology (`0.0`) unless `persistence_restart_file` points to a previous `*_analysis.nc` file (from which the final `{var}_anom_regrid` slice is loaded and damped by $\alpha(z)$).
     - At `n > 0`, it computes $A_{\text{bg}}(n, k) = \alpha(z_k)\,\hat{A}(n - 1, k)$ using $\Delta t = \text{times}[n] - \text{times}[n - 1]$, subtracts $A_{\text{bg}}$ from valid observations (`innov = obs - bg_k`), kriges the innovation, and adds $A_{\text{bg}}$ back.
     - Unobserved cells (e.g., `depth > depth_max + lengthscale` where `ds_obs` is `NaN`) and wet cells outside `radius` smoothly retain $A_{\text{bg}}(n, k)$, damping toward climatology over time.
     - *Spin-up note:* If `persistence_restart_file` is not used, include ~2–3 months of spin-up (upper ocean) or ~6–12 months (deep ocean) in `[inputs]` before the evaluation window.
2. Initializes `out_k` to `bg_k` (or `0.0`) on wet cells (`ds_mdl["mask"][k]`) and `NaN` on land.
3. Filters valid observations (`nan_mask = ~np.isnan(data)`). Levels with no valid observations keep `bg_k` (or `0.0`) on wet cells (`NaN` on land).
4. For each active `basin_id > 0` containing valid observations:
   - Packs `basin_coords` and `obs_vals` (anomalies or innovations) into `pyinterp.RTree3D(spheroid=geographic.Spheroid())`.
   - Calls `pyinterp.kriging(mesh, target_coords, **interp_kwargs)` **only** on wet grid cells belonging to `basin_id`.
   - **Optional Pass 2 (`pass2_interp_kwargs`):** Evaluates Pass 1 at `basin_coords`, kriges the residuals `obs_vals - pass1_at_obs` with `pass2_interp_kwargs`, and adds them to Pass 1 (preserving Pass 1 where Pass 2 returns `NaN` outside its tighter `radius`).
   - **Optional Obs-Weight Diagnostic (`output_obs_weight = true`):** Packs `1.0`s at `basin_coords` and kriges with identical `interp_kwargs` to produce `{var}_obs_weight` (`0.0` in unobserved wet cells/depths, `~1.0` where constrained by observations, `NaN` on land).

### 3.4 Full-Field Reconstruction (`_align_climatology()`)
`{var}_climatology` is aligned to `analysis_time` by loading only the needed monthly slices (`isel(time=sel_indices).load()`, avoiding loading all 73 input steps into memory) and added back:
```python
ds_out[f"{var}_regrid"] = ds_out[f"{var}_anom_regrid"] + aligned_clim
```

### 3.5 Post-Kriging Convective Adjustment (`convective_adjustment`)
When `convective_adjustment = true` (or `{ enabled = true, temp_var = ..., sal_var = ... }`):
- Computes pressure `p` from `depth` and `lat` via `gsw.p_from_z`.
- Runs batch-vectorized `apply_convective_adjustment(SA, CT, p, h=ds_mdl["thkcello"], dim="lev")` (checking stability across wet columns in C-level `gsw.density.rho` and mixing only columns with static density inversions).
- Updates `{var}_regrid` (preserving `("time", "lev", "j", "i")` dimension order) and recomputes `{var}_anom_regrid = {var}_regrid - aligned_clim` for consistency.

---

## Step 4: Output Writing (`NetCDFDataWriter`)
`NetCDFDataWriter` writes `ds_out` to `{output_dir}/{output_name}_{YYYY-MM}_{YYYY-MM}_analysis.nc` with chunking and compression. Depending on `output_obs_weight`, each tracer produces:
- `{var}_anom_regrid` (`time_counter`, `deptht`, `y`, `x`)
- `{var}_regrid` (`time_counter`, `deptht`, `y`, `x`)
- `{var}_obs_weight` *(when `output_obs_weight = true`)*

---

## Example Configurations & Slurm Notes
- **Single-pass default (recommended for Core Argo):** [eORCA025_ERA5v1_N_ref_kriging_config.toml](OceanOSSE/examples/eORCA025_ERA5v1/eORCA025_ERA5v1_N_ref_kriging_config.toml) (`matern_12`, `lambda_ = 400 km`, `radius = 1200 km`, `nugget = 0.40`, `k = 20`, `vertical_taper = 750 m`).
- **Two-pass reference:** [eORCA025_ERA5v1_N_ref_kriging_2pass_config.toml](OceanOSSE/examples/eORCA025_ERA5v1/eORCA025_ERA5v1_N_ref_kriging_2pass_config.toml).
- **Slurm CPU & memory note:** On clusters where `DefMemPerCPU` caps default node memory below physical RAM, use `#SBATCH --nodes=1`, `#SBATCH --cpus-per-task=64`, and `#SBATCH --mem=0` (without `--ntasks-per-*`) so multi-threaded `pyinterp` (`num_threads = 0`) has access to all 64 CPUs and the full node RAM.
