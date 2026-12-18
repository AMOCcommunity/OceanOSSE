import numpy as np
import xarray as xr

from OceanOSSE.gridding.regridder import KrigingRegridder


def _make_synthetic_datasets(depths: list[float]):
    """Build minimal ds_mdl and ds_obs datasets spanning shallow and deep levels."""
    n_lev = len(depths)
    ny, nx = 4, 4
    lons_1d = np.linspace(-20.0, -17.0, nx)
    lats_1d = np.linspace(30.0, 33.0, ny)
    lon2d, lat2d = np.meshgrid(lons_1d, lats_1d)

    # Mask: 1 everywhere except corner (0, 0) at all depths and (3, 3) at deepest level
    mask = np.ones((n_lev, ny, nx), dtype=bool)
    mask[:, 0, 0] = False
    mask[-1, 3, 3] = False

    ds_mdl = xr.Dataset(
        data_vars={
            "thetao": (("time", "lev", "j", "i"), np.zeros((1, n_lev, ny, nx), dtype=np.float64)),
            "mask": (("lev", "j", "i"), mask),
        },
        coords={
            "time": np.array(["2015-01-15"], dtype="datetime64[ns]"),
            "lev": np.arange(n_lev),
            "depth": ("lev", np.array(depths, dtype=np.float64)),
            "lat": (("j", "i"), lat2d),
            "lon": (("j", "i"), lon2d),
        },
    )

    # Three profiles at one analysis_time:
    # - profiles 0 & 1 reach 2000 m (unobserved below -> 0.0)
    # - profile 2 reaches 4000 m (deep horizon)
    # - deepest level (5000 m) is NaN (bathymetry / no obs)
    n_prof = 3
    anom = np.zeros((n_prof, n_lev), dtype=np.float64)
    # Shallow/mid-depth signal up to 2000 m
    for k, z in enumerate(depths):
        if z <= 2000.0:
            anom[:, k] = 1.0
        elif z == 4000.0:
            anom[0:2, k] = 0.0
            anom[2, k] = 2.0
        elif z >= 5000.0:
            anom[:, k] = np.nan

    ds_obs = xr.Dataset(
        data_vars={
            "thetao_anom": (("profile_id", "lev"), anom),
        },
        coords={
            "profile_id": np.arange(n_prof),
            "lev": np.arange(n_lev),
            "depth": ("lev", np.array(depths, dtype=np.float64)),
            "lon": ("profile_id", np.array([-19.0, -18.0, -18.5])),
            "lat": ("profile_id", np.array([31.0, 32.0, 31.5])),
            "analysis_time": ("profile_id", np.array(["2015-01-15"] * n_prof, dtype="datetime64[ns]")),
        },
    )
    return ds_mdl, ds_obs


def test_kriging_regridder_full_depth_with_taper_and_deep_obs():
    depths = [100.0, 1000.0, 2000.0, 2250.0, 4000.0, 5000.0]
    ds_mdl, ds_obs = _make_synthetic_datasets(depths)

    regridder = KrigingRegridder(
        variables=["thetao"],
        kwargs={
            "depth_max": 2000.0,  # kept for backward-compatible configs, must not truncate
            "vertical_taper": {"lengthscale": 500.0, "method": "cosine"},
            "interp_kwargs": {
                "k": 3,
                "radius": 1000e3,
                "covariance_model": "matern_32",
                "lambda_": 400e3,
                "sigma": 1.0,
                "nugget": 0.1,
                "num_threads": 1,
            },
        },
    )

    ds_out = regridder.regrid(ds_obs=ds_obs, ds_mdl=ds_mdl)
    out = ds_out["thetao_anom_regrid"].isel(time=0).values

    # Level at 2250 m (below depth_max=2000 m) should reflect vertical_taper (> 0 on wet cells)
    wet_2250 = out[3][ds_mdl["mask"].isel(lev=3).values]
    assert np.all(np.isfinite(wet_2250))
    assert np.all(wet_2250 > 0.1)

    # Level at 4000 m (deep observation horizon) should be kriged (> 0 on wet cells)
    wet_4000 = out[4][ds_mdl["mask"].isel(lev=4).values]
    assert np.all(np.isfinite(wet_4000))
    assert np.all(wet_4000 > 0.0)

    # Level at 5000 m (all-NaN obs) should be 0.0 on wet cells and NaN on land cells
    assert np.all(out[5][ds_mdl["mask"].isel(lev=5).values] == 0.0)
    assert np.isnan(out[5, 0, 0])
    assert np.isnan(out[5, 3, 3])


def test_kriging_regridder_without_depth_max():
    depths = [100.0, 2500.0]
    ds_mdl, ds_obs = _make_synthetic_datasets(depths)

    regridder = KrigingRegridder(
        variables=["thetao"],
        kwargs={
            "vertical_taper": {"lengthscale": 500.0, "method": "cosine"},
            "interp_kwargs": {
                "k": 3,
                "radius": 1000e3,
                "covariance_model": "matern_32",
                "lambda_": 400e3,
                "sigma": 1.0,
                "nugget": 0.1,
                "num_threads": 1,
            },
        },
    )

    ds_out = regridder.regrid(ds_obs=ds_obs, ds_mdl=ds_mdl)
    assert ds_out["thetao_anom_regrid"].shape == (1, 2, 4, 4)


def test_random_sampler_depth_max_with_kriging_and_taper():
    from OceanOSSE.sampling.sampler import RandomSampler

    depths = [100.0, 1000.0, 2000.0, 2250.0, 4000.0, 5000.0]
    n_lev = len(depths)
    ny, nx = 4, 4
    lons_1d = np.linspace(-20.0, -17.0, nx)
    lats_1d = np.linspace(30.0, 33.0, ny)
    lon2d, lat2d = np.meshgrid(lons_1d, lats_1d)

    mask = np.ones((n_lev, ny, nx), dtype=bool)
    mask[:, 0, 0] = False
    mask[-1, :, :] = False  # 5000 m is bathymetry everywhere

    clim = np.full((1, n_lev, ny, nx), 10.0, dtype=np.float64)
    anom = np.full((1, n_lev, ny, nx), 1.5, dtype=np.float64)
    for k in range(n_lev):
        clim[:, k, ~mask[k]] = np.nan
        anom[:, k, ~mask[k]] = np.nan

    ds_mdl = xr.Dataset(
        data_vars={
            "thetao": (("time", "lev", "j", "i"), clim + anom),
            "thetao_climatology": (("time", "lev", "j", "i"), clim),
            "thetao_anom": (("time", "lev", "j", "i"), anom),
            "mask": (("lev", "j", "i"), mask),
        },
        coords={
            "time": np.array(["2015-01-15"], dtype="datetime64[ns]"),
            "lev": np.arange(n_lev),
            "depth": ("lev", np.array(depths, dtype=np.float64)),
            "lat": (("j", "i"), lat2d),
            "lon": (("j", "i"), lon2d),
        },
    )

    sampler = RandomSampler(
        n_samples=6,
        source="idealised",
        depth_max=2000.0,
        seed=42,
    )
    ds_obs = sampler.sample(ds_mdl=ds_mdl)

    # Check sampler masking: <= 2000 m has 1.5, > 2000 m (and bathymetry) is NaN
    assert np.allclose(ds_obs["thetao_anom"].isel(lev=2).values, 1.5)
    assert np.all(np.isnan(ds_obs["thetao_anom"].isel(lev=3).values))
    assert np.all(np.isnan(ds_obs["thetao_anom"].isel(lev=4).values))
    assert np.all(np.isnan(ds_obs["thetao_anom"].isel(lev=5).values))
    assert np.all(np.isnan(ds_obs["thetao"].isel(lev=4).values))

    regridder = KrigingRegridder(
        variables=["thetao"],
        kwargs={
            "output_obs_weight": True,
            "vertical_taper": {"lengthscale": 500.0, "method": "cosine"},
            "interp_kwargs": {
                "k": 6,
                "radius": 1000e3,
                "covariance_model": "matern_32",
                "lambda_": 400e3,
                "sigma": 1.0,
                "nugget": 0.1,
                "num_threads": 1,
            },
        },
    )
    ds_out = regridder.regrid(ds_obs=ds_obs, ds_mdl=ds_mdl)
    out = ds_out["thetao_anom_regrid"].isel(time=0).values
    w_out = ds_out["thetao_obs_weight"].isel(time=0).values

    # 2250 m (within 2000 + 500 m taper): tapered anomaly > 0 and obs_weight > 0.5 on wet cells
    wet_2250 = out[3][mask[3]]
    assert np.all(wet_2250 > 0.1)
    assert np.all(w_out[3][mask[3]] > 0.5)

    # 4000 m (below 2000 + 500 m): 0.0 anomaly and 0.0 obs_weight on wet cells, NaN on land
    wet_4000 = out[4][mask[4]]
    assert np.allclose(wet_4000, 0.0)
    assert np.allclose(w_out[4][mask[4]], 0.0)
    assert np.isnan(out[4, 0, 0])
    assert np.isnan(w_out[4, 0, 0])

    # 5000 m (all bathymetry): NaN everywhere
    assert np.all(np.isnan(out[5]))


def test_kriging_basin_masking_blocks_cross_barrier_bleeding(tmp_path):
    from OceanOSSE.gridding.basin_mask import build_basin_mask, compute_basin_labels

    # 1x5 grid (lat=0, lon=-2..2) with a land cell at j=0, i=2 separating west (i=0,1) and east (i=3,4)
    ny, nx = 3, 5
    lons_1d = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    lats_1d = np.array([10.0, 11.0, 12.0])
    lon2d, lat2d = np.meshgrid(lons_1d, lats_1d)

    mask = np.ones((2, ny, nx), dtype=bool)
    mask[:, :, 2] = False  # vertical land barrier at i=2

    # Static basin masks (e.g., atlmsk on west, pacmsk on east, even if level 0 is connected in another test)
    west_msk = np.zeros((ny, nx), dtype=np.int8)
    west_msk[:, :2] = 1
    east_msk = np.zeros((ny, nx), dtype=np.int8)
    east_msk[:, 3:] = 1

    ds_mdl = xr.Dataset(
        data_vars={
            "thetao": (("time", "lev", "j", "i"), np.zeros((1, 2, ny, nx), dtype=np.float64)),
            "mask": (("lev", "j", "i"), mask),
            "west_msk": (("j", "i"), west_msk),
            "east_msk": (("j", "i"), east_msk),
        },
        coords={
            "time": np.array(["2015-01-15"], dtype="datetime64[ns]"),
            "lev": np.arange(2),
            "depth": ("lev", np.array([10.0, 100.0])),
            "lat": (("j", "i"), lat2d),
            "lon": (("j", "i"), lon2d),
        },
    )
    ds_mdl["basin_mask"] = build_basin_mask(ds_mdl, ["west_msk", "east_msk"])

    # Observation ONLY in the west basin (j=1, i=0), radius=1000 km easily spans across i=2 to east basin
    ds_obs = xr.Dataset(
        data_vars={"thetao_anom": (("profile_id", "lev"), np.array([[2.0, 2.0]]))},
        coords={
            "profile_id": np.array([0]),
            "lev": np.arange(2),
            "depth": ("lev", np.array([10.0, 100.0])),
            "lon": ("profile_id", np.array([-2.0])),
            "lat": ("profile_id", np.array([11.0])),
            "j": ("profile_id", np.array([1])),
            "i": ("profile_id", np.array([0])),
            "analysis_time": ("profile_id", np.array(["2015-01-15"], dtype="datetime64[ns]")),
        },
    )

    interp_kwargs = {
        "k": 5,
        "radius": 1000e3,
        "covariance_model": "matern_32",
        "lambda_": 500e3,
        "sigma": 1.0,
        "nugget": 0.1,
        "num_threads": 1,
    }

    # Mode 1: connected components only (periodic_x=False so i=0 and i=4 don't wrap)
    regridder_cc = KrigingRegridder(
        variables=["thetao"],
        kwargs={"periodic_x": False, "interp_kwargs": interp_kwargs},
    )
    out_cc = regridder_cc.regrid(ds_obs=ds_obs, ds_mdl=ds_mdl)["thetao_anom_regrid"].isel(time=0).values
    assert np.all(out_cc[:, :, :2] > 0.5)
    assert np.all(np.isnan(out_cc[:, :, 2]))
    assert np.all(out_cc[:, :, 3:] == 0.0)  # no bleeding across barrier!

    # Mode 2: generated on the fly from separate masks + saved to NetCDF
    out_nc = str(tmp_path / "generated_basin_mask.nc")
    regridder_list = KrigingRegridder(
        variables=["thetao"],
        kwargs={
            "basin_mask": ["west_msk", "east_msk"],
            "basin_mask_output": out_nc,
            "interp_kwargs": interp_kwargs,
        },
    )
    out_list = regridder_list.regrid(ds_obs=ds_obs, ds_mdl=ds_mdl)["thetao_anom_regrid"].isel(time=0).values
    assert np.all(out_list[:, :, :2] > 0.5)
    assert np.all(out_list[:, :, 3:] == 0.0)
    with xr.open_dataset(out_nc) as ds_saved:
        assert "basin_mask" in ds_saved
        assert np.array_equal(ds_saved["basin_mask"].values, ds_mdl["basin_mask"].values)

    # Mode 3: reading precomputed basin_mask variable
    regridder_str = KrigingRegridder(
        variables=["thetao"],
        kwargs={"basin_mask": "basin_mask", "interp_kwargs": interp_kwargs},
    )
    out_str = regridder_str.regrid(ds_obs=ds_obs, ds_mdl=ds_mdl)["thetao_anom_regrid"].isel(time=0).values
    assert np.allclose(out_str, out_list, equal_nan=True)

    # Periodic x-wrap check: with periodic_x=True and no static mask, i=0 and i=4 share a label
    labels_wrap = compute_basin_labels(mask, periodic_x=True)
    assert labels_wrap[0, 1, 0] == labels_wrap[0, 1, 4]
    assert labels_wrap[0, 1, 2] == 0


def test_kriging_full_field_obs_weight_and_convective_adjustment():
    import gsw

    depths = [10.0, 100.0, 500.0]
    n_lev, ny, nx = 3, 3, 3
    lon2d, lat2d = np.meshgrid(np.linspace(-20.0, -18.0, nx), np.linspace(30.0, 32.0, ny))

    mask = np.ones((n_lev, ny, nx), dtype=bool)
    mask[:, 0, 0] = False
    thkcello = np.broadcast_to(np.array([20.0, 100.0, 400.0])[:, None, None], (n_lev, ny, nx)).copy()

    # 2 input 5-day timestamps in January, with a single monthly analysis_time
    mdl_times = np.array(["2015-01-03", "2015-01-08"], dtype="datetime64[ns]")
    t_clim = np.full((2, n_lev, ny, nx), 10.0, dtype=np.float64)
    s_clim = np.full((2, n_lev, ny, nx), 35.0, dtype=np.float64)
    for k in range(n_lev):
        t_clim[:, k, ~mask[k]] = np.nan
        s_clim[:, k, ~mask[k]] = np.nan

    ds_mdl = xr.Dataset(
        data_vars={
            "thetao_con": (("time", "lev", "j", "i"), t_clim.copy()),
            "so_abs": (("time", "lev", "j", "i"), s_clim.copy()),
            "thetao_con_climatology": (("time", "lev", "j", "i"), t_clim),
            "so_abs_climatology": (("time", "lev", "j", "i"), s_clim),
            "mask": (("lev", "j", "i"), mask),
            "thkcello": (("lev", "j", "i"), thkcello),
        },
        coords={
            "time": mdl_times,
            "month": ("time", np.array([1, 1])),
            "lev": np.arange(n_lev),
            "depth": ("lev", np.array(depths, dtype=np.float64)),
            "lat": (("j", "i"), lat2d),
            "lon": (("j", "i"), lon2d),
        },
    )

    # Create a surface cold anomaly (-4 C -> denser water over lighter water)
    t_anom = np.array([[-4.0, 0.0, 0.0], [-4.0, 0.0, 0.0]], dtype=np.float64)
    s_anom = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    ds_obs = xr.Dataset(
        data_vars={
            "thetao_con_anom": (("profile_id", "lev"), t_anom),
            "so_abs_anom": (("profile_id", "lev"), s_anom),
        },
        coords={
            "profile_id": np.array([0, 1]),
            "lev": np.arange(n_lev),
            "depth": ("lev", np.array(depths, dtype=np.float64)),
            "lon": ("profile_id", np.array([-19.0, -18.5])),
            "lat": ("profile_id", np.array([31.0, 31.5])),
            "j": ("profile_id", np.array([1, 2])),
            "i": ("profile_id", np.array([1, 2])),
            "analysis_time": ("profile_id", np.array(["2015-01-01", "2015-01-01"], dtype="datetime64[ns]")),
        },
    )

    regridder = KrigingRegridder(
        variables=["thetao_con", "so_abs"],
        kwargs={
            "output_obs_weight": True,
            "convective_adjustment": True,
            "interp_kwargs": {
                "k": 2,
                "radius": 500e3,
                "covariance_model": "matern_32",
                "lambda_": 300e3,
                "sigma": 1.0,
                "nugget": 0.05,
                "num_threads": 1,
            },
        },
    )
    ds_out = regridder.regrid(ds_obs=ds_obs, ds_mdl=ds_mdl)

    # 1. Full fields and obs_weight exist with monthly time dimension
    assert "thetao_con_regrid" in ds_out
    assert "so_abs_regrid" in ds_out
    assert "thetao_con_obs_weight" in ds_out
    assert ds_out["thetao_con_regrid"].shape == (1, n_lev, ny, nx)

    # 2. Observation weight is high (> 0.5) near obs on wet cells and NaN on land
    w = ds_out["thetao_con_obs_weight"].isel(time=0).values
    assert np.isnan(w[:, 0, 0]).all()
    assert np.all(w[:, 1, 1] > 0.5)

    # 3. Convective adjustment removed the static density inversion at (j=1, i=1)
    ct_col = ds_out["thetao_con_regrid"].isel(time=0, j=1, i=1).values
    sa_col = ds_out["so_abs_regrid"].isel(time=0, j=1, i=1).values
    p_col = gsw.p_from_z(-np.array(depths), lat2d[1, 1])
    rho_upper = gsw.density.rho(sa_col[:-1], ct_col[:-1], p_col[1:])
    rho_lower = gsw.density.rho(sa_col[1:], ct_col[1:], p_col[1:])
    assert np.all(rho_upper <= rho_lower + 1e-10)

    # 4. Anomaly and full field remain consistent
    assert np.allclose(
        ds_out["thetao_con_regrid"].isel(time=0).values - t_clim[0],
        ds_out["thetao_con_anom_regrid"].isel(time=0).values,
        equal_nan=True,
    )


def test_kriging_two_scale_residual_pass():
    ny, nx = 3, 6
    lons_1d = np.linspace(-20.0, -10.0, nx)
    lats_1d = np.linspace(30.0, 32.0, ny)
    lon2d, lat2d = np.meshgrid(lons_1d, lats_1d)
    mask = np.ones((1, ny, nx), dtype=bool)

    ds_mdl = xr.Dataset(
        data_vars={
            "thetao": (("time", "lev", "j", "i"), np.zeros((1, 1, ny, nx), dtype=np.float64)),
            "mask": (("lev", "j", "i"), mask),
        },
        coords={
            "time": np.array(["2015-01-15"], dtype="datetime64[ns]"),
            "lev": np.array([0]),
            "depth": ("lev", np.array([10.0])),
            "lat": (("j", "i"), lat2d),
            "lon": (("j", "i"), lon2d),
        },
    )

    # Broad +1.0 background with a sharp +3.0 peak at (-20, 31)
    ds_obs = xr.Dataset(
        data_vars={"thetao_anom": (("profile_id", "lev"), np.array([[3.0], [1.0], [1.0]]))},
        coords={
            "profile_id": np.array([0, 1, 2]),
            "lev": np.array([0]),
            "depth": ("lev", np.array([10.0])),
            "lon": ("profile_id", np.array([-20.0, -18.0, -14.0])),
            "lat": ("profile_id", np.array([31.0, 31.0, 31.0])),
            "j": ("profile_id", np.array([1, 1, 1])),
            "i": ("profile_id", np.array([0, 1, 3])),
            "analysis_time": ("profile_id", np.array(["2015-01-15"] * 3, dtype="datetime64[ns]")),
        },
    )

    pass1 = {
        "k": 3,
        "radius": 1500e3,
        "covariance_model": "matern_12",
        "lambda_": 600e3,
        "sigma": 1.0,
        "nugget": 0.4,
        "num_threads": 1,
    }
    pass2 = {
        "k": 3,
        "radius": 300e3,  # tighter than 1500 km -> far east cells are outside pass2 radius
        "covariance_model": "matern_12",
        "lambda_": 150e3,
        "sigma": 1.0,
        "nugget": 0.05,
        "num_threads": 1,
    }

    r1 = KrigingRegridder(variables=["thetao"], kwargs={"interp_kwargs": pass1})
    r2 = KrigingRegridder(
        variables=["thetao"],
        kwargs={"interp_kwargs": pass1, "pass2_interp_kwargs": pass2},
    )
    out1 = r1.regrid(ds_obs=ds_obs, ds_mdl=ds_mdl)["thetao_anom_regrid"].isel(time=0, lev=0).values
    out2 = r2.regrid(ds_obs=ds_obs, ds_mdl=ds_mdl)["thetao_anom_regrid"].isel(time=0, lev=0).values

    # Pass 2 sharpens the local peak at (j=1, i=0) closer to 3.0
    assert out2[1, 0] > out1[1, 0]
    # Far east cell (j=1, i=5, outside pass2 radius) retains Pass 1 value instead of NaN
    assert np.isfinite(out2[1, 5])
    assert np.isclose(out2[1, 5], out1[1, 5])


def test_convective_adjustment_batch_matches_columnwise():
    from OceanOSSE.gridding.convective_adjustment import (
        _convective_adjustment,
        apply_convective_adjustment,
    )

    # 2x2x4: (0,0) all land, (0,1) stable, (1,0) unstable top, (1,1) partial depth unstable
    sa = np.array(
        [
            [[np.nan, np.nan, np.nan, np.nan], [34.5, 34.8, 35.0, 35.1]],
            [[35.5, 34.8, 35.0, 35.1], [35.2, 34.9, 35.0, np.nan]],
        ],
        dtype=np.float64,
    )
    ct = np.array(
        [
            [[np.nan, np.nan, np.nan, np.nan], [14.0, 12.0, 10.0, 8.0]],
            [[8.0, 12.0, 10.0, 8.0], [10.0, 12.0, 10.0, np.nan]],
        ],
        dtype=np.float64,
    )
    p = np.broadcast_to(np.array([10.0, 50.0, 200.0, 500.0]), (2, 2, 4))
    h = np.broadcast_to(np.array([20.0, 60.0, 200.0, 400.0]), (2, 2, 4))

    sa_da = xr.DataArray(sa.transpose(2, 0, 1), dims=("lev", "j", "i"))
    ct_da = xr.DataArray(ct.transpose(2, 0, 1), dims=("lev", "j", "i"))
    p_da = xr.DataArray(p.transpose(2, 0, 1), dims=("lev", "j", "i"))
    h_da = xr.DataArray(h.transpose(2, 0, 1), dims=("lev", "j", "i"))

    sa_batch, ct_batch = apply_convective_adjustment(sa_da, ct_da, p_da, h_da, dim="lev")
    assert sa_batch.dims == ("lev", "j", "i")

    for j in range(2):
        for i in range(2):
            sa_ref, ct_ref = _convective_adjustment(sa[j, i], ct[j, i], p[j, i], h[j, i])
            assert np.allclose(sa_batch[:, j, i].values, sa_ref, equal_nan=True)
            assert np.allclose(ct_batch[:, j, i].values, ct_ref, equal_nan=True)


def test_kriging_damped_persistence_and_restart(tmp_path):
    ny, nx, n_lev = 2, 2, 2
    lon2d, lat2d = np.meshgrid(np.array([-20.0, -19.0]), np.array([30.0, 31.0]))
    mask = np.ones((n_lev, ny, nx), dtype=bool)
    mask[:, 0, 0] = False

    ds_mdl = xr.Dataset(
        data_vars={
            "thetao": (("time", "lev", "j", "i"), np.zeros((2, n_lev, ny, nx), dtype=np.float64)),
            "mask": (("lev", "j", "i"), mask),
        },
        coords={
            "time": np.array(["2015-01-01", "2015-02-01"], dtype="datetime64[ns]"),
            "lev": np.array([0, 1]),
            "depth": ("lev", np.array([50.0, 2500.0])),
            "lat": (("j", "i"), lat2d),
            "lon": (("j", "i"), lon2d),
        },
    )

    # Month 0: observation at both depths (+2.0). Month 1: observation ONLY at 50 m (+2.0), 2500 m is NaN!
    ds_obs = xr.Dataset(
        data_vars={
            "thetao_anom": (
                ("profile_id", "lev"),
                np.array([[2.0, 2.0], [2.0, np.nan]], dtype=np.float64),
            )
        },
        coords={
            "profile_id": np.array([0, 1]),
            "lev": np.array([0, 1]),
            "depth": ("lev", np.array([50.0, 2500.0])),
            "lon": ("profile_id", np.array([-19.0, -19.0])),
            "lat": ("profile_id", np.array([31.0, 31.0])),
            "j": ("profile_id", np.array([1, 1])),
            "i": ("profile_id", np.array([1, 1])),
            "analysis_time": (
                "profile_id",
                np.array(["2015-01-01", "2015-02-01"], dtype="datetime64[ns]"),
            ),
        },
    )

    interp_kwargs = {
        "k": 2,
        "radius": 500e3,
        "covariance_model": "matern_12",
        "lambda_": 300e3,
        "sigma": 1.0,
        "nugget": 0.1,
        "num_threads": 1,
    }
    r_pers = KrigingRegridder(
        variables=["thetao"],
        kwargs={
            "persistence": {"alpha": 0.8},
            "interp_kwargs": interp_kwargs,
        },
    )
    ds_out = r_pers.regrid(ds_obs=ds_obs, ds_mdl=ds_mdl)
    out = ds_out["thetao_anom_regrid"].values

    # Month 1 at 2500 m (no obs!) retains 0.8 * Month 0 on wet cells, NaN on land
    assert np.allclose(out[1, 1, mask[1]], 0.8 * out[0, 1, mask[1]])
    assert np.isnan(out[1, 1, 0, 0])

    # Save ds_out as restart file and run a 1-month continuation (March 2015, no deep obs)
    restart_nc = str(tmp_path / "prev_analysis.nc")
    ds_out.rename({"time": "time_counter"}).to_netcdf(restart_nc)

    ds_obs_mar = ds_obs.isel(profile_id=[1]).assign_coords(
        profile_id=np.array([0]),
        analysis_time=("profile_id", np.array(["2015-03-01"], dtype="datetime64[ns]")),
    )
    r_cont = KrigingRegridder(
        variables=["thetao"],
        kwargs={
            "persistence": {"alpha": 0.8},
            "persistence_restart_file": restart_nc,
            "interp_kwargs": interp_kwargs,
        },
    )
    ds_mar = r_cont.regrid(ds_obs=ds_obs_mar, ds_mdl=ds_mdl)
    out_mar = ds_mar["thetao_anom_regrid"].values
    assert np.allclose(out_mar[0, 1, mask[1]], 0.8 * out[1, 1, mask[1]])


def test_random_sampler_n_samplers_and_mask_scaling():
    import pytest
    from OceanOSSE.sampling.sampler import RandomSampler

    with pytest.raises(ValueError, match="not both"):
        RandomSampler(n_samples=100, n_samplers=50)

    s_freq = RandomSampler(n_samplers=100, sample_frequency=10.0, source="idealised", seed=0)
    assert s_freq._n_samples == 300

    s_pm = RandomSampler(n_samplers=100, n_samples_per_month=2.5, source="idealised", seed=0)
    assert s_pm._n_samples == 250

    ny, nx = 4, 4
    lon2d, lat2d = np.meshgrid(np.linspace(-20, -17, nx), np.linspace(30, 33, ny))
    mask = np.ones((1, ny, nx), dtype=bool)
    atlmsk = np.zeros((ny, nx), dtype=np.int8)
    atlmsk[:, :2] = 1  # half of the wet surface

    ds_mdl = xr.Dataset(
        data_vars={
            "thetao": (("time", "lev", "j", "i"), np.ones((1, 1, ny, nx))),
            "mask": (("lev", "j", "i"), mask),
            "atlmsk": (("j", "i"), atlmsk),
        },
        coords={
            "time": np.array(["2015-01-15"], dtype="datetime64[ns]"),
            "lev": np.array([0]),
            "depth": ("lev", np.array([10.0])),
            "lat": (("j", "i"), lat2d),
            "lon": (("j", "i"), lon2d),
        },
    )

    # Default scale_by_sampling_mask=True scales 20 floats * 3/mo = 60 by 0.5 -> 30 profiles
    s_scaled = RandomSampler(
        n_samplers=20, sample_frequency=10.0, source="idealised", sampling_mask="atlmsk", seed=1
    )
    ds_obs_scaled = s_scaled.sample(ds_mdl=ds_mdl)
    assert ds_obs_scaled.sizes["profile_id"] == 30

    # With scale_by_sampling_mask=False, full 60 profiles are drawn
    s_unscaled = RandomSampler(
        n_samplers=20,
        sample_frequency=10.0,
        source="idealised",
        sampling_mask="atlmsk",
        scale_by_sampling_mask=False,
        seed=1,
    )
    ds_obs_unscaled = s_unscaled.sample(ds_mdl=ds_mdl)
    assert ds_obs_unscaled.sizes["profile_id"] == 60
