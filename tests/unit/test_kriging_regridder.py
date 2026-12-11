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

    # Check sampler masking: <= 2000 m has 1.5, > 2000 m wet has 0.0, bathymetry has NaN
    assert np.allclose(ds_obs["thetao_anom"].isel(lev=2).values, 1.5)
    assert np.all(ds_obs["thetao_anom"].isel(lev=3).values == 0.0)
    assert np.all(ds_obs["thetao_anom"].isel(lev=4).values == 0.0)
    assert np.all(np.isnan(ds_obs["thetao_anom"].isel(lev=5).values))
    assert np.allclose(ds_obs["thetao"].isel(lev=4).values, 10.0)

    regridder = KrigingRegridder(
        variables=["thetao"],
        kwargs={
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

    # 2250 m (within 2000 + 500 m taper): tapered anomaly > 0 on wet cells
    wet_2250 = out[3][mask[3]]
    assert np.all(wet_2250 > 0.1)

    # 4000 m (below 2000 + 500 m): 0.0 on wet cells, NaN on land
    wet_4000 = out[4][mask[4]]
    assert np.allclose(wet_4000, 0.0)
    assert np.isnan(out[4, 0, 0])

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
