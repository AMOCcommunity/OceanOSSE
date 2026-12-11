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
