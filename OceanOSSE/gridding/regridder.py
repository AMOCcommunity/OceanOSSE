"""
regridder.py

Description: Regridding module for OceanOSSE package.

Created By: OceanOSSE Development Team (NOC, UK)
"""

# -- Import Dependencies -- #
from __future__ import annotations

import abc
import logging
from typing import Self

import gsw
import numpy as np
import pyinterp
import xarray as xr
from pyinterp.geometry import geographic
from tqdm import tqdm

from OceanOSSE.gridding.basin_mask import (
    build_basin_mask,
    compute_basin_labels,
    resolve_obs_grid_indices,
    save_basin_mask,
)
from OceanOSSE.gridding.convective_adjustment import apply_convective_adjustment
from OceanOSSE.gridding.vertical_anomaly_taper import apply_vertical_anomaly_taper

logger = logging.getLogger(__name__)


# -- Regridder Abstract Base Class -- #
class Regridder(abc.ABC):
    """
    Abstract base class for regridding synthetic ocean observations onto
    the original model grid, using methods such as objective analysis
    or interpolation.

    Parameters
    ----------
    variables : list of str or None, optional
        List of variable names to regrid.
    kwargs : dict, optional
        Additional keyword arguments for the regridding method.
    """

    def __init__(
        self,
        variables: list[str] | None = None,
        kwargs: dict = None,
    ) -> None:
        # -- Validate Inputs -- #
        if variables is not None and not isinstance(variables, list):
            raise TypeError("``variables`` must be a list of strings or None.")

        # -- Attributes -- #
        self._variables = variables
        self._kwargs = kwargs or {}

    def __repr__(self) -> str:
        return f"{type(self).__name__}(variables={self._variables}, kwargs={self._kwargs})"

    @classmethod
    @abc.abstractmethod
    def from_config(cls, config: dict) -> Self:
        """
        Construct a Regridder from the from the `[regridding]` table of
        the .toml configuration file.

        Parameters
        ----------
        config : dict
            Configuration dictionary containing input parameters from .toml
            configuration file.

        Returns
        -------
        Self
            Initialised Regridder instance.
        """
        ...

    @abc.abstractmethod
    def regrid(
        self,
        ds_obs: xr.Dataset,
        ds_mdl: xr.Dataset,
        **kwargs
        ) -> xr.Dataset:
        """
        Regrid the synthetic ocean observation dataset onto the target model grid.

        Parameters
        ----------
        ds_obs : xarray.Dataset
            Dataset of synthetic ocean observations.
        ds_mdl : xarray.Dataset
            Dataset of time-evolving data on target model grid.
        **kwargs
            Additional keyword arguments for regridding method.

        Returns
        -------
        xarray.Dataset
            Dataset of synthetic ocean observations regridded onto target model grid.
        """
        ...


# -- Regridder Implementations -- #


class MockRegridder(Regridder):
    """
    Regridder used for testing and scaffold validation.

    Returns the original ocean model dataset unchanged.
    """

    @classmethod
    def from_config(cls) -> Self:
        """
        Instantiate a MockRegridder from the `[regridding]` table of
        the .toml configuration file.
        """
        return cls()

    def regrid(
        self,
        ds_obs: xr.Dataset,
        ds_mdl: xr.Dataset,
        ) -> xr.Dataset:
        """
        Regrid the synthetic observation dataset onto the target grid.

        Parameters
        ----------
        ds_obs : xarray.Dataset
            Dataset of synthetic ocean observations.
        ds_mdl : xarray.Dataset
            Dataset of time-evolving data on target model grid.

        Returns
        -------
        xarray.Dataset
            Dataset of synthetic observations (unchanged from input).
        """
        logger.debug(
            "Regridding synthetic observations with MockRegridder -> returns input dataset unchanged."
        )
        logging.info(
            "--> Completed: Regridded synthetic observations with MockRegridder."
        )
        # -- Validate Inputs -- #
        if not isinstance(ds_obs, xr.Dataset):
            raise TypeError("ds_obs must be an xarray.Dataset.")
        if not isinstance(ds_mdl, xr.Dataset):
            raise TypeError("ds_mdl must be an xarray.Dataset.")

        return ds_mdl


class SwapRegridder(Regridder):
    """
    Basic Regridder to exchange climatological data with synthetic ocean
    observations defined on the original ocean model grid.

    Parameters
    ----------
    variables : list of str or None, optional
        List of variable names to regrid to ocean model grid.
    kwargs : dict, optional
        Additional keyword arguments for the SwapRegridder, including
        maximum depth to regrid synthetic observations, `depth_max`.
    """

    def __init__(
        self,
        variables: list[str] | None = None,
        kwargs: dict | None = None,
    ) -> None:
        # -- Initialise Regridder -- #
        super().__init__(variables=variables, kwargs=kwargs)

        # -- Validate Inputs -- #
        if kwargs.get("depth_max", None) is None:
            raise ValueError(
                "Missing `depth_max` entry in [regridding] table of config .toml file."
            )
        if not isinstance(kwargs.get("depth_max"), (int, float)):
            raise TypeError(
                "Maximum depth `depth_max` must be a float or int."
                )

        # -- Assign depth_max from kwargs -- #
        self._depth_max = kwargs["depth_max"]


    @classmethod
    def from_config(cls, config: dict) -> Self:
        """
        Construct a Regridder from the from the `[regridding]` table of
        the .toml configuration file.

        Parameters
        ----------
        config : dict
            Configuration dictionary containing input parameters from .toml
            configuration file.

        Returns
        -------
        Self
            Initialised Regridder instance.
        """
        # -- Validate config dict -- #
        if not isinstance(config, dict):
            raise TypeError("config must be a dictionary.")

        # -- Instantiate SwapRegridder from config dict -- #
        source = config["inputs"].get("variables", None)
        if source is None:
            raise ValueError(
                "Missing `variables` entry in [inputs] table of config .toml file."
            )
        variables = source.keys()

        regridder_kwargs = config["regridding"].get("regridder_kwargs", None)
        if regridder_kwargs is None:
            logger.info(
                "Missing `regridder_kwargs` entry in [regridding] table of config .toml file."
            )

        return cls(variables=variables, kwargs=regridder_kwargs)

    
    def regrid(
        self,
        ds_obs: xr.Dataset,
        ds_mdl: xr.Dataset,
        ds_clim: xr.Dataset
        ) -> xr.Dataset:
        """
        Regrid synthetic ocean observations onto the target grid.

        Parameters
        ----------
        ds_obs : xarray.Dataset
            Dataset of synthetic ocean observations.
        ds_mdl : xarray.Dataset
            Dataset of time-evolving data on target model grid.
        ds_clim : xarray.Dataset
            Dataset of climatological data on the target model grid.

        Returns
        -------
        xarray.Dataset
            Dataset of synthetic observations regridded onto target model grid.
        """
        # Initialise an empty 2-dimensional DataArray representing the model target grid:
        mask_2d = xr.full_like(ds_mdl["lon"].squeeze(), fill_value=False, dtype=bool).load()

        # Define 2-dimensional boolean mask of target model grid points to insert synthetic profiles:
        mask_2d.data[ds_obs["t"].values, ds_obs["j"].values, ds_obs["i"].values] = True

        # Define depth mask:
        mask_depth = ds_mdl['depth'] <= self._depth_max

        # Define sampling mask using 2-dimensional profile mask, depth mask, and land-sea mask:
        mask = (mask_2d & mask_depth & ds_mdl["mask"]).transpose("time", "lev", "j", "i")

        # Define output Dataset:
        ds_out = xr.Dataset()
        for var in self._variables:
            # Assign synthetic observations to model grid where mask is True, otherwise assign climatology:
            ds_out[var] = xr.where(cond=mask, x=ds_mdl[var], y=ds_clim[var])

        return ds_out


class IDWRegridder(Regridder):
    """
    Inverse Distance Weighted (IDW) Regridder to interpolate sparse synthetic ocean
    observations onto the original ocean model grid using pyinterp.

    Parameters
    ----------
    variables : list of str or None, optional
        List of variable names to regrid to ocean model grid.
    kwargs : dict, optional
        Additional keyword arguments for the IDWRegridder, including
        maximum depth to regrid synthetic observations, `depth_max`,
        and pyinterp-specific interpolation kwargs, `interp_kwargs`.
    """

    def __init__(
        self,
        variables: list[str] | None = None,
        kwargs: dict | None = None,
    ) -> None:
        # -- Initialise Regridder -- #
        super().__init__(variables=variables, kwargs=kwargs)

        # -- Validate Inputs -- #
        if kwargs.get("depth_max", None) is None:
            raise ValueError(
                "Missing `depth_max` entry in [regridding] table of config .toml file."
            )
        if not isinstance(kwargs.get("depth_max"), (int, float)):
            raise TypeError(
                "Maximum depth `depth_max` must be a float or int."
                )
        self._depth_max = kwargs.get("depth_max")

        if kwargs.get("vertical_taper", None) is not None and not isinstance(kwargs.get("vertical_taper"), dict):
            raise TypeError("``vertical_taper`` must be a dictionary or None.")
        self._vertical_taper = kwargs.get("vertical_taper")

        if kwargs.get("interp_kwargs", None) is not None and not isinstance(kwargs.get("interp_kwargs"), dict):
            raise TypeError("``interp_kwargs`` must be a dictionary or None.")
        self._interp_kwargs = kwargs.get("interp_kwargs")


    @classmethod
    def from_config(cls, config: dict) -> Self:
        """
        Construct a Regridder from the from the `[regridding]` table of
        the .toml configuration file.

        Parameters
        ----------
        config : dict
            Configuration dictionary containing input parameters from .toml
            configuration file.

        Returns
        -------
        Self
            Initialised Regridder instance.
        """
        # -- Validate config dict -- #
        if not isinstance(config, dict):
            raise TypeError("config must be a dictionary.")

        # -- Instantiate IDWRegridder from config dict -- #
        source = config["inputs"].get("variables", None)
        if source is None:
            raise ValueError(
                "Missing `variables` entry in [inputs] table of config .toml file."
            )
        variables = list(source.keys())

        regridder_kwargs = config["regridding"].get("regridder_kwargs", None)
        if regridder_kwargs is None:
            logger.info(
                "Missing `regridder_kwargs` entry in [regridding] table of config .toml file."
            )

        return cls(variables=variables, kwargs=regridder_kwargs)

    
    def regrid(
        self,
        ds_obs: xr.Dataset,
        ds_mdl: xr.Dataset,
        ) -> xr.Dataset:
        """
        Regrid synthetic ocean observations onto the target grid
        via Inverse Distance Weighted (IDW) interpolation.

        Parameters
        ----------
        ds_obs : xarray.Dataset
            Dataset of synthetic ocean observations.
        ds_mdl : xarray.Dataset
            Dataset of time-evolving data on target model grid.

        Returns
        -------
        xarray.Dataset
            Dataset of synthetic observations regridded onto target model grid.
        """
        # -- Validate Inputs -- #
        if not isinstance(ds_obs, xr.Dataset):
            raise TypeError("ds_obs must be an xarray.Dataset.")
        if not isinstance(ds_mdl, xr.Dataset):
            raise TypeError("ds_mdl must be an xarray.Dataset.")

        if self._interp_kwargs is None:
            self._interp_kwargs = {"k": 9,
                                   "p": 2,
                                   "radius": 500E3, # 500 km
                                   "boundary_check": None,
                                   "num_threads": 0,
                                   }

        # -- Apply Vertical Anomaly Taper to Profiles -- #
        if self._vertical_taper is not None:
            ds_obs = apply_vertical_anomaly_taper(
                data=ds_obs,
                variables=[f"{var}_anom" for var in self._variables],
                **self._vertical_taper
            )

        # -- Load Profile Data -- #
        prof_lons = ds_obs["lon"].values
        prof_lats = ds_obs["lat"].values
        prof_times = ds_obs["analysis_time"].values
        prof_values = {var: ds_obs[f"{var}_anom"].values for var in self._variables}

        # -- Load Model Grid Data -- #
        grid_lons = ds_mdl["lon"].values.flatten()
        grid_lats = ds_mdl["lat"].values.flatten()
        grid_coords = np.vstack((grid_lons, grid_lats)).T
        grid_shape = ds_mdl["lon"].shape

        logger.info("Completed: Loaded synthetic profiles and model grid data.")

        # -- Inverse Distance Weighted (IDW) Interpolation -- #
        # Identify unique analysis times:
        times = np.unique(prof_times)

        # Determine maximum depth level to regrid:
        k_max = np.where(ds_mdl["depth"] <= self._depth_max)[0][-1] + 1

        # Initialise output Dataset:
        ds_out = xr.Dataset()

        # Iterate over each variable to regrid:
        for var in self._variables:
            logger.info(f"In Progress: Regridding variable `{var}` using pyinterp.inverse_distance_weighting()")
            shape = (len(times), ds_mdl["lev"].size, ds_mdl["j"].size, ds_mdl["i"].size)
            ds_out[f"{var}_anom_regrid"] = xr.DataArray(
                np.full(shape, 0.0, dtype=ds_mdl[var].dtype),
                dims=("time", "lev", "j", "i"),
                coords={
                    "time": times,
                    "depth": ds_mdl["depth"],
                    "lat": ds_mdl["lat"],
                    "lon": ds_mdl["lon"]
                    },
                name=f"{var}_anom_regrid",
                )

            # Iterate over unique time-steps:
            for n in tqdm(range(len(times)),
                          desc="Interpolation Progress",
                          unit="time-step",
                          ):
                # Select only profiles at chosen time-step:
                time_mask = prof_times == times[n]
                lons = prof_lons[time_mask]
                lats = prof_lats[time_mask]
                coords = np.vstack((lons, lats)).T

                # Perform IDW interpolation at each vertical level:
                for k in range(k_max):
                    # Select profile values at chosen vertical level:
                    data = prof_values[var][time_mask, k]
                    nan_mask = ~np.isnan(data)

                    # Define R-tree configured with ECEF geodetic system:
                    mesh = pyinterp.RTree3D(spheroid=geographic.Spheroid())
                    # Add sparse synthetic profiles, excluding NaNs values:
                    mesh.packing(coords[nan_mask, :], data[nan_mask])

                    # Perform IDW interpolation onto target ocean model grid:
                    result, _ = pyinterp.inverse_distance_weighting(
                        mesh,
                        grid_coords,
                        **self._interp_kwargs
                    )

                    # Apply land-sea mask to regridded field:
                    ds_out[f"{var}_anom_regrid"].data[n, k, :, :] = np.where(ds_mdl["mask"][k, :, :],
                                                                             result.reshape(grid_shape),
                                                                             np.nan
                                                                             )
                    # Reconstruct regridded field from climatology + regridded anomalies:
                    ds_out[f"{var}_regrid"] = ds_out[f"{var}_anom_regrid"] + ds_mdl[f"{var}_climatology"]

        logger.info(f"Completed: Regridded variable `{var}` using pyinterp.inverse_distance_weighting()")

        return ds_out


class KrigingRegridder(Regridder):
    """
    Kriging Regridder to interpolate sparse synthetic ocean
    observations onto the original ocean model grid using pyinterp.

    Parameters
    ----------
    variables : list of str or None, optional
        List of variable names to regrid to ocean model grid.
    kwargs : dict, optional
        Additional keyword arguments for the KrigingRegridder, including
        optional vertical tapering configuration ``vertical_taper`` and
        pyinterp-specific interpolation kwargs ``interp_kwargs``.
    """

    def __init__(
        self,
        variables: list[str] | None = None,
        kwargs: dict | None = None,
    ) -> None:
        # -- Initialise Regridder -- #
        super().__init__(variables=variables, kwargs=kwargs)

        # -- Validate Inputs -- #
        depth_max = self._kwargs.get("depth_max", None)
        if depth_max is not None:
            if not isinstance(depth_max, (int, float)):
                raise TypeError(
                    "Maximum depth `depth_max` must be a float or int."
                )
            logger.info(
                "KrigingRegridder operates over the full model depth; `depth_max` is ignored."
            )
        self._depth_max = depth_max

        if self._kwargs.get("vertical_taper", None) is not None and not isinstance(self._kwargs.get("vertical_taper"), dict):
            raise TypeError("``vertical_taper`` must be a dictionary or None.")
        self._vertical_taper = self._kwargs.get("vertical_taper")

        if self._kwargs.get("interp_kwargs", None) is not None and not isinstance(self._kwargs.get("interp_kwargs"), dict):
            raise TypeError("``interp_kwargs`` must be a dictionary or None.")
        self._interp_kwargs = self._kwargs.get("interp_kwargs")

        basin_mask = self._kwargs.get("basin_mask", None)
        if basin_mask is not None and not (
            isinstance(basin_mask, str)
            or (isinstance(basin_mask, (list, tuple)) and all(isinstance(v, str) for v in basin_mask))
        ):
            raise TypeError("``basin_mask`` must be a variable name, a list of variable names, or None.")
        self._basin_mask = basin_mask

        connected_components = self._kwargs.get("connected_components", True)
        if not isinstance(connected_components, bool):
            raise TypeError("``connected_components`` must be a bool.")
        self._connected_components = connected_components

        periodic_x = self._kwargs.get("periodic_x", True)
        if not isinstance(periodic_x, bool):
            raise TypeError("``periodic_x`` must be a bool.")
        self._periodic_x = periodic_x

        basin_mask_output = self._kwargs.get("basin_mask_output", None)
        if basin_mask_output is not None and not isinstance(basin_mask_output, str):
            raise TypeError("``basin_mask_output`` must be a string path or None.")
        self._basin_mask_output = basin_mask_output

        output_obs_weight = self._kwargs.get("output_obs_weight", False)
        if not isinstance(output_obs_weight, bool):
            raise TypeError("``output_obs_weight`` must be a bool.")
        self._output_obs_weight = output_obs_weight

        convective_adjustment = self._kwargs.get("convective_adjustment", False)
        if not isinstance(convective_adjustment, (bool, dict)):
            raise TypeError("``convective_adjustment`` must be a bool or dict.")
        self._convective_adjustment = convective_adjustment

        pass2_interp_kwargs = self._kwargs.get("pass2_interp_kwargs", None)
        if pass2_interp_kwargs is not None and not isinstance(pass2_interp_kwargs, dict):
            raise TypeError("``pass2_interp_kwargs`` must be a dictionary or None.")
        self._pass2_interp_kwargs = pass2_interp_kwargs

        persistence = self._kwargs.get("persistence", None)
        if persistence is not None and not isinstance(persistence, dict):
            raise TypeError("``persistence`` must be a dictionary or None.")
        self._persistence = persistence

        persistence_restart_file = self._kwargs.get("persistence_restart_file", None)
        if persistence_restart_file is not None and not isinstance(persistence_restart_file, str):
            raise TypeError("``persistence_restart_file`` must be a string path or None.")
        self._persistence_restart_file = persistence_restart_file


    @classmethod
    def from_config(cls, config: dict) -> Self:
        """
        Construct a Regridder from the from the `[regridding]` table of
        the .toml configuration file.

        Parameters
        ----------
        config : dict
            Configuration dictionary containing input parameters from .toml
            configuration file.

        Returns
        -------
        Self
            Initialised Regridder instance.
        """
        # -- Validate config dict -- #
        if not isinstance(config, dict):
            raise TypeError("config must be a dictionary.")

        # -- Instantiate KrigingRegridder from config dict -- #
        source = config["inputs"].get("variables", None)
        if source is None:
            raise ValueError(
                "Missing `variables` entry in [inputs] table of config .toml file."
            )
        variables = list(source.keys())

        regridder_kwargs = config["regridding"].get("regridder_kwargs", None)
        if regridder_kwargs is None:
            logger.info(
                "Missing `regridder_kwargs` entry in [regridding] table of config .toml file."
            )

        return cls(variables=variables, kwargs=regridder_kwargs)

    def _compute_persistence_alpha(
        self,
        depths: np.ndarray,
        dt_days: float,
    ) -> np.ndarray:
        """Compute per-level damped-persistence factor ``alpha(z)`` in ``[0, 1]``."""
        cfg = self._persistence
        if "alpha" in cfg:
            alpha = float(cfg["alpha"])
            if not 0.0 <= alpha <= 1.0:
                raise ValueError("``persistence['alpha']`` must be in [0, 1].")
            return np.full(depths.shape, alpha, dtype=np.float64)

        tau_surface = float(cfg.get("tau_surface_days", 45.0))
        tau_deep = float(cfg.get("tau_deep_days", 180.0))
        z_trans = float(cfg.get("transition_depth", 1000.0))
        z_width = float(cfg.get("transition_width_m", 250.0))
        if tau_surface <= 0.0 or tau_deep <= 0.0 or z_width <= 0.0:
            raise ValueError("Persistence timescales and transition width must be positive.")

        w = 0.5 * (1.0 + np.tanh((depths - z_trans) / z_width))
        tau = tau_surface + (tau_deep - tau_surface) * w
        return np.exp(-dt_days / tau)

    @staticmethod
    def _load_persistence_restart(
        restart_file: str,
        var: str,
    ) -> tuple[np.ndarray, np.datetime64 | None]:
        """Load the final time slice of ``{var}_anom_regrid`` from a previous analysis."""
        anom_name = f"{var}_anom_regrid"
        with xr.open_dataset(restart_file) as ds_res:
            if anom_name not in ds_res:
                raise KeyError(
                    f"Restart variable {anom_name!r} not found in {restart_file!r}."
                )
            da = ds_res[anom_name]
            time_dim = "time_counter" if "time_counter" in da.dims else "time"
            last_slice = da.isel({time_dim: -1}).values.copy()
            restart_time = None
            if time_dim in ds_res.coords:
                t_val = ds_res[time_dim].isel({time_dim: -1}).values
                if np.issubdtype(np.asarray(t_val).dtype, np.datetime64):
                    restart_time = np.datetime64(t_val)
        return last_slice, restart_time

    @staticmethod
    def _align_climatology(
        ds_mdl: xr.Dataset,
        var: str,
        times: np.ndarray,
    ) -> xr.DataArray | None:
        """Align ``{var}_climatology`` in ``ds_mdl`` to the target ``times``."""
        clim_name = f"{var}_climatology"
        if clim_name not in ds_mdl:
            logger.debug(
                f"Climatology variable {clim_name!r} not in ds_mdl; skipping `{var}_regrid` reconstruction."
            )
            return None

        da_clim = ds_mdl[clim_name]
        if "month" in da_clim.coords and "time" in da_clim.dims:
            target_months = xr.DataArray(times, dims="time").dt.month.values
            clim_months = da_clim["month"].values
            # Pick a single time index per target month so Dask only loads the needed slices.
            idx_for_month: dict[int, int] = {}
            for m in np.unique(target_months):
                matches = np.flatnonzero(clim_months == m)
                if len(matches) == 0:
                    raise KeyError(f"Month {int(m)} not found in {clim_name!r}.")
                idx_for_month[int(m)] = int(matches[0])
            sel_indices = [idx_for_month[int(m)] for m in target_months]
            aligned = da_clim.isel(time=sel_indices).load()
            if "month" in aligned.coords:
                aligned = aligned.drop_vars("month")
            return aligned.assign_coords(time=times)

        if "time" in da_clim.dims:
            return da_clim.sel(time=times, method="nearest").assign_coords(time=times).load()

        return da_clim.load()

    def _apply_convective_adjustment_step(
        self,
        ds_out: xr.Dataset,
        ds_mdl: xr.Dataset,
        aligned_clims: dict[str, xr.DataArray | None],
    ) -> xr.Dataset:
        """Apply optional post-kriging convective adjustment to reconstructed T/S."""
        cfg = self._convective_adjustment
        if isinstance(cfg, dict):
            if not cfg.get("enabled", True):
                return ds_out
            temp_var = cfg.get("temp_var")
            sal_var = cfg.get("sal_var")
        else:
            if not cfg:
                return ds_out
            temp_var = next((v for v in self._variables if v.startswith("thetao")), None)
            sal_var = next((v for v in self._variables if v.startswith("so")), None)

        if temp_var is None or sal_var is None:
            raise ValueError(
                "convective_adjustment requires temperature and salinity variables "
                "(e.g. `thetao_con` and `so_abs`, or `temp_var`/`sal_var` in config)."
            )
        if f"{temp_var}_regrid" not in ds_out or f"{sal_var}_regrid" not in ds_out:
            raise ValueError(
                f"convective_adjustment requires reconstructed `{temp_var}_regrid` and `{sal_var}_regrid`."
            )
        if "thkcello" not in ds_mdl:
            raise KeyError("convective_adjustment requires `thkcello` in ds_mdl.")

        p_vals = gsw.p_from_z(
            -ds_mdl["depth"].values[:, None, None],
            ds_mdl["lat"].values[None, :, :],
        )
        p_da = xr.DataArray(p_vals, dims=("lev", "j", "i"))

        sa_da = ds_out[f"{sal_var}_regrid"]
        ct_da = ds_out[f"{temp_var}_regrid"]
        sa_dims = sa_da.dims
        ct_dims = ct_da.dims
        sa_dtype = sa_da.dtype
        ct_dtype = ct_da.dtype

        # Process one time-step at a time so broadcast p/h buffers stay ~4 GB instead of 24x.
        n_times = sa_da.sizes["time"] if "time" in sa_da.dims else 1
        if "time" in sa_da.dims and n_times > 1:
            sa_out = np.empty_like(sa_da.values)
            ct_out = np.empty_like(ct_da.values)
            for t_idx in range(n_times):
                sa_t, ct_t = apply_convective_adjustment(
                    SA=sa_da.isel(time=t_idx),
                    CT=ct_da.isel(time=t_idx),
                    p=p_da,
                    h=ds_mdl["thkcello"],
                    dim="lev",
                )
                sa_out[t_idx] = sa_t.transpose(*(d for d in sa_dims if d != "time")).values
                ct_out[t_idx] = ct_t.transpose(*(d for d in ct_dims if d != "time")).values
            ds_out[f"{sal_var}_regrid"] = xr.DataArray(
                sa_out.astype(sa_dtype, copy=False), dims=sa_dims, coords=sa_da.coords, name=sa_da.name
            )
            ds_out[f"{temp_var}_regrid"] = xr.DataArray(
                ct_out.astype(ct_dtype, copy=False), dims=ct_dims, coords=ct_da.coords, name=ct_da.name
            )
        else:
            sa_adj, ct_adj = apply_convective_adjustment(
                SA=sa_da,
                CT=ct_da,
                p=p_da,
                h=ds_mdl["thkcello"],
                dim="lev",
            )
            ds_out[f"{sal_var}_regrid"] = sa_adj.transpose(*sa_dims).astype(sa_dtype)
            ds_out[f"{temp_var}_regrid"] = ct_adj.transpose(*ct_dims).astype(ct_dtype)

        if aligned_clims.get(sal_var) is not None:
            ds_out[f"{sal_var}_anom_regrid"] = (
                (ds_out[f"{sal_var}_regrid"] - aligned_clims[sal_var])
                .transpose(*ds_out[f"{sal_var}_anom_regrid"].dims)
                .astype(ds_out[f"{sal_var}_anom_regrid"].dtype)
            )
        if aligned_clims.get(temp_var) is not None:
            ds_out[f"{temp_var}_anom_regrid"] = (
                (ds_out[f"{temp_var}_regrid"] - aligned_clims[temp_var])
                .transpose(*ds_out[f"{temp_var}_anom_regrid"].dims)
                .astype(ds_out[f"{temp_var}_anom_regrid"].dtype)
            )

        logger.info(
            f"Completed: Applied convective adjustment to `{temp_var}_regrid` and `{sal_var}_regrid`."
        )
        return ds_out

    def regrid(
        self,
        ds_obs: xr.Dataset,
        ds_mdl: xr.Dataset,
        ) -> xr.Dataset:
        """
        Regrid synthetic ocean observations onto the target grid
        via Kriging unstructured interpolation.

        Parameters
        ----------
        ds_obs : xarray.Dataset
            Dataset of synthetic ocean observations.
        ds_mdl : xarray.Dataset
            Dataset of time-evolving data on target model grid.

        Returns
        -------
        xarray.Dataset
            Dataset of synthetic observations regridded onto target model grid.
        """
        # -- Validate Inputs -- #
        if not isinstance(ds_obs, xr.Dataset):
            raise TypeError("ds_obs must be an xarray.Dataset.")
        if not isinstance(ds_mdl, xr.Dataset):
            raise TypeError("ds_mdl must be an xarray.Dataset.")

        if self._interp_kwargs is None:
            self._interp_kwargs = {"k": 20,
                                   "covariance_model": "matern_32",
                                   "sigma": 1.0,
                                   "lambda_": 300E3, # 300 km
                                   "nugget": 0.2,
                                   "drift_function": None,
                                   "radius": 750E3, # 750 km
                                   "boundary_check": None,
                                   "num_threads": 0
                                   }

        # -- Apply Vertical Anomaly Taper to Profiles -- #
        if self._vertical_taper is not None:
            ds_obs = apply_vertical_anomaly_taper(
                data=ds_obs,
                variables=[f"{var}_anom" for var in self._variables],
                **self._vertical_taper
            )

        # -- Load Profile Data -- #
        prof_lons = ds_obs["lon"].values
        prof_lats = ds_obs["lat"].values
        prof_times = ds_obs["analysis_time"].values
        prof_values = {var: ds_obs[f"{var}_anom"].values for var in self._variables}
        prof_j, prof_i = resolve_obs_grid_indices(ds_obs=ds_obs, ds_mdl=ds_mdl)

        # -- Load Model Grid Data -- #
        grid_lons = ds_mdl["lon"].values.flatten()
        grid_lats = ds_mdl["lat"].values.flatten()
        grid_coords = np.vstack((grid_lons, grid_lats)).T
        grid_shape = ds_mdl["lon"].shape

        # -- Precompute WOA-style Basin Labels -- #
        if isinstance(self._basin_mask, str):
            if self._basin_mask not in ds_mdl:
                raise KeyError(
                    f"Basin mask variable {self._basin_mask!r} not found in ds_mdl."
                )
            static_basin_mask = ds_mdl[self._basin_mask].values
        elif isinstance(self._basin_mask, (list, tuple)):
            da_basin = build_basin_mask(ds=ds_mdl, mask_vars=self._basin_mask)
            if self._basin_mask_output is not None:
                save_basin_mask(da_basin, self._basin_mask_output)
            static_basin_mask = da_basin.values
        else:
            static_basin_mask = None

        basin_labels = compute_basin_labels(
            mask_3d=ds_mdl["mask"].values,
            static_basin_mask=static_basin_mask,
            connected_components=self._connected_components,
            periodic_x=self._periodic_x,
        )

        logger.info("Completed: Loaded synthetic profiles, model grid data, and basin labels.")

        # -- Kriging Interpolation -- #
        # Identify unique analysis times:
        times = np.unique(prof_times)
        n_lev = ds_mdl["lev"].size
        depths = ds_mdl["depth"].values

        # Initialise output Dataset:
        ds_out = xr.Dataset()
        aligned_clims: dict[str, xr.DataArray | None] = {}

        # Iterate over each variable to regrid:
        for var in self._variables:
            logger.info(f"In Progress: Regridding variable `{var}` using pyinterp.kriging()")
            shape = (len(times), n_lev, ds_mdl["j"].size, ds_mdl["i"].size)
            base_coords = {
                "time": times,
                "depth": ds_mdl["depth"],
                "lat": ds_mdl["lat"],
                "lon": ds_mdl["lon"],
            }
            ds_out[f"{var}_anom_regrid"] = xr.DataArray(
                np.full(shape, 0.0, dtype=ds_mdl[var].dtype),
                dims=("time", "lev", "j", "i"),
                coords=base_coords,
                name=f"{var}_anom_regrid",
            )
            if self._output_obs_weight:
                ds_out[f"{var}_obs_weight"] = xr.DataArray(
                    np.full(shape, 0.0, dtype=ds_mdl[var].dtype),
                    dims=("time", "lev", "j", "i"),
                    coords=base_coords,
                    name=f"{var}_obs_weight",
                    attrs={
                        "long_name": f"EN4-style observation weight for {var}",
                        "units": "1",
                    },
                )

            restart_anom = None
            restart_time = None
            if self._persistence is not None and self._persistence_restart_file is not None:
                restart_anom, restart_time = self._load_persistence_restart(
                    self._persistence_restart_file, var
                )

            # Iterate over unique time-steps:
            for n in tqdm(range(len(times)),
                          desc="Interpolation Progress",
                          unit="time-step",
                          ):
                # Select only profiles at chosen time-step:
                time_mask = prof_times == times[n]
                lons = prof_lons[time_mask]
                lats = prof_lats[time_mask]
                coords = np.vstack((lons, lats)).T
                obs_j = prof_j[time_mask]
                obs_i = prof_i[time_mask]

                prev_anom = None
                alpha_vec = None
                if self._persistence is not None:
                    if n > 0:
                        prev_anom = ds_out[f"{var}_anom_regrid"].data[n - 1]
                        if np.issubdtype(times.dtype, np.datetime64):
                            dt_days = max(1.0, float((times[n] - times[n - 1]) / np.timedelta64(1, "D")))
                        else:
                            dt_days = float(self._persistence.get("dt_days", 30.0))
                        alpha_vec = self._compute_persistence_alpha(depths, dt_days)
                    elif restart_anom is not None:
                        prev_anom = restart_anom
                        if restart_time is not None and np.issubdtype(times.dtype, np.datetime64):
                            dt_days = max(1.0, float((times[0] - restart_time) / np.timedelta64(1, "D")))
                        else:
                            dt_days = float(self._persistence.get("dt_days", 30.0))
                        alpha_vec = self._compute_persistence_alpha(depths, dt_days)

                # Perform Kriging interpolation at every vertical level (full depth):
                for k in range(n_lev):
                    # Select profile values at chosen vertical level:
                    data = prof_values[var][time_mask, k]
                    nan_mask = ~np.isnan(data)
                    labels_k = basin_labels[k]
                    labels_k_flat = labels_k.ravel()

                    wet_k = ds_mdl["mask"][k, :, :].values
                    if prev_anom is not None:
                        bg_k = alpha_vec[k] * np.where(wet_k & np.isfinite(prev_anom[k]), prev_anom[k], 0.0)
                        out_k = np.ascontiguousarray(
                            np.where(wet_k, bg_k, np.nan),
                            dtype=ds_mdl[var].dtype,
                        )
                    else:
                        bg_k = None
                        out_k = np.ascontiguousarray(
                            np.where(wet_k, 0.0, np.nan),
                            dtype=ds_mdl[var].dtype,
                        )

                    if self._output_obs_weight:
                        weight_k = np.ascontiguousarray(
                            np.where(wet_k, 0.0, np.nan),
                            dtype=ds_mdl[var].dtype,
                        )

                    if np.any(nan_mask):
                        obs_labels = labels_k[obs_j, obs_i]
                        active_basins = np.unique(obs_labels[nan_mask])
                        active_basins = active_basins[active_basins > 0]

                        for basin_id in active_basins:
                            obs_in_basin = nan_mask & (obs_labels == basin_id)
                            target_mask = labels_k_flat == basin_id
                            if not np.any(target_mask):
                                continue

                            basin_coords = coords[obs_in_basin, :]
                            target_coords = grid_coords[target_mask]
                            obs_vals = data[obs_in_basin]
                            if bg_k is not None:
                                obs_vals = obs_vals - bg_k[obs_j[obs_in_basin], obs_i[obs_in_basin]]

                            # Define R-tree configured with ECEF geodetic system:
                            mesh = pyinterp.RTree3D(spheroid=geographic.Spheroid())
                            # Add sparse synthetic profiles for this basin only:
                            mesh.packing(basin_coords, obs_vals)

                            # Perform Kriging interpolation onto this basin's wet grid points:
                            result, _ = pyinterp.kriging(
                                mesh,
                                target_coords,
                                **self._interp_kwargs
                            )

                            # Optional Pass 2: krige residuals at a finer scale
                            if self._pass2_interp_kwargs is not None:
                                pass1_at_obs, _ = pyinterp.kriging(
                                    mesh,
                                    basin_coords,
                                    **self._interp_kwargs
                                )
                                pass1_at_obs = np.where(np.isnan(pass1_at_obs), 0.0, pass1_at_obs)
                                resid = obs_vals - pass1_at_obs
                                mesh2 = pyinterp.RTree3D(spheroid=geographic.Spheroid())
                                mesh2.packing(basin_coords, resid)
                                res2, _ = pyinterp.kriging(
                                    mesh2,
                                    target_coords,
                                    **self._pass2_interp_kwargs
                                )
                                result = result + np.where(np.isnan(res2), 0.0, res2)

                            if bg_k is not None:
                                result = bg_k.ravel()[target_mask] + np.where(
                                    np.isnan(result), 0.0, result
                                )

                            out_k.ravel()[target_mask] = result

                            if self._output_obs_weight:
                                w_mesh = pyinterp.RTree3D(spheroid=geographic.Spheroid())
                                w_mesh.packing(
                                    basin_coords,
                                    np.ones(basin_coords.shape[0], dtype=data.dtype),
                                )
                                w_result, _ = pyinterp.kriging(
                                    w_mesh,
                                    target_coords,
                                    **self._interp_kwargs,
                                )
                                weight_k.ravel()[target_mask] = w_result

                    ds_out[f"{var}_anom_regrid"].data[n, k, :, :] = out_k
                    if self._output_obs_weight:
                        ds_out[f"{var}_obs_weight"].data[n, k, :, :] = weight_k

            aligned_clim = self._align_climatology(ds_mdl=ds_mdl, var=var, times=times)
            aligned_clims[var] = aligned_clim
            if aligned_clim is not None:
                ds_out[f"{var}_regrid"] = (
                    ds_out[f"{var}_anom_regrid"] + aligned_clim
                ).astype(ds_mdl[var].dtype)
                ds_out[f"{var}_regrid"].name = f"{var}_regrid"

            logger.info(f"Completed: Regridded variable `{var}` using pyinterp.kriging()")

        ds_out = self._apply_convective_adjustment_step(
            ds_out=ds_out,
            ds_mdl=ds_mdl,
            aligned_clims=aligned_clims,
        )

        return ds_out