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

        # Initialise output Dataset:
        ds_out = xr.Dataset()

        # Iterate over each variable to regrid:
        for var in self._variables:
            logger.info(f"In Progress: Regridding variable `{var}` using pyinterp.kriging()")
            shape = (len(times), n_lev, ds_mdl["j"].size, ds_mdl["i"].size)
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
                obs_j = prof_j[time_mask]
                obs_i = prof_i[time_mask]

                # Perform Kriging interpolation at every vertical level (full depth):
                for k in range(n_lev):
                    # Select profile values at chosen vertical level:
                    data = prof_values[var][time_mask, k]
                    nan_mask = ~np.isnan(data)
                    labels_k = basin_labels[k]
                    labels_k_flat = labels_k.ravel()

                    out_k = np.ascontiguousarray(
                        np.where(ds_mdl["mask"][k, :, :].values, 0.0, np.nan),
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

                            # Define R-tree configured with ECEF geodetic system:
                            mesh = pyinterp.RTree3D(spheroid=geographic.Spheroid())
                            # Add sparse synthetic profiles for this basin only:
                            mesh.packing(coords[obs_in_basin, :], data[obs_in_basin])

                            # Perform Kriging interpolation onto this basin's wet grid points:
                            result, _ = pyinterp.kriging(
                                mesh,
                                grid_coords[target_mask],
                                **self._interp_kwargs
                            )
                            out_k.ravel()[target_mask] = result

                    ds_out[f"{var}_anom_regrid"].data[n, k, :, :] = out_k

            logger.info(f"Completed: Regridded variable `{var}` using pyinterp.kriging()")

        return ds_out