"""
sampler.py

Description: Sampling module for OceanOSSE package.

Created By: OceanOSSE Development Team (NOC, UK)
"""

# -- Import Dependencies -- #
from __future__ import annotations

import abc
import logging
from typing import Self

import numpy as np
import xarray as xr
from xarray.indexes import NDPointIndex
from xoak import SklearnGeoBallTreeAdapter

from OceanOSSE.sampling.utils import (
    _collect_obs_probability,
    _collect_obs_profiles,
    _extract_locations_ij,
)
from OceanOSSE.utils import import_class

logger = logging.getLogger(__name__)


# -- Utility Functions -- #
def get_error_kernels(config: dict) -> list[ErrorKernel] | None:
    """
    Utility function to instantiate ErrorKernel instances from the `[sampling]`
    table of the .toml configuration file.

    Parameters
    ----------
    config : dict
        Configuration dictionary containing input parameters from .toml
        configuration file.

    Returns
    -------
    list[ErrorKernel] | None
        List of initialised ErrorKernel instances, or None if no kernels are
        specified in the configuration.
    """
    error_kernels_config = config["sampling"].get("error_kernels", None)

    if error_kernels_config is not None:
        _ERROR_KERNEL_REGISTRY = {
            "Test": MockErrorKernel,
            "InstrumentPrecision": InstrumentPrecisionErrorKernel,
            "InstrumentCalibration": InstrumentCalibrationErrorKernel
            }
        kernels: list[ErrorKernel] = []
        for kernel_cfg in error_kernels_config:
            if ("module" in kernel_cfg) and ("name" in kernel_cfg):
                # -- Import custom ErrorKernel class -- #
                Kernel = import_class(
                    module=kernel_cfg["module"],
                    class_name=kernel_cfg["name"],
                    class_type=ErrorKernel,
                )

            else:
                # -- Use ErrorKernel class from registry -- #
                try:
                    Kernel = _ERROR_KERNEL_REGISTRY[kernel_cfg["name"]]
                except KeyError as e:
                    raise KeyError(
                        f"ErrorKernel name '{kernel_cfg['name']}' not found in registry."
                    ) from e

            # -- Instantiate ErrorKernel from configuration -- #
            kernels.append(Kernel.from_config(config=config))
    else:
        kernels = None

    return kernels


# -- ErrorKernel Abstract Base Class -- #
class ErrorKernel(abc.ABC):
    """
    Abstract base class for applying instrument or representation errors
    to synthetic ocean observations.

    ErrorKernel transforms a sampled xarray.Dataset by adding noise,
    applying a bias, convolving a point-spread function, etc.

    Multiple kernels can be chained by an :class:`ObsSampler` and are applied
    sequentially in declaration order.
    """
    def __init__(self, kwargs: dict | None = None):
        self._kwargs = kwargs or {}

    def __repr__(self) -> str:
        return f"{type(self).__name__}(kwargs={self._kwargs})"

    @classmethod
    @abc.abstractmethod
    def from_config(cls, config: dict) -> Self:
        """
        Abstract class method to instantiate an ErrorKernel from the `[sampling]`
        table of the .toml configuration file.

        This is the required constructor for all ErrorKernel subclasses - plugin
        authors must implement this method for use in OceanOSSE.

        Parameters
        ----------
        config : dict
            Configuration dictionary containing input parameters from .toml
            configuration file.

        Returns
        -------
        Self
            Initialised ErrorKernel instance.
        """
        ...

    @abc.abstractmethod
    def apply(self, ds: xr.Dataset) -> xr.Dataset:
        """
        Abstract method to apply the error kernel to an xarray.Dataset of
        synthetic observations.

        Parameters
        ----------
        ds : xarray.Dataset
            Synthetic observations dataset produced by `ObsSampler.sample`.

        Returns
        -------
        xarray.Dataset
            Synthetic observations dataset with error applied.
        """
        ...


class MockErrorKernel(ErrorKernel):
    """
    ErrorKernel used for testing and scaffold validation.

    Returns the synthetic observations xarray.Dataset unchanged.
    """

    @classmethod
    def from_config(cls, config: dict) -> Self:
        """
        Instantiate a MockErrorKernel from the `[sampling]` table of
        the .toml configuration file.
        """
        return cls()

    def apply(self, ds: xr.Dataset) -> xr.Dataset:
        """
        Apply the MockErrorKernel to an xarray.Dataset of synthetic observations.

        Parameters
        ----------
        ds : xarray.Dataset
            Synthetic observations dataset produced by `ObsSampler.sample`.

        Returns
        -------
        xarray.Dataset
            Synthetic observations dataset unchanged.
        """
        logger.debug(
            "Applying MockErrorKernel -> returns synthetic observations dataset unchanged."
        )
        return ds


class InstrumentPrecisionErrorKernel(ErrorKernel):
    """
    ErrorKernel used to emulate instrument precision errors.

    Add instrument precision errors to variables in synthetic
    observations xarray.Dataset.
    """
    def __init__(self,
                 precision: dict[str, float],
                 seed: int | None = None,
                 ):
        # -- Validate Inputs -- #
        if not isinstance(precision, dict):
            raise TypeError("``precision`` must be a dictionary of variable names to float values.")
        for var, val in precision.items():
            if not isinstance(val, (float, int)):
                raise TypeError(f"``precision`` for variable {var} must be a float.")
        if seed is not None and not isinstance(seed, int):
            raise TypeError("``seed`` must be an integer or None.")

        # -- Initialise ErrorKernel -- #
        super().__init__(kwargs={"precision": precision, "seed": seed})

        # -- Initialise Attributes -- #
        self._precision = precision
        self._rng = np.random.default_rng(seed=seed)
        if seed is None:
            logger.info(f"Random seed not specified, using default entropy -> seed={self._rng.bit_generator.seed_seq.entropy}.")

    @classmethod
    def from_config(cls, config: dict) -> Self:
        """
        Instantiate an InstrumentPrecisionErrorKernel from the `[sampling]` table of
        the .toml configuration file.
        """
        # -- Verify Input -- #
        if not isinstance(config, dict):
            raise TypeError("config must be a dictionary.")

        # -- Instantiate InstrumentPrecisionErrorKernel from config dict -- #
        kernel = [k for k in config["sampling"]["error_kernels"] if k["name"] == "InstrumentPrecision"]
        if not kernel:
            raise ValueError("InstrumentPrecisionErrorKernel not specified in [sampling.error_kernels] in config .toml file.")
        if len(kernel) > 1:
            logger.warning("Multiple InstrumentPrecisionErrorKernel entries in [sampling.error_kernels] in config .toml file -> using the first by default.")

        precision = kernel[0].get("precision", None)
        if precision is None:
            raise ValueError("Missing `precision` entry for InstrumentPrecisionErrorKernel in config .toml file.")
        seed = kernel[0].get("seed", None)

        return cls(precision=precision, seed=seed)

    def apply(self, ds: xr.Dataset) -> xr.Dataset:
        """
        Apply the InstrumentPrecisionErrorKernel to an xarray.Dataset of synthetic observations.

        Parameters
        ----------
        ds : xarray.Dataset
            Synthetic observations dataset produced by `ObsSampler.sample`.

        Returns
        -------
        xarray.Dataset
            Synthetic observations dataset with instrument precision errors applied.
        """
        ds_out = ds.copy()

        # Apply errors in fixed order for reproducibility:
        for var in sorted(self._precision):
            var_anom = f"{var}_anom"
            precision_std = self._precision[var]
            if var_anom not in ds.data_vars:
                raise KeyError(f"{var_anom!r} not included in synthetic observations: {list(ds.data_vars)}")
            if precision_std <= 0:
                raise ValueError(f"precision std. for {var_anom!r} must be greater than zero. {precision_std} specified")

            # Generate random noise based on the specified precision and add to observations:
            precision = xr.full_like(ds[var_anom], fill_value=0, dtype=ds[var_anom].dtype)
            precision.data = self._rng.normal(
                loc=0.0,
                scale=precision_std,
                size=ds[var_anom].shape
                ).astype(ds[var_anom].dtype, copy=False)
            ds_out[var_anom].data = ds[var_anom] + precision
            ds_out[var_anom].attrs["instrument_precision_std"] = precision_std
            # Store the instrument precision noise for this variable:
            ds_out[f"{var}_precision"] = precision
            ds_out[f"{var}_precision"].attrs["instrument_precision_std"] = precision_std

        return ds_out


class InstrumentCalibrationErrorKernel(ErrorKernel):
    """
    ErrorKernel used to emulate instrument calibration errors.

    Add instrument calibration bias (offset) to synthetic
    observation profiles xarray.Dataset.
    """
    def __init__(self,
                 bias: dict[str, float],
                 seed: int | None = None,
                 ):
        # -- Validate Inputs -- #
        if not isinstance(bias, dict):
            raise TypeError("``bias`` must be a dictionary of variable names to float values.")
        for var, val in bias.items():
            if not isinstance(val, (float, int)):
                raise TypeError(f"``bias`` for variable {var} must be a float.")
        if seed is not None and not isinstance(seed, int):
            raise TypeError("``seed`` must be an integer or None.")

        # -- Initialise ErrorKernel -- #
        super().__init__(kwargs={"bias": bias, "seed": seed})

        # -- Initialise Attributes -- #
        self._bias = bias
        self._rng = np.random.default_rng(seed=seed)
        if seed is None:
            logger.info(f"Random seed not specified, using default entropy -> seed={self._rng.bit_generator.seed_seq.entropy}.")

    @classmethod
    def from_config(cls, config: dict) -> Self:
        """
        Instantiate an InstrumentCalibrationErrorKernel from the `[sampling]` table of
        the .toml configuration file.
        """
        # -- Verify Input -- #
        if not isinstance(config, dict):
            raise TypeError("config must be a dictionary.")

        # -- Instantiate InstrumentCalibrationErrorKernel from config dict -- #
        kernel = [k for k in config["sampling"]["error_kernels"] if k["name"] == "InstrumentCalibration"]
        if not kernel:
            raise ValueError("InstrumentCalibrationErrorKernel not specified in [sampling.error_kernels] in config .toml file.")
        if len(kernel) > 1:
            logger.warning("Multiple InstrumentCalibrationErrorKernel entries in [sampling.error_kernels] in config .toml file -> using the first by default.")

        bias = kernel[0].get("bias", None)
        if bias is None:
            raise ValueError("Missing `bias` entry for InstrumentCalibrationErrorKernel in config .toml file.")
        seed = kernel[0].get("seed", None)

        return cls(bias=bias, seed=seed)

    def apply(self, ds: xr.Dataset) -> xr.Dataset:
        """
        Apply the InstrumentCalibrationErrorKernel to an xarray.Dataset of synthetic observations.

        Parameters
        ----------
        ds : xarray.Dataset
            Synthetic observations dataset produced by `ObsSampler.sample`.

        Returns
        -------
        xarray.Dataset
            Synthetic observations dataset with instrument calibration errors applied.
        """
        ds_out = ds.copy()

        # Apply errors in fixed order for reproducibility:
        for var in sorted(self._bias):
            var_anom = f"{var}_anom"
            bias_std = self._bias[var]
            if var_anom not in ds.data_vars:
                raise KeyError(f"{var_anom!r} not included in synthetic observations: {list(ds.data_vars)}")
            if bias_std <= 0:
                raise ValueError(f"calibration bias std. for {var_anom!r} must be greater than zero. {bias_std} specified")

            # Generate random noise based on specified calibration bias and add to observations:
            profile_id = ds["profile_id"]
            bias = xr.full_like(profile_id, fill_value=0, dtype=ds[var_anom].dtype)
            bias.data = self._rng.normal(
                loc=0.0,
                scale=bias_std,
                size=profile_id.size
                ).astype(ds[var_anom].dtype, copy=False)
            ds_out[var_anom].data = ds[var_anom] + bias
            # Store the calibration bias for this variable:
            ds_out[f"{var}_bias"] = bias
            ds_out[f"{var}_bias"].attrs["instrument_calibration_bias_std"] = bias_std

        return ds_out


# -- ObsSampler Abstract Base Class -- #
class ObsSampler(abc.ABC):
    """
    Abstract base class for sampling gridded ocean model output analogously
    to an ocean observing platform (e.g., Argo floats).

    Parameters
    ----------
    error_kernels : list[ErrorKernel], optional
        List of ErrorKernel instances to apply sequentially to the sampled
        synthetic observations dataset, by default None.
    """

    def __init__(self, error_kernels: list[ErrorKernel] | None = None):
        # -- Validate Inputs -- #
        if error_kernels is not None:
            if not isinstance(error_kernels, list):
                raise TypeError(
                    "`error_kernels` must be a list of ErrorKernel instances."
                )
            for n, kernel in enumerate(error_kernels):
                if not isinstance(kernel, ErrorKernel):
                    raise TypeError(f"`error_kernels[{n}]` must be an ErrorKernel.")

        # -- Class Attributes -- #
        self._error_kernels = error_kernels

    def __repr__(self) -> str:
        return f"{type(self).__name__}(error_kernels={self._error_kernels!r})"

    @classmethod
    @abc.abstractmethod
    def from_config(cls, config: dict) -> Self:
        """
        Abstract class method to instantiate an ObsSampler from the `[sampling]`
        table of the .toml configuration file.

        This is the required constructor for all ObsSampler subclasses - plugin
        authors must implement this method for use in OceanOSSE.

        Parameters
        ----------
        config : dict
            Configuration dictionary containing input parameters from .toml
            configuration file.

        Returns
        -------
        Self
            Initialised ObsSampler instance.
        """
        ...

    @abc.abstractmethod
    def collect_samples(self, ds_mdl: xr.Dataset) -> xr.Dataset:
        """
        Abstract method to sample a gridded xarray.Dataset of ocean model output
        to produce a synthetic observations dataset.

        This is the required sampling method for all ObsSampler subclasses -
        plugin authors must implement this method for use in OceanOSSE.

        Parameters
        ----------
        ds_mdl : xarray.Dataset
            Dataset of gridded ocean model outputs.

        Returns
        -------
        xarray.Dataset
            Sampled synthetic observations dataset.
        """
        ...

    def apply_errors(self, ds: xr.Dataset) -> xr.Dataset:
        """
        Apply all registered `ErrorKernel` instances to synthetic
        observations sequentially.

        If no kernels are registered, the synthetic observations
        dataset is returned unchanged.

        Parameters
        ----------
        ds : xarray.Dataset
            Synthetic observations dataset.

        Returns
        -------
        xarray.Dataset
            Synthetic observations dataset with all error kernels
            applied in order.
        """
        # -- Apply each Error Kernel sequentially -- #
        if self._error_kernels is not None:
            for kernel in self._error_kernels:
                logger.debug(f"Applying ErrorKernel --> {repr(kernel)}")
                ds = kernel.apply(ds)
            logger.info(
                "--> Completed: Applied ErrorKernels to synthetic observations."
            )

        return ds

    @staticmethod
    def _apply_depth_mask(ds_obs: xr.Dataset, depth_max: float) -> xr.Dataset:
        """
        Mask synthetic profile observations below ``depth_max`` to ``NaN``.

        Unobserved cells deeper than ``depth_max`` are set to ``NaN`` for
        anomaly variables (``*_anom``) and full variables (when ``*_climatology``
        is present), while preserving domain/mask variables.
        """
        within_depth = ds_obs["depth"] <= depth_max
        ds_out = ds_obs.copy()

        for name, da in ds_obs.data_vars.items():
            if "lev" not in da.dims:
                continue
            if name.endswith("_anom") or f"{name}_climatology" in ds_obs:
                ds_out[name] = da.where(within_depth).transpose(*da.dims)

        return ds_out

    def sample(self, ds_mdl: xr.Dataset) -> xr.Dataset:
        """
        Perform sampling pipeline for chosen ocean observing platform.

        Parameters
        ----------
        ds_mdl : xarray.Dataset
            Dataset of gridded ocean model outputs.

        Returns
        -------
        xarray.Dataset
            Synthetic observations dataset with errors applied.
        """
        # -- Sample the gridded ocean model output -- #
        ds_sampled = self.collect_samples(ds_mdl)
        logger.info(
            "--> Completed: Collected samples from ocean model dataset using ObsSampler."
        )

        # -- Apply error kernels sequentially to the synthetic observations -- #
        ds_obs = self.apply_errors(ds_sampled)

        # -- Mask synthetic observations below depth_max -- #
        depth_max = getattr(self, "_depth_max", None)
        if depth_max is not None:
            ds_obs = self._apply_depth_mask(ds_obs=ds_obs, depth_max=depth_max)

        return ds_obs


# -- ObsSampler Implementations -- #


class MockObsSampler(ObsSampler):
    """
    ObsSampler used for testing and scaffold validation.

    Returns the input gridded ocean model dataset unchanged as the synthetic
    observations dataset.
    """

    @classmethod
    def from_config(cls, config: dict) -> Self:
        """
        Instantiate a MockObsSampler from the `[sampling]` table of
        the .toml configuration file.
        """
        # -- Collect ErrorKernel instances from configuration -- #
        error_kernels = get_error_kernels(config=config)

        # -- Instantiate MockObsSampler with collected ErrorKernel instances -- #
        return cls(error_kernels=error_kernels or None)

    def collect_samples(self, ds_mdl: xr.Dataset) -> xr.Dataset:
        """
        Sample a gridded xarray.Dataset of ocean model output to produce a
        synthetic observations dataset.

        Parameters
        ----------
        ds_mdl : xarray.Dataset
            Dataset of gridded ocean model outputs.

        Returns
        -------
        xarray.Dataset
            Synthetic observations dataset (unchanged from input).
        """
        logger.debug(
            "Collecting samples with MockObsSampler -> returns input dataset unchanged."
        )
        return ds_mdl


class NearestNeighbourSampler(ObsSampler):
    """
    Basic nearest neighbour ObsSampler to sample gridded ocean model output
    analogously to an ocean observing platform (e.g., Argo floats).

    Parameters
    ----------
    error_kernels : list[ErrorKernel], optional
        List of ErrorKernel instances to apply sequentially to the sampled
        synthetic observations dataset, by default None.
    """
    def __init__(self,
                 error_kernels: list[ErrorKernel] | None = None,
                 start_date: str | None = None,
                 end_date: str | None = None,
                 bbox: list[float] | None = None,
                 depth_max: float | None = None,
                 ):
        # -- Validate Inputs -- #
        if error_kernels is not None:
            if not isinstance(error_kernels, list):
                raise TypeError(
                    "`error_kernels` must be a list of ErrorKernel instances."
                )
            for n, kernel in enumerate(error_kernels):
                if not isinstance(kernel, ErrorKernel):
                    raise TypeError(f"`error_kernels[{n}]` must be an ErrorKernel.")
        if start_date is not None and not isinstance(start_date, str):
            raise TypeError("``start_date`` must be a string (YYYY-MM-DD) or None.")
        if end_date is not None and not isinstance(end_date, str):
            raise TypeError("``end_date`` must be a string (YYYY-MM-DD) or None.")
        if bbox is not None and not (isinstance(bbox, list) and len(bbox) == 4):
            raise TypeError("``bbox`` must be a list of length 4 [min_lon, min_lat, max_lon, max_lat].")
        if depth_max is not None:
            if isinstance(depth_max, bool) or not isinstance(depth_max, (int, float)):
                raise TypeError("``depth_max`` must be a float, int, or None.")
            if depth_max <= 0:
                raise ValueError("``depth_max`` must be strictly positive.")

        # -- Initialise ObsSampler -- #
        super().__init__(error_kernels=error_kernels)

        # -- Validate Inputs -- #
        self._start_date = start_date
        self._end_date = end_date
        self._bbox = bbox
        self._depth_max = float(depth_max) if depth_max is not None else None

    @classmethod
    def from_config(cls, config: dict) -> Self:
        """
        Parameters
        ----------
        config : dict
            Configuration dictionary containing input parameters from .toml
            configuration file.

        Returns
        -------
        Self
            Initialised ObsSampler instance.
        """
        # -- Verify Input -- #
        if not isinstance(config, dict):
            raise TypeError("config must be a dictionary.")

        # -- Collect ErrorKernel instances from configuration -- #
        error_kernels = get_error_kernels(config=config)

        # -- Instantiate NNSampler from config dict -- #
        sampler_kwargs = config["sampling"].get("sampler_kwargs", None)
        if sampler_kwargs is None:
            raise ValueError(
                "Missing `sampler_kwargs` entry in [sampling] in config .toml file."
            )
        start_date = sampler_kwargs.get("start_date", None)
        if start_date is None:
            logger.info(
                "Missing `start_date` entry in [sampling.sampler_kwargs] in config .toml file -> default is None."
            )
        end_date = sampler_kwargs.get("end_date", None)
        if end_date is None:
            logger.info(
                "Missing `end_date` entry in [sampling.sampler_kwargs] in config .toml file -> default is None."
            )
        bbox = sampler_kwargs.get("bbox", None)
        if bbox is None:
            logger.info(
                "Missing `bbox` entry in [sampling.sampler_kwargs] in config .toml file -> default is None."
            )
        depth_max = sampler_kwargs.get("depth_max", None)
        if depth_max is None:
            logger.info(
                "Missing `depth_max` entry in [sampling.sampler_kwargs] in config .toml file -> default is None."
            )

        return cls(error_kernels=error_kernels or None,
                   start_date=start_date,
                   end_date=end_date,
                   bbox=bbox,
                   depth_max=depth_max,
                   )


    def collect_samples(
        self,
        ds_mdl : xr.Dataset,
        ds_prof: xr.Dataset | None = None,
        method: str = "ij"
        ) -> xr.Dataset:
        """
        Sample gridded ocean model outputs to produce a Dataset
        of synthetic vertical profile observations.

        Parameters
        ----------
        ds_mdl : xarray.Dataset
            Dataset of gridded ocean model outputs.
        ds_prof : xarray.Dataset | None
            Dataset of synthetic observation locations.
            If None, historical observational profiles will be collected.
        method : str, optional
            Method for sampling the gridded ocean model outputs. Options are:
            - "ij" : Use nearest neighbour in i,j grid coordinates.
            - "geoball" : Use nearest neighbour in geospatial coordinates (lat, lon).
            Default is "ij".
            
        Returns
        -------
        xarray.Dataset
            Sampled synthetic observations dataset.
        """
        # Collect historical observational profiles:
        if ds_prof is None:
            ds_prof = _collect_obs_profiles(start_date=ds_mdl["time"].min().dt.strftime("%Y-%m-%d").item(),
                                            end_date=ds_mdl["time"].max().dt.strftime("%Y-%m-%d").item(),
                                            bbox=self._bbox,
                                            )

        if method == "ij":
            # Find nearest model grid point in i,j coordinates for each profile:
            t_nn = self._find_nearest_time(ds_mdl, ds_prof)
            i_nn, j_nn = self._find_nearest_ij(ds_mdl, ds_prof)
            ds_synth = _extract_locations_ij(ds_mdl, i_nn, j_nn, t_nn)
        
        elif method == "geoball":
            # Find nearest model grid point in geospatial coordinates for each profile:
            ds_mdl = self._find_nearest_geoball(ds_mdl)
            ds_synth = self._extract_locations_geoball(ds_mdl, ds_prof)

        else:
            raise ValueError(
                f"Invalid sampling method '{method}'. Must be 'ij' or 'geoball'."
            )

        # Add integer time-index coordinate:
        t_index = np.searchsorted(ds_mdl['time'].values, ds_synth['time'].values)
        ds_synth = ds_synth.assign_coords(t=xr.DataArray(data=t_index, dims="profile_id"))
        
        return ds_synth

    def sample(
        self,
        ds_mdl: xr.Dataset,
        ds_prof: xr.Dataset | None = None,
        method="ij"
        ) -> xr.Dataset:
        """
        Perform sampling pipeline for chosen ocean observing platform.
        
        Parameters
        ----------
        ds_mdl : xarray.Dataset
            Dataset of gridded ocean model outputs.
        ds_prof : xarray.Dataset | None
            Dataset of synthetic observation locations.
            If None, historical observational profiles will be collected.
        method : str, optional
            Method for sampling the gridded ocean model outputs. Options are:
            - "ij" : Use nearest neighbour in i,j grid coordinates.
            - "geoball" : Use nearest neighbour in geospatial coordinates (lat, lon).
            Default is "ij".

        Returns
        -------
        xarray.Dataset
            Synthetic observations dataset with errors applied.
        """
        # -- Sample the gridded ocean model output -- #
        ds_sampled = self.collect_samples(ds_mdl=ds_mdl, ds_prof=ds_prof, method=method)
        logger.info(
            "--> Completed: Collected samples from ocean model dataset using ObsSampler."
        )

        # -- Apply error kernels sequentially to the synthetic observations -- #
        ds_obs = self.apply_errors(ds_sampled)

        # -- Mask synthetic observations below depth_max -- #
        depth_max = getattr(self, "_depth_max", None)
        if depth_max is not None:
            ds_obs = self._apply_depth_mask(ds_obs=ds_obs, depth_max=depth_max)

        return ds_obs

    def _time_bounds(self, ds, profile):
        """
        Remove profiles that are out of model bounds in time.
        
        Parameters
        ----------
        ds : xarray.Dataset
            Gridded ocean model dataset.
        profile : xarray.Dataset 
            observation profile dataset

        Return
        profile : xarray.Dataset
            observation profile dataset
        """
        st_date = ds.time.min(dim="t").to_numpy()
        en_date = ds.time.max(dim="t").to_numpy()
        p_time = profile.time.to_numpy()
        
        t_index = (p_time >= st_date) & (p_time <= en_date)
        n_reject = np.sum(np.invert(t_index).astype(int))
        n_total = profile.time.size
        logger.info('Profiles rejected for being outside time bounds: {:.2f}'.format((n_reject / n_total) * 100))
        logger.info('Profiles rejected for being outside time bounds: {:.2f}%'.format((n_reject / n_total) * 100))
        logger.info(
            "--> Completed: Applied time bounds to observation profiles."
        )
        
        t_xa = xr.DataArray(t_index, coords={"profile_id": profile.coords['profile_id']})
        profile = profile.where(t_xa, drop=True)

        return profile

    def _find_nearest_ij(self, ds, profile):
        """
        Turn observation lat and lon into model index

        Parameters
        ----------
        ds : xarray.Dataset
            Gridded ocean model dataset.
        profile : xarray.Dataset observation profile dataset

        Return
        index: indicies of model in i an j
        """

        lon_sub = np.abs(ds.lon - profile.lon)
        lat_sub = np.abs(ds.lat - profile.lat)
        dist = ((lon_sub + lat_sub) / 2)
        dist = dist.stack(gridpoint=("j", "i"))
        
        # Tiny tie-break penalties to sort dist, j , i
        # Gives consitent results and 0.5 rounds up on j and down on i
        if (dist.min("gridpoint") == 0.5).any():
            score = (
                dist
                - 1e-6 * dist["j"]
                - 1e-9 * dist["i"]
                )
        else:
            score = dist
        
        nearest = score.argmin("gridpoint")
        ji = score["gridpoint"].isel(gridpoint=nearest)        

        i_nn = ji["i"]
        j_nn = ji["j"]
        i_nn = i_nn.drop_vars("gridpoint")
        j_nn = j_nn.drop_vars("gridpoint")

        return i_nn, j_nn

    def _find_nearest_time(self, ds, profile, thresh=10):
        """
        Turn observation time into model time index

        Parameters
        ----------
        ds : xarray.Dataset
            Gridded ocean model dataset.
        profile : xarray.Dataset 
            observation profile dataset
        thresh : int 
            threshold in model timesteps for a profile being out of time bounds

        Return
        index: indicies of model in time
        """
        # Time difference in microsec
        time_delta = np.abs(ds.time - profile.time)

        # Find nearest and take first occurance (i.e. round down)
        nearest = time_delta.argmin("t")
        t_near = time_delta.isel(t=nearest)

        t_nn = t_near["t"]

        # Check for out of bounds
        n_profile = len(profile.coords['profile_id'])
        for p in range(n_profile):
            ps = profile.coords['profile_id'][p].to_numpy()
            if time_delta.sel(profile_id=ps).min() > (ds.time.isel(t=1) - ds.time.isel(t=0)):
                raise ValueError("Profile time is outside model time bounds.")
        
        return t_nn

    def _find_nearest_geoball(self, ds):
        """
        Assign geoball distance indexer with lat and lon.

        Parameters
        ----------
        ds : xarray.Dataset
            Gridded ocean model dataset.

        Return
        index: indicies of model in i an j
        """

        self.lat_name = 'lat'
        self.lon_name = 'lon'
        self.time_name = 'time'
        ds = (ds.assign_coords({
                self.lat_name: ds[self.lat_name], 
                self.lon_name: ds[self.lon_name],
                self.time_name: ds[self.time_name]}).set_xindex(
                (self.lat_name, self.lon_name), 
                NDPointIndex, 
                tree_adapter_cls=SklearnGeoBallTreeAdapter))

        return ds

    def _extract_locations_geoball(self, ds, profile):
        """
        Extract a model profile at the obs profile lat and lon.

        Parameters
        ----------
        ds : xarray.Dataset
            Gridded ocean model dataset.
        profile : xarray.Dataset observation profile dataset

        Return
        xarray.Dataset
            Model profile dataset
        """
        self.prof_lat_name = 'lat'
        self.prof_lon_name = 'lon'
        self.prof_time_name = 'time'
        ds_model_profile = ds.sel({
            self.time_name: profile[self.prof_time_name],
            self.lat_name: profile[self.prof_lat_name], 
            self.lon_name: profile[self.prof_lon_name]}, 
            method='nearest')

        ds_model_profile = ds_model_profile.assign_coords(profile_id=profile["profile_id"])
        ds_model_profile = ds_model_profile.reset_coords(['lat', 'lon', 'time'])
      
        return ds_model_profile


class RandomSampler(ObsSampler):
    """
    Class for randomly sampling gridded ocean model output analogously
    to an ocean observing platform (e.g., Argo floats).
    """
    def __init__(self,
                 error_kernels: list[ErrorKernel] | None = None,
                 n_samples: int | None = None,
                 n_samplers: int | None = None,
                 sample_frequency: float = 10.0,
                 n_samples_per_month: float | None = None,
                 source: str = "argo",
                 start_date: str | None = None,
                 end_date: str | None = None,
                 bbox: list[float] | None = None,
                 sampling_mask: str | None = None,
                 scale_by_sampling_mask: bool = True,
                 depth_max: float | None = None,
                 seed: int | None = None,
                 ):
        # -- Validate Inputs -- #
        if error_kernels is not None:
            if not isinstance(error_kernels, list):
                raise TypeError(
                    "`error_kernels` must be a list of ErrorKernel instances."
                )
            for n, kernel in enumerate(error_kernels):
                if not isinstance(kernel, ErrorKernel):
                    raise TypeError(f"`error_kernels[{n}]` must be an ErrorKernel.")

        # -- Initialise ObsSampler -- #
        super().__init__(error_kernels=error_kernels)

        # -- Validate Sample Count Inputs -- #
        if n_samples is not None and n_samplers is not None:
            raise ValueError("Specify either `n_samples` or `n_samplers`, not both.")
        if not isinstance(scale_by_sampling_mask, bool):
            raise TypeError("``scale_by_sampling_mask`` must be a bool.")
        self._scale_by_sampling_mask = scale_by_sampling_mask

        if n_samplers is not None:
            if isinstance(n_samplers, bool) or not isinstance(n_samplers, int) or n_samplers <= 0:
                raise ValueError("``n_samplers`` must be a positive int.")
            if n_samples_per_month is not None:
                if isinstance(n_samples_per_month, bool) or not isinstance(n_samples_per_month, (int, float)) or n_samples_per_month <= 0:
                    raise ValueError("``n_samples_per_month`` must be a positive number.")
                per_month = float(n_samples_per_month)
            else:
                if isinstance(sample_frequency, bool) or not isinstance(sample_frequency, (int, float)) or sample_frequency <= 0:
                    raise ValueError("``sample_frequency`` must be a positive number (days).")
                per_month = 30.0 / float(sample_frequency)
            self._n_samples = int(round(n_samplers * per_month))
            self._n_samplers = n_samplers
            self._sample_frequency = float(sample_frequency)
            self._n_samples_per_month = per_month
        else:
            if n_samples is None:
                n_samples = 100
            if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples <= 0:
                raise ValueError("``n_samples`` must be a positive int.")
            self._n_samples = n_samples
            self._n_samplers = None
            self._sample_frequency = None
            self._n_samples_per_month = None

        if not isinstance(source, str):
            raise TypeError("``source`` must be a str.")
        self._source = source

        if start_date is not None and not isinstance(start_date, str):
            raise TypeError("``start_date`` must be a string (YYYY-MM-DD) or None.")
        self._start_date = start_date

        if end_date is not None and not isinstance(end_date, str):
            raise TypeError("``end_date`` must be a string (YYYY-MM-DD) or None.")
        self._end_date = end_date

        if bbox is not None and not (isinstance(bbox, list) and len(bbox) == 4):
            raise TypeError("``bbox`` must be a list of length 4 (min_lon, min_lat, max_lon, max_lat) or None.")
        self._bbox = bbox

        if not isinstance(sampling_mask, str) and sampling_mask is not None:
            raise TypeError("``sampling_mask`` must be a string or None.")
        self._sampling_mask = sampling_mask

        if depth_max is not None:
            if isinstance(depth_max, bool) or not isinstance(depth_max, (int, float)):
                raise TypeError("``depth_max`` must be a float, int, or None.")
            if depth_max <= 0:
                raise ValueError("``depth_max`` must be strictly positive.")
        self._depth_max = float(depth_max) if depth_max is not None else None

        if not isinstance(seed, int) and seed is not None:
            raise TypeError("``seed`` must be an int or None.")
        self._rng = np.random.default_rng(seed=seed)
        if seed is None:
            logger.info(f"RandomSampler seed not specified, using default entropy to generate random profiles -> seed={self._rng.bit_generator.seed_seq.entropy}.")

    @classmethod
    def from_config(cls, config: dict) -> Self:
        """
        Parameters
        ----------
        config : dict
            Configuration dictionary containing input parameters from .toml
            configuration file.

        Returns
        -------
        Self
            Initialised ObsSampler instance.
        """
        # -- Verify Input -- #
        if not isinstance(config, dict):
            raise TypeError("config must be a dictionary.")

        # -- Collect ErrorKernel instances from configuration -- #
        error_kernels = get_error_kernels(config=config)

        # -- Instantiate RandomSampler from config dict -- #
        sampler_kwargs = config["sampling"].get("sampler_kwargs", None)
        if sampler_kwargs is None:
            raise ValueError(
                "Missing `sampler_kwargs` entry in [sampling] table of config .toml file."
            )

        n_samples = sampler_kwargs.get("n_samples", None)
        n_samplers = sampler_kwargs.get("n_samplers", None)
        sample_frequency = sampler_kwargs.get("sample_frequency", 10.0)
        n_samples_per_month = sampler_kwargs.get("n_samples_per_month", None)
        if n_samples is None and n_samplers is None:
            raise ValueError(
                "Missing `n_samples` or `n_samplers` entry in [sampling.sampler_kwargs] in config .toml file."
            )
        source = sampler_kwargs.get("source", None)
        if source is None:
            raise ValueError(
                "Missing `source` entry in [sampling.sampler_kwargs] in config .toml file. Options are: 'idealised' or 'argo'."
            )
        start_date = sampler_kwargs.get("start_date", None)
        if start_date is None:
            logger.info(
                "Missing `start_date` entry in [sampling.sampler_kwargs] in config .toml file -> default is None."
            )
        end_date = sampler_kwargs.get("end_date", None)
        if end_date is None:
            logger.info(
                "Missing `end_date` entry in [sampling.sampler_kwargs] in config .toml file -> default is None."
            )
        if sampler_kwargs.get("use_sampling_mask", False):
            sampling_mask = config["domain"].get("sampling_mask", None)
            if sampling_mask is None:
                raise ValueError(
                    "Missing `sampling_mask` entry in [domain] table of config .toml file."
                )
        else:
            sampling_mask = None

        scale_by_sampling_mask = sampler_kwargs.get("scale_by_sampling_mask", True)
        bbox = sampler_kwargs.get("bbox", None)
        depth_max = sampler_kwargs.get("depth_max", None)
        if depth_max is None:
            logger.info(
                "Missing `depth_max` entry in [sampling.sampler_kwargs] in config .toml file -> default is None."
            )
        seed = sampler_kwargs.get("seed", None)

        return cls(error_kernels=error_kernels or None,
                   n_samples=n_samples,
                   n_samplers=n_samplers,
                   sample_frequency=sample_frequency,
                   n_samples_per_month=n_samples_per_month,
                   source=source,
                   start_date=start_date,
                   end_date=end_date,
                   bbox=bbox,
                   sampling_mask=sampling_mask,
                   scale_by_sampling_mask=scale_by_sampling_mask,
                   depth_max=depth_max,
                   seed=seed,
                   )

    def collect_samples(
        self,
        ds_mdl: xr.Dataset,
        ds_prob: xr.Dataset = None
        ) -> xr.Dataset:
        """
        Parameters
        ----------
        ds_mdl : xarray.Dataset
            Gridded ocean model output dataset.
        ds_prob : xarray.Dataset
            Sample probability distribution.
            
        Returns
        -------
        xarray.Dataset
            Sampled synthetic observations dataset.
        """
        # -- Determine analysis times [YYYY-MM] from input times -- #
        t_monthly = xr.DataArray(np.unique(ds_mdl["time"].astype("datetime64[M]")), dims="time")
        m_monthly = t_monthly.dt.month
        analysis_freq = ds_mdl["time"].size == t_monthly.size

        if not analysis_freq:
            logger.info(
                f"--> Number of input time-steps ({ds_mdl['time'].size}) exceeds monthly analysis time-steps ({t_monthly.size}). Input time-steps within each monthly analysis period will be sampled uniformly."
                )

        # -- Determine effective monthly sample count -- #
        n_samples_eff = self._n_samples
        if self._scale_by_sampling_mask and self._sampling_mask is not None:
            if ds_prob is not None and "basin_fraction" in ds_prob:
                frac = float(ds_prob["basin_fraction"].item())
            else:
                wet0 = np.asarray(ds_mdl["mask"].isel(lev=0).values, dtype=bool)
                sm = np.asarray(ds_mdl[self._sampling_mask].values, dtype=bool)
                frac = float(np.count_nonzero(wet0 & sm)) / float(max(1, np.count_nonzero(wet0)))
            n_samples_eff = max(1, int(round(self._n_samples * frac)))
            logger.info(
                f"--> Scaling monthly sample count ({self._n_samples}) by sampling_mask '{self._sampling_mask}' fraction ({frac:.4f}) -> {n_samples_eff} profiles/month."
            )

        # -- Create empty (i,j,t) indices for sampled profiles -- #
        n_profiles = n_samples_eff * t_monthly.size
        prof_id = xr.DataArray(np.arange(n_profiles), dims="profile_id")
        i_index = xr.DataArray(np.zeros((n_profiles), dtype=int), dims="profile_id", coords={"profile_id": prof_id})
        j_index = xr.zeros_like(i_index)
        time_index = xr.zeros_like(i_index)
        analysis_index = xr.zeros_like(i_index)

        # -- Collect random samples from the ocean model grid -- #
        for t in range(t_monthly.size):
            # Define sample profile indices for target analysis month:
            nst = t * n_samples_eff
            nen = (t + 1) * n_samples_eff

            if ds_prob is not None:
                # Select probability distribution for analysis month:
                prob = ds_prob["probability"].sel({"month": m_monthly.isel(time=t)})
            else:
                # Use uniform probability distribution for idealised random sampling:
                prob = None

            # Collect (time) indices for randomly sampled profiles:
            if analysis_freq:
                # Assign all profiles time + analysis index of target analysis month:
                time_index.data[nst:nen] = t
            else:
                # Assign each profile random time index within the target month:
                t_inds = np.arange(ds_mdl["time"].size)
                t_mask = ds_mdl["time"].astype("datetime64[M]") == t_monthly.isel(time=t)
                # Use uniform random sampling with replacement within the target month:
                time_index.data[nst:nen] = self._rng.choice(a=t_inds[t_mask], size=n_samples_eff)

            # Assign all profiles analysis index of target month:
            analysis_index.data[nst:nen] = t

            # Collect (i,j) indices for randomly sampled profiles:
            i_index.data[nst:nen], j_index.data[nst:nen] = self._collect_random_sample(ds_mdl=ds_mdl,
                                                                                       n_samples=n_samples_eff,
                                                                                       rng=self._rng,
                                                                                       probability=prob
                                                                                       )

        logger.info("--> Completed: Collected ocean model grid indices for synthetic profiles.")

        # -- Extract model profiles at the sampled locations -- #
        ds_synth = _extract_locations_ij(ds_mdl=ds_mdl,
                                         i_index=i_index,
                                         j_index=j_index,
                                         time_index=time_index
                                         )

        # Add analysis time to synthetic observation dataset:
        ds_synth["analysis_time"] = t_monthly.isel(time=analysis_index)

        logger.info("--> Completed: Extracted synthetic profiles from ocean model dataset.")

        return ds_synth

    def apply_errors(self, ds_obs: xr.Dataset) -> xr.Dataset:
        """
        Parameters
        ----------
        ds_obs : xarray.Dataset
            Synthetic observations dataset.

        Returns
        -------
        xarray.Dataset
            Synthetic observations dataset with all error kernels
            applied in order.
        """
        # -- Apply each Error Kernel sequentially -- #
        if self._error_kernels is not None:
            for kernel in self._error_kernels:
                logger.debug(f"Applying ErrorKernel --> {repr(kernel)}")
                ds_obs = kernel.apply(ds_obs)
            logger.info(
                "--> Completed: Applied ErrorKernels to synthetic observations."
            )

        return ds_obs

    def sample(self, ds_mdl: xr.Dataset) -> xr.Dataset:
        """
        Perform sampling pipeline for chosen ocean observing platform.
        
        Parameters
        ----------
        ds_mdl : xarray.Dataset
            Gridded ocean model dataset.

        Returns
        -------
        xarray.Dataset
            Synthetic observations dataset with errors applied.
        """
        # -- Collect probability distribution for sampling -- #
        if self._source == "argo":
            ds_prob = _collect_obs_probability(ds_mdl=ds_mdl,
                                               start_date=self._start_date,
                                               end_date=self._end_date,
                                               sampling_mask=self._sampling_mask,
                                               bbox=self._bbox,
                                               )
            logger.info(
                "--> Completed: Collected probability distribution for historical Argo profile observations."
            )
        elif self._source == "idealised":
            ds_prob = None
            logger.info(
                "--> Completed: Using uniform probability distribution for idealised random sampling."
            )
        else:
            raise ValueError(
                "Invalid `source` value in [sampling] table of config .toml file. Options are: 'argo' or 'idealised'."
            )

        # -- Sample the gridded ocean model output -- #
        ds_obs = self.collect_samples(ds_mdl=ds_mdl, ds_prob=ds_prob)

        # -- Apply error kernels sequentially to the synthetic observations -- #
        ds_obs = self.apply_errors(ds_obs=ds_obs)

        # -- Mask synthetic observations below depth_max -- #
        depth_max = getattr(self, "_depth_max", None)
        if depth_max is not None:
            ds_obs = self._apply_depth_mask(ds_obs=ds_obs, depth_max=depth_max)

        return ds_obs

    def _collect_random_sample(
        self,
        ds_mdl: xr.Dataset,
        n_samples: int,
        rng: np.random.Generator,
        probability: xr.DataArray = None,
        ) -> tuple[np.ndarray, np.ndarray]:
        """
        Collect a random set of profiles in the model domain. 
        If probability is given take a semi-random set of profiles 
        in the model domain based on a probability distribution.
        
        Parameters
        ----------
        ds_mdl : xarray.Dataset
            Gridded ocean model dataset.
        n_samples : int 
            Number of samples desired.
        rng : np.random.Generator
            Random number generator for reproducibility.
        probability : xarray.DataArray
            Sampling probability distribution.

        Returns
        -------
        tuple
            (i, j) coordinates of synthetic profiles
        """
        # Define surface land-sea mask [0: land, 1: sea]:
        mask = ds_mdl["mask"].isel({"lev": 0})
                            
        if probability is None:
            # Create time-independent probability map neglecting land points:
            probability = xr.ones_like(mask).where(mask == 1).fillna(0)
            # Normalise probabilities (0-1):
            probability = probability / probability.sum()

        # Sample random indices using the probability distribution:
        flat_idx = rng.choice(mask.size, size=n_samples, p=probability.values.ravel())
        j_random, i_random = np.unravel_index(flat_idx, mask.shape)
        
        return i_random, j_random
