"""
pipeline.py

Description: Pipeline functions for OceanOSSE package.

Created By: Ollie Tooth (oliver.tooth@noc.ac.uk)
"""

# -- Import Dependencies -- #
import logging

import xarray as xr

from OceanOSSE.gridding.regridder import (
    IDWRegridder,
    KrigingRegridder,
    MockRegridder,
    Regridder,
)
from OceanOSSE.io.dataloader import DataLoader, NetCDFDataLoader
from OceanOSSE.io.datawriter import DataWriter, NetCDFDataWriter
from OceanOSSE.sampling.sampler import (
    MockObsSampler,
    NearestNeighbourSampler,
    ObsSampler,
    RandomSampler,
)
from OceanOSSE.utils import import_class, load_config

logger = logging.getLogger(__name__)

# -- Registries -- #
_DATA_LOADER_REGISTRY: dict[str, type[DataLoader]] = {
    "NetCDF": NetCDFDataLoader,
}

_OBS_SAMPLER_REGISTRY: dict[str, type[ObsSampler]] = {
    "Test": MockObsSampler,
    "NearestNeighbour": NearestNeighbourSampler,
    "Random": RandomSampler,
}

_REGRIDDER_REGISTRY: dict[str, type[Regridder]] = {
    "Test": MockRegridder,
    "InverseDistanceWeighted": IDWRegridder,
    "Kriging": KrigingRegridder,
}

_DATA_WRITER_REGISTRY: dict[str, type[DataWriter]] = {
    "NetCDF": NetCDFDataWriter,
}


# -- Factory Functions -- #
def _create_DataLoader(config: dict, table: str = "inputs") -> DataLoader:
    """
    Instantiate a DataLoader from the specified table of the .toml configuration file.

    Options:
    - Built-in Registry:
        - name: "NetCDF" -> NetCDFDataLoader

    - Plugins:
        - Custom DataLoader imported from `module` and `name` specified in config.
    """
    # -- Validate Inputs -- #
    if not isinstance(config, dict):
        raise TypeError("``config`` must be a dictionary.")
    if not isinstance(table, str):
        raise TypeError("``table`` must be a string.")
    if table not in ["domain", "inputs", "climatology"]:
        raise ValueError("``table`` must be either 'domain', 'inputs' or 'climatology'.")

    # -- Instantiate DataLoader -- #
    # 1. Plugin DataLoader:
    if (config[table].get("module") is not None) and (config[table].get("name") is not None):
        # -- Import custom DataLoader class -- #
        data_loader = import_class(
            module=config[table]["module"], class_name=config[table]["name"], class_type=DataLoader
        )
        logger.info(
            f"Completed: Created DataLoader from Plugin: {config[table]['module']}.{config[table]['name']}"
        )

    # 2. Registry DataLoader:
    else:
        # -- Use DataLoader class from registry -- #
        format = config[table].get("format", "NetCDF")
        try:
            data_loader = _DATA_LOADER_REGISTRY[format]
        except KeyError as e:
            raise KeyError(
                f"DataLoader '{format}' not found in registry. Available options: {list(_DATA_LOADER_REGISTRY.keys())}"
            ) from e
        logger.info(
            f"Completed: Created DataLoader from Registry -> {format}: {data_loader.__name__}"
        )

    return data_loader.from_config(config=config, table=table)


def _create_ObsSampler(config: dict) -> ObsSampler:
    """
    Instantiate an ObsSampler from the `[sampling]` table of the .toml configuration file.

    Options:
    - Built-in Registry:
        - name: "Test" -> TestObsSampler

    - Plugins:
        - Custom ObsSampler imported from `module` and `name` specified in config.
    """
    # -- Validate Inputs -- #
    if not isinstance(config, dict):
        raise TypeError("``config`` must be a dictionary.")

    # -- Instantiate ObsSampler -- #
    sampling = config["sampling"]

    # 1. Plugin ObsSampler:
    if (sampling.get("module") is not None) and (sampling.get("name") is not None):
        # -- Import custom ObsSampler class -- #
        obs_sampler = import_class(
            module=sampling["module"],
            class_name=sampling["name"],
            class_type=ObsSampler,
        )
        logger.info(
            f"Completed: Created ObsSampler from Plugin: {sampling['module']}.{sampling['name']}"
        )

    # 2. Registry ObsSampler:
    else:
        # -- Use ObsSampler class from registry -- #
        name = sampling.get("name", "Test")
        try:
            obs_sampler = _OBS_SAMPLER_REGISTRY[name]
        except KeyError as e:
            raise KeyError(
                f"ObsSampler '{name}' not found in registry. Available options: {list(_OBS_SAMPLER_REGISTRY.keys())}"
            ) from e
        logger.info(
            f"Completed: Created ObsSampler from Registry -> {name}: {obs_sampler.__name__}"
        )

    return obs_sampler.from_config(config=config)


def _create_Regridder(config: dict) -> Regridder:
    """
    Instantiate a Regridder from the `[regridding]` table of the .toml configuration file.

    Options:
    - Built-in Registry:
        - name: "Test" -> TestRegridder

    - Plugins:
        - Custom Regridder imported from `module` and `name` specified in config.
    """
    # -- Validate Inputs -- #
    if not isinstance(config, dict):
        raise TypeError("``config`` must be a dictionary.")

    # -- Instantiate Regridder -- #
    regridding = config["regridding"]

    # 1. Plugin Regridder:
    if (regridding.get("module") is not None) and (regridding.get("name") is not None):
        # -- Import custom Regridder class -- #
        regridder = import_class(
            module=regridding["module"],
            class_name=regridding["name"],
            class_type=Regridder,
        )
        logger.info(
            f"Completed: Created Regridder from Plugin: {regridding['module']}.{regridding['name']}"
        )

    # 2. Registry Regridder:
    else:
        # -- Use Regridder class from registry -- #
        name = regridding.get("name", "Test")
        try:
            regridder = _REGRIDDER_REGISTRY[name]
        except KeyError as e:
            raise KeyError(
                f"Regridder '{name}' not found in registry. Available options: {list(_REGRIDDER_REGISTRY.keys())}"
            ) from e
        logger.info(
            f"Completed: Created Regridder from Registry -> {name}: {regridder.__name__}"
        )

    return regridder.from_config(config=config)


def _create_DataWriter(config: dict, output_type: str) -> DataWriter:
    """
    Instantiate a DataWriter from the `[outputs]` table of the .toml configuration file.

    Options:
    - Built-in Registry:
        - name: "netcdf" -> NetCDFDataWriter

    - Plugins:
        - Custom DataWriter imported from `module` and `name` specified in config.
    """
    # -- Validate Inputs -- #
    if not isinstance(config, dict):
        raise TypeError("``config`` must be a dictionary.")
    if not isinstance(output_type, str):
        raise TypeError("``output_type`` must be a string.")

    # -- Instantiate DataWriter -- #
    outputs = config["outputs"]

    # 1. Plugin DataWriter:
    if (outputs.get("module") is not None) and (outputs.get("name") is not None):
        # -- Import custom DataWriter class -- #
        data_writer = import_class(
            module=outputs["module"], class_name=outputs["name"], class_type=DataWriter
        )
        logger.info(
            f"Completed: Created DataWriter from Plugin: {outputs['module']}.{outputs['name']}"
        )

    # 2. Registry DataWriter:
    else:
        # -- Use DataWriter class from registry -- #
        format = outputs.get("format", "NetCDF")
        try:
            data_writer = _DATA_WRITER_REGISTRY[format]
        except KeyError as e:
            raise KeyError(
                f"DataWriter '{format}' not found in registry. Available options: {list(_DATA_WRITER_REGISTRY.keys())}"
            ) from e
        logger.info(
            f"Completed: Created DataWriter from Registry -> {format}: {data_writer.__name__}"
        )

    return data_writer.from_config(config=config, output_type=output_type)


# -- Define Pipeline Functions -- #
def run_pipeline(args: dict) -> None:
    """
    Run OceanOSSE pipeline using specified config .ini file.

    Pipeline Steps:
    1a. Instantiate DataLoader -> Load standardised ocean model dataset.
    1b. Compute or Load monthly climatology dataset.
    2. Instantiate ObsSampler -> Sample synthetic ocean observations from model dataset.
    3. Instantiate Regridder -> Regrid synthetic observations onto original model grid.
    4. Instantiate DataWriter -> Write output dataset to file.

    Parameters:
    -----------
    args : dict
        Command line arguments.
    """
    # === Inputs === #
    logger.info("==== Inputs ====")
    # Load config .toml file:
    config = load_config(config_path=args["config_file"])
    logger.info(f"Completed: Read & validated config file -> {args['config_file']}")

    # Load ocean model domain using DataLoader:
    data_loader = _create_DataLoader(config=config, table="domain")
    logger.info(f"In Progress: Loading ocean input model domain using DataLoader:\n {data_loader}")
    ds_domain = data_loader.load_data()
    logger.info("Completed: Loaded ocean model input domain dataset.")

    # Load ocean model dataset using DataLoader:
    data_loader = _create_DataLoader(config=config, table="inputs")
    logger.info(f"In Progress: Loading ocean input model dataset using DataLoader:\n {data_loader}...")
    ds_mdl = data_loader.load_data()
    logger.info("Completed: Loaded ocean model input dataset.")

    # Merge ocean model domain & variable datasets - conflicting values taken from input dataset:
    ds_mdl = xr.merge([ds_mdl, ds_domain], compat='override')
    # Assign month coordinate:
    ds_mdl = ds_mdl.assign_coords(month=ds_mdl['time'].dt.month)

    if config["climatology"].get("read_climatology", False):
        # Load monthly climatology from file:
        clim_loader = _create_DataLoader(config=config, table="climatology")
        logger.info(
            f"In Progress: Loading monthly climatology from file using DataLoader:\n {clim_loader}..."
        )
        ds_clim = clim_loader.load_data()
        logger.info("Completed: Loaded monthly climatology from file.")
    else:
        # Calculate monthly climatology from model dataset:
        logger.info(
            "In Progress: Calculating monthly climatology from model input dataset..."
        )
        ds_clim = data_loader.compute_monthly_climatology()
        logger.info("Completed: Calculated monthly climatology from model input dataset.")
        clim_writer = _create_DataWriter(config=config, output_type="climatology")
        logger.info(
            f"In Progress: Writing monthly climatology to file using DataWriter:\n {clim_writer}..."
        )
        clim_output_filepath = clim_writer.write_data(ds=ds_clim)
        logger.info(f"Completed: Written monthly climatology to file: {clim_output_filepath}")

    # Broadcast monthly climatology to ocean model timeseries:
    ds_clim = ds_clim.sel(month=ds_mdl["month"])
    # Add climatology & anomaly variables to ocean model dataset:
    for var in config["inputs"]["variables"].keys():
        ds_mdl[f"{var}_climatology"] = ds_clim[var]
        ds_mdl[f"{var}_anom"] = ds_mdl[var] - ds_clim[var]

    # === Sampling === #
    logger.info("==== Sampling ====")
    # Sample synthetic ocean observations using ObsSampler:
    obs_sampler = _create_ObsSampler(config=config)
    logger.info(
        f"In Progress: Sampling synthetic ocean observations using ObsSampler:\n {obs_sampler}..."
    )
    ds_obs = obs_sampler.sample(ds_mdl=ds_mdl)
    # Write sampled observations to file using DataWriter:
    if config["sampling"].get("write_samples", False):
        samples_writer = _create_DataWriter(config=config, output_type="samples")
        logger.info(
            f"In Progress: Writing sampled observations to file using DataWriter:\n {samples_writer}..."
        )
        samples_output_filepath = samples_writer.write_data(ds=ds_obs)
        logger.info(f"Completed: Written sampled observations to file: {samples_output_filepath}")

    # === Regridding === #
    logger.info("==== Regridding ====")
    # Regrid synthetic ocean observations using Regridder:
    regridder = _create_Regridder(config=config)
    logger.info(
        f"In Progress: Regridding synthetic ocean observations using Regridder:\n {regridder}..."
    )
    ds_regridded = regridder.regrid(ds_obs=ds_obs, ds_mdl=ds_mdl)

    # === Outputs === #
    logger.info("==== Outputs ====")
    # Write output dataset to file using DataWriter:
    data_writer = _create_DataWriter(config=config, output_type="analysis")
    logger.info(f"In Progress: Writing output dataset to file using DataWriter:\n {data_writer}...")
    output_filepath = data_writer.write_data(ds=ds_regridded)
    logger.info(f"Completed: Written output dataset to file: {output_filepath}")
    # Close all files:
    for ds in [ds_domain, ds_mdl, ds_obs, ds_regridded, ds_clim]:
        ds.close()
    logger.info("--> Completed: Closed all dataset files.")


def describe_pipeline(args: dict) -> str:
    """
    Describe & validate OceanOSSE pipeline using config.

    Parameters:
    -----------
    args : dict
        Command line arguments.

    Returns:
    --------
    str
        Description of OceanOSSE pipeline.
    """
    # === Inputs === #
    logger.info("==== Inputs ====")
    # Load config .toml file:
    config = load_config(config_path=args["config_file"])
    logger.info(f"Completed: Read & validated config file -> {args['config_file']}")

    # Load ocean model dataset using DataLoader:
    data_loader = _create_DataLoader(config=config, table="domain")
    logger.info("Action: Load ocean model domain using...")
    logger.info(f"* DataLoader   :\n {data_loader}")

    # Load ocean model dataset using DataLoader:
    data_loader = _create_DataLoader(config=config, table="inputs")
    logger.info("Action: Load ocean model dataset using...")
    logger.info(f"* DataLoader   :\n {data_loader}")

    if config["climatology"].get("read_climatology", False):
        # Calculate monthly climatology from model dataset:
        logger.info("Action: Calculate monthly climatology from model input dataset using...")
        logger.info(f"* DataLoader   :\n {data_loader}")
    else:
        # Load monthly climatology from file:
        clim_loader = _create_DataLoader(config=config, table="climatology")
        logger.info("Action: Load monthly climatology from file using...")
        logger.info(f"* DataLoader   :\n {clim_loader}")

    # === Sampling === #
    logger.info("==== Sampling ====")
    # Sample synthetic ocean observations using ObsSampler:
    obs_sampler = _create_ObsSampler(config=config)
    logger.info("Action: Sample synthetic ocean observations using...")
    logger.info(f"* ObsSampler   :\n {obs_sampler}")

    # === Regridding === #
    logger.info("==== Regridding ====")
    # Regrid synthetic ocean observations using Regridder:
    regridder = _create_Regridder(config=config)
    logger.info("Action: Regrid synthetic ocean observations using...")
    logger.info(f"* Regridder   :\n {regridder}")

    # === Outputs === #
    logger.info("==== Outputs ====")
    # Write output dataset to file using DataWriter:
    data_writer = _create_DataWriter(config=config)
    logger.info("Action: Write output dataset to file using...")
    logger.info(f"* DataWriter   :\n {data_writer}")
    # Define output filepath:
    outputs = config["outputs"]
    if outputs["format"] == "netcdf":
        extension = "nc"
    else:
        extension = "zarr"
    logger.info(
        f"* Output File = {outputs['output_dir']}/{outputs['output_name']}_YYYY-MM_YYYY-MM.{extension}"
    )
