"""
basin_mask.py

Description: WOA-style ocean basin masking utilities for OceanOSSE kriging.

Created By: OceanOSSE Development Team (NOC, UK)
"""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
import xarray as xr
from scipy import ndimage
from sklearn.neighbors import BallTree

logger = logging.getLogger(__name__)

# 4-connectivity structure prevents diagonal corner-touching ocean cells from
# bleeding across narrow land barriers.
_FOUR_CONNECTED = np.array(
    [
        [0, 1, 0],
        [1, 1, 1],
        [0, 1, 0],
    ],
    dtype=np.int8,
)


def build_basin_mask(
    ds: xr.Dataset,
    mask_vars: Sequence[str],
) -> xr.DataArray:
    """
    Combine separate binary basin mask variables into a single integer mask.

    Each variable in ``mask_vars`` is assigned a sequential integer ID
    ``1, 2, ..., N``. Uncovered cells remain ``0`` (e.g., marginal/enclosed
    seas, which connected-component labeling will still separate).

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset containing the binary mask variables.
    mask_vars : sequence of str
        Ordered names of mutually exclusive binary mask variables in ``ds``.

    Returns
    -------
    xarray.DataArray
        Integer ``basin_mask`` DataArray with the same spatial dimensions as
        the input mask variables.
    """
    mask_list = list(mask_vars)
    if not mask_list:
        raise ValueError("``mask_vars`` must contain at least one variable name.")

    missing = [name for name in mask_list if name not in ds]
    if missing:
        raise KeyError(f"Basin mask variable(s) not found in dataset: {missing}")

    template = ds[mask_list[0]]
    dtype = np.int8 if len(mask_list) <= 127 else np.int16
    combined = np.zeros(template.shape, dtype=dtype)

    for idx, name in enumerate(mask_list, start=1):
        da = ds[name]
        if da.dims != template.dims or da.shape != template.shape:
            raise ValueError(
                f"Basin mask {name!r} has shape {da.shape} and dims {da.dims}, "
                f"expected {template.shape} and {template.dims}."
            )
        active = da.values > 0
        if np.any((combined > 0) & active):
            raise ValueError(
                f"Basin mask {name!r} overlaps with an earlier mask in {mask_list}."
            )
        combined[active] = idx

    return xr.DataArray(
        combined,
        dims=template.dims,
        coords={k: v for k, v in template.coords.items() if set(v.dims).issubset(template.dims)},
        name="basin_mask",
        attrs={
            "long_name": "Multi-basin integer mask",
            "flag_values": np.arange(1, len(mask_list) + 1, dtype=dtype),
            "flag_meanings": " ".join(mask_list),
        },
    )


def save_basin_mask(basin_mask: xr.DataArray, output_path: str) -> str:
    """Write a generated ``basin_mask`` DataArray to a NetCDF file."""
    ds_out = basin_mask.to_dataset(name="basin_mask")
    ds_out.to_netcdf(output_path)
    logger.info(f"Saved generated basin_mask to {output_path}")
    return output_path


def _merge_periodic_x_labels(labels_2d: np.ndarray) -> np.ndarray:
    """Merge connected-component labels that touch across the i=0 / i=-1 seam."""
    left = labels_2d[:, 0]
    right = labels_2d[:, -1]
    seam = (left > 0) & (right > 0) & (left != right)
    if not np.any(seam):
        return labels_2d

    max_label = int(labels_2d.max())
    parent = np.arange(max_label + 1, dtype=np.int32)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    for l_val, r_val in zip(left[seam].tolist(), right[seam].tolist()):
        rl, rr = _find(l_val), _find(r_val)
        if rl != rr:
            if rl < rr:
                parent[rr] = rl
            else:
                parent[rl] = rr

    for i in range(1, max_label + 1):
        parent[i] = _find(i)

    return parent[labels_2d]


def compute_basin_labels(
    mask_3d: np.ndarray,
    static_basin_mask: np.ndarray | None = None,
    connected_components: bool = True,
    periodic_x: bool = True,
) -> np.ndarray:
    """
    Precompute per-level integer basin labels for a 3D wet/dry ocean mask.

    Parameters
    ----------
    mask_3d : np.ndarray
        Boolean/binary 3D wet/dry mask of shape ``(n_lev, ny, nx)``.
    static_basin_mask : np.ndarray or None, optional
        Optional 2D ``(ny, nx)`` or 3D ``(n_lev, ny, nx)`` integer basin mask.
    connected_components : bool, optional
        If True (default), split disconnected ocean regions via 4-connected
        component labeling at each depth level.
    periodic_x : bool, optional
        If True (default), merge connected components across the ``i=0`` / ``i=-1``
        periodic boundary.

    Returns
    -------
    np.ndarray
        ``int32`` array of shape ``(n_lev, ny, nx)`` where ``0`` is land and
        ``1..B`` are distinct ocean basins.
    """
    wet_3d = np.asarray(mask_3d, dtype=bool)
    n_lev, ny, nx = wet_3d.shape
    labels_3d = np.zeros((n_lev, ny, nx), dtype=np.int32)

    if static_basin_mask is not None:
        static_arr = np.asarray(static_basin_mask, dtype=np.int32)
        if static_arr.ndim == 2:
            if static_arr.shape != (ny, nx):
                raise ValueError(
                    f"2D static_basin_mask shape {static_arr.shape} != {(ny, nx)}."
                )
        elif static_arr.ndim == 3:
            if static_arr.shape != (n_lev, ny, nx):
                raise ValueError(
                    f"3D static_basin_mask shape {static_arr.shape} != {(n_lev, ny, nx)}."
                )
        else:
            raise ValueError("static_basin_mask must be 2D or 3D.")
    else:
        static_arr = None

    prev_wet: np.ndarray | None = None
    prev_static: np.ndarray | None = None
    prev_labels: np.ndarray | None = None

    for k in range(n_lev):
        wet_k = wet_3d[k]
        static_k = (
            static_arr if (static_arr is None or static_arr.ndim == 2) else static_arr[k]
        )

        # Reuse previous level's labels when mask and static basin slice are identical.
        if (
            prev_wet is not None
            and np.array_equal(wet_k, prev_wet)
            and (
                static_k is prev_static
                or (
                    static_k is not None
                    and prev_static is not None
                    and np.array_equal(static_k, prev_static)
                )
            )
        ):
            labels_3d[k] = prev_labels
            continue

        if not np.any(wet_k):
            labels_k = np.zeros((ny, nx), dtype=np.int32)
        elif connected_components:
            cc_k, _ = ndimage.label(wet_k, structure=_FOUR_CONNECTED)
            cc_k = cc_k.astype(np.int32, copy=False)
            if periodic_x and nx > 1:
                cc_k = _merge_periodic_x_labels(cc_k)

            if static_k is not None:
                stride = int(cc_k.max()) + 1
                pair = static_k.astype(np.int64) * stride + cc_k
                _, compact = np.unique(pair[wet_k], return_inverse=True)
                labels_k = np.zeros((ny, nx), dtype=np.int32)
                labels_k[wet_k] = (compact + 1).astype(np.int32)
            else:
                labels_k = cc_k
        else:
            if static_k is not None:
                labels_k = np.zeros((ny, nx), dtype=np.int32)
                fallback_id = int(static_k.max()) + 1
                labels_k[wet_k] = np.where(static_k[wet_k] > 0, static_k[wet_k], fallback_id)
            else:
                labels_k = wet_k.astype(np.int32)

        labels_3d[k] = labels_k
        prev_wet = wet_k
        prev_static = static_k
        prev_labels = labels_k

    return labels_3d


def resolve_obs_grid_indices(
    ds_obs: xr.Dataset,
    ds_mdl: xr.Dataset,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return model grid ``(j, i)`` indices for each profile in ``ds_obs``.

    Uses ``ds_obs['j']`` and ``ds_obs['i']`` directly when available, and falls
    back to nearest-wet-cell lookup on ``ds_mdl`` otherwise.
    """
    if "j" in ds_obs and "i" in ds_obs:
        return (
            ds_obs["j"].values.astype(np.intp),
            ds_obs["i"].values.astype(np.intp),
        )

    wet_surface = np.asarray(ds_mdl["mask"].isel(lev=0).values, dtype=bool)
    wet_flat = np.flatnonzero(wet_surface.ravel())
    mdl_lat = ds_mdl["lat"].values.ravel()[wet_flat]
    mdl_lon = ds_mdl["lon"].values.ravel()[wet_flat]

    tree = BallTree(np.deg2rad(np.column_stack([mdl_lat, mdl_lon])), metric="haversine")
    obs_pts = np.column_stack([ds_obs["lat"].values, ds_obs["lon"].values])
    ind = tree.query(np.deg2rad(obs_pts), k=1, return_distance=False)[:, 0]

    j_idx, i_idx = np.unravel_index(wet_flat[ind], ds_mdl["lat"].shape)
    return j_idx.astype(np.intp), i_idx.astype(np.intp)
