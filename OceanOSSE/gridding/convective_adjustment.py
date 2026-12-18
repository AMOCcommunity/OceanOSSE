import multiprocessing
import os

import gsw
import numpy as np
import xarray as xr

# Direct C ufunc avoids per-call Python wrapper overhead on validated float64 inputs.
_rho_ufunc = getattr(getattr(gsw, "_gsw_ufuncs", None), "rho", gsw.density.rho)

# Module-level read-only buffer references shared copy-on-write across forked workers.
_FORK_ARRAYS: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None


# -- Utility Functions -- #
def _convective_adjustment(
    SA: np.ndarray,
    CT: np.ndarray,
    p: np.ndarray,
    h: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fully convectively mix an unstable water column.

    Parameters
    ----------
    SA : np.ndarray
        Absolute Salinity
    CT : np.ndarray
        Conservative Temperature
    p : np.ndarray
        Pressure (dbar)
    h : np.ndarray
        Grid cell thickness

    Returns
    -------
    SA_new : np.ndarray
        Adjusted Absolute Salinity
    CT_new : np.ndarray
        Adjusted Conservative Temperature
    """
    SA = np.asarray(SA, dtype=np.float64)
    CT = np.asarray(CT, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)

    SA_out = np.full_like(SA, np.nan)
    CT_out = np.full_like(CT, np.nan)

    # Find valid ocean points
    nwet = np.count_nonzero(np.isfinite(SA))

    SA = SA[:nwet]
    CT = CT[:nwet]
    p = p[:nwet]
    h = h[:nwet]

    assert SA.ndim == 1
    assert CT.ndim == 1
    assert p.ndim == 1
    assert h.ndim == 1

    # 1. FAST PATH: Check if the column is already stable in one go
    if nwet >= 2:
        rho_upper = _rho_ufunc(SA[:-1], CT[:-1], p[1:])
        rho_lower = _rho_ufunc(SA[1:], CT[1:], p[1:])
        if np.all(rho_upper <= rho_lower):
            SA_out[:nwet] = SA
            CT_out[:nwet] = CT
            return SA_out, CT_out

    # 2. SLOW PATH: Run stack-based merging algorithm (optimized)
    stack_top = []
    stack_bottom = []
    stack_h = []
    stack_heat = []
    stack_salt = []

    for k in range(nwet):
        stack_top.append(k)
        stack_bottom.append(k)
        stack_h.append(h[k])
        stack_heat.append(CT[k] * h[k])
        stack_salt.append(SA[k] * h[k])

        while len(stack_top) >= 2:
            top_lower = stack_top[-1]
            h_lower = stack_h[-1]
            heat_lower = stack_heat[-1]
            salt_lower = stack_salt[-1]

            h_upper = stack_h[-2]
            heat_upper = stack_heat[-2]
            salt_upper = stack_salt[-2]

            p_interface = float(p[top_lower])
            rho_upper = _rho_ufunc(salt_upper / h_upper, heat_upper / h_upper, p_interface)
            rho_lower = _rho_ufunc(salt_lower / h_lower, heat_lower / h_lower, p_interface)

            if rho_upper <= rho_lower:
                break

            # Merge: upper gets the values
            stack_bottom[-2] = stack_bottom[-1]
            stack_h[-2] = h_upper + h_lower
            stack_heat[-2] = heat_upper + heat_lower
            stack_salt[-2] = salt_upper + salt_lower

            # Pop lower
            stack_top.pop()
            stack_bottom.pop()
            stack_h.pop()
            stack_heat.pop()
            stack_salt.pop()

    SA_new = np.empty_like(SA)
    CT_new = np.empty_like(CT)

    for i in range(len(stack_top)):
        top = stack_top[i]
        bottom = stack_bottom[i]
        SA_mix = stack_salt[i] / stack_h[i]
        CT_mix = stack_heat[i] / stack_h[i]

        SA_new[top : bottom + 1] = SA_mix
        CT_new[top : bottom + 1] = CT_mix

    SA_out[:nwet] = SA_new
    CT_out[:nwet] = CT_new

    return SA_out, CT_out


def _adjust_column_chunk(
    col_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Worker function to convectively adjust a chunk of unstable columns."""
    sa_2d, ct_2d, p_2d, h_2d = _FORK_ARRAYS
    n_lev = sa_2d.shape[1]
    sa_chunk = np.empty((col_indices.size, n_lev), dtype=sa_2d.dtype)
    ct_chunk = np.empty((col_indices.size, n_lev), dtype=ct_2d.dtype)
    for pos, col_idx in enumerate(col_indices):
        sa_c, ct_c = _convective_adjustment(
            sa_2d[col_idx], ct_2d[col_idx], p_2d[col_idx], h_2d[col_idx]
        )
        sa_chunk[pos] = sa_c.astype(sa_2d.dtype, copy=False)
        ct_chunk[pos] = ct_c.astype(ct_2d.dtype, copy=False)
    return col_indices, sa_chunk, ct_chunk


def _convective_adjustment_batch(
    SA: np.ndarray,
    CT: np.ndarray,
    p: np.ndarray,
    h: np.ndarray,
    batch_size: int = 250_000,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Batch-vectorized convective adjustment over ``(..., lev)`` arrays.

    Performs a single C-level ``gsw._gsw_ufuncs.rho`` stability check per batch
    of wet columns and only invokes ``_convective_adjustment`` on columns with
    static density inversions (parallelized across forked workers on Linux when
    multiple CPUs are available).
    """
    global _FORK_ARRAYS

    SA_arr = np.asarray(SA)
    CT_arr = np.asarray(CT)
    orig_shape = SA_arr.shape
    n_lev = orig_shape[-1]

    SA_out = SA_arr.copy()
    CT_out = CT_arr.copy()
    if n_lev < 2:
        return SA_out, CT_out

    n_cols = int(np.prod(orig_shape[:-1])) if len(orig_shape) > 1 else 1
    if n_cols == 0:
        return SA_out, CT_out

    SA_2d = SA_arr.reshape(n_cols, n_lev)
    CT_2d = CT_arr.reshape(n_cols, n_lev)
    p_2d = np.broadcast_to(np.asarray(p), orig_shape).reshape(n_cols, n_lev)
    h_2d = np.broadcast_to(np.asarray(h), orig_shape).reshape(n_cols, n_lev)
    SA_out_2d = SA_out.reshape(n_cols, n_lev)
    CT_out_2d = CT_out.reshape(n_cols, n_lev)

    finite_2d = np.isfinite(SA_2d) & np.isfinite(CT_2d) & np.isfinite(p_2d) & np.isfinite(h_2d)
    pair_wet = finite_2d[:, :-1] & finite_2d[:, 1:]
    wet_cols = np.flatnonzero(np.any(pair_wet, axis=1))

    unstable_parts = []
    for start in range(0, wet_cols.size, batch_size):
        b = wet_cols[start : start + batch_size]
        rho_upper = _rho_ufunc(SA_2d[b, :-1], CT_2d[b, :-1], p_2d[b, 1:])
        rho_lower = _rho_ufunc(SA_2d[b, 1:], CT_2d[b, 1:], p_2d[b, 1:])
        unstable = np.any((rho_upper > rho_lower) & pair_wet[b], axis=1)
        if np.any(unstable):
            unstable_parts.append(b[unstable])

    if not unstable_parts:
        return SA_out, CT_out

    unstable_cols = np.concatenate(unstable_parts)
    n_workers = min(int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)), 32)
    use_fork = (
        n_workers > 1
        and unstable_cols.size >= 10_000
        and "fork" in multiprocessing.get_all_start_methods()
        and multiprocessing.current_process().name == "MainProcess"
    )

    if use_fork:
        chunks = [c for c in np.array_split(unstable_cols, n_workers) if c.size > 0]
        _FORK_ARRAYS = (SA_2d, CT_2d, p_2d, h_2d)
        try:
            ctx = multiprocessing.get_context("fork")
            with ctx.Pool(processes=len(chunks)) as pool:
                for col_indices, sa_chunk, ct_chunk in pool.map(_adjust_column_chunk, chunks):
                    SA_out_2d[col_indices] = sa_chunk
                    CT_out_2d[col_indices] = ct_chunk
        finally:
            _FORK_ARRAYS = None
    else:
        for col_idx in unstable_cols:
            sa_c, ct_c = _convective_adjustment(
                SA_2d[col_idx], CT_2d[col_idx], p_2d[col_idx], h_2d[col_idx]
            )
            SA_out_2d[col_idx] = sa_c.astype(SA_out_2d.dtype, copy=False)
            CT_out_2d[col_idx] = ct_c.astype(CT_out_2d.dtype, copy=False)

    return SA_out, CT_out


# -- Public Functions -- #
def apply_convective_adjustment(
    SA: xr.DataArray,
    CT: xr.DataArray,
    p: xr.DataArray,
    h: xr.DataArray,
    dim="lev",
    ) -> tuple[xr.DataArray, xr.DataArray]:
    """
    Apply convective adjustment along a specified depth dimension (`dim`).

    Parameters
    ----------
    SA : xarray.DataArray
        Absolute Salinity
    CT : xarray.DataArray
        Conservative Temperature
    p : xarray.DataArray
        Pressure (dbar)
    h : xarray.DataArray
        Grid cell thickness
    dim : str, optional
        Name of the depth dimension (default is "lev")

    Returns
    -------
    SA_out : xarray.DataArray
        Adjusted Absolute Salinity
    CT_out : xarray.DataArray
        Adjusted Conservative Temperature
    """
    SA_out, CT_out = xr.apply_ufunc(
        _convective_adjustment_batch,
        SA,
        CT,
        p,
        h,
        input_core_dims=[[dim], [dim], [dim], [dim]],
        output_core_dims=[[dim], [dim]],
        dask="parallelized",
        vectorize=False,
        output_dtypes=[SA.dtype, CT.dtype],
    )

    return SA_out.transpose(*SA.dims), CT_out.transpose(*CT.dims)