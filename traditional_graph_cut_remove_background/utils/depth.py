"""
Depth map generation from point cloud data.

Provides :func:`pointcloud_to_depth` which converts a point cloud to a pixel grid
in the XY plane at a configurable resolution, recording the maximum Z per cell as depth.
"""

from __future__ import annotations

import numpy as np


def pointcloud_to_depth(arr: np.ndarray, pixel_size: float = 2.5) -> np.ndarray:
    """Convert a point cloud to a depth map by XY pixelation.

    For each point, ``x`` and ``y`` are discretised to the nearest multiple of
    *pixel_size* (…, -*v*, 0.0, +*v*, …).  Every unique ``(x, y)`` pair
    defines a *pixel_size* × *pixel_size* cell centred at that coordinate;
    the **depth** of the cell is the **maximum Z** among all points falling
    into it.

    Parameters
    ----------
    arr : np.ndarray
        Structured array with fields ``'x'``, ``'y'``, ``'z'`` — typically
        returned by :func:`utils.io.read_pcd`.
    pixel_size : float
        Grid spacing in millimetres (default ``2.5``).  Both x and y are
        rounded to the nearest multiple of this value.

    Returns
    -------
    np.ndarray
        Array of shape ``(M, 3)`` with columns ``[x, y, depth]``, one row per
        non-empty pixel cell.  ``x`` and ``y`` are the cell-centre coordinates
        (multiples of *pixel_size*); ``depth`` is the max Z in that cell.
        Rows are sorted by ``x`` then ``y``.

    Notes
    -----
    - Empty pixel cells (containing zero points) do **not** appear in the
      output.
    - The ``depth`` value will be NaN only if the original Z contained NaN;
      otherwise it is always a finite float.
    """
    if arr.shape[0] == 0:
        return np.empty((0, 3), dtype=np.float64)

    x = arr["x"]
    y = arr["y"]
    z = arr["z"]

    # Discretise to the nearest pixel_size grid
    x_pix = np.round(x / pixel_size) * pixel_size
    y_pix = np.round(y / pixel_size) * pixel_size

    # Build (x, y) key pairs for grouping
    key_dtype = np.dtype([("x", x_pix.dtype), ("y", y_pix.dtype)])
    keys = np.empty(arr.shape[0], dtype=key_dtype)
    keys["x"] = x_pix
    keys["y"] = y_pix

    # Unique keys + inverse mapping (which point belongs to which group)
    unique_keys, inverse = np.unique(keys, return_inverse=True)

    # Per-group max Z via vectorised scatter-max
    depth = np.full(len(unique_keys), -np.inf)
    np.maximum.at(depth, inverse, z)

    # Compose output: [x, y, depth]
    result = np.column_stack([unique_keys["x"], unique_keys["y"], depth])
    return result
