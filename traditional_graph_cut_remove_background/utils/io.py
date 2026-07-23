"""
Point Cloud Data (PCD) file I/O utilities.

Provides `read_pcd` to load a PCD file into a NumPy array.
Supports ASCII, binary, binary_big_endian, and binary_compressed formats.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

# Type mapping: PCD type char -> numpy dtype
_TYPE_MAP = {
    "I": np.int32,  # signed int32
    "U": np.uint32,  # unsigned int32
    "F": np.float32,  # float
}


def _parse_header(path: str) -> dict:
    """Read and parse the ASCII header of a PCD file.

    Returns a dict with keys: version, fields, size, type, count, width,
    height, viewpoint, points, data (data format).
    """
    header: dict = {}
    with open(path, "rb") as f:
        while True:
            line = f.readline()
            if not line:
                break
            # Strip trailing whitespace/newline
            raw = line.rstrip(b"\n\r").decode("ascii", errors="replace").strip()
            if not raw:
                continue
            parts = raw.split(None, 1)  # split on first whitespace
            key = parts[0].upper()
            if key == "DATA":
                header["data"] = parts[1].strip() if len(parts) > 1 else "ascii"
                # DATA is the last header line; record file position for payload
                header["_payload_offset"] = f.tell()
                break
            elif key in ("VERSION", "FIELDS", "SIZE", "TYPE", "COUNT",
                         "WIDTH", "HEIGHT", "VIEWPOINT", "POINTS"):
                val = parts[1].strip() if len(parts) > 1 else ""
                header[key.lower()] = val
            # Silently skip unknown keys (comments, etc.)
    return header


def _dtype_from_header(header: dict) -> np.dtype:
    """Build a structured numpy dtype from the PCD header field specs."""
    fields = header.get("fields", "").split()
    sizes = [int(s) for s in header.get("size", "").split()]
    types = header.get("type", "").split()
    counts = [int(c) for c in header.get("count", "1").split()]

    # Default count to 1 if missing or short
    while len(counts) < len(fields):
        counts.append(1)

    dtype_fields = []
    for i, name in enumerate(fields):
        base_type = _TYPE_MAP.get(types[i].upper(), np.float32)
        size = sizes[i] if i < len(sizes) else 4
        cnt = counts[i] if i < len(counts) else 1

        if cnt == 1:
            dtype_fields.append((name, base_type))
        else:
            dtype_fields.append((name, base_type, (cnt,)))
    return np.dtype(dtype_fields)


def _lzf_decompress(data: bytes, expected_size: int) -> bytes:
    """Decompress the LZF payload used by PCD binary_compressed files."""
    output = bytearray(expected_size)
    in_pos = 0
    out_pos = 0
    data_len = len(data)

    while in_pos < data_len:
        ctrl = data[in_pos]
        in_pos += 1

        if ctrl < 32:
            length = ctrl + 1
            output[out_pos:out_pos + length] = data[in_pos:in_pos + length]
            in_pos += length
            out_pos += length
            continue

        length = ctrl >> 5
        ref_offset = (ctrl & 0x1F) << 8
        if length == 7:
            length += data[in_pos]
            in_pos += 1
        ref_offset += data[in_pos]
        in_pos += 1

        ref_pos = out_pos - ref_offset - 1
        length += 2
        for _ in range(length):
            output[out_pos] = output[ref_pos]
            out_pos += 1
            ref_pos += 1

    if out_pos != expected_size:
        raise ValueError(
            f"LZF decompressed size mismatch: expected {expected_size}, got {out_pos}."
        )

    return bytes(output)


def _read_binary_compressed(f, dtype: np.dtype, n_points: int, path: str) -> np.ndarray:
    """Read a PCD binary_compressed payload from the current file position."""
    sizes = f.read(8)
    if len(sizes) != 8:
        raise ValueError(f"Missing binary_compressed size header: {path}")

    compressed_size = int(np.frombuffer(sizes[:4], dtype="<u4", count=1)[0])
    uncompressed_size = int(np.frombuffer(sizes[4:], dtype="<u4", count=1)[0])
    compressed = f.read(compressed_size)
    if len(compressed) != compressed_size:
        raise ValueError(
            f"Truncated compressed PCD data: expected {compressed_size} bytes, "
            f"got {len(compressed)}."
        )

    raw = _lzf_decompress(compressed, uncompressed_size)
    expected_size = n_points * dtype.itemsize
    if len(raw) != expected_size:
        raise ValueError(
            f"Unexpected uncompressed PCD size: expected {expected_size} bytes, "
            f"got {len(raw)}."
        )

    arr = np.empty(n_points, dtype=dtype)
    field_offset = 0
    for name in dtype.names:
        field_dtype = dtype.fields[name][0]
        block_size = n_points * field_dtype.itemsize
        block = raw[field_offset:field_offset + block_size]
        arr[name] = np.frombuffer(block, dtype=field_dtype, count=n_points)
        field_offset += block_size

    return arr


def save_pixel(arr: np.ndarray, path: str, pixel_size: float = 2.5) -> None:
    """Save a pixel array ``[x, y, value]`` as a grayscale PNG image.

    The ``(x, y)`` coordinates (multiples of *pixel_size* on a regular grid)
    determine the pixel positions in the image.  The y-axis is flipped so that
    larger ``y`` values appear at the top of the image (top-down view).

    Parameters
    ----------
    arr : np.ndarray
        Array of shape ``(M, 3)`` where columns are ``[x, y, value]``.
        ``x`` and ``y`` must lie on a regular grid with spacing *pixel_size*.
    path : str
        Output ``.png`` file path.
    pixel_size : float
        Grid spacing used to convert coordinates to pixel indices
        (default ``2.5`` mm).
    """

    x = arr[:, 0]
    y = arr[:, 1]
    v = arr[:, 2]

    # Convert to integer grid indices
    col = np.round(x / pixel_size).astype(np.int64)
    row = np.round(y / pixel_size).astype(np.int64)

    c_min, c_max = col.min(), col.max()
    r_min, r_max = row.min(), row.max()

    width = int(c_max - c_min + 1)
    height = int(r_max - r_min + 1)

    # Fill image: y is flipped so largest y -> row 0 (top of image)
    img = np.full((height, width), np.nan, dtype=np.float64)
    img[r_max - row, col - c_min] = v

    # NaN / no-data → 0, ≤ 0 → 0, > 255 → 255 (clamp, no normalisation)
    img = np.nan_to_num(img, nan=0.0)
    out = np.clip(img, 0, 255).astype(np.uint8)

    Image.fromarray(out, mode="L").save(path)


def read_pcd(path: str) -> np.ndarray:
    """Read a PCD file and return the point cloud as a structured NumPy array.

    The returned array has one element per point, with named fields matching
    the PCD header (e.g. ``x``, ``y``, ``z``, ``intensity``).

    Parameters
    ----------
    path : str
        Path to the ``.pcd`` file.

    Returns
    -------
    np.ndarray
        Structured array of shape ``(N,)`` where ``N`` = number of points.
        Each element is a record with the fields declared in the PCD header.

    Raises
    ------
    ValueError
        If the file format is unsupported (e.g. unknown data type, corrupt
        header, mismatched field count).
    FileNotFoundError
        If ``path`` does not exist.
    """
    header = _parse_header(path)
    dtype = _dtype_from_header(header)
    n_points = int(header.get("points", 0))
    data_fmt = header.get("data", "ascii").lower()

    if n_points == 0:
        return np.empty(0, dtype=dtype)

    offset = header.get("_payload_offset", 0)

    with open(path, "rb") as f:
        f.seek(offset)

        if data_fmt == "ascii":
            # ASCII: one point per line, space-separated values
            raw = f.read().decode("ascii", errors="replace")
            lines = raw.strip().splitlines()
            # Build flat float buffer, then reshape into the structured dtype
            values = np.fromstring(
                " ".join(line.strip() for line in lines), sep=" ", dtype=np.float64
            )
            n_fields = len(dtype.names)
            values = values.reshape(-1, n_fields).astype(
                [dtype[name] for name in dtype.names]
            )
            arr = np.zeros(len(values), dtype=dtype)
            for i, name in enumerate(dtype.names):
                arr[name] = values[:, i]
            return arr

        elif data_fmt == "binary_compressed":
            return _read_binary_compressed(f, dtype, n_points, path)
        elif data_fmt == "binary":
            # Little-endian binary
            byte_order = "<"
        elif data_fmt == "binary_big_endian":
            byte_order = ">"
        else:
            raise ValueError(
                f"Unsupported PCD data format: '{data_fmt}'. "
                "Expected 'ascii', 'binary', 'binary_big_endian', "
                "or 'binary_compressed'."
            )

        # Binary path: build a dtype with the correct byte order
        le_dtype = np.dtype(dtype.descr)  # native-endian copy
        if le_dtype.itemsize != dtype.itemsize:
            le_dtype = dtype
        # Force byte order
        be_dtype = le_dtype.newbyteorder(byte_order)

        expected_bytes = n_points * be_dtype.itemsize
        data_bytes = f.read(expected_bytes)
        if len(data_bytes) < expected_bytes:
            raise ValueError(
                f"Truncated PCD binary data: expected {expected_bytes} bytes, "
                f"got {len(data_bytes)}."
            )

        arr = np.frombuffer(data_bytes, dtype=be_dtype).copy()
        # Convert back to native byte order for consistent usage
        arr = arr.astype(arr.dtype.newbyteorder("="))
        return arr
