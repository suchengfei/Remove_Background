#!/usr/bin/env python3
"""
Graph cut segmentation for ``diff_*.png`` images.

For each input PNG:

1. Randomly sample **100 foreground seeds** (pixel value > 5) and
   **100 background seeds** (pixel value ≤ 3).
2. Build a 4-connected grid graph where the edge weight between neighbouring
   pixels is
   ``w = max(d₀ - |vᵢ - vⱼ|, 0) / d₀``,  with ``d₀ = 5``.
3. Run min-cut / max-flow to separate foreground from background.
4. Save the binary mask as ``mask_<input>.png``.

Large images are downsampled so that the graph never exceeds 100 000 nodes.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEPTH_THRESHOLD: float = 5.0
D0: float = 10.0          # edge-weight denominator / threshold
N_SEEDS: int = 200       # seeds per class
MAX_PIXELS: int = 100_000  # graph-size cap — downscale if larger


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _downscale(img: np.ndarray,
               max_pixels: int) -> tuple[np.ndarray, float]:
    """Downscale *img* so that pixel count ≤ *max_pixels*.

    Returns (downscaled array, scale factor).  *scale* = 1.0 if no
    downscaling was needed.
    """
    h, w = img.shape
    if h * w <= max_pixels:
        return img, 1.0
    ratio = np.sqrt(max_pixels / float(h * w))
    nh = max(1, int(round(h * ratio)))
    nw = max(1, int(round(w * ratio)))
    pil = Image.fromarray(img)
    small = np.array(pil.resize((nw, nh), Image.NEAREST))
    return small, float(nh) / float(h)


def _upscale(mask: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    """Resize a binary mask (0/1) to *target_shape* (H, W)."""
    pil = Image.fromarray((mask * 255).astype(np.uint8))
    big = np.array(
        pil.resize((target_shape[1], target_shape[0]), Image.NEAREST)
    )
    return (big > 127).astype(np.uint8)


# ---------------------------------------------------------------------------
# Core segmentation
# ---------------------------------------------------------------------------

def segment_image(
    img_path: str,
    output_path: str,
    *,
    d0: float = D0,
    n_seeds: int = N_SEEDS,
    max_pixels: int = MAX_PIXELS,
    seed: int | None = 0,
) -> np.ndarray:
    """Run graph‑cut segmentation on a single ``diff_*.png`` image.

    Parameters
    ----------
    img_path
        Path to the input grayscale PNG.
    output_path
        Path where the binary mask (foreground = 255) is saved.
    d0
        Edge‑weight constant ``d₀``.
    n_seeds
        Number of seed pixels sampled for each class.
    max_pixels
        If the image has more pixels than this, it is downscaled before
        building the graph.
    seed
        Random seed for reproducible sampling.

    Returns
    -------
    mask
        The binary foreground mask (uint8, values 0 or 255) at the
        **original** image resolution.
    """
    rng = np.random.default_rng(seed)

    # ── load ──────────────────────────────────────────────────────────
    img = np.array(Image.open(img_path))
    if img.ndim == 3:
        img = img[..., 0]  # take first channel
    orig_shape = img.shape

    # ── downscale if needed ───────────────────────────────────────────
    img_small, scale = _downscale(img, max_pixels)
    h, w = img_small.shape

    # ── seed pixels ───────────────────────────────────────────────────
    fg_mask = img_small > DEPTH_THRESHOLD
    bg_mask = img_small <= DEPTH_THRESHOLD

    fg_coords = np.argwhere(fg_mask)   # (y, x)
    bg_coords = np.argwhere(bg_mask)

    if len(fg_coords) == 0:
        raise ValueError(f"No foreground seeds (pixel > 5) found in {img_path}")
    if len(bg_coords) == 0:
        raise ValueError(f"No background seeds (pixel ≤ 3) found in {img_path}")

    sel_fg = rng.choice(len(fg_coords), min(n_seeds, len(fg_coords)),
                        replace=False)
    sel_bg = rng.choice(len(bg_coords), min(n_seeds, len(bg_coords)),
                        replace=False)

    fg_seeds = fg_coords[sel_fg]   # shape (N_fg, 2)
    bg_seeds = bg_coords[sel_bg]   # shape (N_bg, 2)

    # ── build graph / min-cut with PyMaxflow ─────────────────────────
    try:
        import maxflow
    except ImportError as exc:
        raise RuntimeError(
            "PyMaxflow is required for the fast graph-cut solver. "
            "Install it with: pip install PyMaxflow"
        ) from exc

    src = img_small.astype(np.float64)
    graph = maxflow.GraphFloat(h * w, 2 * h * w)
    nodes = graph.add_grid_nodes((h, w))

    INF = 1e9  # much larger than the sum of all local edge weights

    source_caps = np.zeros((h, w), dtype=np.float64)
    sink_caps = np.zeros((h, w), dtype=np.float64)
    source_caps[fg_seeds[:, 0], fg_seeds[:, 1]] = INF
    sink_caps[bg_seeds[:, 0], bg_seeds[:, 1]] = INF
    graph.add_grid_tedges(nodes, source_caps, sink_caps)

    right_weights = np.zeros((h, w), dtype=np.float64)
    down_weights = np.zeros((h, w), dtype=np.float64)
    right_weights[:, :-1] = np.maximum(
        d0 - np.abs(src[:, :-1] - src[:, 1:]), 0.0
    ) / d0
    down_weights[:-1, :] = np.maximum(
        d0 - np.abs(src[:-1, :] - src[1:, :]), 0.0
    ) / d0

    graph.add_grid_edges(
        nodes,
        weights=right_weights,
        structure=np.array([[0, 0, 0], [0, 0, 1], [0, 0, 0]]),
        symmetric=True,
    )
    graph.add_grid_edges(
        nodes,
        weights=down_weights,
        structure=np.array([[0, 0, 0], [0, 0, 0], [0, 1, 0]]),
        symmetric=True,
    )

    graph.maxflow()
    mask_small = np.logical_not(graph.get_grid_segments(nodes)).astype(np.uint8)

    # ── upscale ───────────────────────────────────────────────────────
    if scale != 1.0:
        mask = _upscale(mask_small, orig_shape)
    else:
        mask = mask_small

    # ── save ──────────────────────────────────────────────────────────
    out = (mask * 255).astype(np.uint8)
    Image.fromarray(out, mode="L").save(output_path)
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Graph‑cut segmentation of diff_*.png images."
    )
    parser.add_argument(
        "inputs", nargs="*",
        help="Input PNG paths. If omitted, scan --base for diff_*.png."
    )
    parser.add_argument(
        "--base",
        default=os.path.join("point_cloud", "train"),
        help="Base directory to scan when inputs are omitted. Default: point_cloud/train.",
    )
    parser.add_argument(
        "--d0", type=float, default=D0,
        help=f"Edge‑weight constant (default {D0})."
    )
    parser.add_argument(
        "--seed", type=int, default=0,
        help="Random seed for reproducible sampling."
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Only print what would be processed."
    )
    args = parser.parse_args()

    if args.inputs:
        paths = args.inputs
    else:
        paths = sorted(glob.glob(os.path.join(args.base, "*", "diff_*.png")))

    if not paths:
        print("No input files found.", file=sys.stderr)
        sys.exit(1)

    for p in paths:
        base = os.path.basename(p)
        d = os.path.dirname(p)
        out = os.path.join(d, f"mask_{base}")
        if args.dry_run:
            print(f"[dry-run] {p}  →  {out}")
            continue

        print(f"  {p}  …", end="", flush=True)
        try:
            seg = segment_image(p, out, d0=args.d0, seed=args.seed)
            fg_ratio = float((seg > 0).sum()) / seg.size * 100
            print(f"  →  {out}  ({fg_ratio:.1f}% foreground, "
                  f"{seg.shape[0]}×{seg.shape[1]})")
        except Exception as exc:
            print(f"  ✗  {exc}")


if __name__ == "__main__":
    main()
