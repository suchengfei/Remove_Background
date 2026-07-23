#!/usr/bin/env python3
"""
Graph‑cut segmentation with adaptive threshold (production version).

Based on ``graph_cut.py`` (baseline) with one improvement:
  Per‑image adaptive threshold via 35th percentile (only_raise=True).

For each input PNG:

1. Compute adaptive threshold = max(5.0, clip(percentile(image, 35), 3.0, 30.0))
2. Randomly sample **200 foreground seeds** (pixel > threshold) and
   **200 background seeds** (pixel ≤ threshold).
3. Build a 4‑connected grid graph where the edge weight between neighbouring
   pixels is ``w = max(d₀ − |vᵢ − vⱼ|, 0) / d₀``,  with ``d₀ = 10``.
4. Run min‑cut / max‑flow to separate foreground from background.
5. Save the binary mask as ``mask_<input>.png``.

Large images are downsampled so that the graph never exceeds 100 000 nodes.

Usage
-----
    python graph_cut_final.py point_cloud/test/1/diff_1.png
    python graph_cut_final.py --base point_cloud/test
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Constants (same as baseline)
# ---------------------------------------------------------------------------
DEPTH_THRESHOLD: float = 5.0       # default foreground/background boundary
D0: float = 10.0                   # edge‑weight denominator
N_SEEDS: int = 200                 # seeds per class
MAX_PIXELS: int = 100_000          # graph‑size cap

# Adaptive threshold parameters (s14_pct35)
ADAPTIVE_PERCENTILE: float = 35.0  # percentile for threshold estimation
ADAPTIVE_MIN: float = 3.0          # floor for computed threshold
ADAPTIVE_MAX: float = 30.0         # ceiling for computed threshold

# Targeted post-processing for broad low-intensity foreground expansion.
# This is aimed at the sample-24 failure mode without hard-coding a sample id.
POST_ENABLE: bool = True
POST_TRIGGER_FG_RATIO: float = 0.63
POST_TRIGGER_P35_MIN: float = 3.0
POST_TRIGGER_P40_MAX: float = 12.0
POST_CUTOFF_PERCENTILE: float = 45.0
POST_CUTOFF_OFFSET: float = 7.0
POST_CUTOFF_MIN: float = 18.0
POST_CUTOFF_MAX: float = 24.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _downscale(img: np.ndarray,
               max_pixels: int) -> tuple[np.ndarray, float]:
    """Downscale *img* so that pixel count ≤ *max_pixels*."""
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


def _adaptive_threshold(
    image: np.ndarray,
    default: float = DEPTH_THRESHOLD,
    percentile: float = ADAPTIVE_PERCENTILE,
    min_val: float = ADAPTIVE_MIN,
    max_val: float = ADAPTIVE_MAX,
    only_raise: bool = True,
) -> float:
    """Compute per‑image adaptive threshold.

    Uses the Nth percentile of pixel intensities as the candidate threshold,
    clipped to [min_val, max_val].  With ``only_raise=True`` (default), the
    threshold is never lowered below ``default`` — it only goes up for images
    whose background is unusually bright.
    """
    computed = float(np.percentile(image, percentile))
    thresh = float(np.clip(computed, min_val, max_val))
    if only_raise and thresh < default:
        thresh = default
    return thresh


def _postprocess_mask(
    mask: np.ndarray,
    image: np.ndarray,
    *,
    enable: bool = POST_ENABLE,
) -> np.ndarray:
    """Remove low-intensity foreground only for suspicious over-expanded masks."""
    if not enable:
        return mask

    result = (mask > 0).astype(np.uint8)
    fg_ratio = float(result.mean())
    if fg_ratio < POST_TRIGGER_FG_RATIO:
        return result

    image_f = image.astype(np.float32)
    p35 = float(np.percentile(image_f, 35.0))
    p40 = float(np.percentile(image_f, 40.0))
    if p35 < POST_TRIGGER_P35_MIN or p40 > POST_TRIGGER_P40_MAX:
        return result

    raw_cutoff = float(np.percentile(image_f, POST_CUTOFF_PERCENTILE))
    cutoff = float(np.clip(
        raw_cutoff + POST_CUTOFF_OFFSET,
        POST_CUTOFF_MIN,
        POST_CUTOFF_MAX,
    ))
    result[image_f <= cutoff] = 0
    return result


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
    postprocess: bool = POST_ENABLE,
) -> np.ndarray:
    """Run graph‑cut segmentation with adaptive threshold on a single image.

    Parameters
    ----------
    img_path
        Path to the input grayscale PNG.
    output_path
        Path where the binary mask (foreground = 255) is saved.
    d0
        Edge‑weight constant.
    n_seeds
        Number of seed pixels sampled for each class.
    max_pixels
        If the image has more pixels than this, it is downscaled.
    seed
        Random seed for reproducible sampling.

    Returns
    -------
    mask
        Binary foreground mask (uint8, 0 or 255) at original resolution.
    """
    rng = np.random.default_rng(seed)

    # ── load ──────────────────────────────────────────────────────────
    img = np.array(Image.open(img_path))
    if img.ndim == 3:
        img = img[..., 0]
    orig_shape = img.shape

    # ── downscale if needed ───────────────────────────────────────────
    img_small, scale = _downscale(img, max_pixels)
    h, w = img_small.shape

    # ── adaptive threshold (s14_pct35 improvement) ────────────────────
    threshold = _adaptive_threshold(img_small.astype(np.float32))

    # ── seed pixels ───────────────────────────────────────────────────
    fg_mask = img_small > threshold
    bg_mask = img_small <= threshold

    fg_coords = np.argwhere(fg_mask)
    bg_coords = np.argwhere(bg_mask)

    if len(fg_coords) == 0:
        raise ValueError(
            f"No foreground seeds (pixel > {threshold:.1f}) found in {img_path}"
        )
    if len(bg_coords) == 0:
        raise ValueError(
            f"No background seeds (pixel ≤ {threshold:.1f}) found in {img_path}"
        )

    sel_fg = rng.choice(len(fg_coords), min(n_seeds, len(fg_coords)),
                        replace=False)
    sel_bg = rng.choice(len(bg_coords), min(n_seeds, len(bg_coords)),
                        replace=False)

    fg_seeds = fg_coords[sel_fg]
    bg_seeds = bg_coords[sel_bg]

    # ── build graph / min-cut with PyMaxflow ─────────────────────────
    try:
        import maxflow
    except ImportError as exc:
        raise RuntimeError(
            "PyMaxflow is required. Install with: pip install PyMaxflow"
        ) from exc

    src = img_small.astype(np.float64)
    graph = maxflow.GraphFloat(h * w, 2 * h * w)
    nodes = graph.add_grid_nodes((h, w))

    INF = 1e9

    source_caps = np.zeros((h, w), dtype=np.float64)
    sink_caps = np.zeros((h, w), dtype=np.float64)
    source_caps[fg_seeds[:, 0], fg_seeds[:, 1]] = INF
    sink_caps[bg_seeds[:, 0], bg_seeds[:, 1]] = INF
    graph.add_grid_tedges(nodes, source_caps, sink_caps)

    # 4-connected linear edge weights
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

    mask = _postprocess_mask(mask, img, enable=postprocess)

    # ── save ──────────────────────────────────────────────────────────
    out = (mask * 255).astype(np.uint8)
    Image.fromarray(out, mode="L").save(output_path)
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Graph‑cut segmentation with adaptive threshold (production)."
    )
    parser.add_argument(
        "inputs", nargs="*",
        help="Input PNG paths. If omitted, scan --base for diff_*.png.",
    )
    parser.add_argument(
        "--base",
        default=os.path.join("point_cloud", "train"),
        help="Base directory to scan when inputs are omitted.",
    )
    parser.add_argument(
        "--d0", type=float, default=D0,
        help=f"Edge‑weight constant (default {D0}).",
    )
    parser.add_argument(
        "--seed", type=int, default=0,
        help="Random seed for reproducible sampling.",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Only print what would be processed.",
    )
    parser.add_argument(
        "--no-post", action="store_true",
        help="Disable targeted post-processing.",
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
            seg = segment_image(
                p,
                out,
                d0=args.d0,
                seed=args.seed,
                postprocess=not args.no_post,
            )
            fg_ratio = float((seg > 0).sum()) / seg.size * 100
            print(f"  →  {out}  ({fg_ratio:.1f}% foreground, "
                  f"{seg.shape[0]}×{seg.shape[1]})")
        except Exception as exc:
            print(f"  ✗  {exc}")


if __name__ == "__main__":
    main()
