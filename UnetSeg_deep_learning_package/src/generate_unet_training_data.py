#!/usr/bin/env python3
"""
Generate 3-channel UNet training data from background/workpiece depth pairs.

Input Excel must contain columns:
  - background: directory that contains depth.npy and depth_image_info.json
  - workpiece: directory that contains depth.npy and depth_image_info.json

Output structure:
  - <output_dir>/images/*.npy     (H, W, 3) float32 in [0, 1]
    - <output_dir>/masks/*.png      pseudo mask (binary)
    - <output_dir>/mask255/*.png    pseudo mask in uint8 0/255 for human inspection
    - <output_dir>/images_background/*.png  background channel visualization (0-255)
    - <output_dir>/images_workpiece/*.png   workpiece channel visualization (0-255)
    - <output_dir>/images_diff/*.png        diff channel visualization (0-255)
  - <output_dir>/meta.csv         mapping metadata

Default behavior:
  - Align workpiece depth map to background coordinate system.
  - Build 3 channels: [background_depth, workpiece_depth, diff_depth].
  - Resize short side to 1024.
  - Crop 1024x1024 along long side with overlap.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd

try:
    import open3d as o3d
except ImportError as exc:  # pragma: no cover
    raise SystemExit("open3d is required. Install with: pip install open3d") from exc


@dataclass
class DepthInfo:
    x_offset: int
    y_offset: int
    width: int
    height: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate 3-channel UNet training data from depth pairs.")
    parser.add_argument(
        "--excel",
        type=Path,
        default=Path(r"D:\Data\pointcloudreconstruction\data_test\background_workpiece_test.xlsx"),
        help="Excel path that contains columns: background, workpiece",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(r"D:\Data\pointcloudreconstruction\data_test\unet_data"),
        help="Output root directory",
    )
    parser.add_argument(
        "--crop-size",
        type=int,
        default=1024,
        help="Square crop size for UNet training",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=256,
        help="Overlap pixels along long side when cropping",
    )
    return parser.parse_args()


def read_depth_info(path: Path) -> DepthInfo:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return DepthInfo(
        x_offset=int(data["x_offset"]),
        y_offset=int(data["y_offset"]),
        width=int(data["width"]),
        height=int(data["height"]),
    )


def load_background_depth(folder: Path) -> Tuple[np.ndarray, DepthInfo]:
    depth_path = folder / "depth.npy"
    info_path = folder / "depth_image_info.json"
    if not depth_path.exists():
        raise FileNotFoundError(f"Missing depth.npy: {depth_path}")
    if not info_path.exists():
        raise FileNotFoundError(f"Missing depth_image_info.json: {info_path}")

    depth = np.load(str(depth_path)).astype(np.float32)
    info = read_depth_info(info_path)
    if depth.shape[:2] != (info.height, info.width):
        raise ValueError(
            f"Depth shape mismatch for {folder}. "
            f"depth.shape={depth.shape}, info=({info.height}, {info.width})"
        )
    return depth, info


def load_workpiece_points(folder: Path) -> np.ndarray:
    cloud_path = folder / "cloud.pcd"
    if cloud_path.exists():
        pcd = o3d.io.read_point_cloud(str(cloud_path))
        pts = np.asarray(pcd.points, dtype=np.float64)
        if pts.size == 0:
            raise ValueError(f"Point cloud is empty: {cloud_path}")
        return pts

    pcd_list = sorted([p for p in folder.glob("*.pcd") if "camOriPos" not in p.name])
    if not pcd_list:
        raise FileNotFoundError(f"No point cloud file found in {folder}. Expected cloud.pcd or *.pcd")

    pts_list: List[np.ndarray] = []
    for p in pcd_list:
        pcd = o3d.io.read_point_cloud(str(p))
        pts = np.asarray(pcd.points, dtype=np.float64)
        if pts.size != 0:
            pts_list.append(pts)

    if not pts_list:
        raise ValueError(f"All pcd files are empty in {folder}")
    return np.vstack(pts_list)


def trunc_to_int(x: np.ndarray) -> np.ndarray:
    return np.trunc(x).astype(np.int32)


def build_depth_from_points(points_xyz: np.ndarray, image_info: DepthInfo) -> np.ndarray:
    x_offset, y_offset = image_info.x_offset, image_info.y_offset
    width, height = image_info.width, image_info.height

    depth_image = np.full((height, width), np.inf, dtype=np.float32)
    if points_xyz.size == 0:
        return depth_image

    idx_x = trunc_to_int(points_xyz[:, 0] + x_offset)
    idx_y = height - 1 - trunc_to_int(points_xyz[:, 1] + y_offset)

    in_bounds = (idx_x >= 0) & (idx_x < width) & (idx_y >= 0) & (idx_y < height)
    if not np.any(in_bounds):
        return depth_image

    vx = idx_x[in_bounds]
    vy = idx_y[in_bounds]
    vz = points_xyz[in_bounds, 2]
    linear = vy * width + vx

    order = np.argsort(vz, kind="mergesort")
    linear_sorted = linear[order]
    _, first_pos = np.unique(linear_sorted, return_index=True)
    chosen = order[first_pos]

    chosen_linear = linear[chosen]
    chosen_depth = vz[chosen].astype(np.float32)
    depth_image.flat[chosen_linear] = chosen_depth
    return depth_image


def robust_normalize(values: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    out = np.zeros_like(values, dtype=np.float32)
    if not np.any(valid_mask):
        return out

    valid = values[valid_mask]
    lo = float(np.percentile(valid, 1.0))
    hi = float(np.percentile(valid, 99.0))
    if hi <= lo:
        hi = lo + 1e-6

    clipped = np.clip(values, lo, hi)
    out[valid_mask] = (clipped[valid_mask] - lo) / (hi - lo)
    return out


def get_normalize_depth_pair_shared_range(
    bg_depth: np.ndarray,
    wp_depth: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Normalize background/workpiece depth using one shared value range."""
    if bg_depth.shape != wp_depth.shape:
        raise ValueError("bg_depth and wp_depth shape mismatch")

    bg_valid = np.isfinite(bg_depth)
    wp_valid = np.isfinite(wp_depth)
    if not np.any(bg_valid) and not np.any(wp_valid):
        return np.zeros_like(bg_depth, dtype=np.float32), np.zeros_like(wp_depth, dtype=np.float32)

    valid_values = []
    if np.any(bg_valid):
        valid_values.append(bg_depth[bg_valid])
    if np.any(wp_valid):
        valid_values.append(wp_depth[wp_valid])
    all_valid = np.concatenate(valid_values).astype(np.float32)

    lo = float(np.percentile(all_valid, 1.0))
    hi = float(np.percentile(all_valid, 99.0))
 
    if hi <= lo:
        hi = lo + 1e-6
    return lo, hi

    # bg_norm = np.zeros_like(bg_depth, dtype=np.float32)
    # wp_norm = np.zeros_like(wp_depth, dtype=np.float32)

    # bg_clipped = np.clip(bg_depth, lo, hi)
    # wp_clipped = np.clip(wp_depth, lo, hi)
    # bg_norm[bg_valid] = (bg_clipped[bg_valid] - lo) / (hi - lo)
    # wp_norm[wp_valid] = (wp_clipped[wp_valid] - lo) / (hi - lo)

    # return bg_norm, wp_norm


def normalize_diff(diff: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    out = np.zeros_like(diff, dtype=np.float32)
    if not np.any(valid_mask):
        return out

    diff_pos = np.zeros_like(diff, dtype=np.float32)
    diff_pos[valid_mask] = np.maximum(diff[valid_mask], 0.0)
    diff_max = np.percentile(diff[valid_mask], 96.0)
    if diff_max > 30.0:
        diff_max = 30.0
    if diff_max < 10.0:
        diff_max = 10.0
    clipped = np.clip(diff_pos, 0.0, diff_max)
    
    out[valid_mask] = clipped[valid_mask] / diff_max
    return out


def fill_depth_with_local_valid_mean(depth_image: np.ndarray, window_size: int = 20) -> np.ndarray:
    if depth_image.size == 0:
        return depth_image
    if window_size <= 0:
        raise ValueError("window_size must be > 0")

    depth = depth_image.astype(np.float32, copy=True)
    valid_mask = np.isfinite(depth)

    depth_values = np.where(valid_mask, depth, 0.0).astype(np.float32)
    local_sum = cv2.boxFilter(
        depth_values,
        ddepth=cv2.CV_32F,
        ksize=(window_size, window_size),
        normalize=False,
        borderType=cv2.BORDER_REFLECT,
    )
    valid_count = cv2.boxFilter(
        valid_mask.astype(np.float32),
        ddepth=cv2.CV_32F,
        ksize=(window_size, window_size),
        normalize=False,
        borderType=cv2.BORDER_REFLECT,
    )

    out = depth.copy()
    can_fill = valid_count > 0
    out[can_fill] = local_sum[can_fill] / valid_count[can_fill]
    return out


def build_depth_mask_with_watershed(
    depth_8u: np.ndarray,
    valid_mask: np.ndarray,
    low_ratio: float = 0.25,
    high_ratio: float = 0.35,
    background_ratio: float = 0.14,
    closing_kernel_size: int = 9,
) -> np.ndarray:
    if depth_8u.size == 0 or not np.any(valid_mask):
        return np.zeros(depth_8u.shape, dtype=np.uint8)

    low_thresh = int(round(255 * low_ratio))
    high_thresh = int(round(255 * high_ratio))
    background_thresh = int(round(255 * background_ratio))
    if high_thresh < low_thresh:
        high_thresh = low_thresh
    if background_thresh > low_thresh:
        background_thresh = low_thresh

    smooth_depth = cv2.GaussianBlur(depth_8u, (5, 5), 0)
    candidate_mask = (smooth_depth >= low_thresh) & valid_mask
    sure_fg = (smooth_depth >= high_thresh) & valid_mask
    sure_bg = ((smooth_depth <= background_thresh) & valid_mask) | (~valid_mask)
    if not np.any(sure_fg):
        sure_fg = candidate_mask.copy()

    fg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    bg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    sure_fg = cv2.morphologyEx(sure_fg.astype(np.uint8), cv2.MORPH_OPEN, fg_kernel) > 0
    sure_fg = cv2.erode(sure_fg.astype(np.uint8), fg_kernel, iterations=1) > 0
    if not np.any(sure_fg):
        sure_fg = (smooth_depth >= high_thresh) & valid_mask
    sure_bg = cv2.dilate(sure_bg.astype(np.uint8), bg_kernel, iterations=1) > 0

    unknown = valid_mask & ~sure_fg & ~sure_bg
    fg_labels, fg_markers = cv2.connectedComponents(sure_fg.astype(np.uint8), connectivity=8)

    markers = np.zeros(depth_8u.shape, dtype=np.int32)
    markers[sure_bg] = 1
    if fg_labels > 1:
        markers[fg_markers > 0] = fg_markers[fg_markers > 0] + 1
    else:
        markers[sure_fg] = 2
    markers[unknown] = 0

    watershed_image = cv2.applyColorMap(smooth_depth, cv2.COLORMAP_JET)
    watershed_markers = cv2.watershed(watershed_image, markers.copy())

    mask_u8 = ((watershed_markers > 1) & valid_mask).astype(np.uint8) * 255
    if closing_kernel_size > 1:
        closing_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (closing_kernel_size, closing_kernel_size),
        )
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, closing_kernel)

    mask_u8[~valid_mask] = 0
    return mask_u8


def build_pseudo_mask_from_depth_minus(workpiece_depth: np.ndarray, background_depth: np.ndarray) -> np.ndarray:
    """Mimic depth_images_minus -> save_depth_visualization segmentation behavior."""
    if workpiece_depth.shape != background_depth.shape:
        raise ValueError("workpiece_depth and background_depth shape mismatch")

    diff = np.full_like(workpiece_depth, np.inf, dtype=np.float32)
    valid_mask = np.isfinite(workpiece_depth) & np.isfinite(background_depth)
    diff[valid_mask] = workpiece_depth[valid_mask] - background_depth[valid_mask]

    finite_mask = np.isfinite(diff)
    if not np.any(finite_mask):
        return np.zeros(diff.shape, dtype=np.uint8)

    # Follow the clipping logic in stitch_images_from_calib.py save_depth_visualization.
    d_min = 1.0
    d_max = 30.0
    depth_image = diff.copy()
    depth_image[depth_image < d_min] = d_min
    depth_image = fill_depth_with_local_valid_mean(depth_image, window_size=15)
    copy_finite_mask = np.isfinite(depth_image).copy()

    depth_image[~copy_finite_mask] = d_min
    depth_image[depth_image > 10.0] = 10.0

    depth_8u = np.zeros(depth_image.shape, dtype=np.uint8)
    if d_max > d_min:
        finite_mask2 = np.isfinite(depth_image)
        normalized = (depth_image[finite_mask2] - d_min) / (d_max - d_min)
        depth_8u[finite_mask2] = np.clip(normalized, 0.0, 1.0) * 255.0
        depth_8u = depth_8u.astype(np.uint8)

    mask = build_depth_mask_with_watershed(
        depth_8u,
        copy_finite_mask,
        low_ratio=0.25,
        high_ratio=0.35,
        background_ratio=0.14,
        closing_kernel_size=9,
    )
    return mask


def resize_short_side(img: np.ndarray, short_side: int, interp: int) -> np.ndarray:
    h, w = img.shape[:2]
    if min(h, w) == short_side:
        return img

    if h <= w:
        new_h = short_side
        new_w = int(round(w * short_side / h))
    else:
        new_w = short_side
        new_h = int(round(h * short_side / w))

    return cv2.resize(img, (new_w, new_h), interpolation=interp)


def crop_with_overlap(img: np.ndarray, mask: np.ndarray, crop_size: int, overlap: int) -> List[Tuple[np.ndarray, np.ndarray, int, int]]:
    h, w = img.shape[:2]
    if h < crop_size or w < crop_size:
        raise ValueError(f"Image is smaller than crop size after resize: {(h, w)} vs {crop_size}")

    stride = crop_size - overlap
    if stride <= 0:
        raise ValueError(f"Invalid overlap={overlap}. It must be less than crop_size={crop_size}.")

    crops: List[Tuple[np.ndarray, np.ndarray, int, int]] = []
    if h >= w:
        starts = list(range(0, h - crop_size + 1, stride))
        if starts[-1] != h - crop_size:
            starts.append(h - crop_size)
        for y0 in starts:
            y1 = y0 + crop_size
            crops.append((img[y0:y1, 0:crop_size], mask[y0:y1, 0:crop_size], y0, 0))
    else:
        starts = list(range(0, w - crop_size + 1, stride))
        if starts[-1] != w - crop_size:
            starts.append(w - crop_size)
        for x0 in starts:
            x1 = x0 + crop_size
            crops.append((img[0:crop_size, x0:x1], mask[0:crop_size, x0:x1], 0, x0))
    return crops


def build_three_channel(bg_depth: np.ndarray, wp_depth_aligned: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    bg_valid = np.isfinite(bg_depth)
    wp_valid = np.isfinite(wp_depth_aligned)
    valid_pair = bg_valid & wp_valid

    # Use the same scale for both channels so brightness is directly comparable.
    
    lo, hi= get_normalize_depth_pair_shared_range(bg_depth, wp_depth_aligned)
    print(f"Shared normalization range: lo={lo:.3f}, hi={hi:.3f}")
    bg_norm = np.zeros_like(bg_depth, dtype=np.float32)
    wp_norm = np.zeros_like(wp_depth_aligned, dtype=np.float32)

    bg_clipped = np.clip(bg_depth, lo, hi)
    wp_clipped = np.clip(wp_depth_aligned, lo, hi)
    bg_norm[bg_valid] = (bg_clipped[bg_valid] - lo) / (hi - lo)
    wp_norm[wp_valid] = (wp_clipped[wp_valid] - lo) / (hi - lo)


    diff = np.zeros_like(bg_depth, dtype=np.float32)
    diff[valid_pair] = wp_depth_aligned[valid_pair] - bg_depth[valid_pair]
    diff_norm = normalize_diff(diff, valid_pair)

    image_3ch = np.stack([bg_norm, wp_norm, diff_norm], axis=-1).astype(np.float32)
    pseudo_mask = build_pseudo_mask_from_depth_minus(wp_depth_aligned, bg_depth)
    return image_3ch, pseudo_mask


def ensure_dirs(root: Path) -> Dict[str, Path]:
    dirs = {
        "root": root,
        "images": root / "images",
        "masks": root / "masks",
        "mask255": root / "mask255",
        "images_background": root / "images_background",
        "images_workpiece": root / "images_workpiece",
        "images_diff": root / "images_diff",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs


def main() -> None:
    args = parse_args()
    dirs = ensure_dirs(args.output_dir)

    if not args.excel.exists():
        raise FileNotFoundError(f"Excel file not found: {args.excel}")

    df = pd.read_excel(args.excel)
    required = {"background", "workpiece"}
    missing = required.difference(set(df.columns.str.lower()))
    if missing:
        # Try exact case fallback first.
        if not required.issubset(set(df.columns)):
            raise ValueError(
                f"Excel must contain columns {sorted(required)}. Current columns: {list(df.columns)}"
            )

    # Keep original casing by resolving column names.
    col_map = {c.lower(): c for c in df.columns}
    bg_col = col_map.get("background", "background")
    wp_col = col_map.get("workpiece", "workpiece")

    records = []
    total_saved = 0

    for row_idx, row in df.iterrows():
        print("\n")
        bg_dir = Path(str(row[bg_col])).expanduser()
        wp_dir = Path(str(row[wp_col])).expanduser()

        if not bg_dir.exists() or not wp_dir.exists():
            print(f"[WARN] Skip row {row_idx}: missing folder. bg={bg_dir}, wp={wp_dir}")
            continue

        try:
            bg_depth, bg_info = load_background_depth(bg_dir)
            wp_points = load_workpiece_points(wp_dir)
            wp_aligned = build_depth_from_points(wp_points, bg_info)
            image_3ch, mask = build_three_channel(bg_depth, wp_aligned)

            image_3ch = resize_short_side(image_3ch, args.crop_size, cv2.INTER_LINEAR)
            mask = resize_short_side(mask, args.crop_size, cv2.INTER_NEAREST)

            crops = crop_with_overlap(image_3ch, mask, args.crop_size, args.overlap)
            for crop_idx, (crop_img, crop_mask, y0, x0) in enumerate(crops):
                sample_id = f"r{row_idx:04d}_c{crop_idx:03d}"
                img_path = dirs["images"] / f"{sample_id}.npy"
                msk_path = dirs["masks"] / f"{sample_id}.png"
                msk255_path = dirs["mask255"] / f"{sample_id}.png"
                bg_vis_path = dirs["images_background"] / f"{sample_id}.png"
                wp_vis_path = dirs["images_workpiece"] / f"{sample_id}.png"
                diff_vis_path = dirs["images_diff"] / f"{sample_id}.png"

                np.save(img_path, crop_img.astype(np.float32))
                cv2.imwrite(str(msk_path), crop_mask)
                cv2.imwrite(str(msk255_path), (crop_mask > 0).astype(np.uint8) * 255)
                cv2.imwrite(str(bg_vis_path), np.clip(crop_img[:, :, 0] * 255.0, 0, 255).astype(np.uint8))
                cv2.imwrite(str(wp_vis_path), np.clip(crop_img[:, :, 1] * 255.0, 0, 255).astype(np.uint8))
                cv2.imwrite(str(diff_vis_path), np.clip(crop_img[:, :, 2] * 255.0, 0, 255).astype(np.uint8))

                records.append(
                    {
                        "sample_id": sample_id,
                        "background_dir": str(bg_dir),
                        "workpiece_dir": str(wp_dir),
                        "image_path": str(img_path),
                        "mask_path": str(msk_path),
                        "mask255_path": str(msk255_path),
                        "background_vis_path": str(bg_vis_path),
                        "workpiece_vis_path": str(wp_vis_path),
                        "diff_vis_path": str(diff_vis_path),
                        "crop_y": int(y0),
                        "crop_x": int(x0),
                        "crop_h": int(args.crop_size),
                        "crop_w": int(args.crop_size),
                    }
                )
                total_saved += 1

            print(f"[OK] row {row_idx}: saved {len(crops)} patches")
        except Exception as exc:
            print(f"[WARN] Skip row {row_idx} due to error: {exc}")

    meta_path = dirs["root"] / "meta.csv"
    pd.DataFrame(records).to_csv(meta_path, index=False, encoding="utf-8-sig")
    print(f"[DONE] saved {total_saved} samples. meta: {meta_path}")


if __name__ == "__main__":
    main()
