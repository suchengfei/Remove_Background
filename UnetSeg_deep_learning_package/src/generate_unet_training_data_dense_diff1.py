#!/usr/bin/env python3
"""Generate 3-channel UNet training data with a denser diff-depth third channel.

This variant keeps the original background/workpiece pipeline but changes the
third channel construction:

1. Compute diff = workpiece_depth - background_depth.
2. Treat diff < 0 as invalid by setting it to +inf.
3. Compute max_t = max(10, min(percentile_96, 30)) on valid diff values.
4. Clip valid diff values to max_t.
5. Fill only invalid holes using local valid mean.
6. Normalize the filled diff map to [0, 1] by max_t.

Compared with the original script, this preserves the existing valid depth-diff
values and only densifies the holes, which is better suited for downstream EDL
edge extraction.

版本说明：
final_edge = strong_normal_edge

python script_tester/generate_unet_training_data_dense_diff.py --output-dir data/unet_data_dense_diff --diff-fill-window-size 21
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import pandas as pd

try:
    import open3d as o3d
except ImportError as exc:  # pragma: no cover
    raise SystemExit("open3d is required. Install with: pip install open3d") from exc

from generate_unet_training_data import (
    build_depth_from_points,
    build_pseudo_mask_from_depth_minus,
    crop_with_overlap,
    ensure_dirs,
    load_background_depth,
    load_workpiece_points,
    get_normalize_depth_pair_shared_range,
    resize_short_side,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate UNet training data with dense diff-depth third channel.")
    parser.add_argument(
        "--excel",
        type=Path,
        default=Path(r"D:\Data\pointcloudreconstruction\data_test\background_workpiece_test.xlsx"),
        help="Excel path that contains columns: background, workpiece",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(r"D:\Data\pointcloudreconstruction\data_test\unet_data_dense_diff"),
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
    parser.add_argument(
        "--diff-fill-window-size",
        type=int,
        default=15,
        help="Local window size used to fill invalid holes in the diff-depth channel",
    )
    parser.add_argument(
        "--normal-radius",
        type=float,
        default=8.0,
        help="Open3D hybrid search radius for workpiece point-cloud normal estimation",
    )
    parser.add_argument(
        "--normal-max-nn",
        type=int,
        default=30,
        help="Open3D hybrid search max_nn for workpiece point-cloud normal estimation",
    )
    parser.add_argument(
        "--normal-fill-window-size",
        type=int,
        default=15,
        help="Window size used to densify sparse projected normal maps before edge extraction",
    )
    parser.add_argument(
        "--normal-fill-iterations",
        type=int,
        default=2,
        help="Number of local-mean fill iterations for sparse projected normal maps",
    )
    parser.add_argument(
        "--normal-edge-threshold",
        type=int,
        default=45,
        help="Threshold for binarizing normal-map edge response",
    )
    parser.add_argument(
        "--strong-normal-edge-threshold",
        type=int,
        default=90,
        help="High threshold for keeping very confident normal-map edges",
    )
    parser.add_argument(
        "--normal-edge-min-area",
        type=int,
        default=40,
        help="Minimum connected-component area kept in normal-map edge images",
    )
    parser.add_argument(
        "--edge-noise-max-area",
        type=int,
        default=225,
        help="Maximum area for isolated edge components treated as noise",
    )
    parser.add_argument(
        "--edge-noise-max-length",
        type=int,
        default=30,
        help="Maximum bounding-box long side for isolated edge components treated as noise",
    )
    return parser.parse_args()


def fill_invalid_only_with_local_valid_mean(depth_image: np.ndarray, window_size: int = 15) -> np.ndarray:
    if depth_image.size == 0:
        return depth_image
    if window_size <= 0:
        raise ValueError("window_size must be > 0")

    depth = depth_image.astype(np.float32, copy=True)
    valid_mask = np.isfinite(depth)
    if not np.any(valid_mask):
        return np.zeros_like(depth, dtype=np.float32)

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
    fill_mask = (~valid_mask) & (valid_count > 0)
    out[fill_mask] = local_sum[fill_mask] / valid_count[fill_mask]
    return out


def build_diff_depth(
    bg_depth: np.ndarray,
    wp_depth_aligned: np.ndarray,
) -> np.ndarray:
    if bg_depth.shape != wp_depth_aligned.shape:
        raise ValueError("bg_depth and wp_depth_aligned shape mismatch")

    diff = np.full_like(bg_depth, np.inf, dtype=np.float32)
    valid_pair = np.isfinite(bg_depth) & np.isfinite(wp_depth_aligned)
    diff[valid_pair] = wp_depth_aligned[valid_pair] - bg_depth[valid_pair]
    diff[diff < 0] = np.inf
    return diff


def build_dense_diff_channel_from_diff(
    diff: np.ndarray,
    window_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    valid_mask = np.isfinite(diff)
    if not np.any(valid_mask):
        return np.zeros_like(diff, dtype=np.float32), np.zeros_like(valid_mask, dtype=bool)

    percentile_96 = float(np.percentile(diff[valid_mask], 96.0))
    max_t = max(10.0, min(percentile_96, 30.0))

    clipped = diff.copy()
    height_overflow_mask = (clipped > max_t) & valid_mask
    clipped[valid_mask] = np.minimum(clipped[valid_mask], max_t)
    filled = fill_invalid_only_with_local_valid_mean(clipped, window_size=window_size)

    filled_valid_mask = np.isfinite(filled)
    dense_diff = np.zeros_like(filled, dtype=np.float32)
    dense_diff[filled_valid_mask] = np.clip(filled[filled_valid_mask] / max_t, 0.0, 1.0)
    return dense_diff, filled_valid_mask


def build_normal_image_from_points(
    points_xyz: np.ndarray,
    image_info,
    radius: float = 8.0,
    max_nn: int = 30,
) -> np.ndarray:
    height, width = image_info.height, image_info.width
    normal_image = np.zeros((height, width, 3), dtype=np.uint8)
    if points_xyz.size == 0 or points_xyz.shape[0] < 3:
        return normal_image

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points_xyz.astype(np.float64, copy=False))
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn)
    )
    try:
        pcd.orient_normals_to_align_with_direction(np.array([0.0, 0.0, 1.0], dtype=np.float64))
    except RuntimeError:
        pass

    normals = np.asarray(pcd.normals, dtype=np.float32)
    if normals.shape[0] != points_xyz.shape[0]:
        return normal_image

    idx_x = np.trunc(points_xyz[:, 0] + image_info.x_offset).astype(np.int32)
    idx_y = height - 1 - np.trunc(points_xyz[:, 1] + image_info.y_offset).astype(np.int32)
    finite_normals = np.isfinite(normals).all(axis=1)
    in_bounds = finite_normals & (idx_x >= 0) & (idx_x < width) & (idx_y >= 0) & (idx_y < height)
    if not np.any(in_bounds):
        return normal_image

    valid_point_idx = np.flatnonzero(in_bounds)
    linear = idx_y[in_bounds] * width + idx_x[in_bounds]
    order = np.argsort(points_xyz[valid_point_idx, 2], kind="mergesort")
    linear_sorted = linear[order]
    _, first_pos = np.unique(linear_sorted, return_index=True)
    chosen_point_idx = valid_point_idx[order[first_pos]]
    chosen_linear = linear_sorted[first_pos]

    chosen_normals = np.clip((normals[chosen_point_idx] + 1.0) * 127.5, 0, 255).astype(np.uint8)
    normal_image.reshape(-1, 3)[chosen_linear] = chosen_normals
    valid_ratio = chosen_linear.size / normal_image.reshape(-1, 3).shape[0]
    print(
        f"[INFO] workpiece point normal projection: {chosen_linear.size}/{height * width} "
        f"pixels ({valid_ratio:.2%})"
    )
    return normal_image


def remove_small_components(binary_image: np.ndarray, min_area: int) -> np.ndarray:
    if min_area <= 1:
        return binary_image

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_image, connectivity=8)
    filtered = np.zeros_like(binary_image)
    for label_idx in range(1, num_labels):
        if stats[label_idx, cv2.CC_STAT_AREA] >= min_area:
            filtered[labels == label_idx] = 255
    return filtered


def refine_structural_edge_image(
    edge_image: np.ndarray,
    noise_max_area: int = 225,
    noise_max_length: int = 30,
) -> np.ndarray:
    if edge_image.size == 0:
        return edge_image

    edge = ((edge_image > 0).astype(np.uint8) * 255)
    if noise_max_area <= 0 or noise_max_length <= 0:
        return edge

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(edge, connectivity=8)
    filtered = np.zeros_like(edge)
    for label_idx in range(1, num_labels):
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        width = int(stats[label_idx, cv2.CC_STAT_WIDTH])
        height = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
        long_side = max(width, height)
        if area < noise_max_area and long_side < noise_max_length:
            continue
        filtered[labels == label_idx] = 255
    return filtered


def fill_sparse_normal_image(normal_image: np.ndarray, window_size: int = 15, iterations: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    if normal_image.size == 0:
        return normal_image, np.zeros(normal_image.shape[:2], dtype=bool)

    valid_mask = np.any(normal_image > 0, axis=2)
    if not np.any(valid_mask):
        return normal_image, valid_mask

    normals = normal_image.astype(np.float32) / 127.5 - 1.0
    fill_mask = valid_mask.copy()
    for _ in range(iterations):
        valid_float = fill_mask.astype(np.float32)
        valid_count = cv2.boxFilter(
            valid_float,
            ddepth=cv2.CV_32F,
            ksize=(window_size, window_size),
            normalize=False,
            borderType=cv2.BORDER_REFLECT,
        )
        can_fill = (~fill_mask) & (valid_count > 0)
        if not np.any(can_fill):
            break

        filled = normals.copy()
        for channel_idx in range(3):
            values = np.where(fill_mask, normals[:, :, channel_idx], 0.0).astype(np.float32)
            local_sum = cv2.boxFilter(
                values,
                ddepth=cv2.CV_32F,
                ksize=(window_size, window_size),
                normalize=False,
                borderType=cv2.BORDER_REFLECT,
            )
            filled[:, :, channel_idx][can_fill] = local_sum[can_fill] / valid_count[can_fill]

        normals = filled
        fill_mask |= can_fill

    length = np.linalg.norm(normals, axis=2)
    normalize_mask = fill_mask & (length > 1e-6)
    normals[normalize_mask] /= length[normalize_mask, None]
    dense_normal = np.zeros_like(normal_image, dtype=np.uint8)
    dense_normal[fill_mask] = np.clip((normals[fill_mask] + 1.0) * 127.5, 0, 255).astype(np.uint8)
    return dense_normal, fill_mask


def build_normal_edge_image(
    normal_image: np.ndarray,
    percentile: float = 99.0,
    edge_threshold: int = 45,
    strong_edge_threshold: int = 90,
    min_component_area: int = 40,
    fill_window_size: int = 15,
    fill_iterations: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    if normal_image.size == 0:
        empty = np.zeros(normal_image.shape[:2], dtype=np.uint8)
        return empty, empty

    dense_normal, valid_mask = fill_sparse_normal_image(
        normal_image,
        window_size=fill_window_size,
        iterations=fill_iterations,
    )
    if not np.any(valid_mask):
        empty = np.zeros(normal_image.shape[:2], dtype=np.uint8)
        return empty, empty

    dense_normal = cv2.medianBlur(dense_normal, 3)
    normal = cv2.GaussianBlur(dense_normal.astype(np.float32) / 255.0, (5, 5), 0)
    edge_response = np.zeros(normal_image.shape[:2], dtype=np.float32)
    for channel_idx in range(3):
        channel = normal[:, :, channel_idx]
        dx = cv2.Sobel(channel, cv2.CV_32F, 1, 0, ksize=3)
        dy = cv2.Sobel(channel, cv2.CV_32F, 0, 1, ksize=3)
        edge_response += dx * dx + dy * dy
    edge_response = np.sqrt(edge_response)
    edge_response[~valid_mask] = 0.0

    edge_values = edge_response[valid_mask]
    edge_max = float(np.percentile(edge_values, percentile))
    if edge_max <= 0.0:
        empty = np.zeros(normal_image.shape[:2], dtype=np.uint8)
        return empty, empty

    edge_image = np.zeros(normal_image.shape[:2], dtype=np.uint8)
    edge_image[valid_mask] = np.clip(edge_response[valid_mask] / edge_max, 0.0, 1.0) * 255.0
    edge_image = cv2.medianBlur(edge_image, 3)

    edge_binary = np.zeros_like(edge_image)
    edge_binary[(edge_image >= edge_threshold) & valid_mask] = 255
    strong_edge_binary = np.zeros_like(edge_image)
    strong_edge_binary[(edge_image >= strong_edge_threshold) & valid_mask] = 255

    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    edge_binary = cv2.morphologyEx(edge_binary, cv2.MORPH_OPEN, open_kernel)
    edge_binary = cv2.morphologyEx(edge_binary, cv2.MORPH_CLOSE, close_kernel)
    edge_binary = remove_small_components(edge_binary, min_component_area)
    edge_binary[~valid_mask] = 0

    strong_edge_binary = cv2.morphologyEx(strong_edge_binary, cv2.MORPH_OPEN, open_kernel)
    strong_edge_binary = cv2.morphologyEx(strong_edge_binary, cv2.MORPH_CLOSE, close_kernel)
    strong_edge_binary = remove_small_components(strong_edge_binary, min_component_area)
    strong_edge_binary[~valid_mask] = 0
    return edge_binary, strong_edge_binary


def build_three_channel_dense_diff(
    bg_depth: np.ndarray,
    wp_depth_aligned: np.ndarray,
    diff: np.ndarray,
    window_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    diff_norm, _ = build_dense_diff_channel_from_diff(diff, window_size)
    pseudo_mask = build_pseudo_mask_from_depth_minus(wp_depth_aligned, bg_depth)
    lo, hi = get_normalize_depth_pair_shared_range(bg_depth, wp_depth_aligned)

    # 计算bg_depth, wp_depth_aligned的共同归一化范围
    lo, hi = get_normalize_depth_pair_shared_range(bg_depth, wp_depth_aligned)
    print(f"normalize range: [{lo:.2f}, {hi:.2f}]")
    bg_norm = np.zeros_like(bg_depth, dtype=np.float32)
    # bg_depth归一化
    bg_norm = np.zeros_like(bg_depth, dtype=np.float32)
    bg_clipped = np.clip(bg_depth, lo, hi)
    bg_valid = np.isfinite(bg_depth)
    bg_norm[bg_valid] = (bg_clipped[bg_valid] - lo) / (hi - lo)
    wp_depth_aligned = wp_depth_aligned.copy()
    wp_depth_aligned[wp_depth_aligned < lo] = np.inf
    # wp_depth_aligned归一化
    wp_depth_aligned[wp_depth_aligned < lo] = np.inf
    # 填充wp_depth_aligned无效值做填充
    wp_depth_aligned = fill_invalid_only_with_local_valid_mean(wp_depth_aligned, window_size=window_size)
    wp_valid = np.isfinite(wp_depth_aligned)
    wp_depth_aligned[wp_valid] = np.clip(wp_depth_aligned[wp_valid], lo, hi)
    wp_norm = np.zeros_like(wp_depth_aligned, dtype=np.float32)
    wp_norm[wp_valid] = (wp_depth_aligned[wp_valid] - lo) / (hi - lo)
    image_3ch = np.stack([bg_norm, wp_norm, diff_norm], axis=-1).astype(np.float32)
    
    # 组合3通道图
    image_3ch = np.stack([bg_norm, wp_norm, diff_norm], axis=-1).astype(np.float32)
    return image_3ch, pseudo_mask


def main() -> None:
    args = parse_args()
    dirs = ensure_dirs(args.output_dir)
    dirs["images_workpiece_norm"] = dirs["root"] / "images_workpiece_norm"
    dirs["images_workpiece_norm_edges"] = dirs["root"] / "images_workpiece_norm_edges"
    dirs["images_workpiece_norm_edges_strong_normal"] = dirs["root"] / "images_workpiece_norm_edges_strong_normal"
    dirs["images_workpiece_norm"].mkdir(parents=True, exist_ok=True)
    dirs["images_workpiece_norm_edges"].mkdir(parents=True, exist_ok=True)
    dirs["images_workpiece_norm_edges_strong_normal"].mkdir(parents=True, exist_ok=True)

    if not args.excel.exists():
        raise FileNotFoundError(f"Excel file not found: {args.excel}")

    df = pd.read_excel(args.excel)
    required = {"background", "workpiece"}
    missing = required.difference(set(df.columns.str.lower()))
    if missing:
        if not required.issubset(set(df.columns)):
            raise ValueError(
                f"Excel must contain columns {sorted(required)}. Current columns: {list(df.columns)}"
            )

    col_map = {c.lower(): c for c in df.columns}
    bg_col = col_map.get("background", "background")
    wp_col = col_map.get("workpiece", "workpiece")

    records = []
    total_saved = 0

    for row_idx, row in df.iterrows():
        print("\n")
        bg_dir = Path(str(row[bg_col])).expanduser()
        wp_dir = Path(str(row[wp_col])).expanduser()

        if row_idx > 18:
            continue

        if not bg_dir.exists() or not wp_dir.exists():
            print(f"[WARN] Skip row {row_idx}: missing folder. bg={bg_dir}, wp={wp_dir}")
            continue

        try:
            bg_depth, bg_info = load_background_depth(bg_dir)
            wp_points = load_workpiece_points(wp_dir)
            wp_aligned = build_depth_from_points(wp_points, bg_info)
            wp_normal = build_normal_image_from_points(
                wp_points,
                bg_info,
                radius=args.normal_radius,
                max_nn=args.normal_max_nn,
            )
            diff = build_diff_depth(bg_depth, wp_aligned)
            image_3ch, mask = build_three_channel_dense_diff(bg_depth, wp_aligned, diff, args.diff_fill_window_size)
            _, wp_normal_edges_strong_normal = build_normal_edge_image(
                wp_normal,
                edge_threshold=args.normal_edge_threshold,
                strong_edge_threshold=args.strong_normal_edge_threshold,
                min_component_area=args.normal_edge_min_area,
                fill_window_size=args.normal_fill_window_size,
                fill_iterations=args.normal_fill_iterations,
            )
            wp_normal_edges = wp_normal_edges_strong_normal

            image_3ch = resize_short_side(image_3ch, args.crop_size, cv2.INTER_LINEAR)
            mask = resize_short_side(mask, args.crop_size, cv2.INTER_NEAREST)
            wp_normal = resize_short_side(wp_normal, args.crop_size, cv2.INTER_LINEAR)
            wp_normal_edges_strong_normal = resize_short_side(
                wp_normal_edges_strong_normal,
                args.crop_size,
                cv2.INTER_NEAREST,
            )
            wp_normal_edges = resize_short_side(wp_normal_edges, args.crop_size, cv2.INTER_NEAREST)
            strong_normal_channel = (wp_normal_edges.astype(np.float32) / 255.0)[:, :, None]
            image_3ch = np.concatenate([image_3ch, strong_normal_channel], axis=-1).astype(np.float32)

            crops = crop_with_overlap(image_3ch, mask, args.crop_size, args.overlap)
            normal_crops = crop_with_overlap(wp_normal, mask, args.crop_size, args.overlap)
            normal_edge_crops = crop_with_overlap(wp_normal_edges, mask, args.crop_size, args.overlap)
            normal_edge_strong_normal_crops = crop_with_overlap(
                wp_normal_edges_strong_normal,
                mask,
                args.crop_size,
                args.overlap,
            )
            for crop_idx, (
                (crop_img, crop_mask, y0, x0),
                (crop_normal, _, _, _),
                (crop_normal_edges, _, _, _),
                (crop_normal_edges_strong_normal, _, _, _),
            ) in enumerate(zip(
                crops,
                normal_crops,
                normal_edge_crops,
                normal_edge_strong_normal_crops,
            )):
                sample_id = f"r{row_idx:04d}_c{crop_idx:03d}"
                crop_normal_edges = refine_structural_edge_image(
                    crop_normal_edges,
                    noise_max_area=args.edge_noise_max_area,
                    noise_max_length=args.edge_noise_max_length,
                )
                crop_img = crop_img.copy()
                crop_img[:, :, 3] = crop_normal_edges.astype(np.float32) / 255.0
                img_path = dirs["images"] / f"{sample_id}.npy"
                msk_path = dirs["masks"] / f"{sample_id}.png"
                msk255_path = dirs["mask255"] / f"{sample_id}.png"
                bg_vis_path = dirs["images_background"] / f"{sample_id}.png"
                wp_vis_path = dirs["images_workpiece"] / f"{sample_id}.png"
                wp_norm_path = dirs["images_workpiece_norm"] / f"{sample_id}.png"
                wp_norm_edges_path = dirs["images_workpiece_norm_edges"] / f"{sample_id}.png"
                wp_norm_edges_strong_normal_path = dirs["images_workpiece_norm_edges_strong_normal"] / f"{sample_id}.png"
                diff_vis_path = dirs["images_diff"] / f"{sample_id}.png"

                np.save(img_path, crop_img.astype(np.float32))
                cv2.imwrite(str(msk_path), crop_mask)
                cv2.imwrite(str(msk255_path), (crop_mask > 0).astype(np.uint8) * 255)
                cv2.imwrite(str(bg_vis_path), np.clip(crop_img[:, :, 0] * 255.0, 0, 255).astype(np.uint8))
                cv2.imwrite(str(wp_vis_path), np.clip(crop_img[:, :, 1] * 255.0, 0, 255).astype(np.uint8))
                cv2.imwrite(str(wp_norm_path), crop_normal)
                cv2.imwrite(str(wp_norm_edges_path), crop_normal_edges)
                cv2.imwrite(str(wp_norm_edges_strong_normal_path), crop_normal_edges_strong_normal)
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
                        "workpiece_norm_path": str(wp_norm_path),
                        "workpiece_norm_edges_path": str(wp_norm_edges_path),
                        "workpiece_norm_edges_strong_normal_path": str(wp_norm_edges_strong_normal_path),
                        "diff_vis_path": str(diff_vis_path),
                        "input_channels": 4,
                        "channel_4": "wp_strong_normal_edge",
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
