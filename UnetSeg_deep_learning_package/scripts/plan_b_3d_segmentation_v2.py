"""
方案 B v2：3D 几何聚类分割 — 距离+法向量夹角双重阈值 + 欧氏聚类

核心思路：
  1. 从背景点云 RANSAC 拟合工作台平面方程
  2. 对工件点云估计法向量
  3. 计算每个工件点到平面的距离 和 法向量与平面法向量的夹角
  4. 距离 > thresh 且 夹角 > angle_thresh = 前景（工件）
  5. 欧氏聚类去噪，保留最大连通分量
  6. 在工件+背景的完整场景点云中做颜色可视化
  7. 同时投影到 2D 深度图做可视化

输入：
  - 背景: depth.npy + depth_image_info.json
  - 工件: cloud.pcd

输出：
  - segmented_t*.pcd: 分割后的工件点云（带颜色）
  - scene_colored_t*.pcd: 完整场景（绿色=背景，红色=工件）
  - depth_visual_t*.png: 2D 深度图可视化
"""

import json
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d


def build_point_cloud_from_depth(bg_dir):
    """从背景 depth.npy 重建背景点云。"""
    bg_depth = np.load(str(bg_dir / "depth.npy")).astype(np.float32)
    with open(bg_dir / "depth_image_info.json", "r", encoding="utf-8") as f:
        info = json.load(f)

    x_off = info["x_offset"]
    y_off = info["y_offset"]
    h, w = bg_depth.shape

    valid = np.isfinite(bg_depth)
    ys, xs = np.where(valid)
    bz = bg_depth[ys, xs]
    bx = xs - x_off
    by = (h - 1 - ys) - y_off

    bg_pts = np.column_stack([bx, by, bz])
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(bg_pts)
    return pcd, bg_depth, info


def voxel_downsample(pcd, voxel_size):
    if len(pcd.points) == 0 or voxel_size <= 0:
        return pcd
    return pcd.voxel_down_sample(voxel_size)


def estimate_normals_o3d(pcd, radius=10.0, max_nn=30):
    """Open3D 法向量估计。"""
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn)
    )
    pcd.orient_normals_towards_camera_location()
    return np.asarray(pcd.normals)


def angle_between_normals(n1, n2):
    """计算两组法向量之间的夹角（弧度），确保结果在 [0, pi/2]。"""
    n1_u = n1 / (np.linalg.norm(n1, axis=1, keepdims=True) + 1e-8)
    n2_u = n2 / (np.linalg.norm(n2, axis=1, keepdims=True) + 1e-8)
    cos = np.clip(np.sum(n1_u * n2_u, axis=1), -1.0, 1.0)
    angle = np.arccos(np.abs(cos))  # 取绝对值，避免方向问题
    return angle


def euclidean_cluster(points, eps, min_points):
    """
    欧氏聚类（Open3D cluster_dbscan 的封装）。
    返回: labels, 其中 -1 为噪声点。
    """
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    labels = np.array(pcd.cluster_dbscan(eps=eps, min_points=min_points, print_progress=False))
    return labels


def plan_b_v2(
    bg_dir: Path,
    wp_dir: Path,
    output_dir: Path,
    # ===== 加速参数 =====
    bg_voxel_size: float = 3.0,
    wp_voxel_size: float = 1.0,
    # ===== 平面拟合参数 =====
    plane_z_percentile: float = 80,
    plane_ransac_distance: float = 1.5,
    plane_ransac_iterations: int = 2000,
    # ===== 分割参数 =====
    distance_thresholds: list = None,
    angle_threshold_deg: float = 15.0,   # 法向量夹角阈值（度），小于此角度视为水平面（背景）
    cluster_eps: float = 10.0,           # 欧氏聚类半径（mm）
    cluster_min_points: int = 100,       # 最小聚类点数
    # ===== 可视化 =====
    enable_2d_visual: bool = True,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if distance_thresholds is None:
        distance_thresholds = [3.0, 5.0, 8.0, 10.0, 15.0]

    angle_threshold_rad = np.radians(angle_threshold_deg)
    total_start = time.time()

    # ==========================================
    # Step 1: 加载背景点云 + 拟合平面
    # ==========================================
    print("=" * 60)
    print("Step 1: 加载背景点云 + RANSAC 拟合平面")
    print("=" * 60)

    bg_pcd, bg_depth, bg_info = build_point_cloud_from_depth(bg_dir)
    print(f"  背景点云: {len(bg_pcd.points)} 点")

    # Voxel 降采样（仅用于拟合平面，加速）
    bg_pcd_down = voxel_downsample(bg_pcd, bg_voxel_size)
    print(f"  降采样后: {len(bg_pcd_down.points)} 点 (voxel={bg_voxel_size}mm)")

    # 提取台面候选点（Z 值较大的点，更靠近相机）
    bg_pts = np.asarray(bg_pcd_down.points)
    z_thresh = np.percentile(bg_pts[:, 2], plane_z_percentile)
    table_mask = bg_pts[:, 2] > z_thresh
    table_pts = bg_pts[table_mask]
    print(f"  台面候选点 (Z>{z_thresh:.1f}): {len(table_pts)} 点")

    table_pcd = o3d.geometry.PointCloud()
    table_pcd.points = o3d.utility.Vector3dVector(table_pts)

    plane_model, inliers = table_pcd.segment_plane(
        distance_threshold=plane_ransac_distance,
        ransac_n=3,
        num_iterations=plane_ransac_iterations,
    )
    a, b, c, d = plane_model
    plane_normal = np.array([a, b, c]) / np.linalg.norm([a, b, c])
    print(f"  平面: {a:.6f}x + {b:.6f}y + {c:.6f}z + {d:.4f} = 0")
    print(f"  法向量: ({plane_normal[0]:.4f}, {plane_normal[1]:.4f}, {plane_normal[2]:.4f})")
    print(f"  内点: {len(inliers)}/{len(table_pts)} ({len(inliers)/len(table_pts)*100:.1f}%)")

    # 保存平面可视化
    plane_vis = o3d.geometry.PointCloud()
    inlier_cloud = table_pcd.select_by_index(inliers)
    inlier_cloud.paint_uniform_color([0.0, 1.0, 0.0])
    outlier_cloud = table_pcd.select_by_index(inliers, invert=True)
    outlier_cloud.paint_uniform_color([1.0, 0.0, 0.0])
    o3d.io.write_point_cloud(str(output_dir / "plane_fit.ply"), inlier_cloud + outlier_cloud)

    # ==========================================
    # Step 2: 加载工件点云 + 估计法向量
    # ==========================================
    print("\n" + "=" * 60)
    print("Step 2: 加载工件点云 + 估计法向量")
    print("=" * 60)

    wp_pcd_raw = o3d.io.read_point_cloud(str(wp_dir / "cloud.pcd"))
    print(f"  原始工件: {len(wp_pcd_raw.points)} 点")

    # Voxel 降采样（保持几何结构，加速法向量估计）
    wp_pcd = voxel_downsample(wp_pcd_raw, wp_voxel_size)
    print(f"  降采样后: {len(wp_pcd.points)} 点 (voxel={wp_voxel_size}mm)")

    # 法向量估计
    print("  估计法向量...")
    wp_normals = estimate_normals_o3d(wp_pcd, radius=10.0, max_nn=30)
    print("  法向量估计完成")

    wp_pts = np.asarray(wp_pcd.points)

    # ==========================================
    # Step 3: 计算距离 + 法向量夹角
    # ==========================================
    print("\n" + "=" * 60)
    print("Step 3: 计算距离 + 法向量夹角")
    print("=" * 60)

    # 到平面距离
    distances = np.abs(a * wp_pts[:, 0] + b * wp_pts[:, 1] + c * wp_pts[:, 2] + d) / \
                np.sqrt(a**2 + b**2 + c**2)

    # 法向量与平面法向量的夹角
    plane_normal_broadcast = np.tile(plane_normal, (len(wp_pts), 1))
    angles = angle_between_normals(wp_normals, plane_normal_broadcast)
    angles_deg = np.degrees(angles)

    print(f"  距离: min={distances.min():.1f}, p25={np.percentile(distances,25):.1f}, "
          f"p50={np.percentile(distances,50):.1f}, p75={np.percentile(distances,75):.1f}, "
          f"p90={np.percentile(distances,90):.1f}, max={distances.max():.1f}")
    print(f"  夹角: min={angles_deg.min():.1f}°, p25={np.percentile(angles_deg,25):.1f}°, "
          f"p50={np.percentile(angles_deg,50):.1f}°, p75={np.percentile(angles_deg,75):.1f}°, "
          f"p90={np.percentile(angles_deg,90):.1f}°, max={angles_deg.max():.1f}°")

    # ==========================================
    # Step 4: 预计算 2D 投影坐标（用于可视化）
    # ==========================================
    x_off = bg_info["x_offset"]
    y_off = bg_info["y_offset"]
    img_h, img_w = bg_info["height"], bg_info["width"]

    idx_x = np.trunc(wp_pts[:, 0] + x_off).astype(np.int32)
    idx_y = img_h - 1 - np.trunc(wp_pts[:, 1] + y_off).astype(np.int32)
    in_bounds_2d = (idx_x >= 0) & (idx_x < img_w) & (idx_y >= 0) & (idx_y < img_h)

    # 预准备 2D 背景图
    bg_valid = np.isfinite(bg_depth)
    bg_lo, bg_hi = np.percentile(bg_depth[bg_valid], [1, 99])
    bg_u8 = np.clip((bg_depth - bg_lo) / (bg_hi - bg_lo + 1e-6) * 255, 0, 255).astype(np.uint8)
    bg_color = cv2.cvtColor(bg_u8, cv2.COLOR_GRAY2BGR)

    scale = 1024 / min(img_h, img_w)
    if img_h <= img_w:
        rh, rw = 1024, int(round(img_w * scale))
    else:
        rh, rw = int(round(img_h * scale)), 1024

    # ==========================================
    # Step 5: 双重阈值分割 + 欧氏聚类
    # ==========================================
    print("\n" + "=" * 60)
    print(f"Step 5: 双重阈值分割 (距离+夹角) + 欧氏聚类")
    print("=" * 60)
    print(f"  法向量夹角阈值: {angle_threshold_deg}°")
    print(f"  欧氏聚类: eps={cluster_eps}mm, min_points={cluster_min_points}")
    print(f"  {'阈值':>8} | {'前景(raw)':>12} | {'聚类后':>12} | {'占比':>8} | {'耗时':>6}")

    for thresh in distance_thresholds:
        t_start = time.time()

        # 双重阈值：距离 > thresh 且 夹角 > angle_threshold
        # 解释：距离平面较远 或 法向量与平面法向量差异大 = 工件
        fg_mask = (distances > thresh) | (angles_deg > angle_threshold_deg)
        n_fg_raw = fg_mask.sum()

        if n_fg_raw < cluster_min_points:
            print(f"  {thresh:>8.1f} | {n_fg_raw:>12} | {'<min_pts':>12} | {'':>8} | {'':>6}")
            continue

        fg_pts = wp_pts[fg_mask]

        # 欧氏聚类
        labels = euclidean_cluster(fg_pts, eps=cluster_eps, min_points=cluster_min_points)
        valid_labels = labels[labels >= 0]

        if len(valid_labels) == 0:
            # 聚类失败，保留所有前景点
            cluster_mask = np.ones(len(fg_pts), dtype=bool)
            cluster_method = "no_cluster"
        else:
            unique_labels, counts = np.unique(valid_labels, return_counts=True)
            largest_label = unique_labels[np.argmax(counts)]
            cluster_mask = (labels == largest_label)
            cluster_method = f"cluster(largest={counts.max()})"

        # 最终工件点云
        final_wp_pts = fg_pts[cluster_mask]

        # 获取在原始降采样工件点云中的索引
        fg_indices = np.where(fg_mask)[0]
        final_indices = fg_indices[cluster_mask]

        # 在完整工件点云上做颜色标记
        wp_colors = np.zeros((len(wp_pts), 3))
        wp_colors[:, :] = [0.8, 0.8, 0.8]  # 默认灰色（未分割）
        wp_colors[fg_mask] = [1.0, 0.0, 0.0]  # 红色 = 前景候选
        wp_colors[final_indices] = [1.0, 0.2, 0.2]  # 亮红色 = 最终分割结果

        wp_pcd.colors = o3d.utility.Vector3dVector(wp_colors)
        o3d.io.write_point_cloud(str(output_dir / f"segmented_t{thresh:.0f}.pcd"), wp_pcd)

        # 完整场景可视化（背景 + 工件）
        scene_pcd = bg_pcd_down + wp_pcd
        scene_colors = np.zeros((len(scene_pcd.points), 3))
        scene_colors[:len(bg_pcd_down.points)] = [0.0, 1.0, 0.0]  # 绿色 = 背景
        scene_colors[len(bg_pcd_down.points):] = wp_colors  # 工件颜色
        scene_pcd.colors = o3d.utility.Vector3dVector(scene_colors)
        o3d.io.write_point_cloud(str(output_dir / f"scene_colored_t{thresh:.0f}.pcd"), scene_pcd)

        # ===== 2D 深度图可视化 =====
        if enable_2d_visual:
            vis_img = bg_color.copy()
            for idx in final_indices:
                if in_bounds_2d[idx]:
                    cv2.circle(vis_img, (int(idx_x[idx]), int(idx_y[idx])), 1, (0, 0, 255), -1)
            vis_resized = cv2.resize(vis_img, (rw, rh), interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(str(output_dir / f"depth_visual_t{thresh:.0f}.png"), vis_resized)

        ratio = len(final_wp_pts) / len(wp_pts) * 100
        t_elapsed = time.time() - t_start
        print(f"  {thresh:>8.1f} | {n_fg_raw:>12} | {len(final_wp_pts):>12} | {ratio:>7.1f}% | {t_elapsed:>5.1f}s ({cluster_method})")

    print(f"\n{'='*60}")
    print(f"总耗时: {time.time()-total_start:.1f}s")
    print(f"输出: {output_dir}")
    for t in distance_thresholds:
        if (output_dir / f"segmented_t{t:.0f}.pcd").exists():
            print(f"  segmented_t{t:.0f}.pcd + scene_colored_t{t:.0f}.pcd + depth_visual_t{t:.0f}.png")


def main():
    dataset = Path(r"D:\BoChu\UnetSeg\UnetSeg\data_test\dataset")
    bg_dir = dataset / "999797" / "2026-04-27-19-24-32-607-bg"
    wp_dir = dataset / "999797" / "2026-04-26-18-28-16-162"
    output_dir = Path(r"D:\BoChu\UnetSeg\UnetSeg\baseline outputs")

    print("=" * 60)
    print("方案 B v2: 3D 几何聚类分割 (距离+法向量夹角)")
    print("=" * 60)

    plan_b_v2(
        bg_dir=bg_dir,
        wp_dir=wp_dir,
        output_dir=output_dir,
        # ===== 加速 =====
        bg_voxel_size=3.0,       # 背景降采样 3mm（仅用于平面拟合）
        wp_voxel_size=1.0,       # 工件降采样 1mm（保持几何细节）
        # ===== 平面拟合 =====
        plane_z_percentile=80,
        plane_ransac_distance=1.5,
        plane_ransac_iterations=2000,
        # ===== 分割 =====
        distance_thresholds=[3.0, 5.0, 8.0, 10.0, 15.0],
        angle_threshold_deg=15.0,  # 法向量夹角 > 15° 视为工件表面
        cluster_eps=10.0,          # 欧氏聚类半径 10mm
        cluster_min_points=100,    # 最小聚类点数
        enable_2d_visual=True,
    )


if __name__ == "__main__":
    main()
