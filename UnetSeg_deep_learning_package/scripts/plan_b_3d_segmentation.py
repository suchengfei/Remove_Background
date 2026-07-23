"""
方案 B：3D 几何聚类分割 — 基于背景平面拟合的工件点云分割

核心思路：
  1. 从背景点云拟合工作台平面（RANSAC）
  2. 计算工件点云中每个点到背景平面的距离
  3. 距离 > 阈值 = 前景（工件）
  4. DBSCAN 聚类去噪，保留最大连通分量
  5. 同时生成 2D 深度图可视化，直观对比各阈值效果

加速策略：
  - 背景点云 voxel 降采样
  - 工件点云 voxel 降采样（可选）
  - 用 Open3D GPU 加速（如果可用）

输入：
  - 背景文件夹: depth.npy + depth_image_info.json（或 cloud.pcd）
  - 工件文件夹: cloud.pcd

输出：
  - segmented_*.pcd: 不同阈值下的分割结果点云
  - plane_fit.ply: 背景平面拟合可视化
  - depth_visual_*.png: 各阈值对应的 2D 深度图分割可视化

可调参数（见底部说明）
"""

import json
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d


# ============================================================
# 加速辅助函数
# ============================================================

def voxel_downsample(pcd: o3d.geometry.PointCloud, voxel_size: float) -> o3d.geometry.PointCloud:
    """Voxel 降采样，大幅加速后续计算。"""
    if len(pcd.points) > 0 and voxel_size > 0:
        return pcd.voxel_down_sample(voxel_size)
    return pcd


def random_downsample(pcd: o3d.geometry.PointCloud, target_points: int) -> o3d.geometry.PointCloud:
    """随机降采样到目标点数。"""
    n = len(pcd.points)
    if n <= target_points or target_points <= 0:
        return pcd
    indices = np.random.choice(n, target_points, replace=False)
    return pcd.select_by_index(indices.tolist())


# ============================================================
# 主函数
# ============================================================

def plan_b_3d_segmentation(
    bg_dir: Path,
    wp_dir: Path,
    output_dir: Path,
    # ===== 加速参数 =====
    bg_voxel_size: float = 2.0,           # 背景点云 voxel 降采样 (mm)，越大越快
    wp_voxel_size: float = 0.0,           # 工件点云 voxel 降采样 (mm)，0=不降采样
    bg_max_points: int = 500000,          # 背景点云最大点数，超限随机采样
    wp_max_points: int = 3000000,         # 工件点云最大点数，超限随机采样
    # ===== 平面拟合参数 =====
    plane_z_percentile: float = 80,       # 取背景 Z 值前百分之多少的点拟合平面
    plane_ransac_distance: float = 1.5,   # RANSAC 内点阈值 (mm)
    plane_ransac_iterations: int = 2000,  # RANSAC 迭代次数
    # ===== 分割参数 =====
    distance_thresholds: list = None,     # 距离阈值列表 (mm)
    dbscan_eps: float = 30.0,             # DBSCAN 聚类半径 (mm)
    dbscan_min_points: int = 200,         # DBSCAN 最小点数
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if distance_thresholds is None:
        distance_thresholds = [10.0, 15.0, 20.0, 30.0, 50.0]

    total_start = time.time()

    # ==========================================
    # Step 1: 加载背景点云 + 降采样加速
    # ==========================================
    t0 = time.time()
    bg_pcd_path = bg_dir / "cloud.pcd"
    if bg_pcd_path.exists():
        bg_pcd = o3d.io.read_point_cloud(str(bg_pcd_path))
        print(f"[Step 1] 加载背景点云: {bg_pcd_path.name} ({len(np.asarray(bg_pcd.points))} 点)")
    else:
        print(f"[Step 1] 未找到 cloud.pcd，从 depth.npy 重建...")
        bg_depth = np.load(str(bg_dir / "depth.npy")).astype(np.float32)
        with open(bg_dir / "depth_image_info.json", "r", encoding="utf-8") as f:
            info = json.load(f)
        x_off, y_off = info["x_offset"], info["y_offset"]
        h, w = bg_depth.shape
        valid = np.isfinite(bg_depth)
        ys, xs = np.where(valid)
        bz = bg_depth[ys, xs]
        bx = xs - x_off
        by = (h - 1 - ys) - y_off
        bg_pts = np.column_stack([bx, by, bz])
        bg_pcd = o3d.geometry.PointCloud()
        bg_pcd.points = o3d.utility.Vector3dVector(bg_pts)
        print(f"  重建完成: {len(bg_pts)} 点")

    # 降采样加速
    if bg_max_points > 0 and len(bg_pcd.points) > bg_max_points:
        bg_pcd = random_downsample(bg_pcd, bg_max_points)
        print(f"  随机降采样到 {bg_max_points} 点")
    if bg_voxel_size > 0:
        bg_pcd = voxel_downsample(bg_pcd, bg_voxel_size)
        print(f"  Voxel 降采样(v={bg_voxel_size}mm): {len(np.asarray(bg_pcd.points))} 点")
    t1 = time.time()
    print(f"  耗时: {t1-t0:.1f}s")

    # ==========================================
    # Step 2: 提取工作台面候选点
    # ==========================================
    t0 = time.time()
    bg_pts_arr = np.asarray(bg_pcd.points)
    z_threshold = np.percentile(bg_pts_arr[:, 2], plane_z_percentile)
    table_mask = bg_pts_arr[:, 2] > z_threshold
    table_pts = bg_pts_arr[table_mask]

    table_pcd = o3d.geometry.PointCloud()
    table_pcd.points = o3d.utility.Vector3dVector(table_pts)
    print(f"\n[Step 2] 提取台面候选点 (Z>{z_threshold:.1f}): {len(table_pts)} 点")
    t1 = time.time()
    print(f"  耗时: {t1-t0:.1f}s")

    # ==========================================
    # Step 3: RANSAC 拟合工作台平面
    # ==========================================
    t0 = time.time()
    plane_model, inliers = table_pcd.segment_plane(
        distance_threshold=plane_ransac_distance,
        ransac_n=3,
        num_iterations=plane_ransac_iterations,
    )
    a, b, c, d = plane_model
    plane_normal = np.array([a, b, c]) / np.linalg.norm([a, b, c])
    print(f"\n[Step 3] 平面拟合: {a:.4f}x + {b:.4f}y + {c:.4f}z + {d:.4f} = 0")
    print(f"  内点: {len(inliers)}/{len(table_pts)} ({len(inliers)/len(table_pts)*100:.1f}%)")

    # 保存平面可视化
    inlier_cloud = table_pcd.select_by_index(inliers)
    inlier_cloud.paint_uniform_color([0.0, 1.0, 0.0])
    outlier_cloud = table_pcd.select_by_index(inliers, invert=True)
    outlier_cloud.paint_uniform_color([1.0, 0.0, 0.0])
    o3d.io.write_point_cloud(str(output_dir / "plane_fit.ply"), inlier_cloud + outlier_cloud)
    t1 = time.time()
    print(f"  耗时: {t1-t0:.1f}s")

    # ==========================================
    # Step 4: 加载工件点云 + 预计算投影坐标
    # ==========================================
    t0 = time.time()
    wp_pcd = o3d.io.read_point_cloud(str(wp_dir / "cloud.pcd"))
    print(f"\n[Step 4] 加载工件: {wp_dir.name} ({len(wp_pcd.points)} 点)")

    # 降采样加速
    if wp_max_points > 0 and len(wp_pcd.points) > wp_max_points:
        wp_pcd = random_downsample(wp_pcd, wp_max_points)
        print(f"  随机降采样到 {wp_max_points} 点")
    if wp_voxel_size > 0:
        wp_pcd = voxel_downsample(wp_pcd, wp_voxel_size)
        print(f"  Voxel 降采样(v={wp_voxel_size}mm): {len(wp_pcd.points)} 点")

    # 预计算每个工件点的 2D 投影坐标（用于后续可视化）
    with open(bg_dir / "depth_image_info.json", "r", encoding="utf-8") as f:
        info = json.load(f)
    x_off, y_off = info["x_offset"], info["y_offset"]
    img_h, img_w = info["height"], info["width"]

    wp_pts = np.asarray(wp_pcd.points, dtype=np.float64)
    idx_x = np.trunc(wp_pts[:, 0] + x_off).astype(np.int32)
    idx_y = img_h - 1 - np.trunc(wp_pts[:, 1] + y_off).astype(np.int32)
    in_bounds_2d = (idx_x >= 0) & (idx_x < img_w) & (idx_y >= 0) & (idx_y < img_h)

    # 计算到平面距离
    distances = (
        np.abs(a * wp_pts[:, 0] + b * wp_pts[:, 1] + c * wp_pts[:, 2] + d)
        / np.sqrt(a**2 + b**2 + c**2)
    )
    print(f"  距离: p25={np.percentile(distances,25):.1f}, "
          f"p50={np.percentile(distances,50):.1f}, "
          f"p90={np.percentile(distances,90):.1f}")
    t1 = time.time()
    print(f"  耗时: {t1-t0:.1f}s")

    # ==========================================
    # Step 5: 多阈值分割 + DBSCAN + 2D 可视化
    # ==========================================
    print(f"\n[Step 5] 多阈值分割 + DBSCAN + 2D 可视化")
    print(f"  DBSCAN: eps={dbscan_eps}, min_points={dbscan_min_points}")
    print(f"  {'阈值':>8} | {'前景':>10} | {'聚类':>10} | {'占比':>8} | {'耗时':>6}")

    # 预分配 2D 可视化图
    bg_depth = np.load(str(bg_dir / "depth.npy")).astype(np.float32)
    bg_valid = np.isfinite(bg_depth)
    bg_lo, bg_hi = np.percentile(bg_depth[bg_valid], [1, 99])
    bg_u8 = np.clip((bg_depth - bg_lo) / (bg_hi - bg_lo + 1e-6) * 255, 0, 255).astype(np.uint8)
    bg_color = cv2.cvtColor(bg_u8, cv2.COLOR_GRAY2BGR)

    # 计算 resize 系数
    scale = 1024 / min(img_h, img_w)
    if img_h <= img_w:
        rh, rw = 1024, int(round(img_w * scale))
    else:
        rh, rw = int(round(img_h * scale)), 1024

    def _generate_depth_visual(thresh, wp_indices_or_mask, label, out_dir):
        """生成 2D 深度图可视化。"""
        vis_img = bg_color.copy()
        # wp_indices_or_mask 可以是索引数组或布尔 mask
        if isinstance(wp_indices_or_mask, np.ndarray) and wp_indices_or_mask.dtype == bool:
            wp_indices = np.where(wp_indices_or_mask)[0]
        else:
            wp_indices = wp_indices_or_mask

        for idx in wp_indices:
            if in_bounds_2d[idx]:
                cv2.circle(vis_img, (int(idx_x[idx]), int(idx_y[idx])), 1, (0, 0, 255), -1)

        vis_resized = cv2.resize(vis_img, (rw, rh), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(out_dir / f"depth_visual_t{thresh:.0f}.png"), vis_resized)

    for thresh in distance_thresholds:
        t_start = time.time()
        wp_mask = distances > thresh
        n_fg = wp_mask.sum()
        if n_fg < dbscan_min_points:
            print(f"  {thresh:>8.1f} | {'<min_pts':>10} | {'':>10} | {'':>8} | {'':>6}")
            # 仍然生成可视化
            _generate_depth_visual(thresh, wp_mask, "raw", output_dir)
            seg_pts = wp_pts[wp_mask]
            final_pcd = o3d.geometry.PointCloud()
            final_pcd.points = o3d.utility.Vector3dVector(seg_pts)
            o3d.io.write_point_cloud(str(output_dir / f"segmented_t{thresh:.0f}.pcd"), final_pcd)
            continue

        seg_pts = wp_pts[wp_mask]
        seg_pcd = o3d.geometry.PointCloud()
        seg_pcd.points = o3d.utility.Vector3dVector(seg_pts)

        # DBSCAN（先尝试用户指定的 eps，失败则自动增大）
        cluster_mask = None
        cluster_method = ""
        for try_eps in [dbscan_eps, dbscan_eps * 2, dbscan_eps * 5]:
            labels = np.array(seg_pcd.cluster_dbscan(
                eps=try_eps, min_points=dbscan_min_points, print_progress=False
            ))
            valid_labels = labels[labels >= 0]
            if len(valid_labels) > 0:
                unique_labels, counts = np.unique(valid_labels, return_counts=True)
                largest_label = unique_labels[np.argmax(counts)]
                cluster_mask = (labels == largest_label)
                cluster_method = f"eps={try_eps}"
                break

        if cluster_mask is None:
            # DBSCAN 全部失败，直接用所有前景点
            print(f"  {thresh:>8.1f} | {n_fg:>10} | {'no_clust':>10} | {'':>8} | {time.time()-t_start:>5.1f}s")
            _generate_depth_visual(thresh, wp_mask, "raw", output_dir)
            final_pts = seg_pts

        else:
            final_pts = seg_pts[cluster_mask]
            ratio = final_pts.shape[0] / len(wp_pts) * 100
            t_elapsed = time.time() - t_start
            print(f"  {thresh:>8.1f} | {n_fg:>10} | {cluster_mask.sum():>10} | {ratio:>7.1f}% | {t_elapsed:>5.1f}s (cluster={cluster_method})")
            # 可视化：用聚类后的点
            fg_indices = np.where(wp_mask)[0]
            cluster_fg_indices = fg_indices[cluster_mask]
            _generate_depth_visual(thresh, cluster_fg_indices, "cluster", output_dir)

        # 保存 PCD
        final_pcd = o3d.geometry.PointCloud()
        final_pcd.points = o3d.utility.Vector3dVector(final_pts)
        o3d.io.write_point_cloud(str(output_dir / f"segmented_t{thresh:.0f}.pcd"), final_pcd)

    print(f"\n{'='*60}")
    print(f"总耗时: {time.time()-total_start:.1f}s")
    print(f"输出: {output_dir}")
    print(f"  plane_fit.ply")
    for t in distance_thresholds:
        if (output_dir / f"segmented_t{t:.0f}.pcd").exists():
            print(f"  segmented_t{t:.0f}.pcd + depth_visual_t{t:.0f}.png")


# ============================================================
# 可调参数说明
# ============================================================
# 1. bg_voxel_size: 背景点云降采样粒度。建议 1~3mm。
#    越大越快，但平面拟合精度可能下降。
#
# 2. wp_voxel_size: 工件点云降采样粒度。建议 0(不降) 或 0.5~1mm。
#    降采样后 2D 可视化会变粗糙，但速度大幅提升。
#
# 3. bg_max_points / wp_max_points: 随机采样上限。
#    超过上限后随机丢弃部分点，简单粗暴但有效。
#
# 4. plane_z_percentile: 取背景中 Z 值(高度)较大的点拟合平面。
#    工作台面通常更靠近相机(Z 更大)，80~90 比较稳健。
#
# 5. plane_ransac_distance: RANSAC 平面拟合内点距离阈值。
#    单位 mm。如果台面本身不平，适当增大到 2~3。
#
# 6. distance_thresholds: 分割距离阈值列表，同时输出多个结果。
#    建议根据工件厚度选取，如 [5, 10, 15, 20, 30]。
#
# 7. dbscan_eps: 聚类搜索半径。工件越大需要越大，建议 10~50mm。
#
# 8. dbscan_min_points: 最小聚类点数。过滤噪声点，建议 50~500。
# ============================================================


def main():
    dataset = Path(r"D:\BoChu\UnetSeg\UnetSeg\data_test\dataset")
    bg_dir = dataset / "999797" / "2026-04-27-19-24-32-607-bg"
    wp_dir = dataset / "999797" / "2026-04-26-18-28-16-162"
    output_dir = Path(r"D:\BoChu\UnetSeg\UnetSeg\baseline outputs")

    print("=" * 60)
    print("方案 B: 3D 几何聚类分割 + 2D 深度图可视化")
    print("=" * 60)

    plan_b_3d_segmentation(
        bg_dir=bg_dir,
        wp_dir=wp_dir,
        output_dir=output_dir,
        # ===== 加速参数 =====
        bg_voxel_size=3.0,           # 背景 voxel 降采样 (mm)
        wp_voxel_size=0.0,           # 工件 voxel 降采样 (mm)，0=不降
        bg_max_points=300000,        # 背景最大点数
        wp_max_points=2000000,       # 工件最大点数
        # ===== 平面拟合 =====
        plane_z_percentile=80,
        plane_ransac_distance=1.5,
        plane_ransac_iterations=2000,
        # ===== 分割参数 =====
        distance_thresholds=[10.0, 15.0, 20.0, 30.0, 50.0],
        dbscan_eps=30.0,
        dbscan_min_points=200,
    )


if __name__ == "__main__":
    main()
