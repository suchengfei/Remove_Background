"""
点云背景减除 + 可视化
输入：背景点云路径、场景点云路径
输出：前景点云（工件）、可视化对比图
"""

import numpy as np
import open3d as o3d
from pathlib import Path


def subtract_point_clouds(
    bg_pcd_path: str,
    scene_pcd_path: str,
    output_dir: str,
    distance_threshold: float = 5.0,  # mm，距离大于此值判定为前景
    voxel_size: float = 2.0,          # 降采样格网大小
    visualize: bool = True,
):
    """
    点云背景减除：
    对场景点云中的每个点，找其在背景点云中的最近邻距离。
    距离 > distance_threshold 的点判定为前景（工件）。
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ========== 1. 加载点云 ==========
    print("加载背景点云...")
    bg_pcd = o3d.io.read_point_cloud(bg_pcd_path)
    print(f"  背景: {len(bg_pcd.points):,} 点")

    print("加载场景点云...")
    scene_pcd = o3d.io.read_point_cloud(scene_pcd_path)
    print(f"  场景: {len(scene_pcd.points):,} 点")

    # ========== 2. 降采样（加速） ==========
    if voxel_size > 0:
        bg_pcd = bg_pcd.voxel_down_sample(voxel_size)
        scene_pcd = scene_pcd.voxel_down_sample(voxel_size)
        print(f"  降采样后 背景: {len(bg_pcd.points):,}, 场景: {len(scene_pcd.points):,}")

    # ========== 3. 点云相减 ==========
    print(f"\n点云相减 (距离阈值 = {distance_threshold}mm)...")
    
    bg_pts = np.asarray(bg_pcd.points)
    scene_pts = np.asarray(scene_pcd.points)

    # 构建背景点云的 KD 树，加速最近邻搜索
    bg_pcd_tree = o3d.geometry.KDTreeFlann(bg_pcd)
    
    foreground_indices = []
    distances_all = np.zeros(len(scene_pts))

    for i, pt in enumerate(scene_pts):
        # 在背景点云中搜索最近点
        _, idx, dist_sq = bg_pcd_tree.search_knn_vector_3d(pt, 1)
        dist = np.sqrt(dist_sq[0])
        distances_all[i] = dist
        
        if dist > distance_threshold:
            foreground_indices.append(i)

    n_fg = len(foreground_indices)
    print(f"  前景点: {n_fg:,} / {len(scene_pts):,} ({n_fg/len(scene_pts)*100:.1f}%)")

    # ========== 4. 提取前景点云 ==========
    fg_pcd = scene_pcd.select_by_index(foreground_indices)
    fg_pcd.paint_uniform_color([1.0, 0.0, 0.0])  # 红色 = 工件

    # ========== 5. 保存 ==========
    o3d.io.write_point_cloud(str(output_dir / "foreground.pcd"), fg_pcd)
    print(f"\n保存: {output_dir / 'foreground.pcd'}")

    # ========== 6. 可视化 ==========
    if visualize:
        # 6.1 场景点云按距离着色
        scene_colored = o3d.geometry.PointCloud(scene_pcd)
        # 归一化距离到 [0, 1]
        d_norm = np.clip(distances_all / distance_threshold, 0, 1)
        colors = np.zeros((len(scene_pts), 3))
        # 距离小 = 蓝色（背景），距离大 = 红色（工件）
        colors[:, 0] = d_norm          # R 通道
        colors[:, 2] = 1.0 - d_norm   # B 通道
        scene_colored.colors = o3d.utility.Vector3dVector(colors)
        o3d.io.write_point_cloud(str(output_dir / "scene_distance_colored.pcd"), scene_colored)

        # 6.2 三个窗口可视化
        # 窗口 1: 背景点云（绿色）
        bg_vis = o3d.geometry.PointCloud(bg_pcd)
        bg_vis.paint_uniform_color([0.0, 1.0, 0.0])
        o3d.visualization.draw_geometries(
            [bg_vis],
            window_name="背景点云（绿色）",
            width=800, height=600,
        )

        # 窗口 2: 场景点云 + 背景点云叠加
        scene_vis = o3d.geometry.PointCloud(scene_pcd)
        scene_vis.paint_uniform_color([0.5, 0.5, 0.5])
        o3d.visualization.draw_geometries(
            [bg_vis, scene_vis],
            window_name="背景(绿) + 场景(灰)",
            width=800, height=600,
        )

        # 窗口 3: 前景工件点云（红色）
        o3d.visualization.draw_geometries(
            [fg_pcd],
            window_name=f"工件点云（红色，阈值={distance_threshold}mm）",
            width=800, height=600,
        )

    return fg_pcd, distances_all


# ========== 使用示例 ==========
if __name__ == "__main__":
    dataset = Path(r"D:\BoChu\UnetSeg\UnetSeg\3D\dataset")
    bg_path = dataset / "2026-04-27-19-24-32-607-bg" / "cloud.pcd"
    scene_path = dataset / "2026-04-26-18-28-16-162" / "cloud.pcd"
    output = Path(r"D:\BoChu\UnetSeg\UnetSeg\3D\baseline outputs\subtraction")

    fg_pcd, dists = subtract_point_clouds(
        bg_pcd_path=str(bg_path),
        scene_pcd_path=str(scene_path),
        output_dir=str(output),
        distance_threshold=10.0,
        voxel_size=2.0,
        visualize=True,
    )