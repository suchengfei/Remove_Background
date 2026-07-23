"""
诊断脚本：分析 3D 分割失败的原因
"""
import json
from pathlib import Path

import numpy as np
import open3d as o3d

# 路径
dataset = Path(r"D:\BoChu\UnetSeg\UnetSeg\data_test\dataset")
bg_dir = dataset / "999797" / "2026-04-27-19-24-32-607-bg"
wp_dir = dataset / "999797" / "2026-04-26-18-28-16-162"

output_dir = Path(r"D:\BoChu\UnetSeg\UnetSeg\baseline outputs")
output_dir.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("Step 1: 检查背景点云和平面拟合")
print("=" * 70)

# 1. 加载背景
depth = np.load(str(bg_dir / "depth.npy")).astype(np.float32)
with open(bg_dir / "depth_image_info.json", "r") as f:
    info = json.load(f)

x_off, y_off = info["x_offset"], info["y_offset"]
h, w = depth.shape
print(f"  depth shape: {depth.shape}")
print(f"  info: x_off={x_off}, y_off={y_off}, w={w}, h={h}")
print(f"  depth match shape: {depth.shape == (h, w)}")

# 2. 重建背景点云
valid = np.isfinite(depth)
ys, xs = np.where(valid)
bz = depth[ys, xs]
bx = xs - x_off
by = (h - 1 - ys) - y_off
bg_pts = np.column_stack([bx, by, bz])
print(f"\n  背景点云: {len(bg_pts)} 点")
print(f"  X range: [{bg_pts[:,0].min():.1f}, {bg_pts[:,0].max():.1f}]")
print(f"  Y range: [{bg_pts[:,1].min():.1f}, {bg_pts[:,1].max():.1f}]")
print(f"  Z range: [{bg_pts[:,2].min():.1f}, {bg_pts[:,2].max():.1f}]")

# 3. Voxel 降采样
bg_pcd = o3d.geometry.PointCloud()
bg_pcd.points = o3d.utility.Vector3dVector(bg_pts)
bg_pcd_down = bg_pcd.voxel_down_sample(3.0)
bg_pts_down = np.asarray(bg_pcd_down.points)
print(f"\n  降采样后: {len(bg_pts_down)} 点")
print(f"  Z range: [{bg_pts_down[:,2].min():.1f}, {bg_pts_down[:,2].max():.1f}]")

# 4. 提取台面候选点
z_thresh = np.percentile(bg_pts_down[:, 2], 80)
table_mask = bg_pts_down[:, 2] > z_thresh
table_pts = bg_pts_down[table_mask]
print(f"\n  台面候选 (Z>{z_thresh:.1f}): {len(table_pts)} 点")
print(f"  Z range: [{table_pts[:,2].min():.1f}, {table_pts[:,2].max():.1f}]")

# 5. RANSAC 拟合平面
table_pcd = o3d.geometry.PointCloud()
table_pcd.points = o3d.utility.Vector3dVector(table_pts)
plane_model, inliers = table_pcd.segment_plane(
    distance_threshold=1.5, ransac_n=3, num_iterations=2000
)
a, b, c, d = plane_model
plane_normal = np.array([a, b, c]) / np.linalg.norm([a, b, c])
print(f"\n  平面: {a:.6f}x + {b:.6f}y + {c:.6f}z + {d:.4f} = 0")
print(f"  法向量: ({plane_normal[0]:.4f}, {plane_normal[1]:.4f}, {plane_normal[2]:.4f})")
print(f"  内点: {len(inliers)}/{len(table_pts)} ({len(inliers)/len(table_pts)*100:.1f}%)")

# 验证平面方向：法向量应该大致指向相机（Z轴负方向？）
print(f"\n  平面法向量 Z 分量: {plane_normal[2]:.4f}")
print(f"  （若 Z < -0.9 表示法向量朝下，Z > 0.9 表示朝上）")

# 6. 加载工件点云
print("\n" + "=" * 70)
print("Step 2: 检查工件点云")
print("=" * 70)

wp_pcd = o3d.io.read_point_cloud(str(wp_dir / "cloud.pcd"))
wp_pts = np.asarray(wp_pcd.points)
print(f"  工件点云: {len(wp_pts)} 点")
print(f"  X range: [{wp_pts[:,0].min():.1f}, {wp_pts[:,0].max():.1f}]")
print(f"  Y range: [{wp_pts[:,1].min():.1f}, {wp_pts[:,1].max():.1f}]")
print(f"  Z range: [{wp_pts[:,2].min():.1f}, {wp_pts[:,2].max():.1f}]")

# 7. Voxel 降采样
wp_pcd_down = wp_pcd.voxel_down_sample(1.0)
wp_pts_down = np.asarray(wp_pcd_down.points)
print(f"\n  降采样后: {len(wp_pts_down)} 点")

# 8. 计算到平面距离（原始工件点云）
distances = np.abs(a * wp_pts[:, 0] + b * wp_pts[:, 1] + c * wp_pts[:, 2] + d) / \
            np.sqrt(a**2 + b**2 + c**2)
print(f"\n  距离分布:")
print(f"    min={distances.min():.2f}, p1={np.percentile(distances,1):.2f}, "
      f"p25={np.percentile(distances,25):.2f}, p50={np.percentile(distances,50):.2f}")
print(f"    p75={np.percentile(distances,75):.2f}, p90={np.percentile(distances,90):.2f}, "
      f"p99={np.percentile(distances,99):.2f}, max={distances.max():.2f}")

# 9. 检查距离阈值的覆盖情况
for thresh in [1, 3, 5, 8, 10, 15, 20]:
    mask = distances > thresh
    print(f"    thresh={thresh:>2.0f}mm: 前景={mask.sum():>8} ({mask.sum()/len(wp_pts)*100:>5.1f}%)")

# 10. 法向量估计（降采样后）
print("\n" + "=" * 70)
print("Step 3: 检查法向量估计")
print("=" * 70)

wp_pcd_down.estimate_normals(
    search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=10.0, max_nn=30)
)
wp_pcd_down.orient_normals_towards_camera_location()
wp_normals = np.asarray(wp_pcd_down.normals)

# 计算夹角
plane_n_broadcast = np.tile(plane_normal, (len(wp_pts_down), 1))
n1_u = wp_normals / (np.linalg.norm(wp_normals, axis=1, keepdims=True) + 1e-8)
n2_u = plane_n_broadcast / (np.linalg.norm(plane_n_broadcast, axis=1, keepdims=True) + 1e-8)
cos = np.clip(np.sum(n1_u * n2_u, axis=1), -1.0, 1.0)
angles = np.arccos(np.abs(cos))
angles_deg = np.degrees(angles)

print(f"  法向量夹角分布:")
print(f"    min={angles_deg.min():.1f}°, p1={np.percentile(angles_deg,1):.1f}°, "
      f"p25={np.percentile(angles_deg,25):.1f}°, p50={np.percentile(angles_deg,50):.1f}°")
print(f"    p75={np.percentile(angles_deg,75):.1f}°, p90={np.percentile(angles_deg,90):.1f}°, "
      f"p99={np.percentile(angles_deg,99):.1f}°, max={angles_deg.max():.1f}°")

# 11. 检查双重阈值效果
print("\n" + "=" * 70)
print("Step 4: 检查双重阈值效果")
print("=" * 70)

# 将距离从原始点云映射到降采样点云（近似：最近点）
from scipy.spatial import cKDTree
tree = cKDTree(wp_pts)
_, nearest_idx = tree.query(wp_pts_down)
distances_down = distances[nearest_idx]

for angle_thresh in [5, 10, 15, 20, 30]:
    for dist_thresh in [1, 3, 5, 8, 10]:
        fg = (distances_down > dist_thresh) | (angles_deg > angle_thresh)
        print(f"  dist>{dist_thresh:>2.0f} OR angle>{angle_thresh:>2.0f}°: "
              f"fg={fg.sum():>8} ({fg.sum()/len(wp_pts_down)*100:>5.1f}%)")
    print()

# 12. 保存诊断可视化
print("=" * 70)
print("Step 5: 保存诊断点云")
print("=" * 70)

# 按距离给工件点云着色
colors = np.zeros((len(wp_pts), 3))
d_norm = np.clip(distances / np.percentile(distances, 95), 0, 1)
colors[:, 0] = d_norm  # 红色 = 距离大
colors[:, 2] = 1 - d_norm  # 蓝色 = 距离小
wp_pcd.colors = o3d.utility.Vector3dVector(colors)
o3d.io.write_point_cloud(str(output_dir / "diagnose_distance.pcd"), wp_pcd)
print(f"  diagnose_distance.pcd: 红色=距离大，蓝色=距离小")

# 按夹角给降采样工件点云着色
colors2 = np.zeros((len(wp_pts_down), 3))
a_norm = np.clip(angles_deg / 90.0, 0, 1)
colors2[:, 0] = a_norm
colors2[:, 2] = 1 - a_norm
wp_pcd_down.colors = o3d.utility.Vector3dVector(colors2)
o3d.io.write_point_cloud(str(output_dir / "diagnose_angle.pcd"), wp_pcd_down)
print(f"  diagnose_angle.pcd: 红色=夹角大，蓝色=夹角小")

print(f"\n请在 Open3D 中查看这两个文件，观察颜色和工件位置是否对应。")
