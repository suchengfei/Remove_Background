#pragma once

#include "rmb/types.hpp"

namespace rmb {

std::vector<PointXYZ> read_pcd_xyz(const fs::path& path);
std::vector<DepthPoint> pointcloud_to_depth(
    const std::vector<PointXYZ>& points,
    double pixel_size = 5.0
);

}  // namespace rmb
