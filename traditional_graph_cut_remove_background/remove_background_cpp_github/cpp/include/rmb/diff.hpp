#pragma once

#include "rmb/types.hpp"

namespace rmb {

DiffResult compute_diff(
    const std::vector<DepthPoint>& cloud,
    const std::vector<DepthPoint>& background
);
DiffResult diff_pcd_files(
    const fs::path& cloud_path,
    const fs::path& background_path,
    double pixel_size = 5.0
);
void save_diff_png(
    const fs::path& path,
    const std::vector<DepthPoint>& rows,
    double pixel_size = 5.0
);

}  // namespace rmb
