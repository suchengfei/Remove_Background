#pragma once

#include "rmb/types.hpp"

namespace rmb {

void write_depth_npy(const fs::path& path, const std::vector<DepthPoint>& rows);
std::vector<DepthPoint> read_depth_npy(const fs::path& path);

}  // namespace rmb
