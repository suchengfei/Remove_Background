#pragma once

#include "rmb/image.hpp"
#include "rmb/types.hpp"

namespace rmb {

ImageF32 rasterize_depth_to_canvas(
    const std::vector<DepthPoint>& depth,
    const std::vector<DepthPoint>& diff_rows,
    int height,
    int width,
    double pixel_size
);
ImageU8 repair_missing_mask(
    const ImageU8& graphcut,
    const ImageF32& cloud_depth,
    const ImageF32& background_depth,
    const RepairConfig& config,
    RepairStats* stats = nullptr
);

}  // namespace rmb
