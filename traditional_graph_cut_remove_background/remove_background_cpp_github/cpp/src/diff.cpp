#include "rmb/diff.hpp"

#include "rmb/image.hpp"
#include "rmb/pcd.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace rmb {
namespace {

std::uint64_t coordinate_key(double x, double y) {
    const auto xi = static_cast<std::int32_t>(std::nearbyint(x));
    const auto yi = static_cast<std::int32_t>(std::nearbyint(y));
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(xi)) << 32U) |
           static_cast<std::uint32_t>(yi);
}

}  // namespace

DiffResult compute_diff(
    const std::vector<DepthPoint>& cloud,
    const std::vector<DepthPoint>& background
) {
    std::unordered_map<std::uint64_t, double> lookup;
    lookup.reserve(background.size());
    for (const auto& row : background)
        lookup[coordinate_key(row.x, row.y)] = row.depth;
    DiffResult result;
    result.cloud_pixels = cloud.size();
    result.background_pixels = background.size();
    result.rows.reserve(std::min(cloud.size(), background.size()));
    for (const auto& row : cloud) {
        const auto found = lookup.find(coordinate_key(row.x, row.y));
        if (found != lookup.end())
            result.rows.push_back({row.x, row.y, row.depth - found->second});
    }
    return result;
}

DiffResult diff_pcd_files(
    const fs::path& cloud_path,
    const fs::path& background_path,
    double pixel_size
) {
    auto background = pointcloud_to_depth(read_pcd_xyz(background_path), pixel_size);
    auto cloud = pointcloud_to_depth(read_pcd_xyz(cloud_path), pixel_size);
    return compute_diff(cloud, background);
}

void save_diff_png(
    const fs::path& path,
    const std::vector<DepthPoint>& rows,
    double pixel_size
) {
    if (rows.empty()) throw std::runtime_error("Cannot rasterize an empty diff");
    std::int64_t cmin = std::numeric_limits<std::int64_t>::max();
    std::int64_t cmax = std::numeric_limits<std::int64_t>::min();
    std::int64_t rmin = cmin, rmax = cmax;
    for (const auto& row : rows) {
        const auto col = static_cast<std::int64_t>(std::nearbyint(row.x / pixel_size));
        const auto y = static_cast<std::int64_t>(std::nearbyint(row.y / pixel_size));
        cmin = std::min(cmin, col); cmax = std::max(cmax, col);
        rmin = std::min(rmin, y); rmax = std::max(rmax, y);
    }
    ImageU8 image(
        static_cast<int>(rmax - rmin + 1),
        static_cast<int>(cmax - cmin + 1),
        0
    );
    for (const auto& row : rows) {
        const auto col = static_cast<int>(std::nearbyint(row.x / pixel_size) - cmin);
        const auto y = static_cast<std::int64_t>(std::nearbyint(row.y / pixel_size));
        // numpy astype(uint8) truncates after clipping.
        const double clipped = std::clamp(row.depth, 0.0, 255.0);
        image.at(static_cast<int>(rmax - y), col) =
            static_cast<std::uint8_t>(clipped);
    }
    write_grayscale_png(path, image);
}

}  // namespace rmb
