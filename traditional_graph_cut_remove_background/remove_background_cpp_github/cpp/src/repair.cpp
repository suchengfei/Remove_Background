#include "rmb/repair.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <queue>
#include <stdexcept>

namespace rmb {
namespace {

struct Offset { int x; int y; };

std::vector<Offset> disk_offsets(int radius) {
    std::vector<Offset> offsets;
    for (int dy = -radius; dy <= radius; ++dy)
        for (int dx = -radius; dx <= radius; ++dx)
            if (dx * dx + dy * dy <= radius * radius)
                offsets.push_back({dx, dy});
    return offsets;
}

ImageU8 dilate_binary(const ImageU8& mask, const std::vector<Offset>& offsets) {
    ImageU8 output(mask.rows, mask.cols, 0);
    for (int y = 0; y < mask.rows; ++y) {
        for (int x = 0; x < mask.cols; ++x) {
            if (!mask.at(y, x)) continue;
            for (const auto& offset : offsets) {
                const int ny = y - offset.y, nx = x - offset.x;
                if (ny >= 0 && ny < mask.rows && nx >= 0 && nx < mask.cols)
                    output.at(ny, nx) = 255;
            }
        }
    }
    return output;
}

ImageU8 erode_binary(const ImageU8& mask, const std::vector<Offset>& offsets) {
    ImageU8 output(mask.rows, mask.cols, 255);
    for (int y = 0; y < mask.rows; ++y) {
        for (int x = 0; x < mask.cols; ++x) {
            for (const auto& offset : offsets) {
                const int sy = y + offset.y, sx = x + offset.x;
                if (sy < 0 || sy >= mask.rows || sx < 0 || sx >= mask.cols ||
                    !mask.at(sy, sx)) {
                    output.at(y, x) = 0;
                    break;
                }
            }
        }
    }
    return output;
}

ImageU8 close_binary(const ImageU8& mask, int radius) {
    if (radius <= 0) return mask;
    const auto offsets = disk_offsets(radius);
    return erode_binary(dilate_binary(mask, offsets), offsets);
}

ImageU8 component_area_filter(const ImageU8& mask, std::size_t max_area) {
    ImageU8 visited(mask.rows, mask.cols, 0);
    ImageU8 output(mask.rows, mask.cols, 0);
    const std::array<Offset, 8> neighbours{{
        {-1, -1}, {0, -1}, {1, -1}, {-1, 0},
        {1, 0}, {-1, 1}, {0, 1}, {1, 1}
    }};
    for (int y = 0; y < mask.rows; ++y) {
        for (int x = 0; x < mask.cols; ++x) {
            if (!mask.at(y, x) || visited.at(y, x)) continue;
            std::vector<Offset> component;
            std::vector<Offset> stack{{x, y}};
            visited.at(y, x) = 1;
            while (!stack.empty()) {
                const auto point = stack.back();
                stack.pop_back();
                component.push_back(point);
                for (const auto& delta : neighbours) {
                    const int nx = point.x + delta.x, ny = point.y + delta.y;
                    if (nx >= 0 && nx < mask.cols && ny >= 0 && ny < mask.rows &&
                        mask.at(ny, nx) &&
                        !visited.at(ny, nx)) {
                        visited.at(ny, nx) = 1;
                        stack.push_back({nx, ny});
                    }
                }
            }
            if (component.size() <= max_area)
                for (const auto& point : component)
                    output.at(point.y, point.x) = 255;
        }
    }
    return output;
}

std::size_t finite_count(const ImageF32& image) {
    std::size_t count = 0;
    for (int y = 0; y < image.rows; ++y)
        for (int x = 0; x < image.cols; ++x)
            if (std::isfinite(image.at(y, x))) ++count;
    return count;
}

}  // namespace

ImageF32 rasterize_depth_to_canvas(
    const std::vector<DepthPoint>& depth,
    const std::vector<DepthPoint>& diff_rows,
    int height,
    int width,
    double pixel_size
) {
    if (diff_rows.empty()) throw std::invalid_argument("Diff rows cannot be empty");
    std::int64_t xmin = std::numeric_limits<std::int64_t>::max();
    std::int64_t xmax = std::numeric_limits<std::int64_t>::min();
    std::int64_t ymin = xmin, ymax = xmax;
    for (const auto& row : diff_rows) {
        const auto x = static_cast<std::int64_t>(std::nearbyint(row.x / pixel_size));
        const auto y = static_cast<std::int64_t>(std::nearbyint(row.y / pixel_size));
        xmin = std::min(xmin, x); xmax = std::max(xmax, x);
        ymin = std::min(ymin, y); ymax = std::max(ymax, y);
    }
    ImageF32 output(height, width, std::numeric_limits<float>::quiet_NaN());
    for (const auto& row : depth) {
        const auto x = static_cast<std::int64_t>(std::nearbyint(row.x / pixel_size));
        const auto y = static_cast<std::int64_t>(std::nearbyint(row.y / pixel_size));
        if (x < xmin || x > xmax || y < ymin || y > ymax) continue;
        const int col = static_cast<int>(x - xmin);
        const int canvas_row = static_cast<int>(ymax - y);
        if (canvas_row >= 0 && canvas_row < height && col >= 0 && col < width)
            output.at(canvas_row, col) = static_cast<float>(row.depth);
    }
    return output;
}

ImageU8 repair_missing_mask(
    const ImageU8& graphcut,
    const ImageF32& cloud_depth,
    const ImageF32& background_depth,
    const RepairConfig& config,
    RepairStats* stats
) {
    if (graphcut.rows != cloud_depth.rows || graphcut.cols != cloud_depth.cols ||
        graphcut.rows != background_depth.rows ||
        graphcut.cols != background_depth.cols)
        throw std::invalid_argument("Repair inputs must have matching shapes/types");
    const auto offsets = disk_offsets(config.radius);
    const ImageU8 support = erode_binary(dilate_binary(graphcut, offsets), offsets);
    ImageU8 candidates(graphcut.rows, graphcut.cols, 0);
    for (int y = 0; y < graphcut.rows; ++y) {
        for (int x = 0; x < graphcut.cols; ++x) {
            if (support.at(y, x) &&
                std::isfinite(background_depth.at(y, x)) &&
                !std::isfinite(cloud_depth.at(y, x)))
                candidates.at(y, x) = 255;
        }
    }
    const ImageU8 missing = component_area_filter(candidates, config.max_hole_area);
    ImageU8 before_close = graphcut;
    for (int y = 0; y < graphcut.rows; ++y)
        for (int x = 0; x < graphcut.cols; ++x)
            if (missing.at(y, x))
                before_close.at(y, x) = 255;
    const ImageU8 refined = close_binary(before_close, config.final_close_radius);
    if (stats) {
        stats->graphcut_pixels = count_nonzero(graphcut);
        stats->cloud_depth_pixels = finite_count(cloud_depth);
        stats->background_depth_pixels = finite_count(background_depth);
        stats->missing_pixels = count_nonzero(missing);
        stats->filled_pixels = 0;
        stats->final_close_added_pixels = 0;
        for (int y = 0; y < graphcut.rows; ++y) {
            for (int x = 0; x < graphcut.cols; ++x) {
                if (before_close.at(y, x) &&
                    !graphcut.at(y, x)) ++stats->filled_pixels;
                if (refined.at(y, x) &&
                    !before_close.at(y, x))
                    ++stats->final_close_added_pixels;
            }
        }
        stats->refined_pixels = count_nonzero(refined);
    }
    return refined;
}

}  // namespace rmb
