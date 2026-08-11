#pragma once

#include "rmb/image.hpp"
#include "rmb/types.hpp"

namespace rmb {

struct ExtractionStats {
    std::size_t input_points{};
    std::size_t output_points{};
    std::size_t foreground_pixels_before{};
    std::size_t foreground_pixels_after{};
};

// One independently selectable workpiece region in the final 2D mask.
// Components are returned from largest to smallest.
struct MaskComponent {
    ImageU8 mask;
    std::size_t pixels{};
};

// Remove 8-connected foreground components smaller than min_component_pixels.
// If every component is smaller, retain the original mask to avoid exporting
// an unexpectedly empty workpiece.
ImageU8 remove_small_mask_components(
    const ImageU8& mask,
    std::size_t min_component_pixels
);

// Remove small foreground regions using the same rule as extraction, then
// split the retained foreground into 8-connected workpiece masks.
std::vector<MaskComponent> split_mask_components(
    const ImageU8& mask,
    std::size_t min_component_pixels
);
// Select source-cloud points whose XY grid cell is a foreground mask pixel.
// `diff_rows` defines the exact canvas origin and size used to create the PNG.
// All PCD fields are retained in the output; binary_compressed input is written
// as ordinary binary PCD because selected records are no longer contiguous.
ExtractionStats extract_foreground_pcd(
    const fs::path& cloud_path,
    const ImageU8& mask,
    const std::vector<DepthPoint>& diff_rows,
    const fs::path& output_path,
    double pixel_size = 5.0,
    std::size_t min_component_pixels = 0
);

}  // namespace rmb
