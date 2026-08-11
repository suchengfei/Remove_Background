#pragma once

#include "rmb/image.hpp"
#include "rmb/types.hpp"

namespace rmb {

double numpy_percentile_u8(const ImageU8& image, double percentile);
std::vector<std::size_t> portable_sample_indices(
    std::size_t population,
    std::size_t count,
    std::uint64_t seed
);
ImageU8 segment_graph_cut(const ImageU8& grayscale, const GraphCutConfig& config);
ImageU8 intensity_postprocess(const ImageU8& mask, const ImageU8& image);

}  // namespace rmb
