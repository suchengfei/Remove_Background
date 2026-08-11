#pragma once

#include "rmb/image.hpp"
#include "rmb/types.hpp"

namespace rmb {

CountMetrics calculate_counts(
    const ImageU8& prediction,
    const ImageU8& ground_truth,
    int threshold = 127
);
Rates rates_from_counts(const CountMetrics& counts);

}  // namespace rmb
