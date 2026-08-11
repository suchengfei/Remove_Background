#include "rmb/evaluate.hpp"

#include <stdexcept>

namespace rmb {

CountMetrics calculate_counts(
    const ImageU8& prediction,
    const ImageU8& ground_truth,
    int threshold
) {
    if (!prediction.same_shape(ground_truth))
        throw std::invalid_argument("Evaluation masks must be matching grayscale images");
    CountMetrics counts;
    for (int y = 0; y < prediction.rows; ++y) {
        for (int x = 0; x < prediction.cols; ++x) {
            const bool pred = prediction.at(y, x) > threshold;
            const bool truth = ground_truth.at(y, x) > threshold;
            if (pred && truth) ++counts.tp;
            else if (pred) ++counts.fp;
            else if (truth) ++counts.fn;
        }
    }
    return counts;
}

Rates rates_from_counts(const CountMetrics& counts) {
    Rates rates;
    const auto positives = counts.tp + counts.fn;
    const auto predictions = counts.tp + counts.fp;
    rates.recall = positives ? static_cast<double>(counts.tp) / positives : 0.0;
    rates.precision = predictions ? static_cast<double>(counts.tp) / predictions : 0.0;
    const double sum = rates.precision + rates.recall;
    rates.f1 = sum ? 2.0 * rates.precision * rates.recall / sum : 0.0;
    return rates;
}

}  // namespace rmb
