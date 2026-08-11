#include "rmb/graph_cut.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "graph.h"

namespace rmb {
namespace {

class SplitMix64 {
public:
    explicit SplitMix64(std::uint64_t state) : state_(state) {}
    std::uint64_t next() {
        std::uint64_t z = (state_ += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31U);
    }
    std::size_t bounded(std::size_t bound) {
        if (bound == 0) return 0;
        // Rejection removes modulo bias and is identical in Python validation.
        const auto threshold = static_cast<std::uint64_t>(-bound) % bound;
        for (;;) {
            const auto value = next();
            if (value >= threshold) return static_cast<std::size_t>(value % bound);
        }
    }
private:
    std::uint64_t state_;
};

ImageU8 nearest_resize(const ImageU8& source, int target_height, int target_width) {
    ImageU8 target(target_height, target_width);
    std::vector<int> x_indices(target_width);
    double source_x = static_cast<double>(source.cols) / target_width * 0.5;
    for (int x = 0; x < target_width; ++x) {
        x_indices[x] = source_x < 0.0 ? -1 : static_cast<int>(source_x);
        source_x += static_cast<double>(source.cols) / target_width;
    }

    double source_y = static_cast<double>(source.rows) / target_height * 0.5;
    for (int y = 0; y < target_height; ++y) {
        const int sy = source_y < 0.0 ? -1 : static_cast<int>(source_y);
        source_y += static_cast<double>(source.rows) / target_height;
        for (int x = 0; x < target_width; ++x) {
            const int sx = x_indices[x];
            if (sy >= 0 && sy < source.rows && sx >= 0 && sx < source.cols)
                target.at(y, x) = source.at(sy, sx);
        }
    }
    return target;
}

std::vector<int> collect_candidates(const ImageU8& image, double threshold, bool fg) {
    std::vector<int> result;
    result.reserve(image.total() / 2);
    for (int y = 0; y < image.rows; ++y) {
        for (int x = 0; x < image.cols; ++x) {
            const bool selected = image.at(y, x) > threshold;
            if (selected == fg) result.push_back(y * image.cols + x);
        }
    }
    return result;
}

}  // namespace

double numpy_percentile_u8(const ImageU8& image, double percentile) {
    if (image.empty())
        throw std::invalid_argument("percentile expects a non-empty grayscale uint8 image");
    std::array<std::uint64_t, 256> histogram{};
    for (int y = 0; y < image.rows; ++y)
        for (int x = 0; x < image.cols; ++x)
            ++histogram[image.at(y, x)];
    const double rank = percentile / 100.0 * static_cast<double>(image.total() - 1);
    const auto lower_rank = static_cast<std::uint64_t>(std::floor(rank));
    const auto upper_rank = static_cast<std::uint64_t>(std::ceil(rank));
    auto value_at = [&](std::uint64_t requested) {
        std::uint64_t cumulative = 0;
        for (int value = 0; value < 256; ++value) {
            cumulative += histogram[value];
            if (cumulative > requested) return static_cast<double>(value);
        }
        return 255.0;
    };
    const double lower = value_at(lower_rank);
    const double upper = value_at(upper_rank);
    return lower + (rank - lower_rank) * (upper - lower);
}

std::vector<std::size_t> portable_sample_indices(
    std::size_t population,
    std::size_t count,
    std::uint64_t seed
) {
    count = std::min(count, population);
    std::vector<std::size_t> indices(population);
    for (std::size_t i = 0; i < population; ++i) indices[i] = i;
    SplitMix64 random(seed);
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t selected = i + random.bounded(population - i);
        std::swap(indices[i], indices[selected]);
    }
    indices.resize(count);
    return indices;
}

ImageU8 intensity_postprocess(const ImageU8& mask, const ImageU8& image) {
    ImageU8 result = mask;
    const double fg_ratio = static_cast<double>(count_nonzero(result)) / result.total();
    if (fg_ratio < 0.63) return result;
    const double p35 = numpy_percentile_u8(image, 35.0);
    const double p40 = numpy_percentile_u8(image, 40.0);
    if (p35 < 3.0 || p40 > 12.0) return result;
    const double cutoff = std::clamp(
        numpy_percentile_u8(image, 45.0) + 7.0, 18.0, 24.0
    );
    for (int y = 0; y < result.rows; ++y)
        for (int x = 0; x < result.cols; ++x)
            if (image.at(y, x) <= cutoff)
                result.at(y, x) = 0;
    return result;
}

ImageU8 segment_graph_cut(const ImageU8& grayscale, const GraphCutConfig& config) {
    if (grayscale.empty())
        throw std::invalid_argument("graph cut expects a non-empty grayscale uint8 image");
    if (config.d0 <= 0.0 || config.max_pixels == 0)
        throw std::invalid_argument("d0 and max_pixels must be positive");
    ImageU8 small = grayscale;
    if (grayscale.total() > config.max_pixels) {
        const double ratio = std::sqrt(
            static_cast<double>(config.max_pixels) / static_cast<double>(grayscale.total())
        );
        const int height = std::max(1, static_cast<int>(std::nearbyint(grayscale.rows * ratio)));
        const int width = std::max(1, static_cast<int>(std::nearbyint(grayscale.cols * ratio)));
        small = nearest_resize(grayscale, height, width);
    }
    double threshold = config.depth_threshold;
    if (config.adaptive_seed_threshold) {
        const double computed = std::clamp(
            numpy_percentile_u8(small, 35.0), 3.0, 30.0
        );
        threshold = std::max(threshold, computed);
    }
    const auto fg_candidates = collect_candidates(small, threshold, true);
    const auto bg_candidates = collect_candidates(small, threshold, false);
    if (fg_candidates.empty()) throw std::runtime_error("No foreground seed candidates");
    if (bg_candidates.empty()) throw std::runtime_error("No background seed candidates");
    const auto fg_selected = portable_sample_indices(
        fg_candidates.size(), config.n_seeds, config.seed
    );
    const auto bg_selected = portable_sample_indices(
        bg_candidates.size(), config.n_seeds,
        config.seed ^ 0xd1b54a32d192ed03ULL
    );

    const int pixels = small.rows * small.cols;
    Graph<double, double, double> graph(pixels, 2 * pixels);
    graph.add_node(pixels);
    constexpr double terminal = 1e9;
    std::vector<double> source_caps(pixels, 0.0);
    std::vector<double> sink_caps(pixels, 0.0);
    for (const auto index : fg_selected)
        source_caps[fg_candidates[index]] = terminal;
    for (const auto index : bg_selected)
        sink_caps[bg_candidates[index]] = terminal;
    for (int node = 0; node < pixels; ++node)
        graph.add_tweights(node, source_caps[node], sink_caps[node]);
    auto add_pair = [&](int a, int b) {
        const int ay = a / small.cols, ax = a % small.cols;
        const int by = b / small.cols, bx = b % small.cols;
        const double delta = std::abs(
            static_cast<double>(small.at(ay, ax)) -
            static_cast<double>(small.at(by, bx))
        );
        const double weight = std::max(config.d0 - delta, 0.0) / config.d0;
        graph.add_edge(a, b, weight, weight);
    };
    // Match PyMaxflow's add_grid_edges call order: the Python reference first
    // adds every right-neighbour edge in row-major order, then every
    // down-neighbour edge in row-major order. BK can choose different but
    // equally valid minimum cuts on ties, so insertion order matters at the
    // last few boundary pixels.
    for (int y = 0; y < small.rows; ++y)
        for (int x = 0; x + 1 < small.cols; ++x)
            add_pair(y * small.cols + x, y * small.cols + x + 1);
    for (int y = 0; y + 1 < small.rows; ++y)
        for (int x = 0; x < small.cols; ++x)
            add_pair(y * small.cols + x, (y + 1) * small.cols + x);
    graph.maxflow();
    ImageU8 mask(small.rows, small.cols, 0);
    for (int y = 0; y < small.rows; ++y)
        for (int x = 0; x < small.cols; ++x)
            if (graph.what_segment(y * small.cols + x) == SOURCE)
                mask.at(y, x) = 255;
    if (!mask.same_shape(grayscale))
        mask = nearest_resize(mask, grayscale.rows, grayscale.cols);
    if (config.intensity_postprocess) mask = intensity_postprocess(mask, grayscale);
    return mask;
}

}  // namespace rmb
