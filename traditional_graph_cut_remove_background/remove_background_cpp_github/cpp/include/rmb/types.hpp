#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace rmb {

namespace fs = std::filesystem;

struct PointXYZ {
    float x{};
    float y{};
    float z{};
};

struct DepthPoint {
    double x{};
    double y{};
    double depth{};
};

struct CountMetrics {
    std::uint64_t tp{};
    std::uint64_t fp{};
    std::uint64_t fn{};
};

struct Rates {
    double recall{};
    double precision{};
    double f1{};
};

struct GraphCutConfig {
    double depth_threshold{5.0};
    bool adaptive_seed_threshold{true};
    bool intensity_postprocess{true};
    double d0{10.0};
    std::size_t n_seeds{200};
    std::size_t max_pixels{200000};
    std::uint64_t seed{0};
};

struct RepairConfig {
    double pixel_size{5.0};
    int radius{50};
    std::size_t max_hole_area{200000};
    int final_close_radius{0};
};

struct DiffResult {
    std::vector<DepthPoint> rows;
    std::size_t cloud_pixels{};
    std::size_t background_pixels{};
};

struct RepairStats {
    std::size_t graphcut_pixels{};
    std::size_t cloud_depth_pixels{};
    std::size_t background_depth_pixels{};
    std::size_t missing_pixels{};
    std::size_t filled_pixels{};
    std::size_t final_close_added_pixels{};
    std::size_t refined_pixels{};
};

}  // namespace rmb
