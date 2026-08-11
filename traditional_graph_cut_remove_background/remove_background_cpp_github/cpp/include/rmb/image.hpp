#pragma once

#include "rmb/types.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace rmb {

template <typename T>
class Image {
public:
    int rows{};
    int cols{};

    Image() = default;
    Image(int height, int width, T value = T{})
        : rows(height), cols(width),
          data_(static_cast<std::size_t>(height) * width, value) {
        if (height < 0 || width < 0) throw std::invalid_argument("Negative image size");
    }
    bool empty() const noexcept { return rows == 0 || cols == 0; }
    std::size_t total() const noexcept {
        return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    }
    T& at(int y, int x) { return data_.at(static_cast<std::size_t>(y) * cols + x); }
    const T& at(int y, int x) const {
        return data_.at(static_cast<std::size_t>(y) * cols + x);
    }
    T* data() noexcept { return data_.data(); }
    const T* data() const noexcept { return data_.data(); }
    bool same_shape(const Image& other) const noexcept {
        return rows == other.rows && cols == other.cols;
    }
private:
    std::vector<T> data_;
};

using ImageU8 = Image<std::uint8_t>;
using ImageF32 = Image<float>;

ImageU8 read_grayscale_png(const fs::path& path);
void write_grayscale_png(const fs::path& path, const ImageU8& image);
std::size_t count_nonzero(const ImageU8& image);

}  // namespace rmb
