#include "rmb/image.hpp"

#include <cstring>
#include <filesystem>
#include <stdexcept>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

namespace rmb {

ImageU8 read_grayscale_png(const fs::path& path) {
    int width{}, height{}, channels{};
    stbi_uc* pixels = stbi_load(path.string().c_str(), &width, &height, &channels, 1);
    if (!pixels)
        throw std::runtime_error(
            "Cannot read PNG " + path.string() + ": " + stbi_failure_reason()
        );
    ImageU8 result(height, width);
    std::memcpy(result.data(), pixels, result.total());
    stbi_image_free(pixels);
    return result;
}

void write_grayscale_png(const fs::path& path, const ImageU8& image) {
    if (image.empty()) throw std::invalid_argument("Cannot write an empty image");
    if (!path.parent_path().empty()) fs::create_directories(path.parent_path());
    if (!stbi_write_png(
            path.string().c_str(), image.cols, image.rows, 1,
            image.data(), image.cols))
        throw std::runtime_error("Cannot write PNG: " + path.string());
}

std::size_t count_nonzero(const ImageU8& image) {
    return static_cast<std::size_t>(std::count_if(
        image.data(), image.data() + image.total(),
        [](std::uint8_t value) { return value != 0; }
    ));
}

}  // namespace rmb
