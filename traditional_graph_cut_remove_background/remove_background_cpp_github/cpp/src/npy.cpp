#include "rmb/npy.hpp"

#include <array>
#include <cstring>
#include <fstream>
#include <regex>
#include <stdexcept>

namespace rmb {

void write_depth_npy(const fs::path& path, const std::vector<DepthPoint>& rows) {
    std::ofstream output(path, std::ios::binary);
    if (!output) throw std::runtime_error("Cannot create NPY: " + path.string());
    std::string header = "{'descr': '<f8', 'fortran_order': False, 'shape': (" +
                         std::to_string(rows.size()) + ", 3), }";
    const std::size_t prefix = 10;
    const std::size_t padding = 16 - ((prefix + header.size() + 1) % 16);
    header.append(padding, ' ');
    header.push_back('\n');
    const std::array<unsigned char, 8> magic{
        0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0
    };
    output.write(reinterpret_cast<const char*>(magic.data()), magic.size());
    const auto length = static_cast<std::uint16_t>(header.size());
    output.put(static_cast<char>(length & 0xffU));
    output.put(static_cast<char>((length >> 8U) & 0xffU));
    output.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (const auto& row : rows) {
        const std::array<double, 3> values{row.x, row.y, row.depth};
        output.write(reinterpret_cast<const char*>(values.data()), sizeof(values));
    }
}

std::vector<DepthPoint> read_depth_npy(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot open NPY: " + path.string());
    std::array<unsigned char, 8> magic{};
    input.read(reinterpret_cast<char*>(magic.data()), magic.size());
    if (magic[0] != 0x93 || std::memcmp(magic.data() + 1, "NUMPY", 5) != 0)
        throw std::runtime_error("Invalid NPY file: " + path.string());
    if (magic[6] != 1)
        throw std::runtime_error("Only NPY v1.0 is supported");
    const auto lo = static_cast<unsigned char>(input.get());
    const auto hi = static_cast<unsigned char>(input.get());
    const std::size_t header_length = lo | (static_cast<std::size_t>(hi) << 8U);
    std::string header(header_length, '\0');
    input.read(header.data(), static_cast<std::streamsize>(header.size()));
    if (header.find("'descr': '<f8'") == std::string::npos &&
        header.find("\"descr\": \"<f8\"") == std::string::npos)
        throw std::runtime_error("NPY must contain little-endian float64");
    if (header.find("False") == std::string::npos)
        throw std::runtime_error("Fortran-order NPY is unsupported");
    std::smatch match;
    if (!std::regex_search(header, match,
            std::regex(R"(\(\s*([0-9]+)\s*,\s*3\s*\))")))
        throw std::runtime_error("NPY shape must be (N, 3)");
    const std::size_t count = std::stoull(match[1].str());
    std::vector<DepthPoint> rows(count);
    for (auto& row : rows) {
        std::array<double, 3> values{};
        input.read(reinterpret_cast<char*>(values.data()), sizeof(values));
        if (!input) throw std::runtime_error("Truncated NPY payload");
        row = {values[0], values[1], values[2]};
    }
    return rows;
}

}  // namespace rmb
