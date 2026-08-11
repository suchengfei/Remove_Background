#include "rmb/pcd.hpp"

#include <algorithm>
#include <bitset>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace rmb {
namespace {

struct Field {
    std::string name;
    int size{4};
    char type{'F'};
    int count{1};
    std::size_t offset{};
};

struct Header {
    std::vector<Field> fields;
    std::size_t points{};
    std::size_t point_step{};
    std::string data;
    std::streamoff payload{};
};

std::vector<std::string> split(const std::string& value) {
    std::istringstream stream(value);
    std::vector<std::string> parts;
    for (std::string item; stream >> item;) parts.push_back(item);
    return parts;
}

Header parse_header(std::ifstream& input, const fs::path& path) {
    std::vector<std::string> names, sizes, types, counts;
    std::size_t points = 0;
    std::string data;
    for (std::string line; std::getline(input, line);) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line.front() == '#') continue;
        const auto space = line.find_first_of(" \t");
        std::string key = line.substr(0, space);
        std::transform(key.begin(), key.end(), key.begin(), [](unsigned char c) {
            return static_cast<char>(std::toupper(c));
        });
        const std::string value =
            space == std::string::npos ? "" : line.substr(space + 1);
        if (key == "FIELDS" || key == "FIELD") names = split(value);
        else if (key == "SIZE") sizes = split(value);
        else if (key == "TYPE") types = split(value);
        else if (key == "COUNT") counts = split(value);
        else if (key == "POINTS") points = std::stoull(value);
        else if (key == "WIDTH" && points == 0) points = std::stoull(value);
        else if (key == "DATA") {
            data = split(value).empty() ? "ascii" : split(value).front();
            break;
        }
    }
    if (names.empty() || data.empty()) {
        throw std::runtime_error("Invalid PCD header: " + path.string());
    }
    Header header;
    header.points = points;
    header.data = data;
    header.payload = input.tellg();
    for (std::size_t i = 0; i < names.size(); ++i) {
        Field field;
        field.name = names[i];
        field.size = i < sizes.size() ? std::stoi(sizes[i]) : 4;
        field.type = i < types.size() ? types[i].front() : 'F';
        field.count = i < counts.size() ? std::stoi(counts[i]) : 1;
        field.offset = header.point_step;
        header.point_step += static_cast<std::size_t>(field.size * field.count);
        header.fields.push_back(field);
    }
    return header;
}

std::vector<std::uint8_t> lzf_decompress(
    const std::vector<std::uint8_t>& input,
    std::size_t expected
) {
    std::vector<std::uint8_t> output(expected);
    std::size_t in = 0, out = 0;
    while (in < input.size()) {
        const unsigned ctrl = input[in++];
        if (ctrl < 32) {
            const std::size_t length = ctrl + 1;
            if (in + length > input.size() || out + length > output.size())
                throw std::runtime_error("Corrupt LZF literal");
            std::copy_n(input.begin() + static_cast<std::ptrdiff_t>(in),
                        length, output.begin() + static_cast<std::ptrdiff_t>(out));
            in += length;
            out += length;
            continue;
        }
        std::size_t length = ctrl >> 5;
        std::size_t offset = (ctrl & 0x1fU) << 8U;
        if (length == 7) {
            if (in >= input.size()) throw std::runtime_error("Corrupt LZF length");
            length += input[in++];
        }
        if (in >= input.size()) throw std::runtime_error("Corrupt LZF offset");
        offset += input[in++];
        if (offset + 1 > out) throw std::runtime_error("Invalid LZF back reference");
        std::size_t ref = out - offset - 1;
        length += 2;
        if (out + length > output.size()) throw std::runtime_error("LZF output overflow");
        while (length--) output[out++] = output[ref++];
    }
    if (out != expected) throw std::runtime_error("LZF size mismatch");
    return output;
}

template <typename T>
T read_scalar(const std::uint8_t* bytes, bool swap) {
    T value{};
    std::memcpy(&value, bytes, sizeof(T));
    if (swap) {
        auto* first = reinterpret_cast<std::uint8_t*>(&value);
        std::reverse(first, first + sizeof(T));
    }
    return value;
}

float field_as_float(const std::uint8_t* bytes, const Field& field, bool swap) {
    if (field.type == 'F' && field.size == 4) return read_scalar<float>(bytes, swap);
    if (field.type == 'F' && field.size == 8)
        return static_cast<float>(read_scalar<double>(bytes, swap));
    if (field.type == 'I' && field.size == 4)
        return static_cast<float>(read_scalar<std::int32_t>(bytes, swap));
    if (field.type == 'U' && field.size == 4)
        return static_cast<float>(read_scalar<std::uint32_t>(bytes, swap));
    if (field.type == 'I' && field.size == 2)
        return static_cast<float>(read_scalar<std::int16_t>(bytes, swap));
    if (field.type == 'U' && field.size == 2)
        return static_cast<float>(read_scalar<std::uint16_t>(bytes, swap));
    if (field.type == 'I' && field.size == 1)
        return static_cast<float>(*reinterpret_cast<const std::int8_t*>(bytes));
    if (field.type == 'U' && field.size == 1) return static_cast<float>(*bytes);
    throw std::runtime_error("Unsupported PCD scalar type");
}

const Field& require_field(const Header& header, std::string_view name) {
    const auto it = std::find_if(header.fields.begin(), header.fields.end(),
        [&](const Field& field) { return field.name == name; });
    if (it == header.fields.end())
        throw std::runtime_error("PCD is missing field " + std::string(name));
    return *it;
}

std::uint64_t key_for(std::int32_t x, std::int32_t y) {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(x)) << 32U) |
           static_cast<std::uint32_t>(y);
}

}  // namespace

std::vector<PointXYZ> read_pcd_xyz(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot open PCD: " + path.string());
    const Header header = parse_header(input, path);
    const Field& fx = require_field(header, "x");
    const Field& fy = require_field(header, "y");
    const Field& fz = require_field(header, "z");
    std::vector<PointXYZ> points;
    points.reserve(header.points);

    if (header.data == "ascii") {
        for (std::size_t row = 0; row < header.points; ++row) {
            std::vector<double> values;
            values.reserve(header.fields.size());
            for (std::size_t i = 0; i < header.fields.size(); ++i) {
                double value{};
                if (!(input >> value)) throw std::runtime_error("Truncated ASCII PCD");
                values.push_back(value);
            }
            auto index_of = [&](const Field& target) {
                return static_cast<std::size_t>(&target - header.fields.data());
            };
            points.push_back({
                static_cast<float>(values[index_of(fx)]),
                static_cast<float>(values[index_of(fy)]),
                static_cast<float>(values[index_of(fz)])
            });
        }
        return points;
    }

    bool compressed = header.data == "binary_compressed";
    const bool swap = header.data == "binary_big_endian";
    if (!compressed && header.data != "binary" && !swap)
        throw std::runtime_error("Unsupported PCD DATA format: " + header.data);

    std::vector<std::uint8_t> payload;
    if (compressed) {
        std::uint32_t compressed_size{}, uncompressed_size{};
        input.read(reinterpret_cast<char*>(&compressed_size), 4);
        input.read(reinterpret_cast<char*>(&uncompressed_size), 4);
        std::vector<std::uint8_t> packed(compressed_size);
        input.read(reinterpret_cast<char*>(packed.data()),
                   static_cast<std::streamsize>(packed.size()));
        if (!input) throw std::runtime_error("Truncated compressed PCD");
        payload = lzf_decompress(packed, uncompressed_size);
    } else {
        payload.resize(header.points * header.point_step);
        input.read(reinterpret_cast<char*>(payload.data()),
                   static_cast<std::streamsize>(payload.size()));
        if (!input) throw std::runtime_error("Truncated binary PCD");
    }

    if (!compressed) {
        for (std::size_t i = 0; i < header.points; ++i) {
            const auto* row = payload.data() + i * header.point_step;
            points.push_back({
                field_as_float(row + fx.offset, fx, swap),
                field_as_float(row + fy.offset, fy, swap),
                field_as_float(row + fz.offset, fz, swap)
            });
        }
    } else {
        auto block_offset = [&](const Field& target) {
            std::size_t offset = 0;
            for (const auto& field : header.fields) {
                if (&field == &target) return offset;
                offset += header.points *
                          static_cast<std::size_t>(field.size * field.count);
            }
            return offset;
        };
        const auto ox = block_offset(fx), oy = block_offset(fy), oz = block_offset(fz);
        for (std::size_t i = 0; i < header.points; ++i) {
            points.push_back({
                field_as_float(payload.data() + ox + i * fx.size, fx, false),
                field_as_float(payload.data() + oy + i * fy.size, fy, false),
                field_as_float(payload.data() + oz + i * fz.size, fz, false)
            });
        }
    }
    return points;
}

std::vector<DepthPoint> pointcloud_to_depth(
    const std::vector<PointXYZ>& points,
    double pixel_size
) {
    std::unordered_map<std::uint64_t, double> depths;
    depths.reserve(points.size() / 2);
    for (const auto& point : points) {
        // nearbyint follows round-to-nearest-even, matching numpy.round's default.
        const auto x = static_cast<std::int32_t>(std::nearbyint(point.x / pixel_size));
        const auto y = static_cast<std::int32_t>(std::nearbyint(point.y / pixel_size));
        const auto key = key_for(x, y);
        const auto found = depths.find(key);
        if (found == depths.end()) depths.emplace(key, point.z);
        else if (point.z > found->second) found->second = point.z;
    }
    std::vector<DepthPoint> result;
    result.reserve(depths.size());
    for (const auto& [key, depth] : depths) {
        const auto x = static_cast<std::int32_t>(key >> 32U);
        const auto y = static_cast<std::int32_t>(key & 0xffffffffU);
        result.push_back({x * pixel_size, y * pixel_size, depth});
    }
    std::sort(result.begin(), result.end(), [](const auto& a, const auto& b) {
        return a.x < b.x || (a.x == b.x && a.y < b.y);
    });
    return result;
}

}  // namespace rmb
