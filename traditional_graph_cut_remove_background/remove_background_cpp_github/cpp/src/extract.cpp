#include "rmb/extract.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>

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
        const std::string value = space == std::string::npos ? "" : line.substr(space + 1);
        if (key == "FIELDS" || key == "FIELD") names = split(value);
        else if (key == "SIZE") sizes = split(value);
        else if (key == "TYPE") types = split(value);
        else if (key == "COUNT") counts = split(value);
        else if (key == "POINTS") points = std::stoull(value);
        else if (key == "WIDTH" && points == 0) points = std::stoull(value);
        else if (key == "DATA") { data = split(value).empty() ? "ascii" : split(value).front(); break; }
    }
    if (names.empty() || data.empty()) throw std::runtime_error("Invalid PCD header: " + path.string());
    Header header;
    header.points = points;
    header.data = data;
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

const Field& require_field(const Header& header, const char* name) {
    const auto it = std::find_if(header.fields.begin(), header.fields.end(),
        [&](const Field& field) { return field.name == name; });
    if (it == header.fields.end()) throw std::runtime_error(std::string("PCD is missing field ") + name);
    return *it;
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
    if (field.type == 'F' && field.size == 8) return static_cast<float>(read_scalar<double>(bytes, swap));
    if (field.type == 'I' && field.size == 4) return static_cast<float>(read_scalar<std::int32_t>(bytes, swap));
    if (field.type == 'U' && field.size == 4) return static_cast<float>(read_scalar<std::uint32_t>(bytes, swap));
    if (field.type == 'I' && field.size == 2) return static_cast<float>(read_scalar<std::int16_t>(bytes, swap));
    if (field.type == 'U' && field.size == 2) return static_cast<float>(read_scalar<std::uint16_t>(bytes, swap));
    if (field.type == 'I' && field.size == 1) return static_cast<float>(*reinterpret_cast<const std::int8_t*>(bytes));
    if (field.type == 'U' && field.size == 1) return static_cast<float>(*bytes);
    throw std::runtime_error("Unsupported PCD scalar type");
}

std::vector<std::uint8_t> lzf_decompress(const std::vector<std::uint8_t>& input, std::size_t expected) {
    std::vector<std::uint8_t> output(expected);
    std::size_t in = 0, out = 0;
    while (in < input.size()) {
        const unsigned ctrl = input[in++];
        if (ctrl < 32) {
            const std::size_t length = ctrl + 1;
            if (in + length > input.size() || out + length > output.size()) throw std::runtime_error("Corrupt LZF literal");
            std::copy_n(input.begin() + static_cast<std::ptrdiff_t>(in), length,
                        output.begin() + static_cast<std::ptrdiff_t>(out));
            in += length; out += length;
        } else {
            std::size_t length = ctrl >> 5;
            std::size_t offset = (ctrl & 0x1fU) << 8U;
            if (length == 7) { if (in >= input.size()) throw std::runtime_error("Corrupt LZF length"); length += input[in++]; }
            if (in >= input.size()) throw std::runtime_error("Corrupt LZF offset");
            offset += input[in++];
            if (offset + 1 > out) throw std::runtime_error("Invalid LZF back reference");
            std::size_t ref = out - offset - 1;
            length += 2;
            if (out + length > output.size()) throw std::runtime_error("LZF output overflow");
            while (length--) output[out++] = output[ref++];
        }
    }
    if (out != expected) throw std::runtime_error("LZF size mismatch");
    return output;
}

struct CountPositions {
    std::streampos width;
    std::streampos points;
};

CountPositions write_header_with_placeholders(
    std::ofstream& output, const Header& header, const char* data
) {
    output << "# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\nFIELDS";
    for (const auto& field : header.fields) output << ' ' << field.name;
    output << "\nSIZE";
    for (const auto& field : header.fields) output << ' ' << field.size;
    output << "\nTYPE";
    for (const auto& field : header.fields) output << ' ' << field.type;
    output << "\nCOUNT";
    for (const auto& field : header.fields) output << ' ' << field.count;
    output << "\nWIDTH ";
    const auto width = output.tellp();
    output << std::setfill('0') << std::setw(20) << 0;
    output << "\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS ";
    const auto points = output.tellp();
    output << std::setfill('0') << std::setw(20) << 0;
    output << "\nDATA " << data << '\n';
    return {width, points};
}

void write_point_count(
    std::ofstream& output, const CountPositions& positions, std::size_t count
) {
    output.flush();
    for (const auto position : {positions.width, positions.points}) {
        output.seekp(position);
        output << std::setfill('0') << std::setw(20) << count;
    }
}

struct Grid {
    std::int64_t c_min{}, c_max{}, r_min{}, r_max{};
};

Grid make_grid(const std::vector<DepthPoint>& rows, double pixel_size, const ImageU8& mask) {
    if (rows.empty()) throw std::invalid_argument("diff NPY contains no rows");
    Grid grid{std::numeric_limits<std::int64_t>::max(), std::numeric_limits<std::int64_t>::min(),
              std::numeric_limits<std::int64_t>::max(), std::numeric_limits<std::int64_t>::min()};
    for (const auto& point : rows) {
        const auto col = static_cast<std::int64_t>(std::nearbyint(point.x / pixel_size));
        const auto row = static_cast<std::int64_t>(std::nearbyint(point.y / pixel_size));
        grid.c_min = std::min(grid.c_min, col); grid.c_max = std::max(grid.c_max, col);
        grid.r_min = std::min(grid.r_min, row); grid.r_max = std::max(grid.r_max, row);
    }
    const auto height = grid.r_max - grid.r_min + 1;
    const auto width = grid.c_max - grid.c_min + 1;
    if (height != mask.rows || width != mask.cols) {
        throw std::runtime_error("Mask dimensions do not match the diff NPY grid");
    }
    return grid;
}

bool selected_by_mask(const ImageU8& mask, const Grid& grid, float x, float y, double pixel_size) {
    const auto col = static_cast<std::int64_t>(std::nearbyint(x / pixel_size));
    const auto row = static_cast<std::int64_t>(std::nearbyint(y / pixel_size));
    if (col < grid.c_min || col > grid.c_max || row < grid.r_min || row > grid.r_max) return false;
    return mask.at(static_cast<int>(grid.r_max - row), static_cast<int>(col - grid.c_min)) > 127;
}

std::vector<std::vector<std::size_t>> foreground_components(const ImageU8& mask) {
    std::vector<std::vector<std::size_t>> components;
    std::vector<std::uint8_t> visited(mask.total(), 0);
    const std::array<std::pair<int, int>, 8> neighbours{{
        {-1, -1}, {-1, 0}, {-1, 1}, {0, -1},
        {0, 1}, {1, -1}, {1, 0}, {1, 1},
    }};
    for (int row = 0; row < mask.rows; ++row) {
        for (int col = 0; col < mask.cols; ++col) {
            const std::size_t start = static_cast<std::size_t>(row) * mask.cols + col;
            if (mask.at(row, col) <= 127 || visited[start]) continue;
            std::vector<std::size_t> component;
            component.push_back(start);
            visited[start] = 1;
            for (std::size_t cursor = 0; cursor < component.size(); ++cursor) {
                const std::size_t current = component[cursor];
                const int current_row = static_cast<int>(current / mask.cols);
                const int current_col = static_cast<int>(current % mask.cols);
                for (const auto [d_row, d_col] : neighbours) {
                    const int next_row = current_row + d_row;
                    const int next_col = current_col + d_col;
                    if (next_row < 0 || next_row >= mask.rows || next_col < 0 || next_col >= mask.cols)
                        continue;
                    const std::size_t next = static_cast<std::size_t>(next_row) * mask.cols + next_col;
                    if (mask.at(next_row, next_col) > 127 && !visited[next]) {
                        visited[next] = 1;
                        component.push_back(next);
                    }
                }
            }
            components.push_back(std::move(component));
        }
    }
    return components;
}

ImageU8 remove_small_components_impl(const ImageU8& mask, std::size_t min_component_pixels) {
    if (min_component_pixels <= 1) return mask;
    ImageU8 cleaned = mask;
    bool has_large_component = false;
    const auto components = foreground_components(mask);
    for (const auto& component : components) {
        if (component.size() < min_component_pixels) {
            for (const std::size_t index : component) cleaned.data()[index] = 0;
        } else {
            has_large_component = true;
        }
    }
    // If no component meets the fixed threshold, it is unsafe to assume the
    // sample contains only noise; retain the original foreground instead.
    return has_large_component ? cleaned : mask;
}
}  // namespace

ImageU8 remove_small_mask_components(const ImageU8& mask, std::size_t min_component_pixels) {
    return remove_small_components_impl(mask, min_component_pixels);
}

std::vector<MaskComponent> split_mask_components(
    const ImageU8& mask, std::size_t min_component_pixels
) {
    const ImageU8 cleaned = remove_small_mask_components(mask, min_component_pixels);
    const auto components = foreground_components(cleaned);
    struct PendingComponent {
        std::vector<std::size_t> pixels;
        std::size_t first_pixel{};
    };
    std::vector<PendingComponent> pending;
    pending.reserve(components.size());
    for (const auto& component : components)
        pending.push_back({component, component.front()});
    std::sort(pending.begin(), pending.end(), [](const auto& left, const auto& right) {
        if (left.pixels.size() != right.pixels.size())
            return left.pixels.size() > right.pixels.size();
        return left.first_pixel < right.first_pixel;
    });

    std::vector<MaskComponent> result;
    result.reserve(pending.size());
    for (const auto& component : pending) {
        ImageU8 component_mask(cleaned.rows, cleaned.cols, 0);
        for (const std::size_t index : component.pixels) component_mask.data()[index] = 255;
        result.push_back({std::move(component_mask), component.pixels.size()});
    }
    return result;
}

ExtractionStats extract_foreground_pcd(
    const fs::path& cloud_path, const ImageU8& mask,
    const std::vector<DepthPoint>& diff_rows, const fs::path& output_path,
    double pixel_size, std::size_t min_component_pixels
) {
    if (pixel_size <= 0) throw std::invalid_argument("pixel_size must be positive");
    std::ifstream input(cloud_path, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot open PCD: " + cloud_path.string());
    const Header header = parse_header(input, cloud_path);
    const Field& fx = require_field(header, "x");
    const Field& fy = require_field(header, "y");
    const ImageU8 filtered_mask = remove_small_mask_components(mask, min_component_pixels);
    const Grid grid = make_grid(diff_rows, pixel_size, filtered_mask);
    if (!output_path.parent_path().empty()) fs::create_directories(output_path.parent_path());
    std::ofstream output(output_path, std::ios::binary);
    if (!output) throw std::runtime_error("Cannot write PCD: " + output_path.string());

    const bool swap = header.data == "binary_big_endian";
    const char* output_data = header.data == "ascii" ? "ascii" :
        (swap ? "binary_big_endian" : "binary");
    const CountPositions count_positions =
        write_header_with_placeholders(output, header, output_data);
    ExtractionStats stats{header.points, 0, count_nonzero(mask), count_nonzero(filtered_mask)};

    if (header.data == "ascii") {
        for (std::size_t i = 0; i < header.points; ++i) {
            std::string line;
            if (!std::getline(input, line)) throw std::runtime_error("Truncated ASCII PCD");
            std::istringstream row(line);
            std::vector<double> values;
            for (const auto& field : header.fields) {
                for (int count = 0; count < field.count; ++count) {
                    double value{};
                    if (!(row >> value)) throw std::runtime_error("Invalid ASCII PCD row");
                    values.push_back(value);
                }
            }
            const auto scalar_index = [&](const Field& field) {
                std::size_t index = 0;
                for (const auto& candidate : header.fields) {
                    if (&candidate == &field) return index;
                    index += static_cast<std::size_t>(candidate.count);
                }
                return index;
            };
            if (selected_by_mask(filtered_mask, grid, static_cast<float>(values[scalar_index(fx)]),
                                 static_cast<float>(values[scalar_index(fy)]), pixel_size)) {
                output << line << '\n';
                ++stats.output_points;
            }
        }
        write_point_count(output, count_positions, stats.output_points);
        return stats;
    }

    const bool compressed = header.data == "binary_compressed";
    if (!compressed && header.data != "binary" && !swap) throw std::runtime_error("Unsupported PCD DATA format: " + header.data);
    std::vector<std::uint8_t> payload;
    if (compressed) {
        std::uint32_t compressed_size{}, uncompressed_size{};
        input.read(reinterpret_cast<char*>(&compressed_size), 4);
        input.read(reinterpret_cast<char*>(&uncompressed_size), 4);
        std::vector<std::uint8_t> packed(compressed_size);
        input.read(reinterpret_cast<char*>(packed.data()), static_cast<std::streamsize>(packed.size()));
        if (!input) throw std::runtime_error("Truncated compressed PCD");
        payload = lzf_decompress(packed, uncompressed_size);
    } else {
        payload.resize(header.points * header.point_step);
        input.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
        if (!input) throw std::runtime_error("Truncated binary PCD");
    }

    std::vector<std::size_t> compressed_offsets;
    if (compressed) {
        std::size_t offset = 0;
        for (const auto& field : header.fields) {
            compressed_offsets.push_back(offset);
            offset += header.points * static_cast<std::size_t>(field.size * field.count);
        }
    }
    std::vector<std::uint8_t> record(header.point_step);
    for (std::size_t i = 0; i < header.points; ++i) {
        const std::uint8_t* row = nullptr;
        if (compressed) {
            std::size_t destination = 0;
            for (std::size_t f = 0; f < header.fields.size(); ++f) {
                const auto width = static_cast<std::size_t>(header.fields[f].size * header.fields[f].count);
                std::memcpy(record.data() + destination, payload.data() + compressed_offsets[f] + i * width, width);
                destination += width;
            }
            row = record.data();
        } else {
            row = payload.data() + i * header.point_step;
        }
        if (selected_by_mask(filtered_mask, grid, field_as_float(row + fx.offset, fx, swap),
                             field_as_float(row + fy.offset, fy, swap), pixel_size)) {
            output.write(reinterpret_cast<const char*>(row), static_cast<std::streamsize>(header.point_step));
            ++stats.output_points;
        }
    }
    write_point_count(output, count_positions, stats.output_points);
    return stats;
}

}  // namespace rmb
