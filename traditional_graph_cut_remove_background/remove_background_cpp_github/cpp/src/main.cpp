#include "rmb/diff.hpp"
#include "rmb/evaluate.hpp"
#include "rmb/extract.hpp"
#include "rmb/graph_cut.hpp"
#include "rmb/image.hpp"
#include "rmb/npy.hpp"
#include "rmb/pcd.hpp"
#include "rmb/repair.hpp"

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

namespace fs = std::filesystem;

#ifndef RMB_VERSION
#define RMB_VERSION "dev"
#endif

class Arguments {
public:
    Arguments(int argc, char** argv, int begin) {
        for (int i = begin; i < argc; ++i) {
            std::string item = argv[i];
            if (item.rfind("--", 0) == 0) {
                if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0)
                    values_[item] = argv[++i];
                else
                    flags_[item] = true;
            } else {
                positional_.push_back(std::move(item));
            }
        }
    }
    std::string value(const std::string& name, const std::string& fallback = "") const {
        const auto found = values_.find(name);
        return found == values_.end() ? fallback : found->second;
    }
    std::string require(const std::string& name) const {
        const auto result = value(name);
        if (result.empty()) throw std::invalid_argument("Missing required option " + name);
        return result;
    }
    bool flag(const std::string& name) const { return flags_.count(name) != 0; }
    int integer(const std::string& name, int fallback) const {
        const auto text = value(name);
        return text.empty() ? fallback : std::stoi(text);
    }
    std::size_t size(const std::string& name, std::size_t fallback) const {
        const auto text = value(name);
        return text.empty() ? fallback : std::stoull(text);
    }
    double real(const std::string& name, double fallback) const {
        const auto text = value(name);
        return text.empty() ? fallback : std::stod(text);
    }
private:
    std::map<std::string, std::string> values_;
    std::map<std::string, bool> flags_;
    std::vector<std::string> positional_;
};

 rmb::ImageU8 read_gray(const fs::path& path) {
    return rmb::read_grayscale_png(path);
}

void write_gray(const fs::path& path, const rmb::ImageU8& image) {
    rmb::write_grayscale_png(path, image);
}

std::string extract_number(const fs::path& input) {
    std::smatch match;
    const std::string name = input.filename().string();
    if (!std::regex_search(name, match, std::regex(R"(diff_([0-9]+))")))
        throw std::invalid_argument("Cannot infer sample number from " + name);
    return match[1].str();
}

void command_diff(const Arguments& args) {
    const fs::path cloud = args.require("--cloud");
    const fs::path background = args.require("--background");
    const fs::path prefix = args.require("--output-prefix");
    const double pixel_size = args.real("--pixel-size", 5.0);
    const auto result = rmb::diff_pcd_files(cloud, background, pixel_size);
    if (!prefix.parent_path().empty()) fs::create_directories(prefix.parent_path());
    rmb::write_depth_npy(prefix.string() + ".npy", result.rows);
    rmb::save_diff_png(prefix.string() + ".png", result.rows, pixel_size);
    std::cout << "{\"module\":\"diff\",\"cloud_pixels\":" << result.cloud_pixels
              << ",\"background_pixels\":" << result.background_pixels
              << ",\"common_pixels\":" << result.rows.size() << "}\n";
}

rmb::GraphCutConfig graph_config(const Arguments& args) {
    rmb::GraphCutConfig config;
    const std::string explicit_threshold = args.value("--seed-threshold");
    if (!explicit_threshold.empty()) {
        config.depth_threshold = std::stod(explicit_threshold);
        config.adaptive_seed_threshold = false;
    }
    config.intensity_postprocess = !args.flag("--no-intensity-postprocess");
    config.d0 = args.real("--d0", 10.0);
    config.n_seeds = args.size("--n-seeds", 200);
    config.max_pixels = args.size("--max-pixels", 200000);
    config.seed = args.size("--seed", 0);
    return config;
}

void command_graph(const Arguments& args) {
    const fs::path input = args.require("--input");
    const fs::path output = args.require("--output");
    const rmb::ImageU8 image = read_gray(input);
    const auto config = graph_config(args);

    rmb::ImageU8 mask = rmb::segment_graph_cut(image, config);
    rmb::RepairStats repair_stats;
    const bool run_repair = !args.flag("--no-repair");
    if (run_repair) {
        const fs::path sample_dir = input.parent_path();
        const bool needs_inference =
            args.value("--repair-cloud").empty() ||
            args.value("--repair-background").empty() ||
            args.value("--diff-npy").empty();
        const std::string number = needs_inference ? extract_number(input) : "";
        const fs::path cloud = args.value(
            "--repair-cloud", (sample_dir / ("cloud_" + number + ".pcd")).string()
        );
        const fs::path background = args.value(
            "--repair-background", (sample_dir / "background.pcd").string()
        );
        const fs::path diff_npy = args.value(
            "--diff-npy", (sample_dir / ("diff_" + number + ".npy")).string()
        );
        if (!fs::is_regular_file(cloud) || !fs::is_regular_file(background) ||
            !fs::is_regular_file(diff_npy)) {
            throw std::runtime_error(
                "Graph Cut repair inputs are missing: cloud PCD, background PCD, and diff NPY are required"
            );
        }
        const double pixel_size = args.real("--pixel-size", 5.0);
        const auto diff_rows = rmb::read_depth_npy(diff_npy);
        const auto cloud_depth = rmb::pointcloud_to_depth(
            rmb::read_pcd_xyz(cloud), pixel_size
        );
        const auto background_depth = rmb::pointcloud_to_depth(
            rmb::read_pcd_xyz(background), pixel_size
        );
        const rmb::ImageF32 cloud_canvas = rmb::rasterize_depth_to_canvas(
            cloud_depth, diff_rows, mask.rows, mask.cols, pixel_size
        );
        const rmb::ImageF32 background_canvas = rmb::rasterize_depth_to_canvas(
            background_depth, diff_rows, mask.rows, mask.cols, pixel_size
        );
        rmb::RepairConfig repair;
        repair.pixel_size = pixel_size;
        repair.radius = args.integer("--repair-radius", 50);
        repair.max_hole_area = args.size("--max-hole-area", 200000);
        repair.final_close_radius = args.integer("--final-close-radius", 0);
        mask = rmb::repair_missing_mask(
            mask, cloud_canvas, background_canvas, repair, &repair_stats
        );
    }

    write_gray(output, mask);
    std::cout << "{\"module\":\"graph-cut"
              << "\",\"foreground_pixels\":" << rmb::count_nonzero(mask)
              << ",\"height\":" << mask.rows << ",\"width\":" << mask.cols
              << ",\"algorithm\":\"optimized\""
              << ",\"intensity_postprocess\":"
              << (config.intensity_postprocess ? "true" : "false")
              << ",\"seed_threshold\":" << config.depth_threshold
              << ",\"adaptive_seed_threshold\":"
              << (config.adaptive_seed_threshold ? "true" : "false")
              << ",\"repair_applied\":" << (run_repair ? "true" : "false")
              << ",\"repair_filled_pixels\":" << repair_stats.filled_pixels;
    std::cout << "}\n";
}

bool numeric_name_less(const fs::path& a, const fs::path& b);

void command_extract(const Arguments& args) {
    const fs::path cloud = args.require("--cloud");
    const fs::path mask = args.require("--mask");
    const fs::path diff_npy = args.require("--diff-npy");
    const fs::path output = args.require("--output");
    const auto stats = rmb::extract_foreground_pcd(
        cloud, read_gray(mask), rmb::read_depth_npy(diff_npy), output,
        args.real("--pixel-size", 5.0), args.size("--min-component-pixels", 0)
    );
    std::cout << "{\"module\":\"extract\",\"input_points\":" << stats.input_points
              << ",\"output_points\":" << stats.output_points
              << ",\"foreground_pixels_before\":" << stats.foreground_pixels_before
              << ",\"foreground_pixels_after\":" << stats.foreground_pixels_after
              << ",\"output\":\"" << output.string() << "\"}\n";
}

void command_clean_mask(const Arguments& args) {
    const fs::path input = args.require("--input");
    const fs::path output = args.require("--output");
    const rmb::ImageU8 mask = read_gray(input);
    const auto cleaned = rmb::remove_small_mask_components(
        mask, args.size("--min-component-pixels", 0)
    );
    write_gray(output, cleaned);
    std::cout << "{\"module\":\"clean-mask\""
              << ",\"foreground_pixels_before\":" << rmb::count_nonzero(mask)
              << ",\"foreground_pixels_after\":" << rmb::count_nonzero(cleaned)
              << ",\"output\":\"" << output.string() << "\"}\n";
}
std::string json_escape(const std::string& value) {
    std::ostringstream escaped;
    for (const unsigned char character : value) {
        switch (character) {
        case '\\': escaped << "\\\\"; break;
        case '"': escaped << "\\\""; break;
        case '\n': escaped << "\\n"; break;
        case '\r': escaped << "\\r"; break;
        case '\t': escaped << "\\t"; break;
        default:
            if (character < 0x20U) {
                escaped << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                        << static_cast<unsigned int>(character) << std::dec;
            } else {
                escaped << static_cast<char>(character);
            }
        }
    }
    return escaped.str();
}

void command_split_workpieces(const Arguments& args) {
    const fs::path cloud = args.require("--cloud");
    const fs::path mask_path = args.require("--mask");
    const fs::path diff_npy = args.require("--diff-npy");
    const fs::path output_dir = args.require("--output-dir");
    const std::string prefix = args.value("--prefix", "workpiece");
    const double pixel_size = args.real("--pixel-size", 5.0);
    const std::size_t min_component_pixels = args.size("--min-component-pixels", 0);
    const rmb::ImageU8 mask = read_gray(mask_path);
    const auto components = rmb::split_mask_components(mask, min_component_pixels);
    if (components.empty()) throw std::runtime_error("No foreground workpiece remains after mask cleanup");
    const auto diff_rows = rmb::read_depth_npy(diff_npy);
    fs::create_directories(output_dir);
    fs::path combined_output = args.value("--combined-output", prefix + "_all.pcd");
    if (!combined_output.is_absolute()) combined_output = output_dir / combined_output;
    const fs::path manifest = args.value(
        "--manifest", (output_dir / "workpieces.json").string()
    );
    if (!manifest.parent_path().empty()) fs::create_directories(manifest.parent_path());

    struct WorkpieceOutput { std::size_t pixels{}; std::size_t points{}; fs::path path; };
    std::vector<WorkpieceOutput> outputs;
    outputs.reserve(components.size());
    rmb::ImageU8 combined_mask(mask.rows, mask.cols, 0);
    for (std::size_t index = 0; index < components.size(); ++index) {
        const fs::path output = output_dir / (prefix + "_" + std::to_string(index + 1) + ".pcd");
        const auto stats = rmb::extract_foreground_pcd(
            cloud, components[index].mask, diff_rows, output, pixel_size, 0
        );
        for (std::size_t pixel = 0; pixel < combined_mask.total(); ++pixel)
            combined_mask.data()[pixel] = std::max(
                combined_mask.data()[pixel], components[index].mask.data()[pixel]
            );
        outputs.push_back({components[index].pixels, stats.output_points, output});
    }
    const auto combined_stats = rmb::extract_foreground_pcd(
        cloud, combined_mask, diff_rows, combined_output, pixel_size, 0
    );

    std::ofstream out(manifest);
    if (!out) throw std::runtime_error("Cannot write workpiece manifest: " + manifest.string());
    out << "{\n  \"source_cloud\": \"" << json_escape(cloud.generic_string())
        << "\",\n  \"source_mask\": \"" << json_escape(mask_path.generic_string())
        << "\",\n  \"source_diff_npy\": \"" << json_escape(diff_npy.generic_string())
        << "\",\n  \"pixel_size\": " << pixel_size
        << ",\n  \"min_component_pixels\": " << min_component_pixels
        << ",\n  \"mask_foreground_pixels_before\": " << rmb::count_nonzero(mask)
        << ",\n  \"combined\": {\"pcd\": \""
        << json_escape(combined_output.filename().generic_string())
        << "\", \"mask_pixels\": " << rmb::count_nonzero(combined_mask)
        << ", \"points\": " << combined_stats.output_points << "}"
        << ",\n  \"workpieces\": [\n";
    for (std::size_t index = 0; index < outputs.size(); ++index) {
        const auto& output = outputs[index];
        out << "    {\"id\": " << (index + 1)
            << ", \"pcd\": \"" << json_escape(output.path.filename().generic_string())
            << "\", \"mask_pixels\": " << output.pixels
            << ", \"points\": " << output.points << "}";
        out << (index + 1 == outputs.size() ? "\n" : ",\n");
    }
    out << "  ]\n}\n";
    std::cout << "{\"module\":\"split-workpieces\",\"combined_points\":"
              << combined_stats.output_points << ",\"workpiece_count\":" << outputs.size()
              << ",\"manifest\":\"" << manifest.string() << "\"}\n";
}

std::string expand_id_template(std::string value, const std::string& id) {
    constexpr const char* marker = "{id}";
    std::size_t position = 0;
    while ((position = value.find(marker, position)) != std::string::npos) {
        value.replace(position, 4, id);
        position += id.size();
    }
    return value;
}

void command_extract_all(const Arguments& args) {
    const fs::path base = args.require("--base");
    if (!fs::is_directory(base)) throw std::runtime_error("Base directory does not exist: " + base.string());
    const std::string mask_template = args.value("--mask-template");
    const std::string diff_template = args.value("--diff-template");
    const std::string output_template = args.value("--output-template", "workpiece_{id}.pcd");
    const double pixel_size = args.real("--pixel-size", 5.0);
    const std::size_t min_component_pixels = args.size("--min-component-pixels", 0);
    std::vector<fs::path> folders;
    for (const auto& entry : fs::directory_iterator(base))
        if (entry.is_directory()) folders.push_back(entry.path());
    std::sort(folders.begin(), folders.end(), numeric_name_less);

    std::size_t processed = 0, skipped = 0, output_points = 0;
    const std::regex cloud_pattern(R"(^cloud_(.+)\.pcd$)");
    for (const auto& folder : folders) {
        std::vector<fs::path> clouds;
        for (const auto& entry : fs::directory_iterator(folder))
            if (entry.is_regular_file()) clouds.push_back(entry.path());
        std::sort(clouds.begin(), clouds.end());
        for (const auto& cloud : clouds) {
            std::smatch match;
            const std::string name = cloud.filename().string();
            if (!std::regex_match(name, match, cloud_pattern)) continue;
            const std::string id = match[1].str();
            fs::path diff_npy;
            fs::path mask;
            if (!mask_template.empty()) {
                mask = folder / expand_id_template(mask_template, id);
                diff_npy = folder / expand_id_template(
                    diff_template.empty() ? "diff_{id}.npy" : diff_template, id
                );
            } else {
                struct Candidate { std::string mask_name; std::string diff_name; };
                const std::vector<Candidate> candidates{
                    {"mask_diff_postprocessed_" + id + ".png", "diff_" + id + ".npy"},
                    {"mask_diff_postprocessed_" + id + "-c.png", "diff_" + id + "-c.npy"},
                    {"mask_diff_" + id + ".png", "diff_" + id + ".npy"},
                    {"mask_diff_" + id + "-c.png", "diff_" + id + "-c.npy"},
                };
                for (const auto& candidate : candidates) {
                    const fs::path candidate_mask = folder / candidate.mask_name;
                    const fs::path candidate_diff = folder / candidate.diff_name;
                    if (fs::is_regular_file(candidate_mask) && fs::is_regular_file(candidate_diff)) {
                        mask = candidate_mask;
                        diff_npy = candidate_diff;
                        break;
                    }
                }
                if (!diff_template.empty()) diff_npy = folder / expand_id_template(diff_template, id);
            }
            if (!fs::is_regular_file(diff_npy) || !fs::is_regular_file(mask)) {
                std::cerr << "[skip] " << cloud.string() << ": matching diff NPY or mask is missing\n";
                ++skipped;
                continue;
            }
            const fs::path output = folder / expand_id_template(output_template, id);
            const auto stats = rmb::extract_foreground_pcd(
                cloud, read_gray(mask), rmb::read_depth_npy(diff_npy), output,
                pixel_size, min_component_pixels
            );
            ++processed;
            output_points += stats.output_points;
            std::cout << cloud.filename().string() << ": " << stats.output_points << "/"
                      << stats.input_points << " -> " << output.filename().string() << '\n';
        }
    }
    std::cout << "{\"module\":\"extract-all\",\"processed\":" << processed
              << ",\"skipped\":" << skipped << ",\"output_points\":" << output_points << "}\n";
}

struct EvaluationRow {
    std::string folder, pred, gt;
    rmb::CountMetrics counts;
    rmb::Rates rates;
};

bool numeric_name_less(const fs::path& a, const fs::path& b) {
    const auto an = a.filename().string(), bn = b.filename().string();
    const bool ad = !an.empty() && std::all_of(an.begin(), an.end(), ::isdigit);
    const bool bd = !bn.empty() && std::all_of(bn.begin(), bn.end(), ::isdigit);
    if (ad && bd) return std::stoll(an) < std::stoll(bn);
    if (ad != bd) return ad;
    return an < bn;
}

void command_evaluate(const Arguments& args) {
    const int threshold = args.integer("--threshold", 127);
    std::vector<EvaluationRow> rows;
    if (!args.value("--pred").empty()) {
        const fs::path pred = args.require("--pred");
        const fs::path gt = args.require("--gt");
        const auto counts = rmb::calculate_counts(read_gray(pred), read_gray(gt), threshold);
        rows.push_back({pred.parent_path().filename().string(),
                        pred.filename().string(), gt.filename().string(),
                        counts, rmb::rates_from_counts(counts)});
    } else {
        const fs::path base = args.require("--base");
        const std::string mask_prefix = args.value("--mask-prefix", "mask_diff");
        const std::string gt_prefix = args.value("--gt-prefix", "refine_mask_diff");
        std::vector<fs::path> folders;
        for (const auto& entry : fs::directory_iterator(base))
            if (entry.is_directory()) folders.push_back(entry.path());
        std::sort(folders.begin(), folders.end(), numeric_name_less);
        const std::regex pattern("^" + mask_prefix + R"(_(.+)\.png$)");
        for (const auto& folder : folders) {
            for (const auto& entry : fs::directory_iterator(folder)) {
                if (!entry.is_regular_file()) continue;
                std::smatch match;
                const std::string filename = entry.path().filename().string();
                if (!std::regex_match(filename, match, pattern)) continue;
                const fs::path gt = folder / (gt_prefix + "_" + match[1].str() + ".png");
                if (!fs::is_regular_file(gt)) continue;
                const auto counts = rmb::calculate_counts(
                    read_gray(entry.path()), read_gray(gt), threshold
                );
                rows.push_back({folder.filename().string(), filename,
                                gt.filename().string(), counts,
                                rmb::rates_from_counts(counts)});
            }
        }
    }
    rmb::CountMetrics total;
    double macro_recall = 0, macro_precision = 0, macro_f1 = 0;
    for (const auto& row : rows) {
        total.tp += row.counts.tp; total.fp += row.counts.fp; total.fn += row.counts.fn;
        macro_recall += row.rates.recall;
        macro_precision += row.rates.precision;
        macro_f1 += row.rates.f1;
    }
    if (!rows.empty()) {
        macro_recall /= rows.size(); macro_precision /= rows.size(); macro_f1 /= rows.size();
    }
    const auto micro = rmb::rates_from_counts(total);
    std::ostringstream summary;
    summary << std::setprecision(17)
            << "{\"image_count\":" << rows.size()
            << ",\"macro_recall\":" << macro_recall
            << ",\"macro_precision\":" << macro_precision
            << ",\"macro_f1\":" << macro_f1
            << ",\"micro_recall\":" << micro.recall
            << ",\"micro_precision\":" << micro.precision
            << ",\"micro_f1\":" << micro.f1 << "}";
    const std::string output_dir = args.value("--output-dir");
    if (!output_dir.empty()) {
        fs::create_directories(output_dir);
        std::ofstream csv(fs::path(output_dir) / "per_image_metrics.csv");
        csv << "folder,pred_file,gt_file,recall,precision,f1\n";
        csv << std::setprecision(17);
        for (const auto& row : rows)
            csv << row.folder << ',' << row.pred << ',' << row.gt << ','
                << row.rates.recall << ',' << row.rates.precision << ','
                << row.rates.f1 << '\n';
        std::ofstream json(fs::path(output_dir) / "summary.json");
        json << "{\"summary\":" << summary.str() << "}\n";
    }
    std::cout << summary.str() << '\n';
}

void print_usage() {
    std::cout <<
        "remove_background " RMB_VERSION "\n"
        "Commands:\n"
        "  diff --cloud C.pcd --background B.pcd --output-prefix PATH\n"
        "  graph-cut --input diff.png --output mask.png [repair inputs] [--seed-threshold N] [options]\n"
        "            Always runs optimized Graph Cut + intensity postprocess + repair\n"
        "            Add --no-repair to export the optimized graph-cut mask before repair\n"
        "            Add --no-intensity-postprocess for ablation only\n"
        "  extract --cloud cloud.pcd --mask mask.png --diff-npy diff.npy --output workpiece.pcd\n"
        "          [--min-component-pixels 0]\n"
        "  clean-mask --input mask.png --output cleaned.png [--min-component-pixels 0]\n"
        "  split-workpieces --cloud cloud.pcd --mask mask.png --diff-npy diff.npy --output-dir DIR\n"
        "                   [--prefix workpiece] [--combined-output workpiece_all.pcd]\n"
        "                   [--manifest workpieces.json]\n"
        "                   [--pixel-size 5] [--min-component-pixels 0]\n"
        "  extract-all --base DIR [--pixel-size 5] [--mask-template NAME_{id}.png]\n"
        "              [--diff-template diff_{id}.npy] [--min-component-pixels 0]\n"
        "  evaluate --pred mask.png --gt gt.png [--threshold 127]\n"
        "  evaluate --base DIR [--mask-prefix P] [--gt-prefix P] [--output-dir DIR]\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2 || std::string(argv[1]) == "--help") {
            print_usage();
            return argc < 2 ? 1 : 0;
        }
        const std::string command = argv[1];
        const Arguments args(argc, argv, 2);
        if (command == "diff") command_diff(args);
        else if (command == "graph-cut") command_graph(args);
        else if (command == "extract") command_extract(args);
        else if (command == "clean-mask") command_clean_mask(args);
        else if (command == "split-workpieces") command_split_workpieces(args);
        else if (command == "extract-all") command_extract_all(args);
        else if (command == "evaluate") command_evaluate(args);
        else throw std::invalid_argument("Unknown command: " + command);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 2;
    }
}
