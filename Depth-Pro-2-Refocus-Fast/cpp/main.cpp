#include "refocus.hpp"
#include "dialog.hpp"

#include <opencv2/core/version.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

#ifndef REFOCUS_SOURCE_DIR
#define REFOCUS_SOURCE_DIR "."
#endif

namespace {
namespace fs = std::filesystem;
using depth_refocus::Renderer;
using Clock = std::chrono::steady_clock;

struct Options {
    fs::path input = fs::path(REFOCUS_SOURCE_DIR) / "assets/lipstick.png";
    fs::path model = fs::path(REFOCUS_SOURCE_DIR) / "models/model.yml";
    fs::path depth;
    fs::path output = fs::path(REFOCUS_SOURCE_DIR) / "outputs";
    cv::Size inference{960, 640};
    cv::Point focus{-1, -1};
    float strength = 7, focusWidth = 0.015F;
    bool explicitFocus = false, headless = false, validate = false;
};

void usage() {
    std::cout << "Usage: depth_refocus_fast [--input IMAGE] [--model MODEL.yml|PREPARED.onnx]\n"
        "  [--focus X Y] [--strength PIXELS]\n"
        "  [--focus-width 0..1] [--depth DEPTH.yml] [--output-dir DIR]\n"
        "  [--no-display] [--validate]\n"
        "Defaults: strength 7 pixels; focus-width 0.015 (1.5% inverse-depth half-width).\n"
        "--focus uses source-image pixels; --no-display blur uses source-image pixels.\n"
        "GUI: L open image, click photo to focus; O original, D depth, R reset, S save, Q/Esc quit.\n";
}

Options parse(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        auto next = [&]() -> std::string {
            if (++i >= argc) throw std::invalid_argument("Missing value for " + argument);
            return argv[i];
        };
        auto integer = [&]() {
            const std::string text = next();
            std::size_t consumed = 0;
            const int value = std::stoi(text, &consumed);
            if (consumed != text.size()) throw std::invalid_argument("Invalid integer for " + argument);
            return value;
        };
        auto real = [&]() {
            const std::string text = next();
            std::size_t consumed = 0;
            const float value = std::stof(text, &consumed);
            if (consumed != text.size() || !std::isfinite(value)) {
                throw std::invalid_argument("Invalid finite number for " + argument);
            }
            return value;
        };
        if (argument == "--input") options.input = next();
        else if (argument == "--model") options.model = next();
        else if (argument == "--depth") options.depth = next();
        else if (argument == "--output-dir") options.output = next();
        else if (argument == "--focus") {
            options.focus.x = integer(); options.focus.y = integer(); options.explicitFocus = true;
        }
        else if (argument == "--strength") options.strength = real();
        else if (argument == "--focus-width") options.focusWidth = real();
        else if (argument == "--no-display") options.headless = true;
        else if (argument == "--validate") options.validate = true;
        else if (argument == "--help" || argument == "-h") { usage(); std::exit(0); }
        else throw std::invalid_argument("Unknown argument: " + argument);
    }
    if (options.strength < 0 || options.strength > 8192 || options.focusWidth < 0 || options.focusWidth > 1) {
        throw std::invalid_argument("Blur must be in [0,8192]; focus width must be in [0,1]");
    }
    return options;
}

double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// FileStorage keeps a depth matrix portable between the Python and C++ examples.
cv::Mat readDepth(const fs::path& path, cv::Size expected) {
    cv::FileStorage stored(path.string(), cv::FileStorage::READ);
    cv::Mat depth;
    if (!stored.isOpened()) throw std::runtime_error("Cannot open depth file: " + path.string());
    stored["depth"] >> depth;
    if (depth.empty() || depth.channels() != 1 || depth.size() != expected) {
        throw std::runtime_error("Depth matrix must match the input image dimensions");
    }
    depth.convertTo(depth, CV_32F);
    return depth;
}

cv::Mat predictDepth(const cv::Mat& image, Options& options, double& inferenceSeconds) {
    fs::path model = options.model;
    if (model.extension() != ".onnx") {
        cv::FileStorage manifest(model.string(), cv::FileStorage::READ);
        if (!manifest.isOpened()) throw std::runtime_error("Cannot open model manifest; run setup_model.py first");
        std::string modelPath;
        manifest["model"] >> modelPath;
        if (modelPath.empty()) throw std::runtime_error("Model manifest is missing 'model'");
        manifest["input_width"] >> options.inference.width;
        manifest["input_height"] >> options.inference.height;
        model = fs::path(modelPath);
        if (model.is_relative()) model = options.model.parent_path() / model;
    }
    if (!fs::is_regular_file(model)) throw std::runtime_error("Prepared ONNX model does not exist: " + model.string());
    const cv::Size size = options.inference;
    if (size.width < 32 || size.height < 32 || size.width > 1536 || size.height > 1536
        || size.width % 32 || size.height % 32) {
        throw std::invalid_argument("Inference dimensions must be multiples of 32 in [32,1536]");
    }
    // Preserve the complete image with replicate-padded letterboxing.
    const double scale = std::min(static_cast<double>(size.width) / image.cols,
                                  static_cast<double>(size.height) / image.rows);
    const cv::Size resizedSize(std::clamp(depth_refocus::rounded(image.cols * scale), 1, size.width),
                               std::clamp(depth_refocus::rounded(image.rows * scale), 1, size.height));
    cv::Mat resized, padded;
    cv::resize(image, resized, resizedSize, 0, 0, scale < 1 ? cv::INTER_AREA : cv::INTER_LINEAR);
    const int left = (size.width - resized.cols) / 2, top = (size.height - resized.rows) / 2;
    cv::copyMakeBorder(resized, padded, top, size.height - resized.rows - top,
                       left, size.width - resized.cols - left, cv::BORDER_REPLICATE);
    // The prepared graph contains ImageNet normalization, so supply RGB [0,1].
    const cv::Mat blob = cv::dnn::blobFromImage(padded, 1.0 / 255.0, {}, {}, true, false);
#if CV_VERSION_MINOR >= 1
    constexpr int engine = cv::dnn::ENGINE_OPENCV;
#else
    constexpr int engine = cv::dnn::ENGINE_NEW;
#endif
    // Explicit native-engine selection prevents automatic ONNX Runtime fallback.
    cv::dnn::Net net = cv::dnn::readNetFromONNX(model.string(), engine);
    net.setInput(blob, "pixel_values");
    cv::Mat focal(1, 1, CV_32F, cv::Scalar(size.width));
    net.setInput(focal, "f_px");  // A fixed focal reference gives relative depth for refocusing.
    const auto started = Clock::now();
    cv::Mat output = net.forward("depth_meters");
    inferenceSeconds = seconds(started);  // Match Python: report forward time only.
    if (output.total() != static_cast<std::size_t>(size.area()) || output.depth() != CV_32F) {
        throw std::runtime_error("Unexpected depth_meters output shape/type");
    }
    cv::Mat predicted = output.reshape(1, size.height);
    cv::Mat inverse(resizedSize, CV_32F);
    for (int y = 0; y < size.height; ++y) {
        for (int x = 0; x < size.width; ++x) {
            const float value = predicted.at<float>(y, x);
            // Native signed-zero division can return either infinity; both mean sky.
            if (std::isnan(value) || (std::isfinite(value) && value <= 0)) {
                throw std::runtime_error("Depth Pro 2 returned NaN or non-positive distances");
            }
        }
    }
    for (int y = 0; y < inverse.rows; ++y) {
        for (int x = 0; x < inverse.cols; ++x) {
            const float value = predicted.at<float>(y + top, x + left);
            inverse.at<float>(y, x) = std::isfinite(value) ? 1.0F / value : 0.0F;
        }
    }
    // Interpolate reciprocal depth rather than averaging distance across sky boundaries.
    cv::resize(inverse, inverse, image.size(), 0, 0, cv::INTER_LINEAR);
    cv::Mat depth(image.size(), CV_32F);
    bool finiteSurface = false;
    for (int y = 0; y < depth.rows; ++y) {
        for (int x = 0; x < depth.cols; ++x) {
            const float value = inverse.at<float>(y, x);
            depth.at<float>(y, x) = value > 0 ? 1.0F / value : std::numeric_limits<float>::infinity();
            finiteSurface = finiteSurface || std::isfinite(depth.at<float>(y, x));
        }
    }
    if (!finiteSurface) throw std::runtime_error("Depth Pro 2 returned no finite surfaces");
    return depth;
}

// Quote local paths safely when writing the small machine-readable report.
std::string jsonString(const std::string& text) {
    std::ostringstream quoted;
    quoted << '"';
    for (const unsigned char character : text) {
        if (character == '"' || character == '\\') quoted << '\\' << character;
        else if (character < 32) quoted << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                                         << static_cast<int>(character) << std::dec;
        else quoted << character;
    }
    quoted << '"';
    return quoted.str();
}

void save(const Options& options, Renderer& renderer, const cv::Mat& depth, float focus,
          float strength, float focusWidth, double inferenceSeconds) {
    const auto started = Clock::now();
    const cv::Mat refocused = renderer.render(focus, strength, focusWidth);
    const double renderSeconds = seconds(started);
    fs::create_directories(options.output);
    const fs::path imagePath = options.output / "refocused.png";
    if (!cv::imwrite(imagePath.string(), refocused)
        || !cv::imwrite((options.output / "depth.png").string(), renderer.depthPreview())) {
        throw std::runtime_error("Cannot write output images");
    }
    cv::FileStorage stored((options.output / "depth.yml").string(), cv::FileStorage::WRITE);
    if (!stored.isOpened()) throw std::runtime_error("Cannot write depth.yml");
    stored << "depth" << depth;
    stored.release();
    std::ofstream report(options.output / "report.json");
    if (!report) throw std::runtime_error("Cannot write report.json");
    report << std::setprecision(10) << "{\n  \"input\": " << jsonString(fs::absolute(options.input).string())
        << ",\n  \"opencv\": " << jsonString(CV_VERSION)
        << ",\n  \"focus_point\": [" << options.focus.x << ", " << options.focus.y << ']'
        << ",\n  \"focus\": " << focus << ",\n  \"strength\": " << strength
        << ",\n  \"focus_width\": " << focusWidth << ",\n  \"inference_seconds\": " << inferenceSeconds
        << ",\n  \"render_seconds\": " << renderSeconds << "\n}\n";
    report.close();
    if (!report) throw std::runtime_error("Cannot finish writing report.json");
    if (options.validate) {
        const cv::Mat readBack = cv::imread(imagePath.string());
        if (readBack.size() != depth.size() || readBack.type() != CV_8UC3) {
            throw std::runtime_error("Saved output failed size/type validation");
        }
        std::cout << "VALIDATION PASSED\n";
    }
    std::cout << "Saved " << fs::absolute(options.output) << " (render " << renderSeconds << " s)\n";
}

// Build a complete photo independently before replacing the visible photo.
// Its source and preview depth stay cached until the next successful Open Image.
struct Photo {
    Options options;
    cv::Mat image, depth, smallImage;
    Renderer source;
    std::unique_ptr<Renderer> preview;
    double inferenceSeconds, scale;

    Photo(Options settings, cv::Mat rgb, cv::Mat distances, double elapsed)
        : options(std::move(settings)), image(std::move(rgb)), depth(std::move(distances)),
          source(image, depth), inferenceSeconds(elapsed) {
        const cv::Size size = depth_refocus::previewSize(image.size());
        cv::Mat inverse, smallDepth;
        cv::resize(image, smallImage, size, 0, 0, cv::INTER_AREA);
        // Resize reciprocal depth and retain the original normalization bounds.
        cv::divide(1.0, depth, inverse);
        cv::resize(inverse, inverse, size, 0, 0, cv::INTER_LINEAR);
        cv::divide(1.0, inverse, smallDepth);
        preview = std::make_unique<Renderer>(smallImage, smallDepth, source.depthRange());
        scale = static_cast<double>(size.width) / image.cols;
    }
};

std::unique_ptr<Photo> loadPhoto(Options options) {
    // imread honors EXIF orientation before inference and mouse coordinates.
    const cv::Mat image = cv::imread(options.input.string(), cv::IMREAD_COLOR);
    if (image.empty() || std::min(image.cols, image.rows) < 8) {
        throw std::runtime_error("Cannot read image, or its dimensions are smaller than 8 pixels: "
                                 + options.input.string());
    }
    if (!options.explicitFocus) options.focus = {image.cols / 2, image.rows / 2};
    if (options.focus.x < 0 || options.focus.y < 0 || options.focus.x >= image.cols || options.focus.y >= image.rows) {
        throw std::invalid_argument("Focus coordinates are outside the input image");
    }
    std::cout << "OpenCV " << CV_VERSION << ": "
              << (options.depth.empty() ? "native DNN CPU inference" : "loading supplied depth") << std::endl;
    double inferenceSeconds = 0;
    cv::Mat depth = options.depth.empty() ? predictDepth(image, options, inferenceSeconds)
                                         : readDepth(options.depth, image.size());
    return std::make_unique<Photo>(std::move(options), image, std::move(depth), inferenceSeconds);
}

bool openImage(std::unique_ptr<Photo>& current, const std::optional<std::string>& selection) {
    if (!selection) return false;  // Cancel leaves image, depth, selection and settings intact.
    Options next = current->options;
    next.input = *selection;
    next.depth.clear();  // A startup --depth matrix belongs only to the startup image.
    next.explicitFocus = false;
    auto candidate = loadPhoto(std::move(next));
    current = std::move(candidate);  // Commit only after reading, DNN and render-cache setup succeed.
    return true;
}

struct Viewer {
    Renderer* renderer;
    cv::Mat image;
    float focus;
    int blur, width;
    cv::Point selected;
    int mode = 0;
    bool dirty = true, reset = false, save = false, open = false;
};

constexpr int toolbarHeight = 48;
constexpr int buttonWidth = 112;
const std::string windowName = "OpenCV Depth Refocus - Fast C++";

void mouse(int event, int x, int y, int, void* pointer) {
    if (event != cv::EVENT_LBUTTONDOWN) return;
    auto& viewer = *static_cast<Viewer*>(pointer);
    if (x >= 0 && y >= 0 && y < toolbarHeight) {
        const int button = x / buttonWidth;
        if (button == 0) viewer.open = true;
        else if (button == 1) viewer.mode = viewer.mode == 1 ? 0 : 1;
        else if (button == 2) viewer.mode = viewer.mode == 2 ? 0 : 2;
        else if (button == 3) viewer.reset = true;
        else if (button == 4) viewer.save = true;
    } else if (x >= 0 && x < viewer.image.cols && y >= toolbarHeight
               && y - toolbarHeight < viewer.image.rows) {
        viewer.selected = {x, y - toolbarHeight};
        viewer.focus = viewer.renderer->sampleFocus(viewer.selected.x, viewer.selected.y);
        viewer.mode = 0;
    }
    viewer.dirty = true;
}

void viewer(std::unique_ptr<Photo> photo) {
    const cv::Size initialSize = photo->smallImage.size();
    Viewer state{photo->preview.get(), photo->smallImage, 0,
                 depth_refocus::rounded(photo->options.strength),
                 depth_refocus::rounded(photo->options.focusWidth * 1000),
                 {std::clamp(depth_refocus::rounded(photo->options.focus.x * photo->scale), 0, initialSize.width - 1),
                  std::clamp(depth_refocus::rounded(photo->options.focus.y * photo->scale), 0, initialSize.height - 1)}};
    state.focus = state.renderer->sampleFocus(state.selected.x, state.selected.y);
    cv::namedWindow(windowName, cv::WINDOW_AUTOSIZE);
    depth_refocus::initializeGui();  // Native dialogs need AppKit launch completed before this manual event loop.
    cv::createTrackbar("Blur", windowName, nullptr, std::max(100, state.blur));
    cv::createTrackbar("Focus width", windowName, nullptr, std::max(100, state.width));
    cv::setTrackbarPos("Blur", windowName, state.blur);
    cv::setTrackbarPos("Focus width", windowName, state.width);
    cv::setMouseCallback(windowName, mouse, &state);
    while (true) {
        const int blur = cv::getTrackbarPos("Blur", windowName);
        const int width = cv::getTrackbarPos("Focus width", windowName);
        if (blur != state.blur || width != state.width) {
            state.blur = blur; state.width = width; state.dirty = true;
        }
        if (state.open) {
            state.open = false;
            try {
                const auto selected = depth_refocus::chooseImage();
                if (selected) {
                    cv::setWindowTitle(windowName, "OpenCV Depth Refocus - Loading image...");
                    cv::waitKey(1);  // Paint the loading title before synchronous model inference.
                }
                if (openImage(photo, selected)) {
                    state.renderer = photo->preview.get();
                    state.image = photo->smallImage;
                    state.selected = {state.image.cols / 2, state.image.rows / 2};
                    state.focus = state.renderer->sampleFocus(state.selected.x, state.selected.y);
                    state.mode = 0;
                    // Blur sliders stay untouched; only the photo-specific focus is reset.
                }
            } catch (const std::exception& error) {
                std::cerr << "Could not open image: " << error.what() << '\n';
                depth_refocus::showError(error.what());
            }
            cv::setWindowTitle(windowName, windowName);
            state.dirty = true;
        }
        const cv::Size size = state.image.size();
        if (state.reset) {
            state.selected = {size.width / 2, size.height / 2};
            state.focus = state.renderer->sampleFocus(state.selected.x, state.selected.y);
            cv::setTrackbarPos("Blur", windowName, 7);
            cv::setTrackbarPos("Focus width", windowName, 15);
            state.blur = 7; state.width = 15; state.mode = 0; state.reset = false; state.dirty = true;
        }
        if (state.save) {
            photo->options.focus = {
                std::clamp(depth_refocus::rounded(state.selected.x / photo->scale), 0, photo->image.cols - 1),
                std::clamp(depth_refocus::rounded(state.selected.y / photo->scale), 0, photo->image.rows - 1)};
            save(photo->options, photo->source, photo->depth, state.focus, static_cast<float>(state.blur / photo->scale),
                 state.width / 1000.0F, photo->inferenceSeconds);
            state.save = false;
        }
        if (state.dirty) {
            cv::Mat view = state.mode == 1 ? state.image.clone() : state.mode == 2 ? state.renderer->depthPreview()
                : state.renderer->render(state.focus, static_cast<float>(state.blur), state.width / 1000.0F);
            cv::circle(view, state.selected, 7, {255, 255, 255}, 1, cv::LINE_AA);
            // Portraits still need room for every toolbar button; blank space stays outside the photo hit area.
            cv::Mat canvas(size.height + toolbarHeight, std::max(size.width, 5 * buttonWidth),
                           CV_8UC3, cv::Scalar(32, 32, 32));
            view.copyTo(canvas(cv::Rect(0, toolbarHeight, size.width, size.height)));
            const std::array<std::string, 5> labels{"Open Image [L]", "Original [O]", "Depth [D]", "Reset [R]", "Save [S]"};
            for (std::size_t i = 0; i < labels.size(); ++i) {
                const int x = static_cast<int>(i) * buttonWidth;
                cv::rectangle(canvas, {x, 0, buttonWidth - 3, toolbarHeight - 4}, {62, 62, 62}, cv::FILLED);
                cv::putText(canvas, labels[i], {x + 8, 28}, cv::FONT_HERSHEY_SIMPLEX, 0.46,
                            {240, 240, 240}, 1, cv::LINE_AA);
            }
            cv::imshow(windowName, canvas);
            state.dirty = false;
        }
        const int key = cv::waitKey(20) & 0xff;
        if (key == 27 || key == 'q' || key == 'Q'
            || cv::getWindowProperty(windowName, cv::WND_PROP_VISIBLE) < 1) break;
        if (key == 'o' || key == 'O') { state.mode = state.mode == 1 ? 0 : 1; state.dirty = true; }
        if (key == 'd' || key == 'D') { state.mode = state.mode == 2 ? 0 : 2; state.dirty = true; }
        if (key == 'r' || key == 'R') state.reset = true;
        if (key == 's' || key == 'S') state.save = true;
        if (key == 'l' || key == 'L') state.open = true;
    }
    cv::destroyAllWindows();
}

}  // namespace

int main(int argc, char** argv) {
    try {
#if CV_VERSION_MAJOR != 5
        throw std::runtime_error("This application requires OpenCV 5's native ONNX engine");
#endif
        auto photo = loadPhoto(parse(argc, argv));
        const float focus = photo->source.sampleFocus(photo->options.focus.x, photo->options.focus.y);
        if (photo->options.headless) {
            save(photo->options, photo->source, photo->depth, focus, photo->options.strength,
                 photo->options.focusWidth, photo->inferenceSeconds);
        } else viewer(std::move(photo));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
