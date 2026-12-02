#include "refocus.hpp"

#include <opencv2/core/version.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
using depth_refocus::Renderer;

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

bool equal(const cv::Mat& left, const cv::Mat& right) {
    return left.size() == right.size() && left.type() == right.type()
           && cv::norm(left, right, cv::NORM_INF) == 0;
}

template <typename Operation> void rejects(Operation operation, const std::string& description) {
    try { operation(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("Invalid input was accepted: " + description);
}

}  // namespace

int main() {
    try {
        // High-frequency texture makes unintended downsampling visible numerically.
        cv::Mat image(48, 128, CV_8UC3), depth(48, 128, CV_32F, cv::Scalar(8));
        depth(cv::Rect(0, 0, 64, 48)).setTo(1);
        for (int y = 0; y < image.rows; ++y) {
            for (int x = 0; x < image.cols; ++x) {
                const auto value = static_cast<uchar>(((x / 2 + y / 2) % 2) * 180 + 35);
                image.at<cv::Vec3b>(y, x) = {value, value, value};
            }
        }
        Renderer renderer(image, depth);
        const cv::Mat focused = renderer.render(1, 12, 0);
        require(equal(focused(cv::Rect(8, 8, 40, 32)), image(cv::Rect(8, 8, 40, 32))),
                "Focused high-frequency texture changed");
        cv::Scalar average, deviation;
        cv::meanStdDev(focused(cv::Rect(88, 8, 32, 32)), average, deviation);
        require(deviation[0] < 9, "Far texture was not blurred");
        require(equal(renderer.render(0.4F, 0, 0), image), "Zero blur did not preserve source pixels");
        require(equal(renderer.render(0.4F, 12, 1), image), "Full focus did not preserve source pixels");
        require(equal(renderer.render(0.4F, 12, 0), renderer.render(0.4F, 12, 0)),
                "Repeated rendering was not deterministic");
        require(renderer.sampleFocus(10, 10) == 1 && renderer.sampleFocus(100, 10) == 0,
                "Focus sampling did not select the clicked plane");
        std::cout << "PASS detail, far blur, zero blur, full focus, determinism, focus sampling\n";

        // A focused foreground must not contaminate the color of the farther blur.
        cv::Mat planes(48, 128, CV_8UC3, cv::Scalar(255, 0, 0));
        planes(cv::Rect(0, 0, 64, 48)).setTo(cv::Scalar(0, 0, 255));
        Renderer colored(planes, depth);
        require(equal(colored.render(1, 15, 0), planes), "Sharp red foreground contaminated the blue background");
        const cv::Mat spread = colored.render(0, 10, 0);
        require(spread.at<cv::Vec3b>(24, 68)[2] > 70 && spread.at<cv::Vec3b>(24, 60)[0] > 70,
                "Defocused foreground did not cover the sharp far surface");
        for (int y = 0; y < spread.rows; ++y) {
            for (int x = 0; x < spread.cols; ++x) {
                const auto pixel = spread.at<cv::Vec3b>(y, x);
                require(std::max({pixel[0], pixel[1], pixel[2]}) >= 170, "A dark silhouette appeared");
            }
        }
        std::cout << "PASS foreground separation and near-over-far coverage\n";

        // Small changes inside the old 1/32 depth band must change the blur smoothly.
        cv::Mat waves(40, 192, CV_8UC3), waveDepth(40, 192, CV_32F);
        constexpr float inverseValues[] = {0.008F, 0.012F, 0.016F};
        for (int y = 0; y < waves.rows; ++y) {
            for (int x = 0; x < waves.cols; ++x) {
                const auto value = static_cast<uchar>(depth_refocus::rounded(
                    128 + 95 * std::sin(2 * CV_PI * x / 8)));
                waves.at<cv::Vec3b>(y, x) = {value, value, value};
                waveDepth.at<float>(y, x) = 1 / inverseValues[x / 64];
            }
        }
        Renderer continuous(waves, waveDepth, {1, std::numeric_limits<double>::infinity()});
        const cv::Mat blurred = continuous.render(0, 120, 0);
        double amplitudes[3]{};
        for (int i = 0; i < 3; ++i) {
            cv::meanStdDev(blurred(cv::Rect(i * 64 + 16, 10, 32, 20)), average, deviation);
            amplitudes[i] = deviation[0];
        }
        require(amplitudes[0] > amplitudes[1] * 1.05 && amplitudes[1] > amplitudes[2] * 1.05,
                "Continuous depths received an identical quantized blur");
        std::cout << "PASS continuous blur radii\n";

        rejects([&] { renderer.render(-0.1F, 12, 0); }, "negative focus");
        rejects([&] { renderer.render(0.4F, -1, 0); }, "negative blur");
        rejects([&] { renderer.render(0.4F, 12, 1.1F); }, "focus width >1");
        rejects([&] { renderer.render(std::numeric_limits<float>::quiet_NaN()); }, "NaN focus");
        rejects([&] { renderer.sampleFocus(128, 0); }, "out-of-bounds click");
        cv::Mat invalid = depth.clone();
        invalid.at<float>(0, 0) = 0;
        rejects([&] { Renderer rejected(image, invalid); }, "nonpositive depth");
        require(depth_refocus::previewSize({1536, 1024}) == cv::Size(930, 620), "Preview sizing differs");
        std::cout << "PASS invalid controls, invalid depths, preview dimensions\n";
        std::cout << "VALIDATION PASSED (OpenCV " << CV_VERSION << ")\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "TEST FAILED: " << error.what() << '\n';
        return 1;
    }
}
