#include "refocus.hpp"

#include <opencv2/core/version.hpp>
#include <opencv2/imgproc.hpp>
#if CV_VERSION_MINOR >= 1
#include <opencv2/geometry/2d.hpp>  // OpenCV 5.1 moved DistanceTypes out of imgproc.
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace depth_refocus {
namespace {

// Reject invalid depth before its values can enter a reciprocal or normalization.
DepthRange bounds(const cv::Mat& depth) {
    if (depth.empty() || depth.channels() != 1 || depth.dims != 2) {
        throw std::invalid_argument("depth must be a nonempty, single-channel matrix");
    }
    cv::Mat values;
    depth.convertTo(values, CV_64F);
    double near = std::numeric_limits<double>::infinity();
    double far = 0.0;
    for (int y = 0; y < values.rows; ++y) {
        const auto* row = values.ptr<double>(y);
        for (int x = 0; x < values.cols; ++x) {
            const double value = row[x];
            if (std::isnan(value) || value <= 0) {
                throw std::invalid_argument("depth must contain positive distances or positive infinity");
            }
            if (std::isfinite(value)) near = std::min(near, value);
            far = std::max(far, value);
        }
    }
    return {std::isfinite(near) ? near : 1.0, far};
}

// Filtering linear radiance avoids darkening mixtures along silhouettes.
cv::Mat linearize(const cv::Mat& image) {
    std::array<float, 256> lut{};
    for (std::size_t i = 0; i < lut.size(); ++i) {
        const float value = static_cast<float>(i) / 255.0F;
        lut[i] = value <= 0.04045F ? value / 12.92F
                                 : std::pow((value + 0.055F) / 1.055F, 2.4F);
    }
    cv::Mat output(image.size(), CV_32FC3);
    for (int y = 0; y < image.rows; ++y) {
        const auto* source = image.ptr<cv::Vec3b>(y);
        auto* target = output.ptr<cv::Vec3f>(y);
        for (int x = 0; x < image.cols; ++x) {
            for (int c = 0; c < 3; ++c) target[x][c] = lut[source[x][c]];
        }
    }
    return output;
}

// Encode once, after compositing, using the Python app's explicit half-up rule.
cv::Mat encode(const cv::Mat& linear) {
    cv::Mat output(linear.size(), CV_8UC3);
    for (int y = 0; y < linear.rows; ++y) {
        const auto* source = linear.ptr<cv::Vec3f>(y);
        auto* target = output.ptr<cv::Vec3b>(y);
        for (int x = 0; x < linear.cols; ++x) {
            for (int c = 0; c < 3; ++c) {
                const float value = std::clamp(source[x][c], 0.0F, 1.0F);
                const float encoded = value <= 0.0031308F ? value * 12.92F
                    : 1.055F * std::pow(value, 1.0F / 2.4F) - 0.055F;
                target[x][c] = static_cast<uchar>(std::clamp(rounded(encoded * 255.0), 0, 255));
            }
        }
    }
    return output;
}

// Distance labels index stable colors on the farther side of each real edge.
struct Seeds {
    cv::Mat distance;
    cv::Mat labels;
    std::vector<cv::Vec3f> colors;
    std::vector<float> depths;
};

Seeds nearestSeeds(const cv::Mat& mask, const cv::Mat& color, const cv::Mat& depth) {
    Seeds result;
    cv::Mat nonSeeds;
    cv::bitwise_not(mask, nonSeeds);
    cv::distanceTransform(nonSeeds, result.distance, result.labels,
                          cv::DIST_L2, cv::DIST_MASK_5, cv::DIST_LABEL_PIXEL);
    double maximum = 0;
    cv::minMaxLoc(result.labels, nullptr, &maximum);
    result.colors.resize(static_cast<std::size_t>(maximum) + 1U);
    result.depths.resize(result.colors.size());
    for (int y = 0; y < mask.rows; ++y) {
        for (int x = 0; x < mask.cols; ++x) {
            if (mask.at<uchar>(y, x) != 0) {
                const auto index = static_cast<std::size_t>(result.labels.at<int>(y, x));
                result.colors[index] = color.at<cv::Vec3f>(y, x);
                result.depths[index] = depth.at<float>(y, x);
            }
        }
    }
    return result;
}

}  // namespace

int rounded(double value) { return static_cast<int>(std::floor(value + 0.5)); }

cv::Size previewSize(cv::Size source, int maxWidth, int maxHeight) {
    const double scale = std::min({1.0, static_cast<double>(maxWidth) / source.width,
                                   static_cast<double>(maxHeight) / source.height});
    return {std::max(1, rounded(source.width * scale)),
            std::max(1, rounded(source.height * scale))};
}

Renderer::Renderer(const cv::Mat& image, const cv::Mat& depth) {
    initialize(image, depth, bounds(depth));
}

Renderer::Renderer(const cv::Mat& image, const cv::Mat& depth, DepthRange range) {
    bounds(depth);  // An override must not bypass validation of the actual depths.
    initialize(image, depth, range);
}

void Renderer::initialize(const cv::Mat& image, const cv::Mat& depth, DepthRange range) {
    if (image.empty() || image.type() != CV_8UC3 || image.size() != depth.size()) {
        throw std::invalid_argument("image must be uint8 BGR and match the depth dimensions");
    }
    if (!std::isfinite(range.near) || range.near <= 0 || std::isnan(range.far)
        || range.far < range.near) {
        throw std::invalid_argument("depth range requires 0 < near <= far");
    }
    image_ = image.clone();
    range_ = range;
    inverse_ = cv::Mat::zeros(image.size(), CV_32F);
    cv::Mat values;
    depth.convertTo(values, CV_64F);
    if (range.far > range.near) {
        const double farInverse = range.near / range.far;
        for (int y = 0; y < values.rows; ++y) {
            for (int x = 0; x < values.cols; ++x) {
                const double value = values.at<double>(y, x);
                const double reciprocal = std::isfinite(value) ? range.near / value : 0.0;
                inverse_.at<float>(y, x) = static_cast<float>(
                    std::clamp((reciprocal - farInverse) / (1.0 - farInverse), 0.0, 1.0));
            }
        }
    }
}

void Renderer::prepareGeometry() {
    if (!geometry_.empty()) return;  // Clicks reuse all image-specific preparation.
    geometry_ = inverse_.clone();
    linear_ = linearize(image_);
    const cv::Mat kernel = cv::Mat::ones(5, 5, CV_8U);
    cv::Mat low, high;
    cv::erode(inverse_, low, kernel);
    cv::dilate(inverse_, high, kernel);
    cv::Mat color;
    image_.convertTo(color, CV_32FC3, 1.0 / 255.0);
    for (int y = 0; y < image_.rows; ++y) {
        for (int x = 0; x < image_.cols; ++x) {
            if (high.at<float>(y, x) - low.at<float>(y, x) <= 0.08F) continue;
            std::array<std::pair<float, float>, 49> samples{};
            const auto center = color.at<cv::Vec3f>(y, x);
            std::size_t index = 0;
            float total = 0;
            // A color-weighted median picks a real local surface, never an averaged edge depth.
            for (int dy = -3; dy <= 3; ++dy) {
                for (int dx = -3; dx <= 3; ++dx) {
                    const int sy = std::clamp(y + dy, 0, image_.rows - 1);
                    const int sx = std::clamp(x + dx, 0, image_.cols - 1);
                    const auto difference = color.at<cv::Vec3f>(sy, sx) - center;
                    const float weight = std::exp(-difference.dot(difference) / (2.0F * 0.08F * 0.08F)
                                                  - static_cast<float>(dx * dx + dy * dy) / 8.0F);
                    samples[index++] = {inverse_.at<float>(sy, sx), weight};
                    total += weight;
                }
            }
            std::sort(samples.begin(), samples.end(), [](const auto& a, const auto& b) {
                return a.first < b.first;
            });
            float cumulative = 0;
            for (const auto& sample : samples) {
                cumulative += sample.second;
                if (cumulative >= total * 0.5F) {
                    geometry_.at<float>(y, x) = sample.first;
                    break;
                }
            }
        }
    }
    cv::erode(geometry_, low, kernel);
    cv::dilate(geometry_, high, kernel);
    cv::Mat boundary(image_.size(), CV_8U, cv::Scalar(0));
    cv::Mat farMask = boundary.clone(), nearMask = boundary.clone();
    for (int y = 0; y < image_.rows; ++y) {
        for (int x = 0; x < image_.cols; ++x) {
            const float lo = low.at<float>(y, x), hi = high.at<float>(y, x);
            const bool edge = hi - lo > std::max(0.04F, 0.4F * hi);
            const float value = geometry_.at<float>(y, x);
            farMask.at<uchar>(y, x) = edge && value <= lo + 0.015F ? 255 : 0;
            nearMask.at<uchar>(y, x) = edge && value >= hi - 0.015F ? 255 : 0;
        }
    }
    background_ = linear_.clone();
    backgroundDepth_ = geometry_.clone();
    if (cv::countNonZero(farMask) == 0) return;
    const Seeds far = nearestSeeds(farMask, linear_, geometry_);
    const Seeds near = nearestSeeds(nearMask, linear_, geometry_);
    cv::Mat hidden(image_.size(), CV_8U, cv::Scalar(0));
    for (int y = 0; y < image_.rows; ++y) {
        for (int x = 0; x < image_.cols; ++x) {
            const auto fi = static_cast<std::size_t>(far.labels.at<int>(y, x));
            const auto ni = static_cast<std::size_t>(near.labels.at<int>(y, x));
            const float behind = far.depths[fi];
            if (geometry_.at<float>(y, x) > behind + 0.015F) {
                hidden.at<uchar>(y, x) = 255;
                background_.at<cv::Vec3f>(y, x) = far.colors[fi];
                backgroundDepth_.at<float>(y, x) = behind;
            }
            // Mixed edge pixels receive the near surface's depth only when two colors explain them.
            if (far.distance.at<float>(y, x) <= 4.0F && near.distance.at<float>(y, x) <= 4.0F
                && near.depths[ni] - behind > 0.08F) {
                const auto foreground = near.colors[ni], background = far.colors[fi];
                const auto observed = linear_.at<cv::Vec3f>(y, x);
                const auto contrast = foreground - background;
                const float norm = contrast.dot(contrast);
                const float alpha = std::clamp((observed - background).dot(contrast)
                                              / std::max(norm, 1e-8F), 0.0F, 1.0F);
                const auto residual = observed - (background + alpha * contrast);
                if (norm > 0.0025F && residual.dot(residual) < 0.005F && alpha > 0.02F && alpha < 0.98F) {
                    geometry_.at<float>(y, x) = near.depths[ni];
                    background_.at<cv::Vec3f>(y, x) = background;
                    backgroundDepth_.at<float>(y, x) = behind;
                }
            }
        }
    }
    // Soften extrapolation seams only inside the estimated hidden background.
    const double sigma = std::max(1.0, 0.01 * std::min(image_.rows, image_.cols));
    cv::Mat softColor, softDepth;
    cv::GaussianBlur(background_, softColor, {}, sigma);
    cv::GaussianBlur(backgroundDepth_, softDepth, {}, sigma);
    softColor.copyTo(background_, hidden);
    softDepth.copyTo(backgroundDepth_, hidden);
}

cv::Mat Renderer::gaussian(const cv::Mat& field, float sigma) {
    if (sigma <= 0.03F) return field.clone();
    int scale = 1;
    while (sigma / scale > 32 && std::min(field.rows, field.cols) / (scale * 2) >= 4) scale *= 2;
    cv::Mat result;
    if (scale == 1) {
        cv::GaussianBlur(field, result, {}, sigma, 0, cv::BORDER_REPLICATE);
    } else {
        // Only premultiplied blur fields shrink; focused source pixels retain their detail.
        cv::resize(field, result, {std::max(1, field.cols / scale), std::max(1, field.rows / scale)},
                   0, 0, cv::INTER_AREA);
        cv::GaussianBlur(result, result, {}, sigma / scale, 0, cv::BORDER_REPLICATE);
        cv::resize(result, result, field.size(), 0, 0, cv::INTER_LINEAR);
    }
    return result;
}

cv::Mat Renderer::scatter(const cv::Mat& color, const cv::Mat& alpha, const cv::Mat& sigma) {
    double maximum = 0;
    cv::minMaxLoc(sigma, nullptr, &maximum);
    constexpr std::size_t levels = 20;
    std::array<float, levels> radii{};
    for (std::size_t i = 0; i < levels; ++i) {
        if (maximum <= 64) {
            const float root = static_cast<float>(std::sqrt(maximum) * i / (levels - 1));
            radii[i] = root * root;
        } else if (i > 0) {
            radii[i] = static_cast<float>(0.25 * std::pow(maximum / 0.25,
                                                        static_cast<double>(i - 1) / (levels - 2)));
        }
    }
    cv::Mat lower(sigma.size(), CV_8U), mix(sigma.size(), CV_32F);
    for (int y = 0; y < sigma.rows; ++y) {
        for (int x = 0; x < sigma.cols; ++x) {
            const float value = sigma.at<float>(y, x);
            const auto found = std::upper_bound(radii.begin(), radii.end(), value);
            const auto index = std::clamp(static_cast<int>(found - radii.begin()) - 1, 0,
                                          static_cast<int>(levels) - 2);
            lower.at<uchar>(y, x) = static_cast<uchar>(index);
            mix.at<float>(y, x) = std::clamp((value - radii[static_cast<std::size_t>(index)])
                / std::max(radii[static_cast<std::size_t>(index + 1)] - radii[static_cast<std::size_t>(index)],
                           1e-7F), 0.0F, 1.0F);
        }
    }
    cv::Mat accumulated = cv::Mat::zeros(color.size(), CV_32FC4);
    for (std::size_t i = 0; i < levels; ++i) {
        cv::Mat field(color.size(), CV_32FC4);
        bool active = false;
        for (int y = 0; y < color.rows; ++y) {
            for (int x = 0; x < color.cols; ++x) {
                const int index = lower.at<uchar>(y, x);
                const float blend = mix.at<float>(y, x);
                const float weight = ((index == static_cast<int>(i) ? 1.0F - blend : 0.0F)
                    + (index + 1 == static_cast<int>(i) ? blend : 0.0F)) * alpha.at<float>(y, x);
                active = active || weight > 1e-8F;
                const auto sample = color.at<cv::Vec3f>(y, x) * weight;
                field.at<cv::Vec4f>(y, x) = {sample[0], sample[1], sample[2], weight};
            }
        }
        if (active) accumulated += gaussian(field, radii[i]);
    }
    return accumulated;
}

cv::Mat Renderer::render(float focus, float strength, float focusWidth) {
    if (!std::isfinite(focus) || focus < 0 || focus > 1 || !std::isfinite(strength)
        || strength < 0 || strength > 8192 || !std::isfinite(focusWidth)
        || focusWidth < 0 || focusWidth > 1) {
        throw std::invalid_argument("require focus/width in [0,1] and blur in [0,8192]");
    }
    if (strength == 0 || focusWidth == 1) return image_.clone();
    prepareGeometry();
    cv::Mat sigma(image_.size(), CV_32F), far(image_.size(), CV_32F), near(image_.size(), CV_32F);
    float maximum = 0, backgroundSigma = 0;
    for (int y = 0; y < image_.rows; ++y) {
        for (int x = 0; x < image_.cols; ++x) {
            const float q = geometry_.at<float>(y, x);
            const float radius = strength * std::max(std::abs(q - focus) - focusWidth, 0.0F) / (1 - focusWidth);
            sigma.at<float>(y, x) = radius;
            maximum = std::max(maximum, radius);
            far.at<float>(y, x) = q < focus - focusWidth ? 1.0F : 0.0F;
            near.at<float>(y, x) = q > focus + focusWidth ? 1.0F : 0.0F;
            backgroundSigma = std::max(backgroundSigma, strength * std::max(
                std::abs(backgroundDepth_.at<float>(y, x) - focus) - focusWidth, 0.0F) / (1 - focusWidth));
        }
    }
    if (maximum < 0.01F) return image_.clone();
    const cv::Mat farField = scatter(linear_, far, sigma);
    const cv::Mat nearField = scatter(linear_, near, sigma);
    const cv::Mat background = gaussian(background_, backgroundSigma);
    cv::Mat result(image_.size(), CV_32FC3);
    for (int y = 0; y < image_.rows; ++y) {
        for (int x = 0; x < image_.cols; ++x) {
            const auto f = farField.at<cv::Vec4f>(y, x), n = nearField.at<cv::Vec4f>(y, x);
            const auto farColor = cv::Vec3f(f[0], f[1], f[2]) / std::max(f[3], 1e-6F);
            const float farAlpha = far.at<float>(y, x) > 0.99F ? 1.0F : std::clamp(f[3], 0.0F, 1.0F);
            const auto farImage = farColor * farAlpha + background.at<cv::Vec3f>(y, x) * (1 - farAlpha);
            const float sharp = 1 - far.at<float>(y, x) - near.at<float>(y, x);
            const auto base = linear_.at<cv::Vec3f>(y, x) * sharp + farImage * (1 - sharp);
            const auto nearColor = cv::Vec3f(n[0], n[1], n[2]) / std::max(n[3], 1e-6F);
            const float nearAlpha = std::clamp(n[3], 0.0F, 1.0F);
            result.at<cv::Vec3f>(y, x) = base * (1 - nearAlpha) + nearColor * nearAlpha;
        }
    }
    return encode(result);
}

float Renderer::sampleFocus(int x, int y) const {
    if (x < 0 || y < 0 || x >= image_.cols || y >= image_.rows) {
        throw std::invalid_argument("focus coordinates are outside the image");
    }
    const float center = inverse_.at<float>(y, x);
    std::vector<float> selected;
    for (int sy = std::max(0, y - 2); sy < std::min(image_.rows, y + 3); ++sy) {
        for (int sx = std::max(0, x - 2); sx < std::min(image_.cols, x + 3); ++sx) {
            const float value = inverse_.at<float>(sy, sx);
            if (std::abs(value - center) <= 0.01F) selected.push_back(value);
        }
    }
    std::sort(selected.begin(), selected.end());
    const std::size_t middle = selected.size() / 2;
    return selected.size() % 2 ? selected[middle] : (selected[middle - 1] + selected[middle]) * 0.5F;
}

cv::Mat Renderer::depthPreview() const {
    cv::Mat gray(image_.size(), CV_8U), color;
    for (int y = 0; y < image_.rows; ++y) {
        for (int x = 0; x < image_.cols; ++x) {
            gray.at<uchar>(y, x) = static_cast<uchar>(rounded(inverse_.at<float>(y, x) * 255.0));
        }
    }
    cv::applyColorMap(gray, color, cv::COLORMAP_TURBO);
    return color;
}

}  // namespace depth_refocus
