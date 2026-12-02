#pragma once

#include <opencv2/core.hpp>

namespace depth_refocus {

// Keep the source bounds when a smaller preview loses a tiny near/far surface.
struct DepthRange {
    double near;
    double far;
};

// Normalize inverse depth, refine silhouette geometry, and cache hidden colors.
// The only rendering path is continuously varying, occlusion-aware Gaussian blur.
class Renderer {
public:
    Renderer(const cv::Mat& image, const cv::Mat& depth);
    Renderer(const cv::Mat& image, const cv::Mat& depth, DepthRange range);
    cv::Mat render(float focus, float strength = 7.0F, float focusWidth = 0.015F);
    float sampleFocus(int x, int y) const;
    cv::Mat depthPreview() const;
    const cv::Mat& inverseDepth() const { return inverse_; }
    DepthRange depthRange() const { return range_; }

private:
    void initialize(const cv::Mat& image, const cv::Mat& depth, DepthRange range);
    void prepareGeometry();
    static cv::Mat gaussian(const cv::Mat& field, float sigma);
    static cv::Mat scatter(const cv::Mat& color, const cv::Mat& alpha, const cv::Mat& sigma);
    cv::Mat image_, inverse_, linear_, geometry_, background_, backgroundDepth_;
    DepthRange range_{};
};

// Preview dimensions use positive half-up rounding in both language versions.
int rounded(double value);
cv::Size previewSize(cv::Size source, int maxWidth = 960, int maxHeight = 620);

}  // namespace depth_refocus
