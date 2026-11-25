#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace
{
struct Axis
{
    cv::Point start;
    cv::Point end;
};

struct Candidate
{
    int angle;
    double mirror_score;
    double score;
    Axis axis;
};

using Rectangle = std::array<cv::Point2d, 4>;
using ContourArray = pybind11::array_t<int, pybind11::array::c_style | pybind11::array::forcecast>;

std::vector<cv::Point> read_contour(const ContourArray& array)
{
    const bool flat_points = array.ndim() == 2 && array.shape(1) == 2;
    const bool opencv_points = array.ndim() == 3 && array.shape(1) == 1 && array.shape(2) == 2;
    if (!flat_points && !opencv_points)
        throw std::invalid_argument("Contour must have shape (N, 2) or (N, 1, 2).");
    if (array.shape(0) > std::numeric_limits<int>::max())
        throw std::invalid_argument("Contour contains too many points.");
    std::vector<cv::Point> contour;
    contour.reserve(static_cast<std::size_t>(array.shape(0)));
    const auto* data = array.data();
    for (pybind11::ssize_t index = 0; index < array.shape(0); ++index)
        contour.emplace_back(data[2 * index], data[2 * index + 1]);
    if (!contour.empty())
    {
        int min_x = contour.front().x, max_x = min_x;
        int min_y = contour.front().y, max_y = min_y;
        for (const auto& point : contour)
        {
            min_x = std::min(min_x, point.x);
            max_x = std::max(max_x, point.x);
            min_y = std::min(min_y, point.y);
            max_y = std::max(max_y, point.y);
        }
        if (static_cast<std::int64_t>(max_x) - min_x >= std::numeric_limits<int>::max() ||
            static_cast<std::int64_t>(max_y) - min_y >= std::numeric_limits<int>::max())
            throw std::invalid_argument("Contour coordinates exceed OpenCV's supported range.");
    }
    return contour;
}

int rounded_coordinate(double value)
{
    // Like Python round() and NumPy round(), nearbyint uses ties to even.
    const double rounded = std::nearbyint(value);
    if (!std::isfinite(rounded) || rounded < std::numeric_limits<int>::min() ||
        rounded > std::numeric_limits<int>::max())
        throw std::overflow_error("Symmetry axis exceeds the supported coordinate range.");
    return static_cast<int>(rounded);
}

double profile_score(const std::vector<double>& widths)
{
    if (widths.size() < 8 || *std::max_element(widths.begin(), widths.end()) <= 0)
        return 0.0;

    std::array<double, 64> interpolated{};
    const double step = static_cast<double>(widths.size() - 1) / 63.0;
    for (std::size_t index = 0; index < interpolated.size(); ++index)
    {
        const double position = index == 63 ? static_cast<double>(widths.size() - 1) : index * step;
        const auto left = static_cast<std::size_t>(position);
        if (left + 1 == widths.size())
            interpolated[index] = widths[left];
        else
            interpolated[index] = widths[left] + (position - left) * (widths[left + 1] - widths[left]);
    }
    std::array<double, 64> profile{};
    for (int index = 0; index < 64; ++index)
        for (int offset = -2; offset <= 2; ++offset)
            profile[index] += interpolated[std::clamp(index + offset, 0, 63)] * 0.2;
    const double maximum = *std::max_element(profile.begin(), profile.end());
    for (double& value : profile)
        value /= maximum;

    double best = 0.0;
    for (int orientation = 0; orientation < 2; ++orientation)
    {
        auto sample = [&](int index) { return profile[orientation == 0 ? index : 63 - index]; };
        int head = 4;
        for (int index = 5; index < 26; ++index)
            if (sample(index) > sample(head))
                head = index;
        int base = 39;
        for (int index = 40; index < 60; ++index)
            if (sample(index) > sample(base))
                base = index;
        if (head + 3 >= base - 2 || sample(base) < 0.8 * sample(head))
            continue;
        int neck = head + 3;
        for (int index = neck + 1; index < base - 2; ++index)
            if (sample(index) < sample(neck))
                neck = index;
        const double contrast = std::max(0.0, std::min(sample(head), sample(base)) - sample(neck));
        double backwards = 0.0;
        for (int index = neck; index < base; ++index)
            backwards += std::max(0.0, sample(index) - sample(index + 1));
        best = std::max(best, contrast / (1.0 + 4.0 * backwards));
    }
    return best;
}

std::optional<Rectangle> fit_rectangle(const std::vector<cv::Point>& contour, const Axis& axis)
{
    const cv::Point2d origin(axis.start);
    cv::Point2d direction = cv::Point2d(axis.end) - origin;
    const double length = std::sqrt(direction.dot(direction));
    if (length == 0 || contour.empty())
        return std::nullopt;
    direction *= 1.0 / length;
    const cv::Point2d normal(-direction.y, direction.x);
    double along_min = std::numeric_limits<double>::infinity();
    double along_max = -std::numeric_limits<double>::infinity();
    double half_width = 0;
    for (const auto& point : contour)
    {
        const cv::Point2d relative = cv::Point2d(point) - origin;
        const double along = relative.dot(direction);
        along_min = std::min(along_min, along);
        along_max = std::max(along_max, along);
        half_width = std::max(half_width, std::abs(relative.dot(normal)));
    }
    if (along_max - along_min + 1e-6 < 2 * half_width)
        return std::nullopt;
    return Rectangle{origin + along_min * direction - half_width * normal,
                     origin + along_max * direction - half_width * normal,
                     origin + along_max * direction + half_width * normal,
                     origin + along_min * direction + half_width * normal};
}

std::optional<Axis> fit_axis(const std::vector<cv::Point>& contour, int angle_step,
                             double offset_percent, double profile_weight,
                             double min_symmetry, double min_confidence, bool exact_nearest)
{
    const cv::Rect bounds = cv::boundingRect(contour);
    if (std::min(bounds.width, bounds.height) < 3)
        return std::nullopt;
    const double scale = std::min(1.0, 96.0 / std::max(bounds.width, bounds.height));
    std::vector<cv::Point2d> points;
    std::vector<cv::Point> polygon;
    points.reserve(contour.size());
    polygon.reserve(contour.size());
    for (const auto& point : contour)
    {
        // Python first casts coordinates to float32, then promotes the subtraction to float64.
        const cv::Point2d local((static_cast<float>(point.x) - static_cast<double>(bounds.x)) * scale + 1,
                                (static_cast<float>(point.y) - static_cast<double>(bounds.y)) * scale + 1);
        points.push_back(local);
        polygon.emplace_back(rounded_coordinate(local.x), rounded_coordinate(local.y));
    }
    cv::Mat silhouette = cv::Mat::zeros(static_cast<int>(std::ceil((bounds.height - 1) * scale)) + 3,
                                        static_cast<int>(std::ceil((bounds.width - 1) * scale)) + 3, CV_8U);
    cv::fillPoly(silhouette, std::vector<std::vector<cv::Point>>{polygon}, cv::Scalar(255));
    const cv::Moments moments = cv::moments(silhouette, true);
    if (moments.m00 < 9)
        return std::nullopt;
    const cv::Point2d center(moments.m10 / moments.m00, moments.m01 / moments.m00);
    double radius = 0;
    for (const auto& point : points)
    {
        const auto relative = point - center;
        radius = std::max(radius, std::sqrt(relative.dot(relative)));
    }
    const int side = 2 * static_cast<int>(std::ceil(radius)) + 5;
    const double middle = (side - 1) / 2.0;
    const int offset_limit = rounded_coordinate(offset_percent / 100.0 * std::max(bounds.width, bounds.height) * scale);
    const cv::Point2d origin((center.x - 1) / scale + bounds.x, (center.y - 1) / scale + bounds.y);

    auto evaluate = [&](int angle) -> std::optional<Candidate> {
        const double radians = angle * (std::acos(-1.0) / 180.0);
        const cv::Point2d direction(std::cos(radians), std::sin(radians));
        const cv::Point2d normal(-direction.y, direction.x);
        double along_min = std::numeric_limits<double>::infinity();
        double along_max = -std::numeric_limits<double>::infinity();
        for (const auto& point : contour)
        {
            const double along = (cv::Point2d(point) - origin).dot(direction);
            along_min = std::min(along_min, along);
            along_max = std::max(along_max, along);
        }
        std::vector<std::optional<Axis>> axes;
        axes.reserve(2 * offset_limit + 1);
        bool any_valid = false;
        for (int offset = -offset_limit; offset <= offset_limit; ++offset)
        {
            const auto anchor = origin + (offset / scale) * normal;
            const auto start = anchor + along_min * direction;
            const auto end = anchor + along_max * direction;
            const Axis axis{{rounded_coordinate(start.x), rounded_coordinate(start.y)},
                            {rounded_coordinate(end.x), rounded_coordinate(end.y)}};
            if (fit_rectangle(contour, axis))
            {
                axes.push_back(axis);
                any_valid = true;
            }
            else
                axes.push_back(std::nullopt);
        }
        if (!any_valid)
            return std::nullopt;

        const cv::Matx23f transform(static_cast<float>(normal.x), static_cast<float>(normal.y),
                                    static_cast<float>(middle - normal.dot(center)),
                                    static_cast<float>(direction.x), static_cast<float>(direction.y),
                                    static_cast<float>(middle - direction.dot(center)));
        cv::Mat aligned;
        if (exact_nearest)
        {
            // OpenCV 5's Python backend samples floating-point nearest coordinates.
            // Older OpenCV uses fixed-point affine maps, which can shift edge pixels.
            cv::Mat inverse;
            cv::invertAffineTransform(cv::Mat(transform), inverse);
            const auto* first = inverse.ptr<float>(0);
            const auto* second = inverse.ptr<float>(1);
            aligned = cv::Mat::zeros(side, side, CV_8U);
            for (int row = 0; row < side; ++row)
            {
                auto* data = aligned.ptr<unsigned char>(row);
                for (int column = 0; column < side; ++column)
                {
                    const int x = rounded_coordinate(first[0] * column + first[1] * row + first[2]);
                    const int y = rounded_coordinate(second[0] * column + second[1] * row + second[2]);
                    if (x >= 0 && x < silhouette.cols && y >= 0 && y < silhouette.rows)
                        data[column] = silhouette.ptr<unsigned char>(y)[x];
                }
            }
        }
        else
            cv::warpAffine(silhouette, aligned, transform, cv::Size(side, side), cv::INTER_NEAREST);
        std::vector<double> widths;
        int area = 0;
        for (int row = 0; row < side; ++row)
        {
            const auto* data = aligned.ptr<unsigned char>(row);
            int first = side, last = -1;
            for (int column = 0; column < side; ++column)
                if (data[column])
                {
                    first = std::min(first, column);
                    last = column;
                    ++area;
                }
            if (last >= first)
                widths.push_back(last - first + 1);
        }
        if (widths.empty())
            return std::nullopt;
        const double profile = profile_score(widths);
        const double elongation = std::clamp((widths.size() / *std::max_element(widths.begin(), widths.end()) - 1.0) / 2.0,
                                             0.0, 1.0);
        std::optional<Candidate> best;
        for (int offset = -offset_limit; offset <= offset_limit; ++offset)
        {
            const auto& axis = axes[offset + offset_limit];
            if (!axis)
                continue;
            const int shift = 2 * offset;
            int overlap = 0;
            for (int row = 0; row < side; ++row)
            {
                const auto* data = aligned.ptr<unsigned char>(row);
                for (int column = std::max(0, shift); column < std::min(side, side + shift); ++column)
                    overlap += data[column] != 0 && data[side - 1 - column + shift] != 0;
            }
            const double mirror = static_cast<double>(overlap) / (2 * area - overlap);
            double score = mirror + profile_weight * profile;
            score += 0.02 * elongation - 0.002 * std::abs(offset) / std::max(1, offset_limit);
            if (!best || score > best->score)
                best = Candidate{angle, mirror, score, *axis};
        }
        return best;
    };

    std::vector<Candidate> candidates;
    std::array<bool, 180> evaluated{};
    for (int angle = 0; angle < 180; angle += angle_step)
        if (const auto candidate = evaluate(angle))
        {
            candidates.push_back(*candidate);
            evaluated[angle] = true;
        }
    if (candidates.empty())
        return std::nullopt;
    auto highest_score = [](const Candidate& first, const Candidate& second) { return first.score < second.score; };
    const int coarse_angle = std::max_element(candidates.begin(), candidates.end(), highest_score)->angle;
    for (int delta = 1 - angle_step; delta < angle_step; ++delta)
    {
        const int angle = (coarse_angle + delta + 180) % 180;
        if (!evaluated[angle])
            if (const auto candidate = evaluate(angle))
            {
                candidates.push_back(*candidate);
                evaluated[angle] = true;
            }
    }
    const auto& best = *std::max_element(candidates.begin(), candidates.end(), highest_score);
    double alternative = -std::numeric_limits<double>::infinity();
    for (const auto& candidate : candidates)
    {
        const int difference = std::abs(candidate.angle - best.angle);
        if (std::min(difference, 180 - difference) >= 20)
            alternative = std::max(alternative, candidate.score);
    }
    if (!std::isfinite(alternative))
        alternative = best.score;
    const double separation = std::max(0.0, best.score - alternative);
    const double confidence = std::min(1.0, separation / 0.08) * best.mirror_score;
    if (best.mirror_score < min_symmetry || confidence < min_confidence)
        return std::nullopt;
    return best.axis;
}
}  // namespace

PYBIND11_MODULE(_piece_symmetry, module)
{
    module.doc() = "Native symmetry fitting for Ludo piece contours.";
    module.def("fit_symmetry_axis", [](const ContourArray& array, int angle_step, double offset_percent,
                                       double profile_weight, double min_symmetry, double min_confidence,
                                       bool exact_nearest) -> pybind11::object {
        if (angle_step < 1 || angle_step > 180 || !std::isfinite(offset_percent) ||
            offset_percent < 0 || offset_percent > 20 || !std::isfinite(profile_weight) ||
            profile_weight < 0 || profile_weight > 1 || !std::isfinite(min_symmetry) ||
            min_symmetry < 0 || min_symmetry > 1 || !std::isfinite(min_confidence) ||
            min_confidence < 0 || min_confidence > 1)
            throw std::invalid_argument("Symmetry settings are outside their supported ranges.");
        const auto contour = read_contour(array);
        std::optional<Axis> result;
        {
            pybind11::gil_scoped_release release;
            result = fit_axis(contour, angle_step, offset_percent, profile_weight, min_symmetry, min_confidence,
                              exact_nearest);
        }
        if (!result)
            return pybind11::none();
        return pybind11::make_tuple(pybind11::make_tuple(result->start.x, result->start.y),
                                   pybind11::make_tuple(result->end.x, result->end.y));
    }, pybind11::arg("contour"), pybind11::arg("angle_step"), pybind11::arg("offset_percent"),
       pybind11::arg("profile_weight"), pybind11::arg("min_symmetry"), pybind11::arg("min_confidence"),
       pybind11::arg("exact_nearest") = false);

    module.def("fit_symmetry_rectangle", [](const ContourArray& array, const std::array<int, 2>& start,
                                            const std::array<int, 2>& end) -> pybind11::object {
        const auto contour = read_contour(array);
        std::optional<Rectangle> result;
        {
            pybind11::gil_scoped_release release;
            result = fit_rectangle(contour, {{start[0], start[1]}, {end[0], end[1]}});
        }
        if (!result)
            return pybind11::none();
        pybind11::array_t<double> rectangle({4, 2});
        auto output = rectangle.mutable_unchecked<2>();
        for (int index = 0; index < 4; ++index)
        {
            output(index, 0) = (*result)[index].x;
            output(index, 1) = (*result)[index].y;
        }
        return rectangle;
    }, pybind11::arg("contour"), pybind11::arg("start"), pybind11::arg("end"));

    module.def("pawn_profile_score", [](const pybind11::array_t<double,
                                        pybind11::array::c_style | pybind11::array::forcecast>& array) {
        if (array.ndim() != 1)
            throw std::invalid_argument("Widths must be a one-dimensional array.");
        std::vector<double> widths(array.data(), array.data() + array.size());
        if (!std::all_of(widths.begin(), widths.end(), [](double value) { return std::isfinite(value); }))
            throw std::invalid_argument("Widths must contain finite values.");
        pybind11::gil_scoped_release release;
        return profile_score(widths);
    }, pybind11::arg("widths"));
}
