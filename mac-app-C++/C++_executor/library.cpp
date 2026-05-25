#include "library.h"

#include <ApplicationServices/ApplicationServices.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <string>

namespace {

using Clock = std::chrono::steady_clock;

enum MovementPath {
    MovementPathDirect = 0,
    MovementPathLinear = 1,
    MovementPathExponential = 2,
    MovementPathAdaptive = 3,
};

double clamp(double value, double min_value, double max_value) {
    return std::max(min_value, std::min(max_value, value));
}

double signed_scale(double value, double scale) {
    return std::copysign(std::abs(value) * scale, value);
}

class MacMouseExecutor {
public:
    explicit MacMouseExecutor(YoloExecutorLimits limits)
        : limits_(limits) {}

    int apply_delta(YoloExecutorMotion motion) {
        if (!motion.valid || !motion.track_mode) {
            return 0;
        }

        auto now = Clock::now();
        double dx = clamp(motion.dx, -std::abs(limits_.max_dx), std::abs(limits_.max_dx));
        double dy = clamp(motion.dy, -std::abs(limits_.max_dy), std::abs(limits_.max_dy));
        shape_motion(dx, dy);
        apply_ema(dx, dy);

        if (std::abs(dx) < std::abs(limits_.deadzone_px)) {
            dx = 0.0;
        }
        if (std::abs(dy) < std::abs(limits_.deadzone_px)) {
            dy = 0.0;
        }

        if (has_last_apply_ && limits_.max_rate_px_per_s > 0.0) {
            std::chrono::duration<double> elapsed = now - last_apply_;
            double dt = std::max(0.001, elapsed.count());
            double cap = std::abs(limits_.max_rate_px_per_s) * dt;
            dx = clamp(dx, -cap, cap);
            dy = clamp(dy, -cap, cap);
        }
        last_apply_ = now;
        has_last_apply_ = true;

        if (dx == 0.0 && dy == 0.0) {
            return 0;
        }
        double scale = motion.scale > 0.0 ? motion.scale : 1.0;
        double point_dx = dx / scale;
        double point_dy = dy / scale;

        CGEventRef current_event = CGEventCreate(nullptr);
        if (current_event == nullptr) {
            last_error_ = "CGEventCreate returned null";
            return -1;
        }
        CGPoint location = CGEventGetLocation(current_event);
        CFRelease(current_event);

        CGPoint next_location = CGPointMake(location.x + point_dx, location.y + point_dy);
        CGEventRef move_event = CGEventCreateMouseEvent(
            nullptr,
            kCGEventMouseMoved,
            next_location,
            kCGMouseButtonLeft
        );
        if (move_event == nullptr) {
            last_error_ = "CGEventCreateMouseEvent returned null";
            return -1;
        }

        CGEventPost(kCGHIDEventTap, move_event);
        CFRelease(move_event);
        last_error_.clear();
        return 1;
    }

    void stop() {
        has_last_apply_ = false;
        has_previous_motion_ = false;
        previous_dx_ = 0.0;
        previous_dy_ = 0.0;
    }

    const char* last_error() const {
        return last_error_.c_str();
    }

private:
    void shape_motion(double& dx, double& dy) const {
        double t = clamp(limits_.movement_strength, 0.0, 1.0);
        if (t >= 1.0 || limits_.movement_path == MovementPathDirect) {
            return;
        }

        double scale = t;
        if (limits_.movement_path == MovementPathExponential) {
            double power = std::max(0.01, std::abs(limits_.exponential_power));
            scale = std::pow(t, power);
        } else if (limits_.movement_path == MovementPathAdaptive) {
            double threshold = std::max(1.0, std::abs(limits_.adaptive_threshold_px));
            double distance = std::hypot(dx, dy);
            if (distance >= threshold) {
                // Inspired by Aimmy's adaptive path: keep small corrections
                // linear, but let larger corrections catch up with an
                // ease-out curve rather than a fixed low multiplier.
                scale = 1.0 - std::pow(1.0 - t, 3.0);
            }
        }

        dx = signed_scale(dx, scale);
        dy = signed_scale(dy, scale);
    }

    void apply_ema(double& dx, double& dy) {
        if (!limits_.ema_smoothing_enabled) {
            has_previous_motion_ = false;
            return;
        }

        double alpha = clamp(limits_.ema_alpha, 0.01, 1.0);
        if (!has_previous_motion_) {
            previous_dx_ = dx;
            previous_dy_ = dy;
            has_previous_motion_ = true;
            return;
        }

        dx = dx * alpha + previous_dx_ * (1.0 - alpha);
        dy = dy * alpha + previous_dy_ * (1.0 - alpha);
        previous_dx_ = dx;
        previous_dy_ = dy;
    }

    YoloExecutorLimits limits_;
    bool has_last_apply_ = false;
    bool has_previous_motion_ = false;
    Clock::time_point last_apply_;
    double previous_dx_ = 0.0;
    double previous_dy_ = 0.0;
    std::string last_error_;
};

MacMouseExecutor* as_executor(void* executor) {
    return static_cast<MacMouseExecutor*>(executor);
}

} // namespace

extern "C" {

void* yolo_executor_create(YoloExecutorLimits limits) {
    try {
        return new MacMouseExecutor(limits);
    } catch (...) {
        return nullptr;
    }
}

void yolo_executor_destroy(void* executor) {
    delete as_executor(executor);
}

int yolo_executor_apply_delta(void* executor, YoloExecutorMotion motion) {
    if (executor == nullptr) {
        return -1;
    }
    return as_executor(executor)->apply_delta(motion);
}

void yolo_executor_stop(void* executor) {
    if (executor == nullptr) {
        return;
    }
    as_executor(executor)->stop();
}

const char* yolo_executor_last_error(void* executor) {
    if (executor == nullptr) {
        return "executor is null";
    }
    return as_executor(executor)->last_error();
}

} // extern "C"
