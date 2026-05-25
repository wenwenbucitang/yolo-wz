#ifndef YOLO_MAC_CPP_EXECUTOR_LIBRARY_H
#define YOLO_MAC_CPP_EXECUTOR_LIBRARY_H

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__)
#define YOLO_EXECUTOR_API __attribute__((visibility("default")))
#else
#define YOLO_EXECUTOR_API
#endif

typedef struct YoloExecutorLimits {
    double max_dx;
    double max_dy;
    double max_rate_px_per_s;
    double deadzone_px;
    int movement_path;
    double movement_strength;
    double exponential_power;
    double adaptive_threshold_px;
    int ema_smoothing_enabled;
    double ema_alpha;
} YoloExecutorLimits;

typedef struct YoloExecutorMotion {
    int valid;
    int track_mode;
    double dx;
    double dy;
    double scale;
} YoloExecutorMotion;

YOLO_EXECUTOR_API void* yolo_executor_create(YoloExecutorLimits limits);
YOLO_EXECUTOR_API void yolo_executor_destroy(void* executor);
YOLO_EXECUTOR_API int yolo_executor_apply_delta(void* executor, YoloExecutorMotion motion);
YOLO_EXECUTOR_API void yolo_executor_stop(void* executor);
YOLO_EXECUTOR_API const char* yolo_executor_last_error(void* executor);

#ifdef __cplusplus
}
#endif

#endif // YOLO_MAC_CPP_EXECUTOR_LIBRARY_H
