/* Windows x64 desktop duplication. A handle belongs to one capture thread. */
#include <stddef.h>
#ifndef YOLO_WIN_DXGI_CAPTURE_H
#define YOLO_WIN_DXGI_CAPTURE_H

#include <stdint.h>

#if defined(_WIN32)
#  define DXGI_CAPTURE_API __declspec(dllexport)
#else
#  define DXGI_CAPTURE_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define DXGI_CAP_OK     0
#define DXGI_CAP_NODATA 2
#define DXGI_CAP_ERROR (-1)

DXGI_CAPTURE_API void* dxgi_capture_create(int output_index);

/* Copy fresh BGRA rows into caller-owned dst. No pointer is retained.
 * Capacity is in bytes, position in virtual desktop pixels. A timeout
 * never returns cached pixels. Only consume dst after DXGI_CAP_OK. */
DXGI_CAPTURE_API int dxgi_capture_grab_into(void* handle,
        int x, int y, int w, int h, int timeout_ms, uint8_t* dst, size_t capacity);

/* Destroy a handle and release all D3D/DXGI resources. NULL-safe. */
DXGI_CAPTURE_API void dxgi_capture_destroy(void* handle);

/*
 * Human-readable description of the most recent failure on this handle, or ""
 * when there is none. The pointer is valid until the next call on the handle.
 */
DXGI_CAPTURE_API const char* dxgi_capture_last_error(void* handle);

#ifdef __cplusplus
}
#endif

#endif /* YOLO_WIN_DXGI_CAPTURE_H */
