/*
 * dxgi_capture — self-controlled DXGI Desktop Duplication ROI capture.
 *
 * This is the native Tier-0 capture backend for win-app. It owns a D3D11
 * device on the target output's adapter, an IDXGIOutputDuplication, and a
 * reusable STAGING texture, so a 640x640 ROI grab costs one GPU
 * CopySubresourceRegion + one CPU map — no Python/numpy/PIL.fromarray in the
 * hot path (the caller still JPEG-encodes via PIL for now; NVENC is a later
 * stage). It falls back, on the Python side, to the existing
 * bettercam -> mss -> PIL chain whenever create/grab returns an error.
 *
 * ABI mirrors mac-app-C++/C++_executor/library.h: a flat `extern "C"` surface
 * loaded from Python with ctypes.CDLL (NOT pybind11), so the build stays a
 * plain CMake shared library with no Python headers.
 *
 * Threading: a handle is NOT thread-safe. Create and grab from one thread
 * (the capture loop). One handle == one output.
 *
 * Microsoft references baked into the implementation:
 *   - Desktop Duplication API: AcquireNextFrame returns a DXGI surface, format
 *     fixed to DXGI_FORMAT_B8G8R8A8_UNORM.
 *   - DXGI_ERROR_WAIT_TIMEOUT from AcquireNextFrame is "no new frame", not an
 *     error (DDA only produces a frame when the desktop changes).
 *   - DXGI_ERROR_ACCESS_LOST means the duplication must be recreated (mode
 *     change, secure desktop, full-screen transition).
 */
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

/* grab() status codes. */
#define DXGI_CAP_OK     0  /* fresh frame; out->is_new == 1, out->data valid   */
#define DXGI_CAP_REUSE  1  /* no new frame this interval; out->data is the last */
                           /* captured content for the SAME ROI, is_new == 0    */
#define DXGI_CAP_NODATA 2  /* no frame yet (timeout before first frame, or ROI  */
                           /* changed with nothing cached); out->data == NULL   */
#define DXGI_CAP_ERROR (-1) /* unrecoverable; call dxgi_capture_last_error and  */
                            /* fall back to another backend                     */

typedef struct DxgiCaptureFrame {
    const uint8_t* data;   /* BGRA, top-down, owned by the handle (do not free) */
    int32_t width;         /* pixels                                           */
    int32_t height;        /* pixels                                           */
    int32_t stride;        /* bytes per row; tight-packed == width * 4         */
    int32_t is_new;        /* 1 = freshly captured this call, 0 = reused        */
} DxgiCaptureFrame;

/*
 * Create a capture handle for the given DXGI output (monitor) index. The index
 * counts outputs globally across all adapters in enumeration order; 0 is the
 * primary output on a single-GPU machine. Returns NULL on failure (no such
 * output, duplication unsupported on the adapter, rotated output, etc.); the
 * caller should then fall back. There is no error string for a NULL handle —
 * a NULL handle has no storage — so failures are logged to stderr instead.
 */
DXGI_CAPTURE_API void* dxgi_capture_create(int output_index);

/*
 * Grab a w x h ROI whose top-left is at virtual-desktop pixel (x, y). The ROI
 * must lie fully within the target output's bounds (Phase 1 supports a single
 * non-rotated output; out-of-bounds returns DXGI_CAP_ERROR so the caller can
 * fall back). timeout_ms is passed to AcquireNextFrame; 0..a few ms keeps the
 * loop latency-bounded. Returns one of the DXGI_CAP_* codes; out_frame is
 * populated for OK/REUSE and zeroed (data == NULL) for NODATA.
 *
 * The returned buffer is owned by the handle and valid only until the next
 * grab/destroy call — copy it out before the next call.
 */
DXGI_CAPTURE_API int dxgi_capture_grab(void* handle,
                                       int x, int y, int w, int h,
                                       int timeout_ms,
                                       DxgiCaptureFrame* out_frame);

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
