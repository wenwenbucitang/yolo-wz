// dxgi_capture — self-controlled DXGI Desktop Duplication ROI capture.
// See dxgi_capture.h for the ABI contract. Built as a CMake shared library
// (yolo_win_dxgi_capture.dll) and loaded from Python via ctypes.
//
// Design notes / correctness landmines handled here (this file is the one part
// of the change that cannot be compiled or run on the dev machine — it is
// written to the Microsoft Desktop Duplication sample's discipline):
//   * ReleaseFrame() is called after EVERY successful AcquireNextFrame —
//     skipping it deadlocks the next AcquireNextFrame.
//   * DXGI_ERROR_WAIT_TIMEOUT is "no new frame", not a failure: we reuse the
//     last ROI buffer (DXGI_CAP_REUSE) instead of erroring.
//   * The staging map's RowPitch is NOT width*4 — rows are copied one at a
//     time using the reported pitch, or the image shears.
//   * DXGI_ERROR_ACCESS_LOST recreates only the duplication; device-removed
//     recreates the whole device. The device, duplication and staging texture
//     are reused across frames; staging is recreated only when the ROI size
//     changes.
//   * The duplicated surface is DXGI_FORMAT_B8G8R8A8_UNORM (BGRA) — the Python
//     side decodes it as "BGRX", matching the existing mss path's color order.

#include "dxgi_capture.h"

#include <d3d11.h>
#include <dxgi1_2.h>
#include <wrl/client.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace {

std::string hresult_message(const char* what, HRESULT hr) {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s (hr=0x%08lX)", what, static_cast<unsigned long>(hr));
    return std::string(buf);
}

struct DxgiCapture {
    // Long-lived devices/objects, reused across grabs.
    ComPtr<IDXGIFactory1> factory;
    ComPtr<IDXGIAdapter1> adapter;
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    ComPtr<IDXGIOutput1> output1;
    ComPtr<IDXGIOutputDuplication> dupl;
    ComPtr<ID3D11Texture2D> staging;
    DXGI_OUTPUT_DESC output_desc{};

    int output_index = 0;
    int staging_w = 0;
    int staging_h = 0;

    // Tight-packed BGRA copy handed back to the caller.
    std::vector<uint8_t> buffer;
    bool has_last = false;
    int last_x = 0, last_y = 0, last_w = 0, last_h = 0;

    std::string last_error;
};

// Enumerate outputs globally across all adapters, pick the one at output_index,
// and create a D3D11 device on its adapter. Fills cap->adapter/device/context/
// output1/output_desc. Returns S_OK or a failing HRESULT (with cap->last_error
// set). Used both at create time and for full device-removed recovery.
HRESULT create_device_and_output(DxgiCapture* cap) {
    cap->adapter.Reset();
    cap->device.Reset();
    cap->context.Reset();
    cap->output1.Reset();

    if (!cap->factory) {
        HRESULT hr = CreateDXGIFactory1(IID_PPV_ARGS(&cap->factory));
        if (FAILED(hr)) {
            cap->last_error = hresult_message("CreateDXGIFactory1 failed", hr);
            return hr;
        }
    }

    ComPtr<IDXGIAdapter1> adapter;
    ComPtr<IDXGIOutput> output;
    int global = 0;
    bool found = false;
    for (UINT ai = 0; cap->factory->EnumAdapters1(ai, adapter.ReleaseAndGetAddressOf()) !=
                      DXGI_ERROR_NOT_FOUND; ++ai) {
        for (UINT oi = 0; adapter->EnumOutputs(oi, output.ReleaseAndGetAddressOf()) !=
                          DXGI_ERROR_NOT_FOUND; ++oi) {
            if (global == cap->output_index) {
                found = true;
                break;
            }
            ++global;
        }
        if (found) break;
    }
    if (!found) {
        cap->last_error = "no DXGI output at requested index";
        return E_INVALIDARG;
    }

    HRESULT hr = output.As(&cap->output1);
    if (FAILED(hr)) {
        cap->last_error = hresult_message("IDXGIOutput1 query failed", hr);
        return hr;
    }
    cap->output1->GetDesc(&cap->output_desc);

    // Phase 1 supports only non-rotated outputs: a rotated duplication surface
    // would need a transform we don't do, so bail and let Python fall back to
    // bettercam (which handles rotation).
    if (cap->output_desc.Rotation != DXGI_MODE_ROTATION_UNSPECIFIED &&
        cap->output_desc.Rotation != DXGI_MODE_ROTATION_IDENTITY) {
        cap->last_error = "rotated output not supported (Phase 1)";
        return E_FAIL;
    }

    cap->adapter = adapter;

    // Driver type MUST be UNKNOWN when an explicit adapter is supplied.
    D3D_FEATURE_LEVEL levels[] = {
        D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_10_1,
        D3D_FEATURE_LEVEL_10_0,
    };
    D3D_FEATURE_LEVEL got = D3D_FEATURE_LEVEL_11_0;
    hr = D3D11CreateDevice(
        cap->adapter.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0,
        levels, static_cast<UINT>(sizeof(levels) / sizeof(levels[0])),
        D3D11_SDK_VERSION, &cap->device, &got, &cap->context);
    if (FAILED(hr)) {
        cap->last_error = hresult_message("D3D11CreateDevice failed", hr);
        return hr;
    }
    return S_OK;
}

// (Re)create the IDXGIOutputDuplication. Cheap to call repeatedly — used for
// lazy first init and for ACCESS_LOST recovery.
HRESULT ensure_duplication(DxgiCapture* cap) {
    if (cap->dupl) return S_OK;
    if (!cap->output1 || !cap->device) {
        HRESULT hr = create_device_and_output(cap);
        if (FAILED(hr)) return hr;
    }
    HRESULT hr = cap->output1->DuplicateOutput(cap->device.Get(), &cap->dupl);
    if (FAILED(hr)) {
        // E_ACCESSDENIED is transient (mode change / secure desktop); the
        // caller retries on the next grab. DXGI_ERROR_UNSUPPORTED is the
        // hybrid-GPU "wrong adapter" case — genuinely unusable here.
        cap->last_error = hresult_message("DuplicateOutput failed", hr);
        return hr;
    }
    return S_OK;
}

bool ensure_staging(DxgiCapture* cap, int w, int h) {
    if (cap->staging && cap->staging_w == w && cap->staging_h == h) return true;
    cap->staging.Reset();

    D3D11_TEXTURE2D_DESC desc{};
    desc.Width = static_cast<UINT>(w);
    desc.Height = static_cast<UINT>(h);
    desc.MipLevels = 1;
    desc.ArraySize = 1;
    desc.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    desc.SampleDesc.Count = 1;
    desc.Usage = D3D11_USAGE_STAGING;
    desc.BindFlags = 0;
    desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    desc.MiscFlags = 0;

    HRESULT hr = cap->device->CreateTexture2D(&desc, nullptr, &cap->staging);
    if (FAILED(hr)) {
        cap->last_error = hresult_message("CreateTexture2D(staging) failed", hr);
        return false;
    }
    cap->staging_w = w;
    cap->staging_h = h;
    cap->buffer.assign(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u, 0u);
    return true;
}

// Fill out_frame from the cached buffer (reuse path). Returns REUSE/NODATA.
int reuse_or_nodata(DxgiCapture* cap, int x, int y, int w, int h, DxgiCaptureFrame* out) {
    if (cap->has_last && cap->last_x == x && cap->last_y == y &&
        cap->last_w == w && cap->last_h == h && !cap->buffer.empty()) {
        out->data = cap->buffer.data();
        out->width = w;
        out->height = h;
        out->stride = w * 4;
        out->is_new = 0;
        return DXGI_CAP_REUSE;
    }
    out->data = nullptr;
    out->width = 0;
    out->height = 0;
    out->stride = 0;
    out->is_new = 0;
    return DXGI_CAP_NODATA;
}

}  // namespace

extern "C" {

void* dxgi_capture_create(int output_index) {
    auto* cap = new (std::nothrow) DxgiCapture();
    if (!cap) return nullptr;
    cap->output_index = output_index;
    HRESULT hr = create_device_and_output(cap);
    if (FAILED(hr)) {
        std::fprintf(stderr, "[dxgi_capture] create failed: %s\n", cap->last_error.c_str());
        delete cap;
        return nullptr;
    }
    // Try duplication eagerly so a misconfigured output fails fast at create
    // (Python then falls back) rather than silently on the first grab.
    hr = ensure_duplication(cap);
    if (FAILED(hr)) {
        std::fprintf(stderr, "[dxgi_capture] create failed: %s\n", cap->last_error.c_str());
        delete cap;
        return nullptr;
    }
    return cap;
}

int dxgi_capture_grab(void* handle, int x, int y, int w, int h, int timeout_ms,
                      DxgiCaptureFrame* out_frame) {
    auto* cap = static_cast<DxgiCapture*>(handle);
    if (!cap || !out_frame || w <= 0 || h <= 0) {
        if (cap) cap->last_error = "invalid arguments to grab";
        return DXGI_CAP_ERROR;
    }
    cap->last_error.clear();

    HRESULT hr = ensure_duplication(cap);
    if (FAILED(hr)) {
        // Could not (re)create the duplication this round — treat like "no new
        // frame" so a transient E_ACCESSDENIED doesn't tear down the loop.
        return reuse_or_nodata(cap, x, y, w, h, out_frame);
    }

    DXGI_OUTDUPL_FRAME_INFO info{};
    ComPtr<IDXGIResource> resource;
    const UINT t = static_cast<UINT>(timeout_ms < 0 ? 0 : timeout_ms);
    // Bootstrap: the first AcquireNextFrame after DuplicateOutput can time out
    // before the initial desktop frame arrives. Retry a few times ONLY while we
    // have no cached frame yet, so call #1 almost always yields a frame and the
    // caller doesn't fall through and spin up a second (bettercam) duplication
    // on the same output. Steady state (has_last) never retries: a timeout there
    // means "no new frame", returned immediately to stay latency-bounded.
    const int attempts = cap->has_last ? 1 : 4;
    for (int i = 0; i < attempts; ++i) {
        hr = cap->dupl->AcquireNextFrame(t, &info, &resource);
        if (hr != DXGI_ERROR_WAIT_TIMEOUT) break;
    }
    if (hr == DXGI_ERROR_WAIT_TIMEOUT) {
        return reuse_or_nodata(cap, x, y, w, h, out_frame);
    }
    if (hr == DXGI_ERROR_ACCESS_LOST) {
        // Desktop switched / mode changed: drop the duplication, rebuild next call.
        cap->dupl.Reset();
        return reuse_or_nodata(cap, x, y, w, h, out_frame);
    }
    if (hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET) {
        cap->dupl.Reset();
        cap->staging.Reset();
        cap->staging_w = cap->staging_h = 0;
        cap->output1.Reset();
        cap->device.Reset();
        cap->last_error = hresult_message("device removed during AcquireNextFrame", hr);
        return reuse_or_nodata(cap, x, y, w, h, out_frame);
    }
    if (FAILED(hr)) {
        cap->last_error = hresult_message("AcquireNextFrame failed", hr);
        return DXGI_CAP_ERROR;
    }

    // From here on we hold a frame and MUST ReleaseFrame before returning.
    ComPtr<ID3D11Texture2D> desktop;
    hr = resource.As(&desktop);
    if (FAILED(hr)) {
        cap->dupl->ReleaseFrame();
        cap->last_error = hresult_message("frame resource is not a texture", hr);
        return DXGI_CAP_ERROR;
    }

    // Convert the virtual-desktop ROI to output-local coordinates and bound-check.
    const LONG ox = cap->output_desc.DesktopCoordinates.left;
    const LONG oy = cap->output_desc.DesktopCoordinates.top;
    const LONG ow = cap->output_desc.DesktopCoordinates.right - ox;
    const LONG oh = cap->output_desc.DesktopCoordinates.bottom - oy;
    const LONG lx = x - ox;
    const LONG ly = y - oy;
    if (lx < 0 || ly < 0 || lx + w > ow || ly + h > oh) {
        cap->dupl->ReleaseFrame();
        cap->last_error = "ROI lies outside the target output";
        return DXGI_CAP_ERROR;
    }

    if (!ensure_staging(cap, w, h)) {
        cap->dupl->ReleaseFrame();
        return DXGI_CAP_ERROR;
    }

    D3D11_BOX box{};
    box.left = static_cast<UINT>(lx);
    box.top = static_cast<UINT>(ly);
    box.front = 0;
    box.right = static_cast<UINT>(lx + w);
    box.bottom = static_cast<UINT>(ly + h);
    box.back = 1;
    cap->context->CopySubresourceRegion(cap->staging.Get(), 0, 0, 0, 0,
                                        desktop.Get(), 0, &box);

    // Release the acquired frame as soon as the copy is queued (MS sample order).
    desktop.Reset();
    resource.Reset();
    cap->dupl->ReleaseFrame();

    D3D11_MAPPED_SUBRESOURCE mapped{};
    hr = cap->context->Map(cap->staging.Get(), 0, D3D11_MAP_READ, 0, &mapped);
    if (FAILED(hr)) {
        cap->last_error = hresult_message("Map(staging) failed", hr);
        return DXGI_CAP_ERROR;
    }
    const size_t row_bytes = static_cast<size_t>(w) * 4u;
    const auto* src = static_cast<const uint8_t*>(mapped.pData);
    uint8_t* dst = cap->buffer.data();
    for (int r = 0; r < h; ++r) {
        // RowPitch >= row_bytes and is usually larger (alignment) — copy per row.
        std::memcpy(dst + static_cast<size_t>(r) * row_bytes,
                    src + static_cast<size_t>(r) * mapped.RowPitch, row_bytes);
    }
    cap->context->Unmap(cap->staging.Get(), 0);

    cap->has_last = true;
    cap->last_x = x;
    cap->last_y = y;
    cap->last_w = w;
    cap->last_h = h;

    out_frame->data = cap->buffer.data();
    out_frame->width = w;
    out_frame->height = h;
    out_frame->stride = w * 4;
    out_frame->is_new = 1;
    return DXGI_CAP_OK;
}

void dxgi_capture_destroy(void* handle) {
    auto* cap = static_cast<DxgiCapture*>(handle);
    if (!cap) return;
    // No frame is ever held across calls (every grab releases before returning),
    // so there is nothing to ReleaseFrame here — ComPtr destructors free the rest.
    delete cap;
}

const char* dxgi_capture_last_error(void* handle) {
    auto* cap = static_cast<DxgiCapture*>(handle);
    if (!cap) return "";
    return cap->last_error.c_str();
}

}  // extern "C"
