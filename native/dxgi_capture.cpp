// DXGI desktop duplication. The caller owns each result buffer, including
// while another thread processes the preceding frame. The staging texture
// remains private to the capture handle and is reused for a fixed ROI.
#include "dxgi_capture.h"

#include <d3d11.h>
#include <dxgi1_2.h>
#include <wrl/client.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>
#include <string>
#include <memory>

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
    for (UINT ai = 0; ; ++ai) {
        HRESULT status = cap->factory->EnumAdapters1(ai, adapter.ReleaseAndGetAddressOf());
        if (status == DXGI_ERROR_NOT_FOUND) break;
        if (FAILED(status)) {
            cap->last_error = hresult_message("EnumAdapters1", status);
            return status;
        }
        for (UINT oi = 0; ; ++oi) {
            status = adapter->EnumOutputs(oi, output.ReleaseAndGetAddressOf());
            if (status == DXGI_ERROR_NOT_FOUND) break;
            if (FAILED(status)) {
                cap->last_error = hresult_message("EnumOutputs", status);
                return status;
            }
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
    hr = cap->output1->GetDesc(&cap->output_desc);
    if (FAILED(hr)) {
        cap->last_error = hresult_message("GetDesc", hr);
        return hr;
    }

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
    return true;
}

}  // namespace

extern "C" {

void* dxgi_capture_create(int output_index) try {
    auto cap = std::make_unique<DxgiCapture>();
    cap->output_index = output_index;
    if (FAILED(ensure_duplication(cap.get()))) {
        std::fprintf(stderr, "[dxgi_capture] create failed: %s\n", cap->last_error.c_str());
        return nullptr;
    }
    return cap.release();
} catch (...) {
    return nullptr;
}

int dxgi_capture_grab_into(void* handle, int x, int y, int w, int h, int timeout_ms,
                           uint8_t* dst, size_t capacity) try {
    auto* cap = static_cast<DxgiCapture*>(handle);
    if (!cap || !dst || w <= 0 || h <= 0 || w > 8192 || h > 8192 ||
        capacity < static_cast<size_t>(w) * h * 4u) {
        if (cap) cap->last_error = "invalid ROI or buffer size";
        return DXGI_CAP_ERROR;
    }
    cap->last_error.clear();
    HRESULT hr = ensure_duplication(cap);
    if (FAILED(hr)) return hr == E_ACCESSDENIED ? DXGI_CAP_NODATA : DXGI_CAP_ERROR;

    DXGI_OUTDUPL_FRAME_INFO info{};
    ComPtr<IDXGIResource> resource;
    const UINT t = static_cast<UINT>(timeout_ms < 0 ? 0 : timeout_ms);
    hr = cap->dupl->AcquireNextFrame(t, &info, &resource);
    if (hr == DXGI_ERROR_WAIT_TIMEOUT) return DXGI_CAP_NODATA;
    if (hr == DXGI_ERROR_ACCESS_LOST || hr == DXGI_ERROR_DEVICE_REMOVED ||
        hr == DXGI_ERROR_DEVICE_RESET) {
        cap->dupl.Reset();
        cap->staging.Reset();
        cap->output1.Reset();
        cap->factory.Reset();
        return DXGI_CAP_NODATA;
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
    const int64_t lx = static_cast<int64_t>(x) - ox;
    const int64_t ly = static_cast<int64_t>(y) - oy;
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
    if (!src || mapped.RowPitch < row_bytes) {
        cap->context->Unmap(cap->staging.Get(), 0);
        cap->last_error = "invalid staging texture pitch";
        return DXGI_CAP_ERROR;
    }
    if (mapped.RowPitch == row_bytes) {
        std::memcpy(dst, src, row_bytes * h);
    } else {
        for (int r = 0; r < h; ++r) {
            std::memcpy(dst + static_cast<size_t>(r) * row_bytes,
                        src + static_cast<size_t>(r) * mapped.RowPitch, row_bytes);
        }
    }
    cap->context->Unmap(cap->staging.Get(), 0);
    return DXGI_CAP_OK;
} catch (...) {
    // Do not propagate a C++ exception through ctypes. The caller closes
    // the handle on an error and switches to another capture backend.
    auto* cap = static_cast<DxgiCapture*>(handle);
    if (cap && cap->dupl) cap->dupl.Reset();
    return DXGI_CAP_ERROR;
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
