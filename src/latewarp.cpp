#include <DirectXMath.h>
#include "latewarp.h"
#include <nvsdk_ngx.h>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <dxgi1_6.h>
#include <wrl/client.h>

namespace {
// No NVIDIA application ID has been assigned to this private integration; NGX specifies 0 until one is issued.
constexpr unsigned long long kAppId = 0ull;
constexpr NVSDK_NGX_Feature kLatewarpFeature = NVSDK_NGX_Feature_Reserved15;  // 15

void setSubrect(NVSDK_NGX_Parameter* p, const char* key, uint32_t w, uint32_t h) {
    char name[128];
    snprintf(name, sizeof(name), "%s.Subrect.Base.X", key); p->Set(name, 0u);
    snprintf(name, sizeof(name), "%s.Subrect.Base.Y", key); p->Set(name, 0u);
    snprintf(name, sizeof(name), "%s.Subrect.Width", key);  p->Set(name, w);
    snprintf(name, sizeof(name), "%s.Subrect.Height", key); p->Set(name, h);
}
}  // namespace

bool Latewarp::check(uint32_t result, const char* what) {
    lastResult_ = result;
    if (NVSDK_NGX_SUCCEED(static_cast<NVSDK_NGX_Result>(result))) return true;
    char buf[160];
    snprintf(buf, sizeof(buf), "%s failed: 0x%08X", what, result);
    status_ = buf;
    logf("Frame Warp: NGX: %s", buf);
    return false;
}

bool Latewarp::init(ID3D12Device* device, const std::wstring& featureDir, const std::wstring& logDir) {
    if (tried_) return supported_;
    tried_ = true;
    device_ = device;
    if (!std::filesystem::is_regular_file(std::filesystem::path(featureDir) / L"nvngx_latewarp.dll")) {
        status_ = "nvngx_latewarp.dll is not next to the add-on";
        logf("Frame Warp: %s", status_.c_str());
        return false;
    }
    std::error_code ec;
    std::filesystem::create_directories(logDir, ec);

    const wchar_t* paths[] = {featureDir.c_str()};
    NVSDK_NGX_FeatureCommonInfo common{};
    common.PathListInfo.Path = paths;
    common.PathListInfo.Length = 1;
    common.LoggingInfo.MinimumLoggingLevel = NVSDK_NGX_LOGGING_LEVEL_ON;

    // Check Feature 15 against the physical adapter before initializing NGX or attempting creation.
    // NVIDIA documents that GetFeatureRequirements does not require NGX_Init first.
    Microsoft::WRL::ComPtr<IDXGIFactory1> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) {
        status_ = "could not create DXGI factory for NGX feature check";
        logf("Frame Warp: %s", status_.c_str());
        return false;
    }
    const LUID deviceLuid = device->GetAdapterLuid();
    Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
    for (UINT index = 0; factory->EnumAdapters1(index, &adapter) == S_OK; ++index) {
        DXGI_ADAPTER_DESC1 desc{};
        if (SUCCEEDED(adapter->GetDesc1(&desc)) &&
            desc.AdapterLuid.HighPart == deviceLuid.HighPart && desc.AdapterLuid.LowPart == deviceLuid.LowPart)
            break;
        adapter.Reset();
    }
    if (!adapter) {
        status_ = "could not identify the D3D12 adapter for NGX feature check";
        logf("Frame Warp: %s", status_.c_str());
        return false;
    }

    NVSDK_NGX_FeatureDiscoveryInfo discovery{};
    discovery.SDKVersion = NVSDK_NGX_Version_API;
    discovery.FeatureID = kLatewarpFeature;
    discovery.Identifier.IdentifierType = NVSDK_NGX_Application_Identifier_Type_Application_Id;
    discovery.Identifier.v.ApplicationId = kAppId;
    discovery.ApplicationDataPath = logDir.c_str();
    discovery.FeatureInfo = &common;
    NVSDK_NGX_FeatureRequirement requirements{};
    if (!check(NVSDK_NGX_D3D12_GetFeatureRequirements(adapter.Get(), &discovery, &requirements),
        "Feature 15 requirements"))
        return false;
    if (requirements.FeatureSupported != NVSDK_NGX_FeatureSupportResult_Supported) {
        char buf[240];
        snprintf(buf, sizeof(buf), "Frame Warp is unsupported on this adapter (flags 0x%X, minimum architecture 0x%X, OS %.80s)",
            static_cast<unsigned>(requirements.FeatureSupported), requirements.MinHWArchitecture, requirements.MinOSVersion);
        status_ = buf;
        logf("Frame Warp: %s", status_.c_str());
        return false;
    }
    logf("Frame Warp: Feature 15 requirements passed (minimum architecture 0x%X, OS %.80s)",
        requirements.MinHWArchitecture, requirements.MinOSVersion);

    // (The game's own Streamline has initialised NGX for this device already; this is a second user of it.
    // It is never shut down from here: that could take the game's features with it.)
    if (!check(NVSDK_NGX_D3D12_Init(kAppId, logDir.c_str(), device, &common, NVSDK_NGX_Version_API), "NGX init")) return false;
    if (!check(NVSDK_NGX_D3D12_AllocateParameters(&params_), "allocate parameters")) return false;
    supported_ = true;
    status_ = "ready";
    logf("Frame Warp: NGX initialised for the add-on");
    return true;
}

void Latewarp::releaseFeature() {
    if (feature_) {
        NVSDK_NGX_D3D12_ReleaseFeature(feature_);
        feature_ = nullptr;
    }
    width_ = height_ = 0;
}

void Latewarp::buildMatrixBuffer(float out[32], const float* targetWorldToView, const float* targetViewToClip, const float* renderedWorldToView,
                                 const float* renderedViewToClip) {
    using namespace DirectX;
    // Row-vector maths: clip_target * inverse(VP_target) = world; world * VP_rendered = clip in the rendered frame.
    const XMMATRIX vpTarget = XMLoadFloat4x4(reinterpret_cast<const XMFLOAT4X4*>(targetWorldToView)) *
                              XMLoadFloat4x4(reinterpret_cast<const XMFLOAT4X4*>(targetViewToClip));
    const XMMATRIX vpRendered = XMLoadFloat4x4(reinterpret_cast<const XMFLOAT4X4*>(renderedWorldToView)) *
                                XMLoadFloat4x4(reinterpret_cast<const XMFLOAT4X4*>(renderedViewToClip));
    const XMMATRIX m = XMMatrixInverse(nullptr, vpTarget) * vpRendered;
    XMStoreFloat4x4(reinterpret_cast<XMFLOAT4X4*>(out), m);
    XMStoreFloat4x4(reinterpret_cast<XMFLOAT4X4*>(out + 16), XMMatrixInverse(nullptr, m));
}

bool Latewarp::evaluate(ID3D12GraphicsCommandList* list, const WarpInputs& in) {
    if (!supported_) return false;
    if (!in.colour || !in.depth || !in.output || !in.renderedWorldToView || !in.renderedViewToClip || !in.targetWorldToView || !in.targetViewToClip) {
        status_ = "missing inputs";
        return false;
    }
    NVSDK_NGX_Parameter* p = params_;
    if (!feature_ || width_ != in.width || height_ != in.height) {
        releaseFeature();
        p->Set("Latewarp.Output.Width", in.width);
        p->Set("Latewarp.Output.Height", in.height);
        if (!check(NVSDK_NGX_D3D12_CreateFeature(list, kLatewarpFeature, p, &feature_), "create feature")) {
            feature_ = nullptr;
            supported_ = false;  // not asked for again: a refusal does not change by asking
            return false;
        }
        width_ = in.width;
        height_ = in.height;
        logf("Frame Warp: NVIDIA's feature (NGX 15) created for %ux%u", width_, height_);
    }

    p->Set("Latewarp.Backbuffer", in.uiColorAlpha ? in.backbuffer : nullptr);
    p->Set("Latewarp.HudlessColor", in.colour);
    p->Set("Latewarp.UIColorAlpha", in.backbuffer ? in.uiColorAlpha : nullptr);
    p->Set("Depth", in.depth);
    p->Set("MotionVectors", static_cast<ID3D12Resource*>(nullptr));
    p->Set("Latewarp.NoWarpMask", in.noWarpMask);
    p->Set("Output", in.output);
    setSubrect(p, "Latewarp.HudlessColor", in.width, in.height);
    setSubrect(p, "Latewarp.Depth", in.depthWidth ? in.depthWidth : in.width, in.depthHeight ? in.depthHeight : in.height);
    setSubrect(p, "Latewarp.Output", in.width, in.height);
    setSubrect(p, "Latewarp.Backbuffer", in.width, in.height);
    setSubrect(p, "Latewarp.UIColorAlpha", in.width, in.height);
    setSubrect(p, "Latewarp.NoWarpMask", in.noWarpMask ? in.maskWidth : 0, in.noWarpMask ? in.maskHeight : 0);

    // The runtime copies 64 bytes from each pointer during the evaluate call.
    p->Set("Latewarp.MatrixBuffer", static_cast<void*>(in.matrixBuffer));
    memcpy(mats_[0], in.targetWorldToView, sizeof(float) * 16);
    memcpy(mats_[1], in.targetViewToClip, sizeof(float) * 16);
    memcpy(mats_[2], in.renderedWorldToView, sizeof(float) * 16);
    memcpy(mats_[3], in.renderedViewToClip, sizeof(float) * 16);
    p->Set("Latewarp.WorldToViewMatrix", static_cast<void*>(mats_[0]));
    p->Set("Latewarp.ViewToClipMatrix", static_cast<void*>(mats_[1]));
    p->Set("Latewarp.PrevRenderedWorldToViewMatrix", static_cast<void*>(mats_[2]));
    p->Set("Latewarp.PrevRenderedViewToClipMatrix", static_cast<void*>(mats_[3]));

    p->Set("Latewarp.DepthInverted", in.depthInverted ? 1u : 0u);
    p->Set("Latewarp.EvalFlags", 0u);
    p->Set("Latewarp.UsePremultiplyUIAlpha", 0u);
    p->Set("Latewarp.IsRenderedFrame", 0u);
    p->Set("Latewarp.FrameID", ++frameId_);

    if (!check(NVSDK_NGX_D3D12_EvaluateFeature(list, feature_, p, nullptr), "evaluate")) return false;
    status_ = "ok";
    return true;
}
