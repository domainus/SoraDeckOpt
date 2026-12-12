#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d11.h>
#include <dxgi1_2.h>
#include <d3dcompiler.h>
#include <xinput.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <algorithm>
#include <mutex>
#include <atomic>

#include "opt_shaders.h"
#include "dxbc_patcher.h"
#include "cpu_opt.h"

// ============================================================================
// SoraDeckOpt v34 - Low-Level D3D11 + x64 CPU Engine Optimizer & Profiler
// Trails in the Sky 1st Chapter (Steam Deck OLED 90 FPS @ Max Quality)
// ============================================================================

struct OptConfig {
    bool masterEnable = true;          // Set MasterEnable=0 in INI to disable all optimizations (pure vanilla baseline)
    bool stateFilter = true;
    bool shadowUnbindDummyRTV = true;
    bool shadowDitherPSOpt = true;
    bool shadowBakePointSampler = true;
    bool shadowBlurOpt = true;
    bool directStaticShadow = true;    // Eliminate 50.3M-pixel PS_3c8dd3deb5f3846c (deferred + volfog + hoisted loop DXBC patcher!)
    bool dynShadowHalfRes = true;      // Scale dynamic-only 3-slice CSM 4096->2048 (11.5 texels/px @ 800p; static shadows stay 4096!)
    bool shadowTileCopyOpt = true;     // Replace PS_43ef2bbbfec75696 4K D16 oDepth copy with CopySubresourceRegion
    bool colorBlitCopyOpt = false;     // Disabled: DXVK/RADV CopySubresourceRegion adds +1.09ms barrier overhead
    bool ssaoBlurOpt = true;           // Optimize PS_8fccbee17f777fcd SSAO bilateral blur (adaptive 5->9 tap)
    bool ssaoContactOpt = true;        // 4-tap temporal SSAO (16 effective taps across 4 frames)
    bool sunShaftOpt = true;           // Depth-first sun-shaft extract + behind-camera/off-screen zero-cost skip!
    bool particleSortOpt = true;       // Move CS_2bc3facdd7785ed0 bitonic sort from global VRAM to groupshared LDS!
    bool bloomGaussOpt = true;         // 15-tap -> 8-tap exact bilinear-paired Gaussian Bloom (PS_87869230900fd5e8)
    bool smaaOpt = true;               // Fast early-out SMAA weight blend + bounded ortho search
    bool gbufferOpt = true;            // Universal POM mip/step fix + Early-Z/Hi-Z unlock + dynamic layer-skip 3-layer terrain/road + grass cull
    bool shadowCascadeCache = true;    // Cascade 0 = 90Hz, Cascade 1 = 30Hz, Cascade 2 = 15Hz (all static shadows = 90Hz!)
    int  cascade1Period = 3;
    int  cascade2Period = 6;
    bool volFogScatterHiZ = true;
    bool volFogInjectHiZ = true;
    int  volFogXYDiv = 2;              // Resolution-scale hardcoded 4K 320x180x256 froxels -> 128x72x48 (>4K Ultra density @ 800p!)
    int  volFogZDiv = 4;
    int  volFogTargetW = 128;
    int  volFogTargetH = 72;
    int  volFogTargetD = 48;
    bool cpuSimdOpt = true;            // AVX2+FMA3 replacement of scalar Vec4xMat4, QuatMul & branchless AVX BVH
    bool cpuParallelCollect = true;    // Reentrant + recursive prefetched Scene::CollectCollidableNodes
    bool cpuParallelChars = true;      // 2-worker zero-straggler work-stealing CharacterNode::ParallelUpdate!
    bool cpuParallelUpload = true;     // Hardware kernel MEM_WRITE_WATCH zero-scan dirty-page uploads!
    bool asyncXInput = true;           // 250 Hz lock-free Async XInputGetState poller (eliminates Wine HID stall)
    bool enableProfiler = false;       // Set EnableProfiler=1 in SoraDeckOpt.ini for WFSO/VtableProf deep CPU profiling
};

static OptConfig g_opt;
static HMODULE g_realD3D11 = nullptr;
static HMODULE g_d3dCompiler = nullptr;
static FILE* g_logFile = nullptr;
static std::mutex g_logMtx;

static void Logf(const char* fmt, ...) {
    std::lock_guard<std::mutex> lk(g_logMtx);
    if (!g_logFile) g_logFile = fopen("Z:\\tmp\\sora_prof.log", "w");
    if (g_logFile) {
        va_list ap; va_start(ap, fmt);
        vfprintf(g_logFile, fmt, ap);
        va_end(ap);
        fflush(g_logFile);
    }
}

static void LoadOptConfig() {
    const char* paths[] = { "Z:\\tmp\\sora_opt.ini", "SoraDeckOpt.ini" };
    FILE* f = nullptr;
    for (auto* p : paths) { f = fopen(p, "r"); if (f) { Logf("[OPT] Loaded config from %s\n", p); break; } }
    if (f) {
        char line[256];
        while (fgets(line, sizeof(line), f)) {
            char key[128]; int val = 0;
            if (sscanf(line, " %127[^= ] = %d", key, &val) == 2) {
                if (strcmp(key, "MasterEnable") == 0) g_opt.masterEnable = (val != 0);
                else if (strcmp(key, "StateFilter") == 0) g_opt.stateFilter = (val != 0);
                else if (strcmp(key, "ShadowUnbindDummyRTV") == 0) g_opt.shadowUnbindDummyRTV = (val != 0);
                else if (strcmp(key, "ShadowDitherPSOpt") == 0) g_opt.shadowDitherPSOpt = (val != 0);
                else if (strcmp(key, "ShadowBakePointSampler") == 0) g_opt.shadowBakePointSampler = (val != 0);
                else if (strcmp(key, "ShadowBlurOpt") == 0) g_opt.shadowBlurOpt = (val != 0);
                else if (strcmp(key, "DirectStaticShadow") == 0) g_opt.directStaticShadow = (val != 0);
                else if (strcmp(key, "DynShadowHalfRes") == 0) g_opt.dynShadowHalfRes = (val != 0);
                else if (strcmp(key, "ShadowTileCopyOpt") == 0) g_opt.shadowTileCopyOpt = (val != 0);
                else if (strcmp(key, "ColorBlitCopyOpt") == 0) g_opt.colorBlitCopyOpt = (val != 0);
                else if (strcmp(key, "SsaoBlurOpt") == 0) g_opt.ssaoBlurOpt = (val != 0);
                else if (strcmp(key, "SsaoContactOpt") == 0) g_opt.ssaoContactOpt = (val != 0);
                else if (strcmp(key, "SunShaftOpt") == 0) g_opt.sunShaftOpt = (val != 0);
                else if (strcmp(key, "ParticleSortOpt") == 0) g_opt.particleSortOpt = (val != 0);
                else if (strcmp(key, "BloomGaussOpt") == 0) g_opt.bloomGaussOpt = (val != 0);
                else if (strcmp(key, "SmaaOpt") == 0) g_opt.smaaOpt = (val != 0);
                else if (strcmp(key, "GBufferOpt") == 0) g_opt.gbufferOpt = (val != 0);
                else if (strcmp(key, "ShadowCascadeCache") == 0) g_opt.shadowCascadeCache = (val != 0);
                else if (strcmp(key, "Cascade1Period") == 0) g_opt.cascade1Period = std::max(1, val);
                else if (strcmp(key, "Cascade2Period") == 0) g_opt.cascade2Period = std::max(1, val);
                else if (strcmp(key, "VolFogScatterHiZ") == 0) g_opt.volFogScatterHiZ = (val != 0);
                else if (strcmp(key, "VolFogInjectHiZ") == 0) g_opt.volFogInjectHiZ = (val != 0);
                else if (strcmp(key, "VolFogXYDiv") == 0) g_opt.volFogXYDiv = std::max(1, val);
                else if (strcmp(key, "VolFogZDiv") == 0) g_opt.volFogZDiv = std::max(1, val);
                else if (strcmp(key, "CpuSimdOpt") == 0) g_opt.cpuSimdOpt = (val != 0);
                else if (strcmp(key, "CpuParallelCollect") == 0) g_opt.cpuParallelCollect = (val != 0);
                else if (strcmp(key, "CpuParallelChars") == 0) g_opt.cpuParallelChars = (val != 0);
                else if (strcmp(key, "CpuParallelUpload") == 0) g_opt.cpuParallelUpload = (val != 0);
                else if (strcmp(key, "AsyncXInput") == 0) g_opt.asyncXInput = (val != 0);
                else if (strcmp(key, "EnableProfiler") == 0) g_opt.enableProfiler = (val != 0);
            }
        }
        fclose(f);
    }
    if (!g_opt.masterEnable) {
        bool prof = g_opt.enableProfiler;
        g_opt = OptConfig{};
        g_opt.masterEnable = false;
        g_opt.stateFilter = false;
        g_opt.shadowUnbindDummyRTV = false;
        g_opt.shadowDitherPSOpt = false;
        g_opt.shadowBakePointSampler = false;
        g_opt.shadowBlurOpt = false;
        g_opt.directStaticShadow = false;
        g_opt.dynShadowHalfRes = false;
        g_opt.shadowTileCopyOpt = false;
        g_opt.colorBlitCopyOpt = false;
        g_opt.ssaoBlurOpt = false;
        g_opt.ssaoContactOpt = false;
        g_opt.sunShaftOpt = false;
        g_opt.particleSortOpt = false;
        g_opt.bloomGaussOpt = false;
        g_opt.smaaOpt = false;
        g_opt.gbufferOpt = false;
        g_opt.shadowCascadeCache = false;
        g_opt.volFogScatterHiZ = false;
        g_opt.volFogInjectHiZ = false;
        g_opt.volFogXYDiv = 1;
        g_opt.volFogZDiv = 1;
        g_opt.cpuSimdOpt = false;
        g_opt.cpuParallelCollect = false;
        g_opt.cpuParallelChars = false;
        g_opt.cpuParallelUpload = false;
        g_opt.asyncXInput = false;
        g_opt.enableProfiler = prof;
    }
    Logf("[OPT] v34 Config: Master=%d DirectStatic=%d GBuffer=%d Smaa=%d SsaoBlur=%d PartSort=%d Bloom=%d CascCache=%d(%d,%d) VolDiv=(%d,%d) CpuSimd=%d ParCol=%d ParChars=%d WriteWatch=%d AsyncXInput=%d\n",
         (int)g_opt.masterEnable, (int)g_opt.directStaticShadow, (int)g_opt.gbufferOpt, (int)g_opt.smaaOpt,
         (int)g_opt.ssaoBlurOpt, (int)g_opt.particleSortOpt, (int)g_opt.bloomGaussOpt,
         (int)g_opt.shadowCascadeCache, g_opt.cascade1Period, g_opt.cascade2Period,
         g_opt.volFogXYDiv, g_opt.volFogZDiv, (int)g_opt.cpuSimdOpt, (int)g_opt.cpuParallelCollect,
         (int)g_opt.cpuParallelChars, (int)g_opt.cpuParallelUpload, (int)g_opt.asyncXInput);
}

static uint64_t fnv1a64(const void* data, size_t len) {
    const uint8_t* p = (const uint8_t*)data;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

static double QpcNowMs() {
    static double invFreqMs = 0.0;
    if (invFreqMs == 0.0) { LARGE_INTEGER f; QueryPerformanceFrequency(&f); invFreqMs = 1000.0 / (double)f.QuadPart; }
    LARGE_INTEGER c; QueryPerformanceCounter(&c);
    return (double)c.QuadPart * invFreqMs;
}

static const char* FormatName(DXGI_FORMAT fmt) {
    switch (fmt) {
        case DXGI_FORMAT_UNKNOWN: return "UNK";
        case DXGI_FORMAT_R32G32B32A32_FLOAT: return "RGBA32F";
        case DXGI_FORMAT_R16G16B16A16_FLOAT: return "RGBA16F";
        case DXGI_FORMAT_R16G16B16A16_UNORM: return "RGBA16U";
        case DXGI_FORMAT_R10G10B10A2_UNORM: return "RGB10A2";
        case DXGI_FORMAT_R11G11B10_FLOAT: return "R11G11B10F";
        case DXGI_FORMAT_R8G8B8A8_UNORM: return "RGBA8";
        case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: return "RGBA8_SRGB";
        case DXGI_FORMAT_B8G8R8A8_UNORM: return "BGRA8";
        case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: return "BGRA8_SRGB";
        case DXGI_FORMAT_R16G16_FLOAT: return "RG16F";
        case DXGI_FORMAT_R16G16_UNORM: return "RG16U";
        case DXGI_FORMAT_R32G32_FLOAT: return "RG32F";
        case DXGI_FORMAT_R32_FLOAT: return "R32F";
        case DXGI_FORMAT_R16_FLOAT: return "R16F";
        case DXGI_FORMAT_R16_UNORM: return "R16U";
        case DXGI_FORMAT_R8_UNORM: return "R8";
        case DXGI_FORMAT_D32_FLOAT: return "D32F";
        case DXGI_FORMAT_D32_FLOAT_S8X24_UINT: return "D32S8";
        case DXGI_FORMAT_D24_UNORM_S8_UINT: return "D24S8";
        case DXGI_FORMAT_D16_UNORM: return "D16";
        case DXGI_FORMAT_R32_TYPELESS: return "R32_TL";
        case DXGI_FORMAT_R24G8_TYPELESS: return "R24G8_TL";
        case DXGI_FORMAT_R16_TYPELESS: return "R16_TL";
        case DXGI_FORMAT_R32G8X24_TYPELESS: return "R32G8X24_TL";
        default: { static char b[32]; snprintf(b, sizeof(b), "FMT_%d", (int)fmt); return b; }
    }
}

// ============================================================================
// Runtime HLSL Compiler with Once-Per-Shader Caching
// ============================================================================

typedef HRESULT (WINAPI *PFN_D3DCompile)(LPCVOID, SIZE_T, LPCSTR, const D3D_SHADER_MACRO*, ID3DInclude*, LPCSTR, LPCSTR, UINT, UINT, ID3DBlob**, ID3DBlob**);
static std::mutex g_compMtx;
static std::unordered_map<uint64_t, std::vector<uint8_t>> g_compiledCache;

static const std::vector<uint8_t>* GetCompiledReplacement(uint64_t hash, const char* src, const char* target, const char* label) {
    std::lock_guard<std::mutex> lk(g_compMtx);
    auto it = g_compiledCache.find(hash);
    if (it != g_compiledCache.end()) return it->second.empty() ? nullptr : &it->second;

    if (!g_d3dCompiler) g_d3dCompiler = LoadLibraryA("d3dcompiler_47.dll");
    if (!g_d3dCompiler) { g_compiledCache[hash] = {}; return nullptr; }
    auto fn = (PFN_D3DCompile)GetProcAddress(g_d3dCompiler, "D3DCompile");
    if (!fn) { g_compiledCache[hash] = {}; return nullptr; }

    ID3DBlob* code = nullptr;
    ID3DBlob* err = nullptr;
    HRESULT hr = fn(src, strlen(src), label, nullptr, nullptr, "main", target, D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code, &err);
    if (FAILED(hr) || !code) {
        Logf("[OPT] HLSL compile FAILED (%s) hr=0x%x: %s\n", label, (unsigned)hr, err ? (const char*)err->GetBufferPointer() : "(no err)");
        if (err) err->Release();
        g_compiledCache[hash] = {};
        return nullptr;
    }
    auto& vec = g_compiledCache[hash];
    vec.assign((const uint8_t*)code->GetBufferPointer(), (const uint8_t*)code->GetBufferPointer() + code->GetBufferSize());
    Logf("[OPT] Compiled %s (%s) -> %zu bytes DXBC\n", label, target, vec.size());
    code->Release();
    if (err) err->Release();
    return &vec;
}

// ============================================================================
// Resource, Shader & Sampler Tracking
// ============================================================================

struct ShaderInfo { uint64_t hash; char type; size_t size; bool replaced; };
struct TexInfo { UINT w, h, d, mips, arraySize, samples; DXGI_FORMAT fmt; UINT bindFlags; };
struct ViewInfo { UINT w, h, d, samples, firstArraySlice, mipSlice; DXGI_FORMAT fmt; void* resource; };
struct BufInfo { UINT byteWidth; UINT usage; UINT bindFlags; };

static std::mutex g_resMtx;
static std::unordered_map<void*, ShaderInfo> g_shaders;
static std::unordered_map<void*, TexInfo> g_textures;
static std::unordered_map<void*, BufInfo> g_buffers;
static std::unordered_map<void*, ViewInfo> g_views;
static std::unordered_map<void*, D3D11_COMPARISON_FUNC> g_samplerCmpFunc;
static std::unordered_map<void*, bool> g_blendOpaque;
static std::unordered_map<void*, bool> g_dsDepthWrite;
static std::unordered_map<void*, std::vector<uint8_t>> g_initBufCopies;
static std::unordered_map<uint64_t, std::vector<uint8_t>> g_patchedDxbcCache;
static std::unordered_set<void*> g_patchedShadowPS;
static std::atomic<uint32_t> g_patchedShadowCount{0};

static ID3D11Device* g_device = nullptr;
static ID3D11DeviceContext* g_immCtx = nullptr;
static IDXGISwapChain* g_swapChain = nullptr;

// Fast-path shader pointers & replacement status flags
static void* g_psShadowDither = nullptr;
static void* g_psShadowBake = nullptr;
static void* g_psDeferredShadow = nullptr;
static void* g_psDepthCopy4K = nullptr;
static void* g_psDepthCopy1280 = nullptr;
static void* g_vsShadowHeavy = nullptr;
static void* g_psHiZDownsample = nullptr;
static void* g_psCopyBlit = nullptr;
static void* g_psSunShaftExtract = nullptr;
static void* g_psSunShaftBlur = nullptr;
static void* g_psSunShaftComposite = nullptr;
static void* g_csVolFogInject = nullptr;
static void* g_csVolFogScatter = nullptr;

static ID3D11ShaderResourceView* g_black1x1SRV = nullptr;
static bool g_sunShaftEmpty = false;
static bool g_loggedSunShaft = false;
static void* g_sunShaftCBs[8] = {};
static float g_sunShaftCBData[8][8] = {};
static uint64_t g_sunShaftCBFrame[8] = {};
static int g_sunShaftCBCount = 0;

// Zero-Copy Ping-Pong Swap for no-op PS_60600d846e2c0997 when sun is off-screen (-0.173ms 100% bit-exact!)
static std::unordered_map<void*, ID3D11RenderTargetView*> g_hdrResToRTV;
static std::unordered_map<void*, ID3D11ShaderResourceView*> g_hdrResToSRV;
static void* g_ppResA = nullptr;
static void* g_ppResB = nullptr;
static ID3D11RenderTargetView* g_ppRtvA = nullptr;
static ID3D11RenderTargetView* g_ppRtvB = nullptr;
static ID3D11ShaderResourceView* g_ppSrvA = nullptr;
static ID3D11ShaderResourceView* g_ppSrvB = nullptr;
static bool g_ppSwapped = false;

struct WatchBuf { void* ptr; UINT bw; uint8_t kind; }; // bit0=scene, bit1=volfog, bit2=shadowBake, bit3=sunShaft
static WatchBuf g_watchBufs[32] = {};
static int g_watchBufCount = 0;

static void RegisterWatchBuf(void* ptr, uint8_t kindBit) {
    if (!ptr) return;
    for (int i = 0; i < g_watchBufCount; ++i) {
        if (g_watchBufs[i].ptr == ptr) { g_watchBufs[i].kind |= kindBit; return; }
    }
    if (g_watchBufCount >= 32) return;
    UINT bw = 0;
    { std::lock_guard<std::mutex> lk(g_resMtx); auto it = g_buffers.find(ptr); if (it != g_buffers.end()) bw = it->second.byteWidth; }
    g_watchBufs[g_watchBufCount++] = { ptr, bw, kindBit };
}

static inline int FindWatchBuf(void* ptr) {
    for (int i = 0; i < g_watchBufCount; ++i) if (g_watchBufs[i].ptr == ptr) return i;
    return -1;
}

static int RegisterSunShaftCB(void* ptr) {
    if (!ptr) return -1;
    for (int i = 0; i < g_sunShaftCBCount; ++i) if (g_sunShaftCBs[i] == ptr) return i;
    if (g_sunShaftCBCount >= 8) return -1;
    int idx = g_sunShaftCBCount++;
    g_sunShaftCBs[idx] = ptr;
    g_sunShaftCBFrame[idx] = 0;
    RegisterWatchBuf(ptr, 8);
    return idx;
}

static bool g_psDeferredShadowReplaced = false;
static bool g_csVolFogInjectReplaced = false;
static bool g_csVolFogScatterReplaced = false;
static bool g_staticBoundForPS = false;
static int  g_loggedDepth1280 = 0;
static int  g_loggedVsHeavy = 0;

// Hi-Z 320x200 R32F SRV captured dynamically from Pass [030]
static ID3D11ShaderResourceView* g_hizSRV = nullptr;
static void* g_hizRes = nullptr;
static bool g_hizReady = false;

// Point sampler fallback for PS_3c8dd3deb5f3846c
static ID3D11SamplerState* g_pointSampler = nullptr;

// Shadow map resource & clear depth detection
static void* g_csmTexRes = nullptr;            // 4096x4096 array=3 dynamic CSM
static float g_shadowClearDepth = 1.0f;        // Auto-detected from s13 ComparisonFunc / ClearDSV
static bool  g_shadowClearDetected = false;

// Direct Static Shadow Sampling state (v3!)
struct alignas(16) StaticShadowCBData {
    float uvRowU[3][4];     // (aU, bU, cU, valid)
    float uvRowV[3][4];     // (aV, bV, cV, 0)
    float tileData[27][4];  // [c*9 + tile]: (tileSlice, depthScale, depthBias, 0)
};
static StaticShadowCBData g_staticCBData{};
static StaticShadowCBData g_cachedStaticCBData{};
static ID3D11Buffer* g_staticShadowCB = nullptr;
static ID3D11ShaderResourceView* g_staticShadowSRV[3] = { nullptr, nullptr, nullptr };
static ID3D11ShaderResourceView* g_cachedStaticSRV[3] = { nullptr, nullptr, nullptr };
static bool g_staticCBDirty = false;
static bool g_staticShadowValid[3] = { false, false, false };
static bool g_cachedStaticValid[3] = { false, false, false };
static bool g_cascadeHasDynDraws[3] = { true, true, true };
static bool g_cachedCascadeHasDyn[3] = { true, true, true };
// Static shadow tile churn fix: freeze redundant round-robin static re-bakes when all 9 tiles + sun + camera zone are unchanged!
static void* g_staticArrayRes[3] = { nullptr, nullptr, nullptr };
static void* g_staticScratchRes[3] = { nullptr, nullptr, nullptr };
static uint32_t g_staticTileSig[3][45 * 4] = {};
static bool g_staticHasSig[3] = { false, false, false };
static int  g_staticStableFrames[3] = { 0, 0, 0 };
static bool g_staticTilesFrozen[3] = { false, false, false };
static float g_curCamPos[3] = { 0, 0, 0 };
static float g_curSunDir[3] = { 0, 0, 0 };
static bool  g_hasCamSun = false;
static float g_staticAnchorPos[3][3] = {};
static float g_staticAnchorSun[3][3] = {};
static int  g_logTileCopyCadence = 0;
static int  g_logDepthDirtyCount = 0;
static void* g_psSmaaBlend = nullptr;
static bool g_loggedSmaaVS = false;

static std::unordered_set<void*> g_shadowBakeVBs;
static std::unordered_set<void*> g_shadowBakeCBs;
static std::unordered_map<void*, std::vector<uint8_t>> g_bufShadows;
static bool g_loggedDirectShadow[3] = { false, false, false };
static int  g_loggedDepthCopy4KCount = 0;
static std::unordered_set<uint64_t> g_csmReaderShaders;

// Temporal Cascade Caching state (optional fallback)
static uint64_t g_frameNum = 0;
static bool g_cascadeSkipThisFrame[4] = { false, false, false, false };
static bool g_cascadeHasCachedMat[4] = { false, false, false, false };
static float g_cascadeCachedMat[4][16] = {};
static void* g_cbScenePtr = nullptr;
static void* g_cbVolFogPtr = nullptr;

// Pending Map() tracking (flat array for zero-overhead hot path!)
struct MappedBuf { void* res; void* pData; UINT byteWidth; uint8_t kind; };
static MappedBuf g_mappedWatch[8] = {};
static int g_mappedWatchCount = 0;
static bool g_loggedCBs = false;

// ============================================================================
// Profiler & Telemetry State
// ============================================================================

enum class ProfMode : int { Idle = 0, BenchClean = 1, DeepGPU = 2 };
static std::atomic<int> g_profMode{(int)ProfMode::Idle};
static std::string g_captureTag = "opt";

struct FrameTiming { double totalMs, cpuMs, presentMs; };
static std::vector<FrameTiming> g_benchFrames;
static const int BENCH_FRAME_TARGET = 300;
static const int DEEP_FRAME_TARGET = 6;
static int g_deepFramesRecorded = 0;

// Main-thread CPU stall profiler (active only during BenchClean!)
static DWORD g_mainTid = 0;
struct CpuStallStats {
    double preDrawMs = 0, renderMs = 0;
    double wfsoMs = 0, sleepMs = 0, switchMs = 0, mapMs = 0, mapReadMs = 0, getDataMs = 0, flushMs = 0;
    uint64_t wfsoCalls = 0, sleepCalls = 0, switchCalls = 0, mapCalls = 0, mapReadCalls = 0, getDataCalls = 0, flushCalls = 0;
    std::unordered_map<uintptr_t, std::pair<uint64_t, double>> wfsoByCaller;
    std::unordered_map<uintptr_t, std::pair<uint64_t, double>> sleepByCaller;
    uint64_t frames = 0;
};
static CpuStallStats g_cpuStall;
static bool g_seenFirstDrawThisFrame = false;
static double g_firstDrawMs = 0.0;

struct ApiCounters {
    uint32_t draws = 0, dispatches = 0, copies = 0, clearsRTV = 0, clearsDSV = 0;
    uint32_t filteredState = 0, unboundShadowRTV = 0, skippedShadowDraws = 0, directStaticSkips = 0;
    uint32_t tileCopyBlts = 0, tileCopySkips = 0, colorCopyBlts = 0, depthCopySkips = 0, colorBlitSkips = 0, sunShaftSkips = 0;
};
static ApiCounters g_cnt, g_lastDeepCnt;

struct BoundState {
    void* ps = nullptr; void* vs = nullptr; void* cs = nullptr;
    bool curPsNeedsStaticShadow = false;
    void* blend = nullptr; float blendFactor[4] = {-1,-1,-1,-1}; UINT sampleMask = 0xFFFFFFFF;
    void* ds = nullptr; UINT stencilRef = 0xFFFFFFFF; bool curDsWritesDepth = true;
    void* rs = nullptr; void* il = nullptr;
    void* vb[8] = {}; UINT vbStride[8] = {}; UINT vbOffset[8] = {};
    void* rtvs[8] = {}; UINT numRtvs = 0; void* dsv = nullptr;
    D3D11_VIEWPORT vp = {};
    D3D11_VIEWPORT origVp = {};
    bool vpScaledForDynCsm = false;
    void* psCB[14] = {}; void* vsCB[14] = {}; void* csCB[14] = {};
    void* psSRV[24] = {}; void* csSRV[24] = {}; void* csUAV[8] = {};
    void* psSamplers[16] = {};
    bool curDsvIsSkippedCascade = false;
    int curCascadeSlice = -1;
};
static BoundState g_state;

static const int MAX_GPU_EVENTS = 2500;
static const int QUERY_RING = 4;

struct GpuEvent {
    enum Kind : uint8_t { Draw = 0, Dispatch = 1, Copy = 2, Clear = 3, Resolve = 4, GenMips = 5 } kind;
    uint64_t psHash, vsHash, csHash;
    UINT rtvW, rtvH; DXGI_FORMAT rtvFmt; UINT numRtvs; void* rtvRes;
    UINT dsvW, dsvH; DXGI_FORMAT dsvFmt; UINT dsvSlice; void* dsvRes;
    UINT srv0W, srv0H; DXGI_FORMAT srv0Fmt; void* srv0Res;
    UINT vpW, vpH;
    UINT tgX, tgY, tgZ;
    int qStart, qEnd;
};

struct QueryFrame {
    ID3D11Query* disjoint = nullptr;
    ID3D11Query* frameStart = nullptr;
    ID3D11Query* frameEnd = nullptr;
    std::vector<ID3D11Query*> ts;
    std::vector<GpuEvent> events;
    int nextQ = 0;
    bool active = false;
    bool pending = false;
};

static QueryFrame g_qframes[QUERY_RING];
static int g_qWriteIdx = 0;
static bool g_queriesInited = false;

struct PassAgg { std::string key; double gpuMs = 0; uint64_t calls = 0; };
struct ShaderAgg { uint64_t hash = 0; char type = 'P'; double gpuMs = 0; uint64_t calls = 0; std::string samplePass; };
struct DeepReport {
    int framesCollected = 0;
    double totalGpuMs = 0, sumEventsGpuMs = 0;
    std::unordered_map<std::string, PassAgg> passes;
    std::unordered_map<uint64_t, ShaderAgg> shaders;
    std::vector<std::string> mysteryLog;
    bool hasMystery = false;
};
static DeepReport g_deepReport;

static void InitQueries(ID3D11Device* dev) {
    if (g_queriesInited || !dev) return;
    D3D11_QUERY_DESC qdDisj = { D3D11_QUERY_TIMESTAMP_DISJOINT, 0 };
    D3D11_QUERY_DESC qdTs = { D3D11_QUERY_TIMESTAMP, 0 };
    for (int i = 0; i < QUERY_RING; ++i) {
        dev->CreateQuery(&qdDisj, &g_qframes[i].disjoint);
        dev->CreateQuery(&qdTs, &g_qframes[i].frameStart);
        dev->CreateQuery(&qdTs, &g_qframes[i].frameEnd);
        g_qframes[i].ts.resize(MAX_GPU_EVENTS * 2, nullptr);
        for (int j = 0; j < MAX_GPU_EVENTS * 2; ++j) dev->CreateQuery(&qdTs, &g_qframes[i].ts[j]);
        g_qframes[i].events.reserve(MAX_GPU_EVENTS);
    }
    g_queriesInited = true;
}

static uint64_t GetShaderHash(void* ptr) {
    if (!ptr) return 0;
    std::lock_guard<std::mutex> lk(g_resMtx);
    auto it = g_shaders.find(ptr);
    return it != g_shaders.end() ? it->second.hash : 0;
}

static void* g_viewCacheKey[512] = {};
static ViewInfo g_viewCacheVal[512] = {};
static std::atomic<uint32_t> g_viewsGen{0};
static uint32_t g_viewCacheGen = 0;

static bool GetViewInfo(void* ptr, ViewInfo& out) {
    if (!ptr) return false;
    if (GetCurrentThreadId() == g_mainTid) {
        uint32_t gen = g_viewsGen.load(std::memory_order_relaxed);
        if (gen != g_viewCacheGen) {
            memset(g_viewCacheKey, 0, sizeof(g_viewCacheKey));
            g_viewCacheGen = gen;
        }
        size_t slot = (((uintptr_t)ptr >> 4) ^ ((uintptr_t)ptr >> 13)) & 511u;
        if (g_viewCacheKey[slot] == ptr) { out = g_viewCacheVal[slot]; return true; }
        std::lock_guard<std::mutex> lk(g_resMtx);
        auto it = g_views.find(ptr);
        if (it == g_views.end()) return false;
        out = it->second;
        g_viewCacheKey[slot] = ptr;
        g_viewCacheVal[slot] = out;
        return true;
    }
    std::lock_guard<std::mutex> lk(g_resMtx);
    auto it = g_views.find(ptr);
    if (it == g_views.end()) return false;
    out = it->second;
    return true;
}

static int BeginGpuEvent(ID3D11DeviceContext* ctx, GpuEvent::Kind kind, UINT tx=0, UINT ty=0, UINT tz=0) {
    if (ctx != g_immCtx || g_profMode.load(std::memory_order_relaxed) != (int)ProfMode::DeepGPU) return -1;
    QueryFrame& qf = g_qframes[g_qWriteIdx];
    if (!qf.active || qf.nextQ + 2 > (int)qf.ts.size()) return -1;
    int idx = (int)qf.events.size();
    GpuEvent ev{};
    ev.kind = kind;
    ev.psHash = (kind == GpuEvent::Draw) ? GetShaderHash(g_state.ps) : 0;
    ev.vsHash = (kind == GpuEvent::Draw) ? GetShaderHash(g_state.vs) : 0;
    ev.csHash = (kind == GpuEvent::Dispatch) ? GetShaderHash(g_state.cs) : 0;
    ev.numRtvs = g_state.numRtvs;
    ViewInfo vi{};
    if (g_state.numRtvs > 0 && GetViewInfo(g_state.rtvs[0], vi)) { ev.rtvW = vi.w; ev.rtvH = vi.h; ev.rtvFmt = vi.fmt; ev.rtvRes = vi.resource; }
    if (GetViewInfo(g_state.dsv, vi)) { ev.dsvW = vi.w; ev.dsvH = vi.h; ev.dsvFmt = vi.fmt; ev.dsvSlice = vi.firstArraySlice; ev.dsvRes = vi.resource; }
    if (g_state.psSRV[0] && GetViewInfo(g_state.psSRV[0], vi)) { ev.srv0W = vi.w; ev.srv0H = vi.h; ev.srv0Fmt = vi.fmt; ev.srv0Res = vi.resource; }
    ev.vpW = (UINT)g_state.vp.Width; ev.vpH = (UINT)g_state.vp.Height;
    ev.tgX = tx; ev.tgY = ty; ev.tgZ = tz;
    ev.qStart = qf.nextQ++; ev.qEnd = qf.nextQ++;
    qf.events.push_back(ev);
    ctx->End(qf.ts[ev.qStart]);
    return idx;
}

static void EndGpuEvent(ID3D11DeviceContext* ctx, int idx) {
    if (idx < 0 || ctx != g_immCtx) return;
    QueryFrame& qf = g_qframes[g_qWriteIdx];
    if (!qf.active || idx >= (int)qf.events.size()) return;
    ctx->End(qf.ts[qf.events[idx].qEnd]);
}

static std::string MakePassKey(const GpuEvent& ev) {
    char buf[160];
    if (ev.kind == GpuEvent::Dispatch) snprintf(buf, sizeof(buf), "CS_%016llx (%ux%ux%u)", (unsigned long long)ev.csHash, ev.tgX, ev.tgY, ev.tgZ);
    else if (ev.kind == GpuEvent::Copy) snprintf(buf, sizeof(buf), "COPY");
    else if (ev.kind == GpuEvent::Clear) snprintf(buf, sizeof(buf), "CLEAR");
    else if (ev.kind == GpuEvent::Resolve) snprintf(buf, sizeof(buf), "RESOLVE");
    else if (ev.kind == GpuEvent::GenMips) snprintf(buf, sizeof(buf), "GENMIPS");
    else snprintf(buf, sizeof(buf), "RT%u[%ux%u:%s] DS[%ux%u:%s] VP[%ux%u]",
                  ev.numRtvs, ev.rtvW, ev.rtvH, FormatName(ev.rtvFmt), ev.dsvW, ev.dsvH, FormatName(ev.dsvFmt), ev.vpW, ev.vpH);
    return std::string(buf);
}

static void ConsumeQueryFrame(ID3D11DeviceContext* ctx, QueryFrame& qf) {
    if (!qf.pending) return;
    D3D11_QUERY_DATA_TIMESTAMP_DISJOINT disj{};
    HRESULT hr = S_FALSE;
    for (int tries = 0; tries < 500; ++tries) { hr = ctx->GetData(qf.disjoint, &disj, sizeof(disj), 0); if (hr == S_OK) break; Sleep(1); }
    qf.pending = false;
    if (hr != S_OK || disj.Disjoint || disj.Frequency == 0) return;

    double toMs = 1000.0 / (double)disj.Frequency;
    UINT64 tS = 0, tE = 0;
    ctx->GetData(qf.frameStart, &tS, 8, 0);
    ctx->GetData(qf.frameEnd, &tE, 8, 0);
    g_deepReport.framesCollected++;
    g_deepReport.totalGpuMs += (tE > tS) ? (double)(tE - tS) * toMs : 0.0;

    bool recMyst = !g_deepReport.hasMystery;
    for (size_t i = 0; i < qf.events.size(); ++i) {
        auto& ev = qf.events[i];
        UINT64 t0 = 0, t1 = 0;
        if (ctx->GetData(qf.ts[ev.qStart], &t0, 8, 0) != S_OK) continue;
        if (ctx->GetData(qf.ts[ev.qEnd], &t1, 8, 0) != S_OK) continue;
        double dt = (t1 >= t0) ? (double)(t1 - t0) * toMs : 0.0;
        if (dt > 200.0) dt = 0.0;
        g_deepReport.sumEventsGpuMs += dt;
        std::string pk = MakePassKey(ev);
        auto& pa = g_deepReport.passes[pk];
        if (pa.key.empty()) pa.key = pk;
        pa.gpuMs += dt; pa.calls++;

        if (ev.kind == GpuEvent::Draw || ev.kind == GpuEvent::Dispatch) {
            uint64_t sh = (ev.kind == GpuEvent::Dispatch) ? ev.csHash : (ev.psHash ? ev.psHash : ev.vsHash);
            char st = (ev.kind == GpuEvent::Dispatch) ? 'C' : (ev.psHash ? 'P' : 'V');
            if (sh) {
                uint64_t sk = sh ^ ((uint64_t)st << 56);
                auto& sa = g_deepReport.shaders[sk];
                if (!sa.hash) { sa.hash = sh; sa.type = st; sa.samplePass = pk; }
                sa.gpuMs += dt; sa.calls++;
            }
            if (recMyst && (ev.psHash == 0x1764a423decb28bdULL || ev.psHash == 0x643115454acf9b48ULL || ev.psHash == 0x43ef2bbbfec75696ULL || ev.psHash == 0x2695c4c59a7103c9ULL || (ev.dsvW == 4096 && dt >= 0.04) || (ev.rtvW == 640 && ev.rtvH == 400 && dt >= 0.04) || dt >= 0.25)) {
                char line[320];
                snprintf(line, sizeof(line), "  ev[%04zu] %6.3f ms %cS_%016llx RT=%ux%u:%s(%p) DS=%ux%u(s%u,%p%s) SRV0=%ux%u:%s(%p)",
                         i, dt, st, (unsigned long long)sh, ev.rtvW, ev.rtvH, FormatName(ev.rtvFmt), ev.rtvRes,
                         ev.dsvW, ev.dsvH, ev.dsvSlice, ev.dsvRes, (ev.dsvRes && ev.dsvRes == g_csmTexRes) ? "=CSM" : "",
                         ev.srv0W, ev.srv0H, FormatName(ev.srv0Fmt), ev.srv0Res);
                g_deepReport.mysteryLog.push_back(line);
            }
        } else if (recMyst && ev.kind == GpuEvent::Copy && dt >= 0.01) {
            char line[256];
            snprintf(line, sizeof(line), "  ev[%04zu] %6.3f ms COPY dst=%ux%u:%s(%p) src=%ux%u:%s(%p)",
                     i, dt, ev.dsvW ? ev.dsvW : ev.rtvW, ev.dsvH ? ev.dsvH : ev.rtvH,
                     FormatName(ev.dsvW ? ev.dsvFmt : ev.rtvFmt), ev.dsvW ? ev.dsvRes : ev.rtvRes,
                     ev.srv0W, ev.srv0H, FormatName(ev.srv0Fmt), ev.srv0Res);
            g_deepReport.mysteryLog.push_back(line);
        }
    }
    if (recMyst) g_deepReport.hasMystery = true;
}

static void WriteDeepReport() {
    char path[256];
    snprintf(path, sizeof(path), "Z:\\tmp\\sora_report_%s.txt", g_captureTag.c_str());
    FILE* f = fopen(path, "w");
    if (!f) return;

    fprintf(f, "================================================================\n");
    fprintf(f, "SORADECKOPT V5 REPORT [%s]\n", g_captureTag.c_str());
    fprintf(f, "================================================================\n\n");

    if (!g_benchFrames.empty()) {
        std::vector<double> tot, cpu, pres;
        double sT = 0, sC = 0, sP = 0;
        for (auto& fr : g_benchFrames) { tot.push_back(fr.totalMs); cpu.push_back(fr.cpuMs); pres.push_back(fr.presentMs); sT += fr.totalMs; sC += fr.cpuMs; sP += fr.presentMs; }
        std::sort(tot.begin(), tot.end()); std::sort(cpu.begin(), cpu.end()); std::sort(pres.begin(), pres.end());
        auto pct = [](const std::vector<double>& v, double p) { return v[(size_t)(p * (double)(v.size() - 1))]; };
        double avgT = sT / tot.size();
        fprintf(f, "=== CLEAN BENCHMARK (%zu frames) ===\n", tot.size());
        fprintf(f, "  Avg FPS       : %.2f fps (avg %.3f ms)\n", 1000.0 / avgT, avgT);
        fprintf(f, "  Frame Time    : p50=%.3f ms | p95=%.3f ms | p99=%.3f ms (%.1f fps) | p99.9=%.3f ms | max=%.3f ms\n",
                pct(tot, 0.50), pct(tot, 0.95), pct(tot, 0.99), 1000.0 / pct(tot, 0.99), pct(tot, 0.999), tot.back());
        fprintf(f, "  CPU Submit    : avg=%.3f ms | p50=%.3f ms | p95=%.3f ms | p99=%.3f ms\n",
                sC / cpu.size(), pct(cpu, 0.50), pct(cpu, 0.95), pct(cpu, 0.99));
        fprintf(f, "  Present Wait  : avg=%.3f ms | p50=%.3f ms | p95=%.3f ms | p99=%.3f ms\n\n",
                sP / pres.size(), pct(pres, 0.50), pct(pres, 0.95), pct(pres, 0.99));
        if (g_cpuStall.frames > 0) {
            double nfC = (double)g_cpuStall.frames;
            fprintf(f, "=== MAIN-THREAD CPU BREAKDOWN (avg over %llu frames) ===\n", (unsigned long long)g_cpuStall.frames);
            fprintf(f, "  PreDraw (PostPresent+Update) : %.3f ms\n", g_cpuStall.preDrawMs / nfC);
            fprintf(f, "  Render  (FirstDraw->Present) : %.3f ms\n", g_cpuStall.renderMs / nfC);
            fprintf(f, "  WaitForSingleObject          : %.3f ms (%.1f calls/f)\n", g_cpuStall.wfsoMs / nfC, g_cpuStall.wfsoCalls / nfC);
            fprintf(f, "  Sleep                        : %.3f ms (%.1f calls/f)\n", g_cpuStall.sleepMs / nfC, g_cpuStall.sleepCalls / nfC);
            fprintf(f, "  SwitchToThread               : %.3f ms (%.1f calls/f)\n", g_cpuStall.switchMs / nfC, g_cpuStall.switchCalls / nfC);
            fprintf(f, "  D3D11 Map (all / READ)       : %.3f ms (%.1f/f) | READ: %.3f ms (%.1f/f)\n",
                    g_cpuStall.mapMs / nfC, g_cpuStall.mapCalls / nfC, g_cpuStall.mapReadMs / nfC, g_cpuStall.mapReadCalls / nfC);
            fprintf(f, "  D3D11 GetData / Flush        : GetData=%.3f ms (%.1f/f) | Flush=%.3f ms (%.1f/f)\n",
                    g_cpuStall.getDataMs / nfC, g_cpuStall.getDataCalls / nfC, g_cpuStall.flushMs / nfC, g_cpuStall.flushCalls / nfC);
            if (!g_cpuStall.wfsoByCaller.empty()) {
                fprintf(f, "  WFSO callers:\n");
                for (auto& kv : g_cpuStall.wfsoByCaller)
                    fprintf(f, "    0x%llx : %.3f ms/f (%.1f calls/f)\n", (unsigned long long)kv.first, kv.second.second / nfC, kv.second.first / nfC);
            }
            if (!g_cpuStall.sleepByCaller.empty()) {
                fprintf(f, "  Sleep callers:\n");
                for (auto& kv : g_cpuStall.sleepByCaller)
                    fprintf(f, "    0x%llx : %.3f ms/f (%.1f calls/f)\n", (unsigned long long)kv.first, kv.second.second / nfC, kv.second.first / nfC);
            }
            fprintf(f, "\n");
        }
        cpu_opt::DumpSparseStats(f);
        if (cpu_opt::g_prof.frames > 0) {
            double nfP = (double)cpu_opt::g_prof.frames;
            fprintf(f, "=== ENGINE CPU PHASE BREAKDOWN (%u frames) ===\n", cpu_opt::g_prof.frames);
            fprintf(f, "  CPU Patches: Vec4Mat4=%d QuatMul=%d ParCollect=%d ParChars=%d ParUpload=%d VtableProf=%d\n",
                    (int)cpu_opt::g_patchedVec4Mat4, (int)cpu_opt::g_patchedQuatMul,
                    (int)cpu_opt::g_patchedCollectNodes, (int)cpu_opt::g_patchedParallelChars,
                    (int)cpu_opt::g_patchedParallelUpload, (int)cpu_opt::g_vtableHooksInstalled);
            fprintf(f, "  Main: PresExit->PreUpd=%.3f ms (Mgr5=%.3f [L0=%.3f L1=%.3f L2=%.3f Tail=%.3f] Mgr6=%.3f) | PreUpd=%.3f | Upd=%.3f | PostUpd=%.3f | Render=%.3f (Field=%.3f)\n",
                    cpu_opt::g_prof.postPresentToPreUpdMs / nfP,
                    cpu_opt::g_prof.mgr5Ms / nfP,
                    cpu_opt::g_prof.mgr5List0Ms / nfP, cpu_opt::g_prof.mgr5List1Ms / nfP,
                    cpu_opt::g_prof.mgr5List2Ms / nfP, cpu_opt::g_prof.mgr5TailMs / nfP,
                    cpu_opt::g_prof.mgr6Ms / nfP,
                    cpu_opt::g_prof.preUpdateMs / nfP, cpu_opt::g_prof.updateMs / nfP,
                    cpu_opt::g_prof.postUpdateMs / nfP, cpu_opt::g_prof.renderMs / nfP,
                    cpu_opt::g_prof.fieldRenderMs / nfP);
            fprintf(f, "  Par : Total=%.3f ms (%u) | FieldPar=%.3f | Collect=%.3f (out=%u) | CharParBatch=%.3f (%u, max=%u) | OtherNodes=%.3f (max=%u) | Collisions=%.3f ms\n",
                    cpu_opt::g_prof.parUpdateMs / nfP, cpu_opt::g_prof.parCalls,
                    cpu_opt::g_prof.fieldParMs / nfP,
                    cpu_opt::g_prof.collectNodesMs / nfP, cpu_opt::g_prof.collectOutMax,
                    cpu_opt::g_prof.charParBatchMs / nfP, cpu_opt::g_prof.parCharBatches, cpu_opt::g_prof.maxCharBatch,
                    cpu_opt::g_prof.otherNodesMs / nfP, cpu_opt::g_prof.maxOtherBatch,
                    cpu_opt::g_prof.collisionsMs / nfP);
            if (cpu_opt::g_prof.parTaskCount > 0 || cpu_opt::g_prof.parStateFnRva) {
                fprintf(f, "  ParTasks (stateFn=0x%llx subFn=0x%llx):\n",
                        (unsigned long long)cpu_opt::g_prof.parStateFnRva, (unsigned long long)cpu_opt::g_prof.parSubStateFnRva);
                for (int i = 0; i < cpu_opt::g_prof.parTaskCount; ++i) {
                    const auto& pt = cpu_opt::g_prof.parTasks[i];
                    if (pt.calls > 0)
                        fprintf(f, "    vt=0x%llx fn=0x%llx : %.3f ms/f (%.1f calls/f)\n",
                                (unsigned long long)pt.vtRva, (unsigned long long)pt.fnRva, pt.ms / nfP, (double)pt.calls / nfP);
                }
            }
            if (cpu_opt::g_prof.otherVtCount > 0) {
                fprintf(f, "  OtherNodes by vtable:\n");
                for (int i = 0; i < cpu_opt::g_prof.otherVtCount; ++i) {
                    const auto& o = cpu_opt::g_prof.otherVts[i];
                    fprintf(f, "    vt 0x%llx : %.3f ms/f (%.1f calls/f)\n",
                            (unsigned long long)o.vtRva, o.ms / nfP, (double)o.calls / nfP);
                }
            }
            fprintf(f, "  DynBuf Upload: total=%.3f ms/f | copy=%.3f ms/f | %.1f KB/f\n",
                    cpu_opt::g_prof.uploadTotalMs / nfP, cpu_opt::g_prof.uploadCopyMs / nfP,
                    (double)cpu_opt::g_prof.uploadBytes / (nfP * 1024.0));
            for (int i = 0; i < cpu_opt::g_prof.upSizeCount; ++i) {
                const auto& u = cpu_opt::g_prof.upSizes[i];
                fprintf(f, "    sz=%7.1f KB : %.3f ms/f (copy=%.3f) | %.1f calls/f (par=%.1f/f)\n",
                        (double)u.byteSize / 1024.0, u.totalMs / nfP, u.copyMs / nfP,
                        (double)u.calls / nfP, (double)u.parCount / nfP);
            }
            fprintf(f, "\n");
        }
    }

    fprintf(f, "=== OPT STATS (last frame) ===\n");
    fprintf(f, "  Draws=%u Dispatches=%u FilteredState=%u UnboundShadowRTV=%u DirectStaticSkips=%u SkipShDraws=%u TileCopies=%u TileSkips=%u SunSkips=%u DepCopySkips=%u ColBlitSkips=%u Frozen=[%d,%d,%d] HiZReady=%d\n",
            g_lastDeepCnt.draws, g_lastDeepCnt.dispatches, g_lastDeepCnt.filteredState,
            g_lastDeepCnt.unboundShadowRTV, g_lastDeepCnt.directStaticSkips, g_lastDeepCnt.skippedShadowDraws,
            g_lastDeepCnt.tileCopyBlts, g_lastDeepCnt.tileCopySkips, g_lastDeepCnt.sunShaftSkips,
            g_lastDeepCnt.depthCopySkips, g_lastDeepCnt.colorBlitSkips,
            (int)g_staticTilesFrozen[0], (int)g_staticTilesFrozen[1], (int)g_staticTilesFrozen[2], (int)g_hizReady);
    fprintf(f, "  Replaced: DeferredShadow=%d VolFogInject=%d VolFogScatter=%d PatchedShadowPS=%u ShadowClearZ=%.1f\n\n",
            (int)g_psDeferredShadowReplaced, (int)g_csVolFogInjectReplaced, (int)g_csVolFogScatterReplaced,
            g_patchedShadowCount.load(), g_shadowClearDepth);

    int nf = g_deepReport.framesCollected;
    if (nf > 0) {
        double avgGpu = g_deepReport.totalGpuMs / nf;
        fprintf(f, "=== GPU FRAME TIMING (%d frames) ===\n", nf);
        fprintf(f, "  Total GPU Frame : %.3f ms (%.1f GPU fps) | SumEvents=%.3f ms\n\n",
                avgGpu, avgGpu > 0 ? 1000.0 / avgGpu : 0.0, g_deepReport.sumEventsGpuMs / nf);

        std::vector<PassAgg> pList;
        for (auto& kv : g_deepReport.passes) pList.push_back(kv.second);
        std::sort(pList.begin(), pList.end(), [](const PassAgg& a, const PassAgg& b) { return a.gpuMs > b.gpuMs; });
        fprintf(f, "=== TOP 20 PASSES ===\n");
        for (size_t i = 0; i < std::min<size_t>(pList.size(), 20); ++i) {
            double ms = pList[i].gpuMs / nf;
            fprintf(f, "  %7.3f ms (%5.1f%%) %5llu calls  %s\n", ms, avgGpu > 0 ? ms / avgGpu * 100.0 : 0.0,
                    (unsigned long long)(pList[i].calls / nf), pList[i].key.c_str());
        }
        fprintf(f, "\n=== TOP 25 SHADERS ===\n");
        std::vector<ShaderAgg> sList;
        for (auto& kv : g_deepReport.shaders) sList.push_back(kv.second);
        std::sort(sList.begin(), sList.end(), [](const ShaderAgg& a, const ShaderAgg& b) { return a.gpuMs > b.gpuMs; });
        for (size_t i = 0; i < std::min<size_t>(sList.size(), 25); ++i) {
            double ms = sList[i].gpuMs / nf;
            fprintf(f, "  %7.3f ms (%5.1f%%) %cS_%016llx %5llu calls  %s\n", ms, avgGpu > 0 ? ms / avgGpu * 100.0 : 0.0,
                    sList[i].type, (unsigned long long)sList[i].hash, (unsigned long long)(sList[i].calls / nf), sList[i].samplePass.c_str());
        }
        fprintf(f, "\n=== HEAVY / KEY EVENTS (Frame 1) ===\n");
        for (auto& l : g_deepReport.mysteryLog) fprintf(f, "%s\n", l.c_str());
    }
    fclose(f);
    Logf("[OPT] Wrote report to %s\n", path);
}

// Screenshot BMP helper
static float HalfToFloat(uint16_t h) {
    uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu, f;
    if (e == 0) { if (!m) f = s; else { while (!(m & 0x400u)) { m <<= 1; e--; } e++; m &= ~0x400u; f = s | ((e + 112) << 23) | (m << 13); } }
    else if (e == 31) f = s | 0x7F800000u | (m << 13);
    else f = s | ((e + 112) << 23) | (m << 13);
    float o; memcpy(&o, &f, 4); return o;
}
static uint8_t LinToSrgb(float v) {
    if (v <= 0) return 0; if (v >= 1) return 255;
    float s = (v <= 0.0031308f) ? (12.92f * v) : (1.055f * powf(v, 1.0f / 2.4f) - 0.055f);
    int iv = (int)(s * 255.0f + 0.5f); return (uint8_t)(iv < 0 ? 0 : (iv > 255 ? 255 : iv));
}
static void SaveScreenshot(IDXGISwapChain* sc, const std::string& tag) {
    if (!sc || !g_device || !g_immCtx) return;
    ID3D11Texture2D* bb = nullptr;
    if (FAILED(sc->GetBuffer(0, __uuidof(ID3D11Texture2D), (void**)&bb))) return;
    D3D11_TEXTURE2D_DESC d{}; bb->GetDesc(&d);
    D3D11_TEXTURE2D_DESC sd = d; sd.Usage = D3D11_USAGE_STAGING; sd.BindFlags = 0; sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ; sd.MiscFlags = 0; sd.SampleDesc.Count = 1; sd.SampleDesc.Quality = 0;
    ID3D11Texture2D* stg = nullptr;
    if (SUCCEEDED(g_device->CreateTexture2D(&sd, nullptr, &stg))) {
        g_immCtx->CopyResource(stg, bb);
        D3D11_MAPPED_SUBRESOURCE mr{};
        if (SUCCEEDED(g_immCtx->Map(stg, 0, D3D11_MAP_READ, 0, &mr))) {
            uint32_t w = d.Width, h = d.Height, stride = ((w * 3 + 3) & ~3u);
            std::vector<uint8_t> px(stride * h, 0);
            for (uint32_t y = 0; y < h; ++y) {
                const uint8_t* src = (const uint8_t*)mr.pData + y * mr.RowPitch;
                uint8_t* dst = px.data() + (h - 1 - y) * stride;
                for (uint32_t x = 0; x < w; ++x) {
                    uint8_t r = 0, g = 0, b = 0;
                    if (d.Format == DXGI_FORMAT_R16G16B16A16_FLOAT) {
                        const uint16_t* hp = (const uint16_t*)src + x * 4;
                        r = LinToSrgb(HalfToFloat(hp[0]) * 0.5f); g = LinToSrgb(HalfToFloat(hp[1]) * 0.5f); b = LinToSrgb(HalfToFloat(hp[2]) * 0.5f);
                    } else if (d.Format == DXGI_FORMAT_R8G8B8A8_UNORM || d.Format == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB) {
                        r = src[x*4+0]; g = src[x*4+1]; b = src[x*4+2];
                    } else if (d.Format == DXGI_FORMAT_B8G8R8A8_UNORM || d.Format == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB) {
                        b = src[x*4+0]; g = src[x*4+1]; r = src[x*4+2];
                    }
                    dst[x*3+0] = b; dst[x*3+1] = g; dst[x*3+2] = r;
                }
            }
            g_immCtx->Unmap(stg, 0);
            char path[256]; snprintf(path, sizeof(path), "Z:\\tmp\\sora_screen_%s.bmp", tag.c_str());
            FILE* f = fopen(path, "wb");
            if (f) {
                uint32_t imgSz = stride * h, fileSz = 54 + imgSz, off = 54, biSz = 40; uint16_t pl = 1, bpp = 24;
                uint8_t hdr[54] = {0}; hdr[0] = 'B'; hdr[1] = 'M';
                memcpy(hdr+2, &fileSz, 4); memcpy(hdr+10, &off, 4); memcpy(hdr+14, &biSz, 4);
                memcpy(hdr+18, &w, 4); memcpy(hdr+22, &h, 4); memcpy(hdr+26, &pl, 2); memcpy(hdr+28, &bpp, 2); memcpy(hdr+34, &imgSz, 4);
                fwrite(hdr, 1, 54, f); fwrite(px.data(), 1, imgSz, f); fclose(f);
            }
        }
        stg->Release();
    }
    bb->Release();
}

// ============================================================================
// VTable Patching & Original Pointers
// ============================================================================

static bool PatchVtable(void* obj, size_t idx, void* hookFn, void** origFn) {
    if (!obj) return false;
    void** vtbl = *(void***)obj;
    if (vtbl[idx] == hookFn) return true;
    DWORD oldProt = 0;
    if (!VirtualProtect(&vtbl[idx], sizeof(void*), PAGE_EXECUTE_READWRITE, &oldProt)) return false;
    if (origFn && !*origFn) *origFn = vtbl[idx];
    vtbl[idx] = hookFn;
    VirtualProtect(&vtbl[idx], sizeof(void*), oldProt, &oldProt);
    return true;
}

typedef HRESULT (STDMETHODCALLTYPE *PFN_CreateBuffer)(ID3D11Device*, const D3D11_BUFFER_DESC*, const D3D11_SUBRESOURCE_DATA*, ID3D11Buffer**);
typedef HRESULT (STDMETHODCALLTYPE *PFN_CreateTexture2D)(ID3D11Device*, const D3D11_TEXTURE2D_DESC*, const D3D11_SUBRESOURCE_DATA*, ID3D11Texture2D**);
typedef HRESULT (STDMETHODCALLTYPE *PFN_CreateTexture3D)(ID3D11Device*, const D3D11_TEXTURE3D_DESC*, const D3D11_SUBRESOURCE_DATA*, ID3D11Texture3D**);
typedef HRESULT (STDMETHODCALLTYPE *PFN_CreateSRV)(ID3D11Device*, ID3D11Resource*, const D3D11_SHADER_RESOURCE_VIEW_DESC*, ID3D11ShaderResourceView**);
typedef HRESULT (STDMETHODCALLTYPE *PFN_CreateUAV)(ID3D11Device*, ID3D11Resource*, const D3D11_UNORDERED_ACCESS_VIEW_DESC*, ID3D11UnorderedAccessView**);
typedef HRESULT (STDMETHODCALLTYPE *PFN_CreateRTV)(ID3D11Device*, ID3D11Resource*, const D3D11_RENDER_TARGET_VIEW_DESC*, ID3D11RenderTargetView**);
typedef HRESULT (STDMETHODCALLTYPE *PFN_CreateDSV)(ID3D11Device*, ID3D11Resource*, const D3D11_DEPTH_STENCIL_VIEW_DESC*, ID3D11DepthStencilView**);
typedef HRESULT (STDMETHODCALLTYPE *PFN_CreateVS)(ID3D11Device*, const void*, SIZE_T, ID3D11ClassLinkage*, ID3D11VertexShader**);
typedef HRESULT (STDMETHODCALLTYPE *PFN_CreatePS)(ID3D11Device*, const void*, SIZE_T, ID3D11ClassLinkage*, ID3D11PixelShader**);
typedef HRESULT (STDMETHODCALLTYPE *PFN_CreateCS)(ID3D11Device*, const void*, SIZE_T, ID3D11ClassLinkage*, ID3D11ComputeShader**);
typedef HRESULT (STDMETHODCALLTYPE *PFN_CreateBlendState)(ID3D11Device*, const D3D11_BLEND_DESC*, ID3D11BlendState**);
typedef HRESULT (STDMETHODCALLTYPE *PFN_CreateDepthStencilState)(ID3D11Device*, const D3D11_DEPTH_STENCIL_DESC*, ID3D11DepthStencilState**);
typedef HRESULT (STDMETHODCALLTYPE *PFN_CreateSamplerState)(ID3D11Device*, const D3D11_SAMPLER_DESC*, ID3D11SamplerState**);

static PFN_CreateBuffer o_CreateBuffer = nullptr;
static PFN_CreateTexture2D o_CreateTexture2D = nullptr;
static PFN_CreateTexture3D o_CreateTexture3D = nullptr;
static PFN_CreateSRV o_CreateSRV = nullptr;
static PFN_CreateUAV o_CreateUAV = nullptr;
static PFN_CreateRTV o_CreateRTV = nullptr;
static PFN_CreateDSV o_CreateDSV = nullptr;
static PFN_CreateVS o_CreateVS = nullptr;
static PFN_CreatePS o_CreatePS = nullptr;
static PFN_CreateCS o_CreateCS = nullptr;
static PFN_CreateBlendState o_CreateBlendState = nullptr;
static PFN_CreateDepthStencilState o_CreateDepthStencilState = nullptr;
static PFN_CreateSamplerState o_CreateSamplerState = nullptr;

typedef void (STDMETHODCALLTYPE *PFN_SetCB)(ID3D11DeviceContext*, UINT, UINT, ID3D11Buffer* const*);
typedef void (STDMETHODCALLTYPE *PFN_SetSRV)(ID3D11DeviceContext*, UINT, UINT, ID3D11ShaderResourceView* const*);
typedef void (STDMETHODCALLTYPE *PFN_SetSamplers)(ID3D11DeviceContext*, UINT, UINT, ID3D11SamplerState* const*);
typedef void (STDMETHODCALLTYPE *PFN_CSSetUAV)(ID3D11DeviceContext*, UINT, UINT, ID3D11UnorderedAccessView* const*, const UINT*);
typedef void (STDMETHODCALLTYPE *PFN_PSSetShader)(ID3D11DeviceContext*, ID3D11PixelShader*, ID3D11ClassInstance* const*, UINT);
typedef void (STDMETHODCALLTYPE *PFN_VSSetShader)(ID3D11DeviceContext*, ID3D11VertexShader*, ID3D11ClassInstance* const*, UINT);
typedef void (STDMETHODCALLTYPE *PFN_CSSetShader)(ID3D11DeviceContext*, ID3D11ComputeShader*, ID3D11ClassInstance* const*, UINT);
typedef void (STDMETHODCALLTYPE *PFN_IASetVB)(ID3D11DeviceContext*, UINT, UINT, ID3D11Buffer* const*, const UINT*, const UINT*);
typedef void (STDMETHODCALLTYPE *PFN_DrawIndexed)(ID3D11DeviceContext*, UINT, UINT, INT);
typedef void (STDMETHODCALLTYPE *PFN_Draw)(ID3D11DeviceContext*, UINT, UINT);
typedef void (STDMETHODCALLTYPE *PFN_DrawIndexedInstanced)(ID3D11DeviceContext*, UINT, UINT, UINT, INT, UINT);
typedef void (STDMETHODCALLTYPE *PFN_DrawInstanced)(ID3D11DeviceContext*, UINT, UINT, UINT, UINT);
typedef void (STDMETHODCALLTYPE *PFN_DrawIndirect)(ID3D11DeviceContext*, ID3D11Buffer*, UINT);
typedef void (STDMETHODCALLTYPE *PFN_Dispatch)(ID3D11DeviceContext*, UINT, UINT, UINT);
typedef void (STDMETHODCALLTYPE *PFN_DispatchIndirect)(ID3D11DeviceContext*, ID3D11Buffer*, UINT);
typedef HRESULT (STDMETHODCALLTYPE *PFN_Map)(ID3D11DeviceContext*, ID3D11Resource*, UINT, D3D11_MAP, UINT, D3D11_MAPPED_SUBRESOURCE*);
typedef void (STDMETHODCALLTYPE *PFN_Unmap)(ID3D11DeviceContext*, ID3D11Resource*, UINT);
typedef void (STDMETHODCALLTYPE *PFN_OMSetRT)(ID3D11DeviceContext*, UINT, ID3D11RenderTargetView* const*, ID3D11DepthStencilView*);
typedef void (STDMETHODCALLTYPE *PFN_OMSetRTUAV)(ID3D11DeviceContext*, UINT, ID3D11RenderTargetView* const*, ID3D11DepthStencilView*, UINT, UINT, ID3D11UnorderedAccessView* const*, const UINT*);
typedef void (STDMETHODCALLTYPE *PFN_OMSetBlend)(ID3D11DeviceContext*, ID3D11BlendState*, const FLOAT[4], UINT);
typedef void (STDMETHODCALLTYPE *PFN_OMSetDS)(ID3D11DeviceContext*, ID3D11DepthStencilState*, UINT);
typedef void (STDMETHODCALLTYPE *PFN_RSSetState)(ID3D11DeviceContext*, ID3D11RasterizerState*);
typedef void (STDMETHODCALLTYPE *PFN_RSSetVP)(ID3D11DeviceContext*, UINT, const D3D11_VIEWPORT*);
typedef void (STDMETHODCALLTYPE *PFN_IASetIL)(ID3D11DeviceContext*, ID3D11InputLayout*);
typedef void (STDMETHODCALLTYPE *PFN_CopySubres)(ID3D11DeviceContext*, ID3D11Resource*, UINT, UINT, UINT, UINT, ID3D11Resource*, UINT, const D3D11_BOX*);
typedef void (STDMETHODCALLTYPE *PFN_CopyRes)(ID3D11DeviceContext*, ID3D11Resource*, ID3D11Resource*);
typedef void (STDMETHODCALLTYPE *PFN_UpdateSubres)(ID3D11DeviceContext*, ID3D11Resource*, UINT, const D3D11_BOX*, const void*, UINT, UINT);
typedef void (STDMETHODCALLTYPE *PFN_ClearRTV)(ID3D11DeviceContext*, ID3D11RenderTargetView*, const FLOAT[4]);
typedef void (STDMETHODCALLTYPE *PFN_ClearDSV)(ID3D11DeviceContext*, ID3D11DepthStencilView*, UINT, FLOAT, UINT8);
typedef void (STDMETHODCALLTYPE *PFN_GenMips)(ID3D11DeviceContext*, ID3D11ShaderResourceView*);
typedef void (STDMETHODCALLTYPE *PFN_ResolveSubres)(ID3D11DeviceContext*, ID3D11Resource*, UINT, ID3D11Resource*, UINT, DXGI_FORMAT);

static PFN_SetCB o_VSSetCB = nullptr, o_PSSetCB = nullptr, o_CSSetCB = nullptr;
static PFN_SetSRV o_PSSetSRV = nullptr, o_CSSetSRV = nullptr;
static PFN_SetSamplers o_PSSetSamplers = nullptr;
static PFN_CSSetUAV o_CSSetUAV = nullptr;
static PFN_PSSetShader o_PSSetShader = nullptr;
static PFN_VSSetShader o_VSSetShader = nullptr;
static PFN_CSSetShader o_CSSetShader = nullptr;
static PFN_IASetVB o_IASetVB = nullptr;
static PFN_DrawIndexed o_DrawIndexed = nullptr;
static PFN_Draw o_Draw = nullptr;
static PFN_DrawIndexedInstanced o_DrawIndexedInstanced = nullptr;
static PFN_DrawInstanced o_DrawInstanced = nullptr;
static PFN_DrawIndirect o_DrawIndexedInstancedIndirect = nullptr, o_DrawInstancedIndirect = nullptr;
static PFN_Dispatch o_Dispatch = nullptr;
static PFN_DispatchIndirect o_DispatchIndirect = nullptr;
static PFN_Map o_Map = nullptr;
static PFN_Unmap o_Unmap = nullptr;
static PFN_OMSetRT o_OMSetRT = nullptr;
static PFN_OMSetRTUAV o_OMSetRTUAV = nullptr;
static PFN_OMSetBlend o_OMSetBlend = nullptr;
static PFN_OMSetDS o_OMSetDS = nullptr;
static PFN_RSSetState o_RSSetState = nullptr;
static PFN_RSSetVP o_RSSetVP = nullptr;
static PFN_IASetIL o_IASetIL = nullptr;
static PFN_CopySubres o_CopySubres = nullptr;
static PFN_CopyRes o_CopyRes = nullptr;
static PFN_UpdateSubres o_UpdateSubres = nullptr;
static PFN_ClearRTV o_ClearRTV = nullptr;
static PFN_ClearDSV o_ClearDSV = nullptr;
static PFN_GenMips o_GenMips = nullptr;
static PFN_ResolveSubres o_ResolveSubres = nullptr;

typedef HRESULT (STDMETHODCALLTYPE *PFN_Present)(IDXGISwapChain*, UINT, UINT);
typedef HRESULT (STDMETHODCALLTYPE *PFN_CreateSwapChain)(IDXGIFactory*, IUnknown*, DXGI_SWAP_CHAIN_DESC*, IDXGISwapChain**);
typedef HRESULT (STDMETHODCALLTYPE *PFN_CreateSwapChainForHwnd)(IDXGIFactory2*, IUnknown*, HWND, const DXGI_SWAP_CHAIN_DESC1*, const DXGI_SWAP_CHAIN_FULLSCREEN_DESC*, IDXGIOutput*, IDXGISwapChain1**);

static PFN_Present o_Present = nullptr;
static PFN_CreateSwapChain o_CreateSwapChain = nullptr;
static PFN_CreateSwapChainForHwnd o_CreateSwapChainForHwnd = nullptr;

typedef HRESULT (STDMETHODCALLTYPE *PFN_GetData)(ID3D11DeviceContext*, ID3D11Asynchronous*, void*, UINT, UINT);
typedef void (STDMETHODCALLTYPE *PFN_Flush)(ID3D11DeviceContext*);
static PFN_GetData o_GetData = nullptr;
static PFN_Flush o_Flush = nullptr;

typedef DWORD (WINAPI *PFN_WFSO)(HANDLE, DWORD);
typedef void (WINAPI *PFN_Sleep)(DWORD);
typedef BOOL (WINAPI *PFN_SwitchToThread)(void);
static PFN_WFSO o_WFSO = nullptr;
static PFN_Sleep o_Sleep = nullptr;
static PFN_SwitchToThread o_SwitchToThread = nullptr;

static DWORD WINAPI hk_WFSO(HANDLE h, DWORD ms) {
    if (g_profMode.load(std::memory_order_relaxed) == (int)ProfMode::BenchClean && GetCurrentThreadId() == g_mainTid) {
        uintptr_t ra = (uintptr_t)__builtin_return_address(0);
        double t0 = QpcNowMs();
        DWORD r = o_WFSO(h, ms);
        double dt = QpcNowMs() - t0;
        g_cpuStall.wfsoMs += dt; g_cpuStall.wfsoCalls++;
        auto& e = g_cpuStall.wfsoByCaller[ra]; e.first++; e.second += dt;
        return r;
    }
    return o_WFSO(h, ms);
}
static void WINAPI hk_Sleep(DWORD ms) {
    if (g_profMode.load(std::memory_order_relaxed) == (int)ProfMode::BenchClean && GetCurrentThreadId() == g_mainTid) {
        uintptr_t ra = (uintptr_t)__builtin_return_address(0);
        double t0 = QpcNowMs();
        o_Sleep(ms);
        double dt = QpcNowMs() - t0;
        g_cpuStall.sleepMs += dt; g_cpuStall.sleepCalls++;
        auto& e = g_cpuStall.sleepByCaller[ra]; e.first++; e.second += dt;
        return;
    }
    o_Sleep(ms);
}
static BOOL WINAPI hk_SwitchToThread(void) {
    if (g_profMode.load(std::memory_order_relaxed) == (int)ProfMode::BenchClean && GetCurrentThreadId() == g_mainTid) {
        double t0 = QpcNowMs();
        BOOL r = o_SwitchToThread();
        g_cpuStall.switchMs += (QpcNowMs() - t0); g_cpuStall.switchCalls++;
        return r;
    }
    return o_SwitchToThread();
}

// Synthetic XInput controller
typedef DWORD (WINAPI *PFN_XInputGetState)(DWORD, XINPUT_STATE*);
static PFN_XInputGetState o_XInputGetState = nullptr;
static std::atomic<uint16_t> g_padButtons{0};
static std::atomic<int> g_padHoldFrames{0};
static std::atomic<int16_t> g_padRX{0};
static std::atomic<int16_t> g_padLY{0};
static std::atomic<uint32_t> g_padPacket{1};

static uint64_t g_xinputDiscFrame[4] = { 0, 0, 0, 0 };
static bool     g_xinputIsDisc[4] = { false, false, false, false };

// Async 250Hz XInput background poller: eliminates 0.48ms/f synchronous Wine HID IPC stall on MainThread!
struct AsyncXInputSlot {
    std::atomic<uint32_t> seq{0};
    DWORD ret = ERROR_DEVICE_NOT_CONNECTED;
    XINPUT_STATE st{};
};
static AsyncXInputSlot g_asyncXInput[4];
static std::atomic<bool> g_xinputThreadStarted{false};

static DWORD WINAPI XInputPollThread(LPVOID) {
    uint32_t tick = 0;
    for (;;) {
        for (DWORD idx = 0; idx < 4; ++idx) {
            bool connected = (g_asyncXInput[idx].ret == ERROR_SUCCESS);
            if (idx > 0 && !connected && (tick % 25u) != 0u) continue;
            XINPUT_STATE tmp{};
            DWORD r = o_XInputGetState ? o_XInputGetState(idx, &tmp) : ERROR_DEVICE_NOT_CONNECTED;
            auto& slot = g_asyncXInput[idx];
            uint32_t s = slot.seq.load(std::memory_order_relaxed);
            slot.seq.store(s + 1u, std::memory_order_release);
            slot.ret = r;
            if (r == ERROR_SUCCESS) slot.st = tmp;
            slot.seq.store(s + 2u, std::memory_order_release);
        }
        tick++;
        Sleep(4); // 250 Hz polling (2.7x faster than 90 FPS!)
    }
    return 0;
}

static DWORD WINAPI hk_XInputGetState(DWORD idx, XINPUT_STATE* st) {
    DWORD r = ERROR_DEVICE_NOT_CONNECTED;
    if (!g_opt.asyncXInput) {
        r = o_XInputGetState ? o_XInputGetState(idx, st) : ERROR_DEVICE_NOT_CONNECTED;
    } else if (idx < 4) {
        if (!g_xinputThreadStarted.load(std::memory_order_relaxed)) {
            if (!g_xinputThreadStarted.exchange(true, std::memory_order_acq_rel)) {
                // Prime slot 0 synchronously once so frame 0 has live controller state immediately
                XINPUT_STATE initSt{};
                DWORD ir = o_XInputGetState ? o_XInputGetState(0, &initSt) : ERROR_DEVICE_NOT_CONNECTED;
                g_asyncXInput[0].ret = ir;
                if (ir == ERROR_SUCCESS) g_asyncXInput[0].st = initSt;
                HANDLE th = CreateThread(nullptr, 0, XInputPollThread, nullptr, 0, nullptr);
                if (th) CloseHandle(th);
            }
        }
        const auto& slot = g_asyncXInput[idx];
        XINPUT_STATE localSt{};
        for (int tries = 0; tries < 8; ++tries) {
            uint32_t s1 = slot.seq.load(std::memory_order_acquire);
            if (s1 & 1u) { _mm_pause(); continue; }
            r = slot.ret;
            if (r == ERROR_SUCCESS) localSt = slot.st;
            uint32_t s2 = slot.seq.load(std::memory_order_acquire);
            if (s1 == s2) break;
        }
        if (r == ERROR_SUCCESS && st) *st = localSt;
    }
    if (idx == 0 && st && g_padHoldFrames.load(std::memory_order_relaxed) > 0) {
        if (r != ERROR_SUCCESS) { memset(st, 0, sizeof(*st)); r = ERROR_SUCCESS; }
        st->dwPacketNumber = g_padPacket.fetch_add(1);
        st->Gamepad.wButtons |= g_padButtons.load(std::memory_order_relaxed);
        int16_t rx = g_padRX.load(std::memory_order_relaxed), ly = g_padLY.load(std::memory_order_relaxed);
        if (rx) st->Gamepad.sThumbRX = rx;
        if (ly) st->Gamepad.sThumbLY = ly;
    }
    return r;
}

static void HookXInputIAT() {
    HMODULE exe = GetModuleHandleA(nullptr);
    if (!exe) return;
    auto base = (uint8_t*)exe;
    auto nt = (IMAGE_NT_HEADERS*)(base + ((IMAGE_DOS_HEADER*)base)->e_lfanew);
    auto& imp = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
    if (!imp.VirtualAddress) return;
    for (auto d = (IMAGE_IMPORT_DESCRIPTOR*)(base + imp.VirtualAddress); d->Name; ++d) {
        if (_stricmp((const char*)(base + d->Name), "XINPUT1_4.dll") == 0) {
            auto ot = (IMAGE_THUNK_DATA*)(base + d->OriginalFirstThunk);
            auto t = (IMAGE_THUNK_DATA*)(base + d->FirstThunk);
            for (; ot->u1.AddressOfData; ++ot, ++t) {
                if ((IMAGE_SNAP_BY_ORDINAL(ot->u1.Ordinal) && IMAGE_ORDINAL(ot->u1.Ordinal) == 2) ||
                    (!IMAGE_SNAP_BY_ORDINAL(ot->u1.Ordinal) && strcmp(((IMAGE_IMPORT_BY_NAME*)(base + ot->u1.AddressOfData))->Name, "XInputGetState") == 0)) {
                    DWORD op = 0;
                    if (VirtualProtect(&t->u1.Function, sizeof(void*), PAGE_READWRITE, &op)) {
                        o_XInputGetState = (PFN_XInputGetState)(void*)t->u1.Function;
                        t->u1.Function = (ULONG_PTR)(void*)hk_XInputGetState;
                        VirtualProtect(&t->u1.Function, sizeof(void*), op, &op);
                    }
                }
            }
        } else if (g_opt.enableProfiler && _stricmp((const char*)(base + d->Name), "KERNEL32.dll") == 0) {
            auto ot = (IMAGE_THUNK_DATA*)(base + d->OriginalFirstThunk);
            auto t = (IMAGE_THUNK_DATA*)(base + d->FirstThunk);
            for (; ot->u1.AddressOfData; ++ot, ++t) {
                if (IMAGE_SNAP_BY_ORDINAL(ot->u1.Ordinal)) continue;
                const char* nm = ((IMAGE_IMPORT_BY_NAME*)(base + ot->u1.AddressOfData))->Name;
                void* repl = nullptr; void** orig = nullptr;
                if (strcmp(nm, "WaitForSingleObject") == 0) { repl = (void*)hk_WFSO; orig = (void**)&o_WFSO; }
                else if (strcmp(nm, "Sleep") == 0) { repl = (void*)hk_Sleep; orig = (void**)&o_Sleep; }
                else if (strcmp(nm, "SwitchToThread") == 0) { repl = (void*)hk_SwitchToThread; orig = (void**)&o_SwitchToThread; }
                if (repl) {
                    DWORD op = 0;
                    if (VirtualProtect(&t->u1.Function, sizeof(void*), PAGE_READWRITE, &op)) {
                        *orig = (void*)t->u1.Function;
                        t->u1.Function = (ULONG_PTR)repl;
                        VirtualProtect(&t->u1.Function, sizeof(void*), op, &op);
                    }
                }
            }
        }
    }
}

// ============================================================================
// Direct Static Shadow Helpers
// ============================================================================

static ID3D11ShaderResourceView* EnsureBlack1x1SRV() {
    if (g_black1x1SRV || !g_device) return g_black1x1SRV;
    D3D11_TEXTURE2D_DESC td{};
    td.Width = 1; td.Height = 1; td.MipLevels = 1; td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_IMMUTABLE;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    uint32_t zeroPx = 0;
    D3D11_SUBRESOURCE_DATA init{ &zeroPx, 4, 4 };
    ID3D11Texture2D* tex = nullptr;
    if (SUCCEEDED(o_CreateTexture2D(g_device, &td, &init, &tex)) && tex) {
        o_CreateSRV(g_device, tex, nullptr, &g_black1x1SRV);
        tex->Release();
    }
    return g_black1x1SRV;
}

static void EnsureStaticShadowCB() {
    if (!g_staticShadowCB && g_device) {
        D3D11_BUFFER_DESC bd{};
        bd.ByteWidth = sizeof(StaticShadowCBData);
        bd.Usage = D3D11_USAGE_DYNAMIC;
        bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
        o_CreateBuffer(g_device, &bd, nullptr, &g_staticShadowCB);
    }
}

static void UploadStaticShadowCB(ID3D11DeviceContext* ctx) {
    if (!g_staticCBDirty) return;
    EnsureStaticShadowCB();
    if (!g_staticShadowCB) return;
    D3D11_MAPPED_SUBRESOURCE mr{};
    if (SUCCEEDED(o_Map(ctx, g_staticShadowCB, 0, D3D11_MAP_WRITE_DISCARD, 0, &mr))) {
        memcpy(mr.pData, &g_staticCBData, sizeof(g_staticCBData));
        o_Unmap(ctx, g_staticShadowCB, 0);
        g_staticCBDirty = false;
    }
}

static bool CaptureDirectStaticShadowCascade(int casc, UINT vc, UINT sv) {
    if (casc < 0 || casc >= 3) return false;
    void* vb = g_state.vb[0];
    void* cb1 = g_state.psCB[1];
    void* srv0 = g_state.psSRV[0];
    if (!vb || !cb1 || !srv0) return false;

    // Register VB & CB1 handles (Falcom double/triple-buffers them!)
    bool isNewVB = g_shadowBakeVBs.insert(vb).second;
    bool isNewCB = g_shadowBakeCBs.insert(cb1).second;
    if (isNewVB) RegisterWatchBuf(vb, 4);
    if (isNewCB) RegisterWatchBuf(cb1, 4);
    if (isNewVB || isNewCB) {
        BufInfo vbi{}, cbi{};
        ViewInfo svi{};
        GetViewInfo(srv0, svi);
        {
            std::lock_guard<std::mutex> lk(g_resMtx);
            if (g_buffers.count(vb)) vbi = g_buffers[vb];
            if (g_buffers.count(cb1)) cbi = g_buffers[cb1];
            if (isNewVB && g_initBufCopies.count(vb)) g_bufShadows[vb] = g_initBufCopies[vb];
            if (isNewCB && g_initBufCopies.count(cb1)) g_bufShadows[cb1] = g_initBufCopies[cb1];
        }
        Logf("[OPT] ShadowBake casc=%d: VB=%p(bw=%u st=%u off=%u sv=%u vc=%u) CB1=%p(bw=%u) SRV0=%p(%ux%u:%s arr=%u res=%p)\n",
             casc, vb, vbi.byteWidth, g_state.vbStride[0], g_state.vbOffset[0], sv, vc,
             cb1, cbi.byteWidth, srv0, svi.w, svi.h, FormatName(svi.fmt), svi.samples, svi.resource);
    }

    auto itVB = g_bufShadows.find(vb);
    auto itCB = g_bufShadows.find(cb1);
    if (itVB == g_bufShadows.end() || itCB == g_bufShadows.end()) return false;
    const auto& vbData = itVB->second;
    const auto& cbData = itCB->second;

    UINT stride = g_state.vbStride[0];
    UINT baseOff = g_state.vbOffset[0] + sv * stride;
    if (stride < 16 || vc < 3) return false;
    if (vbData.size() < baseOff + 3 * stride) return false;
    if (cbData.size() < 48 * 16) return false;

    // Read 3 (or 4) quad vertices: float4(ndcX, ndcY, gridU, gridV)
    float u[4], w[4], gU[4], gV[4];
    UINT nVerts = std::min(vc, 4u);
    if (vbData.size() < baseOff + nVerts * stride) nVerts = 3;
    for (UINT k = 0; k < nVerts; ++k) {
        const float* vf = (const float*)(vbData.data() + baseOff + k * stride);
        u[k]  =  vf[0] * 0.5f + 0.5f;
        w[k]  = -vf[1] * 0.5f + 0.5f;
        gU[k] =  vf[2];
        gV[k] =  vf[3];
    }

    // Pick 3 non-collinear vertices
    int i0 = 0, i1 = 1, i2 = 2;
    float du1 = u[i1] - u[i0], dw1 = w[i1] - w[i0];
    float du2 = u[i2] - u[i0], dw2 = w[i2] - w[i0];
    float det = du1 * dw2 - du2 * dw1;
    if (fabsf(det) < 1e-8f && nVerts == 4) {
        i2 = 3;
        du2 = u[i2] - u[i0]; dw2 = w[i2] - w[i0];
        det = du1 * dw2 - du2 * dw1;
    }
    if (fabsf(det) < 1e-8f) return false;

    float dgU1 = gU[i1] - gU[i0], dgU2 = gU[i2] - gU[i0];
    float aU = ( dgU1 * dw2 - dgU2 * dw1) / det;
    float bU = (-dgU1 * du2 + dgU2 * du1) / det;
    float cU = gU[i0] - aU * u[i0] - bU * w[i0];

    float dgV1 = gV[i1] - gV[i0], dgV2 = gV[i2] - gV[i0];
    float aV = ( dgV1 * dw2 - dgV2 * dw1) / det;
    float bV = (-dgV1 * du2 + dgV2 * du1) / det;
    float cV = gV[i0] - aV * u[i0] - bV * w[i0];

    if (!std::isfinite(aU) || !std::isfinite(bU) || !std::isfinite(cU) ||
        !std::isfinite(aV) || !std::isfinite(bV) || !std::isfinite(cV)) {
        return false;
    }

    const uint32_t* cbU = (const uint32_t*)cbData.data();
    const float* cbF = (const float*)cbData.data();
    float c2z = cbF[47 * 4 + 2];
    float c2w = cbF[47 * 4 + 3];
    if (!std::isfinite(c2z) || !std::isfinite(c2w)) return false;

    int validTiles = 0;
    float sampleA = 0.0f, sampleB = 0.0f;
    for (int t = 0; t < 9; ++t) {
        int slice = (int)cbU[t * 4 + 0];
        float* dst = g_staticCBData.tileData[casc * 9 + t];
        if (slice < 0 || slice >= 9) {
            dst[0] = -1.0f; dst[1] = 1.0f; dst[2] = 0.0f; dst[3] = 0.0f;
        } else {
            int row = 11 + slice * 4;
            float g2z = cbF[row * 4 + 2];
            float g2w = cbF[row * 4 + 3];
            float A = c2z * g2z;
            float B = c2z * g2w + c2w;
            if (!std::isfinite(A) || !std::isfinite(B) || A <= 1e-12f) {
                dst[0] = -1.0f; dst[1] = 1.0f; dst[2] = 0.0f; dst[3] = 0.0f;
            } else {
                dst[0] = (float)slice;
                dst[1] = 1.0f / A;
                dst[2] = -B / A;
                dst[3] = 0.0f;
                if (validTiles == 0) { sampleA = A; sampleB = B; }
                validTiles++;
            }
        }
    }
    if (validTiles == 0) return false;

    g_staticCBData.uvRowU[casc][0] = aU;
    g_staticCBData.uvRowU[casc][1] = bU;
    g_staticCBData.uvRowU[casc][2] = cU;
    g_staticCBData.uvRowU[casc][3] = 1.0f;

    g_staticCBData.uvRowV[casc][0] = aV;
    g_staticCBData.uvRowV[casc][1] = bV;
    g_staticCBData.uvRowV[casc][2] = cV;
    g_staticCBData.uvRowV[casc][3] = 1.0f; // Updated in SyncCachedStaticCascades with g_cascadeHasDynDraws[casc]

    if (!g_loggedDirectShadow[casc]) {
        g_loggedDirectShadow[casc] = true;
        Logf("[OPT] DirectStaticShadow casc=%d: uvU=(%.5f,%.5f,%.5f) uvV=(%.5f,%.5f,%.5f) SRV0=%p validTiles=%d A=%.6f B=%.6f\n",
             casc, aU, bU, cU, aV, bV, cV, srv0, validTiles, sampleA, sampleB);
        for (UINT k = 0; k < nVerts; ++k) {
            float pu = aU * u[k] + bU * w[k] + cU;
            float pv = aV * u[k] + bV * w[k] + cV;
            Logf("  v[%u] cascUV=(%.4f,%.4f) gridUV=(%.4f,%.4f) pred=(%.4f,%.4f)\n", k, u[k], w[k], gU[k], gV[k], pu, pv);
        }
        Logf("  c2=(%.6f,%.6f) tile0: slice=%.0f scale=%.6f bias=%.6f | slices=[%d,%d,%d,%d,%d,%d,%d,%d,%d]\n",
             c2z, c2w, g_staticCBData.tileData[casc*9][0], g_staticCBData.tileData[casc*9][1], g_staticCBData.tileData[casc*9][2],
             (int)cbU[0], (int)cbU[4], (int)cbU[8], (int)cbU[12], (int)cbU[16], (int)cbU[20], (int)cbU[24], (int)cbU[28], (int)cbU[32]);
    }

    g_staticShadowSRV[casc] = (ID3D11ShaderResourceView*)srv0;
    g_staticShadowValid[casc] = true;
    g_staticCBDirty = true;

    // Track 9-slice static array resource + tile matrix stability for StaticTileChurnFix!
    {
        ViewInfo svi{};
        if (GetViewInfo(srv0, svi) && svi.resource) g_staticArrayRes[casc] = svi.resource;
        bool sigSame = (validTiles == 9 && g_staticHasSig[casc]);
        if (sigSame) {
            for (int k = 0; k < 9; ++k) {
                if (cbU[k * 4] != g_staticTileSig[casc][k * 4]) { sigSame = false; break; }
            }
        }
        if (sigSame) {
            const float* prevF = (const float*)g_staticTileSig[casc];
            for (int k = 9 * 4; k < 45 * 4; ++k) {
                if (fabsf(cbF[k] - prevF[k]) > 1e-4f) { sigSame = false; break; }
            }
        }
        if (sigSame && g_hasCamSun) {
            float dSun = fabsf(g_curSunDir[0] - g_staticAnchorSun[casc][0]) +
                         fabsf(g_curSunDir[1] - g_staticAnchorSun[casc][1]) +
                         fabsf(g_curSunDir[2] - g_staticAnchorSun[casc][2]);
            float dx = g_curCamPos[0] - g_staticAnchorPos[casc][0];
            float dy = g_curCamPos[1] - g_staticAnchorPos[casc][1];
            float dz = g_curCamPos[2] - g_staticAnchorPos[casc][2];
            float maxMove = (casc == 0) ? 2.5f : ((casc == 1) ? 12.0f : 40.0f);
            if (dSun > 1e-4f || (dx*dx + dy*dy + dz*dz) > maxMove * maxMove) sigSame = false;
        }
        if (sigSame) {
            g_staticStableFrames[casc]++;
            int needF = (casc == 0) ? 25 : ((casc == 1) ? 8 : 5);
            if (g_staticStableFrames[casc] >= needF && g_staticScratchRes[casc] != nullptr) {
                if (!g_staticTilesFrozen[casc]) {
                    Logf("[OPT] StaticTileChurnFix: Froze static shadow tile churn for casc=%d (scratch=%p -> arr=%p)\n",
                         casc, g_staticScratchRes[casc], g_staticArrayRes[casc]);
                }
                g_staticTilesFrozen[casc] = true;
            }
        } else {
            memcpy(g_staticTileSig[casc], cbU, 45 * 16);
            g_staticHasSig[casc] = (validTiles == 9);
            g_staticStableFrames[casc] = 0;
            g_staticTilesFrozen[casc] = false;
            if (g_hasCamSun) {
                for (int j = 0; j < 3; ++j) {
                    g_staticAnchorPos[casc][j] = g_curCamPos[j];
                    g_staticAnchorSun[casc][j] = g_curSunDir[j];
                }
            }
        }
    }

    // Cache per-cascade static shadow mapping so skipped far-cascade frames stay 100% synced with frozen cb0 matrices!
    memcpy(g_cachedStaticCBData.uvRowU[casc], g_staticCBData.uvRowU[casc], 16);
    memcpy(g_cachedStaticCBData.uvRowV[casc], g_staticCBData.uvRowV[casc], 16);
    memcpy(g_cachedStaticCBData.tileData[casc * 9], g_staticCBData.tileData[casc * 9], 9 * 16);
    g_cachedStaticSRV[casc] = (ID3D11ShaderResourceView*)srv0;
    g_cachedStaticValid[casc] = true;
    return true;
}

static void SyncCachedStaticCascades() {
    // If Cascade 0 updated this frame (active 3D scene) and Cascade 1 or 2 was skipped by ShadowCascadeCache,
    // restore the cached static mapping matching its frozen cb0[58 + c*4] matrix!
    if (!g_staticShadowValid[0]) return;
    for (int c = 0; c < 3; ++c) {
        if (c > 0 && !g_staticShadowValid[c] && g_cascadeSkipThisFrame[c] && g_cachedStaticValid[c] && g_cachedStaticSRV[c]) {
            memcpy(g_staticCBData.uvRowU[c], g_cachedStaticCBData.uvRowU[c], 16);
            memcpy(g_staticCBData.uvRowV[c], g_cachedStaticCBData.uvRowV[c], 16);
            memcpy(g_staticCBData.tileData[c * 9], g_cachedStaticCBData.tileData[c * 9], 9 * 16);
            g_staticShadowSRV[c] = g_cachedStaticSRV[c];
            g_staticShadowValid[c] = true;
            g_cascadeHasDynDraws[c] = g_cachedCascadeHasDyn[c];
            g_staticCBDirty = true;
        } else if (g_staticShadowValid[c]) {
            g_cachedCascadeHasDyn[c] = g_cascadeHasDynDraws[c];
        }
        float dynFlag = g_cascadeHasDynDraws[c] ? 1.0f : 0.0f;
        if (g_staticCBData.uvRowV[c][3] != dynFlag) {
            g_staticCBData.uvRowV[c][3] = dynFlag;
            g_staticCBDirty = true;
        }
    }
}

// ============================================================================
// Device Hooks
// ============================================================================

static HRESULT STDMETHODCALLTYPE hk_CreateBuffer(ID3D11Device* dev, const D3D11_BUFFER_DESC* desc, const D3D11_SUBRESOURCE_DATA* init, ID3D11Buffer** out) {
    bool trySparse = (g_opt.cpuParallelUpload && desc &&
                      desc->Usage == D3D11_USAGE_DYNAMIC &&
                      (desc->CPUAccessFlags & D3D11_CPU_ACCESS_WRITE) &&
                      desc->ByteWidth >= 262144 &&
                      !(desc->BindFlags & D3D11_BIND_CONSTANT_BUFFER) &&
                      cpu_opt::EnsureWriteWatchSupported());
    HRESULT hr = E_FAIL;
    bool madeSparse = false;
    if (trySparse) {
        D3D11_BUFFER_DESC mod = *desc;
        mod.Usage = D3D11_USAGE_DEFAULT;
        mod.CPUAccessFlags = 0;
        if (init && init->pSysMem) {
            hr = o_CreateBuffer(dev, &mod, init, out);
        } else {
            std::vector<uint8_t> zeros(desc->ByteWidth, 0);
            D3D11_SUBRESOURCE_DATA zi = { zeros.data(), 0, 0 };
            hr = o_CreateBuffer(dev, &mod, &zi, out);
        }
        if (SUCCEEDED(hr) && out && *out) {
            madeSparse = true;
            cpu_opt::RegisterSparseBuf(*out, desc->ByteWidth, (init && init->pSysMem) ? init->pSysMem : nullptr);
            Logf("[OPT] SparseBuf created: %p sz=%u (%.1f KB) bind=0x%x misc=0x%x stride=%u init=%d\n",
                 *out, desc->ByteWidth, desc->ByteWidth / 1024.0, desc->BindFlags, desc->MiscFlags, desc->StructureByteStride, (init && init->pSysMem) ? 1 : 0);
        }
    }
    if (!madeSparse) {
        hr = o_CreateBuffer(dev, desc, init, out);
        if (SUCCEEDED(hr) && out && *out && desc && desc->Usage == D3D11_USAGE_DYNAMIC && desc->ByteWidth >= 262144) {
            Logf("[OPT] DynBuf (non-sparse): %p sz=%u bind=0x%x misc=0x%x init=%d\n",
                 *out, desc->ByteWidth, desc->BindFlags, desc->MiscFlags, init ? 1 : 0);
        }
    }
    if (SUCCEEDED(hr) && out && *out && desc) {
        std::lock_guard<std::mutex> lk(g_resMtx);
        g_buffers[*out] = { desc->ByteWidth, (UINT)(madeSparse ? D3D11_USAGE_DEFAULT : desc->Usage), desc->BindFlags };
        if (init && init->pSysMem && desc->ByteWidth <= 16384 &&
            (desc->BindFlags & (D3D11_BIND_VERTEX_BUFFER | D3D11_BIND_CONSTANT_BUFFER))) {
            auto& v = g_initBufCopies[*out];
            v.assign((const uint8_t*)init->pSysMem, (const uint8_t*)init->pSysMem + desc->ByteWidth);
        }
    }
    return hr;
}

static HRESULT STDMETHODCALLTYPE hk_CreateTexture2D(ID3D11Device* dev, const D3D11_TEXTURE2D_DESC* desc, const D3D11_SUBRESOURCE_DATA* init, ID3D11Texture2D** out) {
    D3D11_TEXTURE2D_DESC modDesc{};
    const D3D11_TEXTURE2D_DESC* useDesc = desc;
    bool isDynCsm = (desc && desc->Width == 4096 && desc->Height == 4096 && desc->Format == DXGI_FORMAT_R16_TYPELESS && desc->ArraySize == 3);
    if (isDynCsm && g_opt.directStaticShadow && g_opt.dynShadowHalfRes && !init) {
        modDesc = *desc;
        modDesc.Width = 2048;
        modDesc.Height = 2048;
        useDesc = &modDesc;
    }
    HRESULT hr = o_CreateTexture2D(dev, useDesc, init, out);
    if (SUCCEEDED(hr) && out && *out && useDesc) {
        std::lock_guard<std::mutex> lk(g_resMtx);
        g_textures[*out] = { useDesc->Width, useDesc->Height, 1, useDesc->MipLevels, useDesc->ArraySize, useDesc->SampleDesc.Count, useDesc->Format, useDesc->BindFlags };
        if (isDynCsm) {
            g_csmTexRes = *out;
            Logf("[OPT] Identified 3-cascade dynamic CSM Texture2DArray: %p (%ux%u, static arrays remain 4096x4096)\n",
                 g_csmTexRes, useDesc->Width, useDesc->Height);
        }
    }
    return hr;
}

static HRESULT STDMETHODCALLTYPE hk_CreateTexture3D(ID3D11Device* dev, const D3D11_TEXTURE3D_DESC* desc, const D3D11_SUBRESOURCE_DATA* init, ID3D11Texture3D** out) {
    D3D11_TEXTURE3D_DESC modDesc{};
    const D3D11_TEXTURE3D_DESC* useDesc = desc;
    if (desc && desc->Width == 320 && desc->Height == 180 && desc->Depth == 256 && (g_opt.volFogXYDiv > 1 || g_opt.volFogZDiv > 1)) {
        modDesc = *desc;
        modDesc.Width = (UINT)std::max(16, g_opt.volFogTargetW);
        modDesc.Height = (UINT)std::max(16, g_opt.volFogTargetH);
        modDesc.Depth = (UINT)std::max(16, g_opt.volFogTargetD);
        useDesc = &modDesc;
        Logf("[OPT] Scaled VolFog Texture3D %ux%ux%u -> %ux%ux%u\n", desc->Width, desc->Height, desc->Depth, modDesc.Width, modDesc.Height, modDesc.Depth);
    }
    HRESULT hr = o_CreateTexture3D(dev, useDesc, init, out);
    if (SUCCEEDED(hr) && out && *out && useDesc) {
        std::lock_guard<std::mutex> lk(g_resMtx);
        g_textures[*out] = { useDesc->Width, useDesc->Height, useDesc->Depth, useDesc->MipLevels, 1, 1, useDesc->Format, useDesc->BindFlags };
    }
    return hr;
}

static HRESULT STDMETHODCALLTYPE hk_CreateSRV(ID3D11Device* dev, ID3D11Resource* res, const D3D11_SHADER_RESOURCE_VIEW_DESC* desc, ID3D11ShaderResourceView** out) {
    HRESULT hr = o_CreateSRV(dev, res, desc, out);
    if (SUCCEEDED(hr) && out && *out) {
        ViewInfo vi{0, 0, 1, 1, 0, 0, desc ? desc->Format : DXGI_FORMAT_UNKNOWN, res};
        if (desc && desc->ViewDimension == D3D11_SRV_DIMENSION_TEXTURE2D) vi.mipSlice = desc->Texture2D.MostDetailedMip;
        else if (desc && desc->ViewDimension == D3D11_SRV_DIMENSION_TEXTURE2DARRAY) { vi.firstArraySlice = desc->Texture2DArray.FirstArraySlice; vi.mipSlice = desc->Texture2DArray.MostDetailedMip; }
        std::lock_guard<std::mutex> lk(g_resMtx);
        auto it = g_textures.find(res);
        if (it != g_textures.end()) {
            vi.w = std::max(1u, it->second.w >> vi.mipSlice); vi.h = std::max(1u, it->second.h >> vi.mipSlice);
            vi.d = it->second.d; vi.samples = it->second.arraySize;
            if (vi.fmt == DXGI_FORMAT_UNKNOWN) vi.fmt = it->second.fmt;
        }
        g_views[*out] = vi;
        if (vi.w == 1280 && vi.h == 800 && vi.fmt == DXGI_FORMAT_R16G16B16A16_FLOAT && vi.mipSlice == 0 && vi.firstArraySlice == 0 && res) {
            g_hdrResToSRV[res] = *out;
        }
        g_viewsGen.fetch_add(1, std::memory_order_relaxed);
    }
    return hr;
}

static HRESULT STDMETHODCALLTYPE hk_CreateUAV(ID3D11Device* dev, ID3D11Resource* res, const D3D11_UNORDERED_ACCESS_VIEW_DESC* desc, ID3D11UnorderedAccessView** out) {
    HRESULT hr = o_CreateUAV(dev, res, desc, out);
    if (SUCCEEDED(hr) && out && *out) {
        ViewInfo vi{0, 0, 1, 1, 0, 0, desc ? desc->Format : DXGI_FORMAT_UNKNOWN, res};
        std::lock_guard<std::mutex> lk(g_resMtx);
        auto it = g_textures.find(res);
        if (it != g_textures.end()) {
            vi.w = it->second.w; vi.h = it->second.h; vi.d = it->second.d; vi.samples = it->second.arraySize;
            if (vi.fmt == DXGI_FORMAT_UNKNOWN) vi.fmt = it->second.fmt;
        }
        g_views[*out] = vi;
        g_viewsGen.fetch_add(1, std::memory_order_relaxed);
    }
    return hr;
}

static HRESULT STDMETHODCALLTYPE hk_CreateRTV(ID3D11Device* dev, ID3D11Resource* res, const D3D11_RENDER_TARGET_VIEW_DESC* desc, ID3D11RenderTargetView** out) {
    HRESULT hr = o_CreateRTV(dev, res, desc, out);
    if (SUCCEEDED(hr) && out && *out) {
        ViewInfo vi{0, 0, 1, 1, 0, 0, desc ? desc->Format : DXGI_FORMAT_UNKNOWN, res};
        if (desc && desc->ViewDimension == D3D11_RTV_DIMENSION_TEXTURE2D) vi.mipSlice = desc->Texture2D.MipSlice;
        else if (desc && desc->ViewDimension == D3D11_RTV_DIMENSION_TEXTURE2DARRAY) { vi.firstArraySlice = desc->Texture2DArray.FirstArraySlice; vi.mipSlice = desc->Texture2DArray.MipSlice; }
        std::lock_guard<std::mutex> lk(g_resMtx);
        auto it = g_textures.find(res);
        if (it != g_textures.end()) {
            vi.w = std::max(1u, it->second.w >> vi.mipSlice); vi.h = std::max(1u, it->second.h >> vi.mipSlice);
            vi.samples = it->second.samples;
            if (vi.fmt == DXGI_FORMAT_UNKNOWN) vi.fmt = it->second.fmt;
        }
        g_views[*out] = vi;
        if (vi.w == 1280 && vi.h == 800 && vi.fmt == DXGI_FORMAT_R16G16B16A16_FLOAT && vi.mipSlice == 0 && vi.firstArraySlice == 0 && res) {
            g_hdrResToRTV[res] = *out;
        }
        g_viewsGen.fetch_add(1, std::memory_order_relaxed);
    }
    return hr;
}

static HRESULT STDMETHODCALLTYPE hk_CreateDSV(ID3D11Device* dev, ID3D11Resource* res, const D3D11_DEPTH_STENCIL_VIEW_DESC* desc, ID3D11DepthStencilView** out) {
    HRESULT hr = o_CreateDSV(dev, res, desc, out);
    if (SUCCEEDED(hr) && out && *out) {
        ViewInfo vi{0, 0, 1, 1, 0, 0, desc ? desc->Format : DXGI_FORMAT_UNKNOWN, res};
        if (desc && desc->ViewDimension == D3D11_DSV_DIMENSION_TEXTURE2D) vi.mipSlice = desc->Texture2D.MipSlice;
        else if (desc && desc->ViewDimension == D3D11_DSV_DIMENSION_TEXTURE2DARRAY) { vi.firstArraySlice = desc->Texture2DArray.FirstArraySlice; vi.mipSlice = desc->Texture2DArray.MipSlice; }
        std::lock_guard<std::mutex> lk(g_resMtx);
        auto it = g_textures.find(res);
        if (it != g_textures.end()) {
            vi.w = std::max(1u, it->second.w >> vi.mipSlice); vi.h = std::max(1u, it->second.h >> vi.mipSlice);
            vi.samples = it->second.samples;
            if (vi.fmt == DXGI_FORMAT_UNKNOWN) vi.fmt = it->second.fmt;
        }
        g_views[*out] = vi;
        g_viewsGen.fetch_add(1, std::memory_order_relaxed);
    }
    return hr;
}

static HRESULT STDMETHODCALLTYPE hk_CreateBlendState(ID3D11Device* dev, const D3D11_BLEND_DESC* desc, ID3D11BlendState** out) {
    HRESULT hr = o_CreateBlendState(dev, desc, out);
    if (SUCCEEDED(hr) && out && *out && desc) {
        bool opaque = !desc->AlphaToCoverageEnable && !desc->RenderTarget[0].BlendEnable &&
                      (desc->RenderTarget[0].RenderTargetWriteMask == D3D11_COLOR_WRITE_ENABLE_ALL);
        std::lock_guard<std::mutex> lk(g_resMtx);
        g_blendOpaque[*out] = opaque;
    }
    return hr;
}

static HRESULT STDMETHODCALLTYPE hk_CreateDepthStencilState(ID3D11Device* dev, const D3D11_DEPTH_STENCIL_DESC* desc, ID3D11DepthStencilState** out) {
    HRESULT hr = o_CreateDepthStencilState(dev, desc, out);
    if (SUCCEEDED(hr) && out && *out && desc) {
        bool dw = (desc->DepthEnable && desc->DepthWriteMask == D3D11_DEPTH_WRITE_MASK_ALL);
        std::lock_guard<std::mutex> lk(g_resMtx);
        g_dsDepthWrite[*out] = dw;
    }
    return hr;
}

static HRESULT STDMETHODCALLTYPE hk_CreateSamplerState(ID3D11Device* dev, const D3D11_SAMPLER_DESC* desc, ID3D11SamplerState** out) {
    HRESULT hr = o_CreateSamplerState(dev, desc, out);
    if (SUCCEEDED(hr) && out && *out && desc) {
        std::lock_guard<std::mutex> lk(g_resMtx);
        g_samplerCmpFunc[*out] = desc->ComparisonFunc;
        if (desc->Filter >= D3D11_FILTER_COMPARISON_MIN_MAG_MIP_POINT && desc->Filter <= D3D11_FILTER_COMPARISON_ANISOTROPIC) {
            Logf("[OPT] ComparisonSampler %p filter=%d cmpFunc=%d\n", *out, (int)desc->Filter, (int)desc->ComparisonFunc);
        }
    }
    return hr;
}

static HRESULT STDMETHODCALLTYPE hk_CreateVS(ID3D11Device* dev, const void* bc, SIZE_T len, ID3D11ClassLinkage* cl, ID3D11VertexShader** out) {
    uint64_t h = (bc && len > 0) ? fnv1a64(bc, len) : 0;
    const std::vector<uint8_t>* repl = nullptr;
    if (g_opt.smaaOpt && h == 0x2c7df075e024e0b7ULL && bc && len > 64) {
        std::lock_guard<std::mutex> lk(g_compMtx);
        auto it = g_patchedDxbcCache.find(h);
        if (it == g_patchedDxbcCache.end()) {
            std::vector<uint8_t> patched;
            if (dxbc_patcher::PatchSmaaVsStepsDXBC(bc, len, patched, 8.0f)) {
                Logf("[OPT] Patched SMAA VS_2c7df075e024e0b7 ortho span 64 -> 8 (%zu bytes)\n", patched.size());
                auto ins = g_patchedDxbcCache.emplace(h, std::move(patched));
                repl = &ins.first->second;
            } else {
                g_patchedDxbcCache.emplace(h, std::vector<uint8_t>{});
            }
        } else if (!it->second.empty()) {
            repl = &it->second;
        }
    }
    HRESULT hr = o_CreateVS(dev, repl ? repl->data() : bc, repl ? repl->size() : len, cl, out);
    if (FAILED(hr) && repl) { repl = nullptr; hr = o_CreateVS(dev, bc, len, cl, out); }
    if (SUCCEEDED(hr) && out && *out && bc && len > 0) {
        if (h == 0x32b4c5bc9839e716ULL) g_vsShadowHeavy = *out;
        std::lock_guard<std::mutex> lk(g_resMtx);
        g_shaders[*out] = { h, 'V', len, repl != nullptr };
    }
    return hr;
}

static HRESULT STDMETHODCALLTYPE hk_CreatePS(ID3D11Device* dev, const void* bc, SIZE_T len, ID3D11ClassLinkage* cl, ID3D11PixelShader** out) {
    uint64_t h = (bc && len > 0) ? fnv1a64(bc, len) : 0;
    const std::vector<uint8_t>* repl = nullptr;
    bool isPatchedShadow = false;

    if (h == 0x989b9a364e92d93cULL && g_opt.shadowDitherPSOpt && g_opt.shadowUnbindDummyRTV) {
        repl = GetCompiledReplacement(h, HLSL_PS_SHADOW_DITHER, "ps_5_0", "PS_ShadowDither");
    } else if (h == 0x74b39a84904063eeULL && g_opt.shadowDitherPSOpt && g_opt.shadowUnbindDummyRTV) {
        repl = GetCompiledReplacement(h, HLSL_PS_SHADOW_ALPHA_DITHER, "ps_5_0", "PS_ShadowAlphaDither");
    } else if (h == 0x560dc5d792905a88ULL && g_opt.shadowDitherPSOpt && g_opt.shadowUnbindDummyRTV) {
        repl = GetCompiledReplacement(h, HLSL_PS_SHADOW_ALPHA_DITHER_7, "ps_5_0", "PS_ShadowAlphaDither7");
    } else if (h == 0x1d46381c901fc883ULL && g_opt.smaaOpt && bc && len > 64) {
        repl = GetCompiledReplacement(h, HLSL_PS_SMAA_BLEND, "ps_5_0", "PS_SmaaBlendFast");
    } else if (h == 0x880578ccba55175eULL && g_opt.shadowBlurOpt) {
        repl = GetCompiledReplacement(h, HLSL_PS_SHADOW_BLUR, "ps_5_0", "PS_ShadowBlur");
    } else if (h == 0x643115454acf9b48ULL && g_opt.directStaticShadow) {
        repl = GetCompiledReplacement(h, HLSL_PS_DEFERRED_SHADOW_DIRECT, "ps_5_0", "PS_DeferredShadowDirect");
    } else if (h == 0x8fccbee17f777fcdULL && g_opt.ssaoBlurOpt) {
        repl = GetCompiledReplacement(h, HLSL_PS_SSAO_BLUR, "ps_5_0", "PS_SsaoBlur");
    } else if (h == 0xc054ddc055104964ULL && g_opt.ssaoContactOpt && bc && len > 64) {
        std::lock_guard<std::mutex> lk(g_compMtx);
        auto it = g_patchedDxbcCache.find(h);
        if (it == g_patchedDxbcCache.end()) {
            std::vector<uint8_t> patched;
            if (dxbc_patcher::PatchSsaoTapCapDXBC(bc, len, patched, 4u)) {
                Logf("[OPT] Patched vanilla SSAO PS_c054ddc055104964 tap cap -> 4 (4-frame temporal = 16 taps, %zu bytes)\n", patched.size());
                auto ins = g_patchedDxbcCache.emplace(h, std::move(patched));
                repl = &ins.first->second;
            } else {
                g_patchedDxbcCache.emplace(h, std::vector<uint8_t>{});
            }
        } else if (!it->second.empty()) {
            repl = &it->second;
        }
    } else if (h == 0x87869230900fd5e8ULL && g_opt.bloomGaussOpt) {
        repl = GetCompiledReplacement(h, HLSL_PS_BLOOM_GAUSS, "ps_5_0", "PS_BloomGauss8");
    } else if (h == 0xd16738bbe24e7f46ULL && g_opt.sunShaftOpt) {
        repl = GetCompiledReplacement(h, HLSL_PS_SUN_SHAFT_EXTRACT, "ps_5_0", "PS_SunShaftExtract");
    } else if (h == 0x7d7ff4f62a4d40c8ULL && g_opt.gbufferOpt) {
        repl = GetCompiledReplacement(h, HLSL_PS_GRASS_FAST, "ps_5_0", "PS_GrassFast");
    } else if (h == 0x1c84784f9af025ebULL && g_opt.gbufferOpt) {
        repl = GetCompiledReplacement(h, HLSL_PS_TERRAIN_3LAYER_FAST, "ps_5_0", "PS_Terrain3LayerFast");
    } else if (h == 0xe82f5ffbec8fec28ULL && g_opt.gbufferOpt) {
        repl = GetCompiledReplacement(h, HLSL_PS_ROAD_POM_3LAYER_FAST, "ps_5_0", "PS_RoadPom3LayerFast");
    } else if (bc && len > 64 && (g_opt.directStaticShadow || g_opt.gbufferOpt)) {
        // Universal DXBC patchers:
        //  1) Direct static shadow sampling for shaders reading t16 (shadowMaps)
        //  2) POM step/mip-cutoff fix + RDNA2 Early-Z/Hi-Z unlock for opaque 5-RT GBuffer shaders
        static std::unordered_set<uint64_t> s_isShadowPatchedHash;
        std::lock_guard<std::mutex> lk(g_compMtx);
        auto it = g_patchedDxbcCache.find(h);
        if (it == g_patchedDxbcCache.end()) {
            std::vector<uint8_t> cur;
            bool didSh = false, didPom = false, didEZ = false;
            if (g_opt.directStaticShadow && dxbc_patcher::PatchShadowMapsDXBC(bc, len, cur)) {
                didSh = true;
            }
            const void* src2 = didSh ? (const void*)cur.data() : bc;
            size_t len2 = didSh ? cur.size() : len;
            std::vector<uint8_t> cur2;
            if (g_opt.gbufferOpt && dxbc_patcher::PatchGBufferPomAndEarlyZDXBC(src2, len2, cur2, true, true, &didPom, &didEZ)) {
                cur = std::move(cur2);
                if (didPom) Logf("[OPT] Patched POM+EarlyZ GBuffer PS_%016llx (pom=%d ez=%d)\n", (unsigned long long)h, (int)didPom, (int)didEZ);
            }
            if (didSh || didPom || didEZ) {
                auto ins = g_patchedDxbcCache.emplace(h, std::move(cur));
                repl = &ins.first->second;
                if (didSh) { s_isShadowPatchedHash.insert(h); isPatchedShadow = true; }
            } else {
                g_patchedDxbcCache.emplace(h, std::vector<uint8_t>{});
            }
        } else if (!it->second.empty()) {
            repl = &it->second;
            isPatchedShadow = (s_isShadowPatchedHash.count(h) > 0);
        }
    }

    HRESULT hr = o_CreatePS(dev, repl ? repl->data() : bc, repl ? repl->size() : len, cl, out);
    if (FAILED(hr) && repl) {
        Logf("[OPT] Replacement PS %016llx (patched=%d) failed hr=0x%x, falling back!\n", (unsigned long long)h, (int)isPatchedShadow, (unsigned)hr);
        repl = nullptr;
        isPatchedShadow = false;
        hr = o_CreatePS(dev, bc, len, cl, out);
    }
    if (SUCCEEDED(hr) && out && *out) {
        if (h == 0x989b9a364e92d93cULL) g_psShadowDither = *out;
        else if (h == 0x3c8dd3deb5f3846cULL) g_psShadowBake = *out;
        else if (h == 0x643115454acf9b48ULL) { g_psDeferredShadow = *out; g_psDeferredShadowReplaced = (repl != nullptr); }
        else if (h == 0x43ef2bbbfec75696ULL) g_psDepthCopy4K = *out;
        else if (h == 0x2695c4c59a7103c9ULL) g_psDepthCopy1280 = *out;
        else if (h == 0x1d46381c901fc883ULL) g_psSmaaBlend = *out;
        else if (h == 0xc79333aeaf26a907ULL) g_psHiZDownsample = *out;
        else if (h == 0x1764a423decb28bdULL) g_psCopyBlit = *out;
        else if (h == 0xd16738bbe24e7f46ULL) g_psSunShaftExtract = *out;
        else if (h == 0x43e1ef64ed3f3ec6ULL) g_psSunShaftBlur = *out;
        else if (h == 0x60600d846e2c0997ULL) g_psSunShaftComposite = *out;
        std::lock_guard<std::mutex> lk(g_resMtx);
        g_shaders[*out] = { h, 'P', len, repl != nullptr };
        if (isPatchedShadow) {
            g_patchedShadowPS.insert(*out);
            g_patchedShadowCount.fetch_add(1, std::memory_order_relaxed);
        }
    }
    return hr;
}

static HRESULT STDMETHODCALLTYPE hk_CreateCS(ID3D11Device* dev, const void* bc, SIZE_T len, ID3D11ClassLinkage* cl, ID3D11ComputeShader** out) {
    uint64_t h = (bc && len > 0) ? fnv1a64(bc, len) : 0;
    const std::vector<uint8_t>* repl = nullptr;

    if (h == 0xface3068d9924657ULL && g_opt.volFogScatterHiZ) {
        repl = GetCompiledReplacement(h, HLSL_CS_VOLFOG_SCATTER_HIZ, "cs_5_0", "CS_VolFogScatterHiZ");
    } else if (h == 0x1d68438980418b48ULL && g_opt.volFogInjectHiZ) {
        repl = GetCompiledReplacement(h, HLSL_CS_VOLFOG_INJECT_HIZ, "cs_5_0", "CS_VolFogInjectHiZ");
    } else if (h == 0x2bc3facdd7785ed0ULL && g_opt.particleSortOpt) {
        repl = GetCompiledReplacement(h, HLSL_CS_PARTICLE_SORT_LDS, "cs_5_0", "CS_ParticleSortLDS");
    } else if (h == 0xbcb631189d07ee09ULL && g_opt.gbufferOpt && bc && len > 64) {
        std::lock_guard<std::mutex> lk(g_compMtx);
        auto it = g_patchedDxbcCache.find(h);
        if (it == g_patchedDxbcCache.end()) {
            std::vector<uint8_t> patched;
            if (dxbc_patcher::PatchGrassFrustumCullDXBC(bc, len, patched, 2.0f)) {
                Logf("[OPT] Patched CS_bcb631189d07ee09 with per-tuft 6-plane frustum culling (%zu -> %zu bytes)\n", len, patched.size());
                auto ins = g_patchedDxbcCache.emplace(h, std::move(patched));
                repl = &ins.first->second;
            } else {
                g_patchedDxbcCache.emplace(h, std::vector<uint8_t>{});
            }
        } else if (!it->second.empty()) {
            repl = &it->second;
        }
    }

    HRESULT hr = o_CreateCS(dev, repl ? repl->data() : bc, repl ? repl->size() : len, cl, out);
    if (FAILED(hr) && repl) {
        Logf("[OPT] Replacement CS %016llx failed hr=0x%x, falling back!\n", (unsigned long long)h, (unsigned)hr);
        repl = nullptr;
        hr = o_CreateCS(dev, bc, len, cl, out);
    }
    if (SUCCEEDED(hr) && out && *out) {
        if (h == 0x1d68438980418b48ULL) { g_csVolFogInject = *out; g_csVolFogInjectReplaced = (repl != nullptr); }
        else if (h == 0xface3068d9924657ULL) { g_csVolFogScatter = *out; g_csVolFogScatterReplaced = (repl != nullptr); }
        std::lock_guard<std::mutex> lk(g_resMtx);
        g_shaders[*out] = { h, 'C', len, repl != nullptr };
    }
    return hr;
}

// ============================================================================
// Context Hooks
// ============================================================================

static void STDMETHODCALLTYPE hk_VSSetCB(ID3D11DeviceContext* ctx, UINT s, UINT n, ID3D11Buffer* const* b) {
    if (ctx == g_immCtx && g_opt.stateFilter && n > 0 && s + n <= 14) {
        bool same = true;
        for (UINT i = 0; i < n; ++i) { void* p = b ? b[i] : nullptr; if (g_state.vsCB[s+i] != p) { same = false; g_state.vsCB[s+i] = p; } }
        if (same) { g_cnt.filteredState++; return; }
    } else if (ctx == g_immCtx) {
        for (UINT i = 0; i < n && s + i < 14; ++i) g_state.vsCB[s+i] = b ? b[i] : nullptr;
    }
    o_VSSetCB(ctx, s, n, b);
}

static void STDMETHODCALLTYPE hk_PSSetCB(ID3D11DeviceContext* ctx, UINT s, UINT n, ID3D11Buffer* const* b) {
    if (ctx == g_immCtx && g_opt.stateFilter && n > 0 && s + n <= 14) {
        bool same = true;
        for (UINT i = 0; i < n; ++i) { void* p = b ? b[i] : nullptr; if (g_state.psCB[s+i] != p) { same = false; g_state.psCB[s+i] = p; } }
        if (same) { g_cnt.filteredState++; return; }
    } else if (ctx == g_immCtx) {
        for (UINT i = 0; i < n && s + i < 14; ++i) g_state.psCB[s+i] = b ? b[i] : nullptr;
    }
    o_PSSetCB(ctx, s, n, b);
}

static void STDMETHODCALLTYPE hk_CSSetCB(ID3D11DeviceContext* ctx, UINT s, UINT n, ID3D11Buffer* const* b) {
    if (ctx == g_immCtx) {
        for (UINT i = 0; i < n && s + i < 14; ++i) g_state.csCB[s+i] = b ? b[i] : nullptr;
    }
    o_CSSetCB(ctx, s, n, b);
}

static void STDMETHODCALLTYPE hk_PSSetSRV(ID3D11DeviceContext* ctx, UINT s, UINT n, ID3D11ShaderResourceView* const* v) {
    if (ctx == g_immCtx) {
        for (UINT i = 0; i < n && s + i < 24; ++i) g_state.psSRV[s+i] = v ? v[i] : nullptr;
        if (g_ppSwapped && v && n > 0 && n <= 24) {
            bool needSwap = false;
            for (UINT i = 0; i < n; ++i) {
                if (v[i] == g_ppSrvA || v[i] == g_ppSrvB) { needSwap = true; break; }
            }
            if (needSwap) {
                ID3D11ShaderResourceView* tmp[24];
                for (UINT i = 0; i < n; ++i) {
                    if (v[i] == g_ppSrvA) tmp[i] = g_ppSrvB;
                    else if (v[i] == g_ppSrvB) tmp[i] = g_ppSrvA;
                    else tmp[i] = v[i];
                }
                o_PSSetSRV(ctx, s, n, tmp);
                return;
            }
        }
    }
    o_PSSetSRV(ctx, s, n, v);
}
static void STDMETHODCALLTYPE hk_CSSetSRV(ID3D11DeviceContext* ctx, UINT s, UINT n, ID3D11ShaderResourceView* const* v) {
    if (ctx == g_immCtx) {
        for (UINT i = 0; i < n && s + i < 24; ++i) g_state.csSRV[s+i] = v ? v[i] : nullptr;
        if (g_ppSwapped && v && n > 0 && n <= 24) {
            bool needSwap = false;
            for (UINT i = 0; i < n; ++i) {
                if (v[i] == g_ppSrvA || v[i] == g_ppSrvB) { needSwap = true; break; }
            }
            if (needSwap) {
                ID3D11ShaderResourceView* tmp[24];
                for (UINT i = 0; i < n; ++i) {
                    if (v[i] == g_ppSrvA) tmp[i] = g_ppSrvB;
                    else if (v[i] == g_ppSrvB) tmp[i] = g_ppSrvA;
                    else tmp[i] = v[i];
                }
                o_CSSetSRV(ctx, s, n, tmp);
                return;
            }
        }
    }
    o_CSSetSRV(ctx, s, n, v);
}
static void STDMETHODCALLTYPE hk_PSSetSamplers(ID3D11DeviceContext* ctx, UINT s, UINT n, ID3D11SamplerState* const* v) {
    if (ctx == g_immCtx) { for (UINT i = 0; i < n && s + i < 16; ++i) g_state.psSamplers[s+i] = v ? v[i] : nullptr; }
    o_PSSetSamplers(ctx, s, n, v);
}
static void STDMETHODCALLTYPE hk_CSSetUAV(ID3D11DeviceContext* ctx, UINT s, UINT n, ID3D11UnorderedAccessView* const* v, const UINT* init) {
    if (ctx == g_immCtx) { for (UINT i = 0; i < n && s + i < 8; ++i) g_state.csUAV[s+i] = v ? v[i] : nullptr; }
    o_CSSetUAV(ctx, s, n, v, init);
}
static void STDMETHODCALLTYPE hk_IASetVB(ID3D11DeviceContext* ctx, UINT s, UINT n, ID3D11Buffer* const* b, const UINT* st, const UINT* off) {
    if (ctx == g_immCtx) {
        for (UINT i = 0; i < n && s + i < 8; ++i) {
            g_state.vb[s+i] = b ? b[i] : nullptr;
            g_state.vbStride[s+i] = st ? st[i] : 0;
            g_state.vbOffset[s+i] = off ? off[i] : 0;
        }
    }
    o_IASetVB(ctx, s, n, b, st, off);
}

static void* g_psStatCacheKey[256] = {};
static uint8_t g_psStatCacheVal[256] = {};
static uint32_t g_psStatCacheGen = 0;

static void STDMETHODCALLTYPE hk_PSSetShader(ID3D11DeviceContext* ctx, ID3D11PixelShader* ps, ID3D11ClassInstance* const* ci, UINT nci) {
    if (ctx == g_immCtx) {
        if (g_opt.stateFilter && !nci && g_state.ps == ps) { g_cnt.filteredState++; return; }
        g_state.ps = ps;
        if (g_opt.directStaticShadow && ps) {
            uint32_t curGen = g_patchedShadowCount.load(std::memory_order_relaxed);
            if (curGen != g_psStatCacheGen) {
                memset(g_psStatCacheKey, 0, sizeof(g_psStatCacheKey));
                g_psStatCacheGen = curGen;
            }
            size_t slot = (((uintptr_t)ps >> 4) ^ ((uintptr_t)ps >> 12)) & 255u;
            if (g_psStatCacheKey[slot] == (void*)ps) {
                g_state.curPsNeedsStaticShadow = (g_psStatCacheVal[slot] != 0);
            } else {
                bool needs = false;
                { std::lock_guard<std::mutex> lk(g_resMtx); needs = (g_patchedShadowPS.count(ps) != 0); }
                g_psStatCacheKey[slot] = (void*)ps;
                g_psStatCacheVal[slot] = needs ? 1 : 0;
                g_state.curPsNeedsStaticShadow = needs;
            }
        } else {
            g_state.curPsNeedsStaticShadow = false;
        }
    }
    o_PSSetShader(ctx, ps, ci, nci);
}
static void STDMETHODCALLTYPE hk_VSSetShader(ID3D11DeviceContext* ctx, ID3D11VertexShader* vs, ID3D11ClassInstance* const* ci, UINT nci) {
    if (ctx == g_immCtx) { if (g_opt.stateFilter && !nci && g_state.vs == vs) { g_cnt.filteredState++; return; } g_state.vs = vs; }
    o_VSSetShader(ctx, vs, ci, nci);
}
static void STDMETHODCALLTYPE hk_CSSetShader(ID3D11DeviceContext* ctx, ID3D11ComputeShader* cs, ID3D11ClassInstance* const* ci, UINT nci) {
    if (ctx == g_immCtx) { if (g_opt.stateFilter && !nci && g_state.cs == cs) { g_cnt.filteredState++; return; } g_state.cs = cs; }
    o_CSSetShader(ctx, cs, ci, nci);
}
static void STDMETHODCALLTYPE hk_IASetIL(ID3D11DeviceContext* ctx, ID3D11InputLayout* il) {
    if (ctx == g_immCtx) { if (g_opt.stateFilter && g_state.il == il) { g_cnt.filteredState++; return; } g_state.il = il; }
    o_IASetIL(ctx, il);
}
static void STDMETHODCALLTYPE hk_OMSetBlend(ID3D11DeviceContext* ctx, ID3D11BlendState* s, const FLOAT bf[4], UINT sm) {
    if (ctx == g_immCtx) {
        float f0 = bf ? bf[0] : 1.0f, f1 = bf ? bf[1] : 1.0f, f2 = bf ? bf[2] : 1.0f, f3 = bf ? bf[3] : 1.0f;
        if (g_opt.stateFilter && g_state.blend == s && g_state.sampleMask == sm &&
            g_state.blendFactor[0] == f0 && g_state.blendFactor[1] == f1 && g_state.blendFactor[2] == f2 && g_state.blendFactor[3] == f3) {
            g_cnt.filteredState++; return;
        }
        g_state.blend = s; g_state.sampleMask = sm;
        g_state.blendFactor[0] = f0; g_state.blendFactor[1] = f1; g_state.blendFactor[2] = f2; g_state.blendFactor[3] = f3;
    }
    o_OMSetBlend(ctx, s, bf, sm);
}
static void* g_dsCacheKey[64] = {};
static uint8_t g_dsCacheVal[64] = {};

static void STDMETHODCALLTYPE hk_OMSetDS(ID3D11DeviceContext* ctx, ID3D11DepthStencilState* s, UINT sr) {
    if (ctx == g_immCtx) {
        if (g_opt.stateFilter && g_state.ds == s && g_state.stencilRef == sr) { g_cnt.filteredState++; return; }
        g_state.ds = s; g_state.stencilRef = sr;
        if (!s) {
            g_state.curDsWritesDepth = true;
        } else {
            size_t slot = (((uintptr_t)s >> 4) ^ ((uintptr_t)s >> 10)) & 63u;
            if (g_dsCacheKey[slot] == (void*)s) {
                g_state.curDsWritesDepth = (g_dsCacheVal[slot] != 0);
            } else {
                bool dw = true;
                { std::lock_guard<std::mutex> lk(g_resMtx); auto it = g_dsDepthWrite.find(s); if (it != g_dsDepthWrite.end()) dw = it->second; }
                g_dsCacheKey[slot] = (void*)s;
                g_dsCacheVal[slot] = dw ? 1 : 0;
                g_state.curDsWritesDepth = dw;
            }
        }
    }
    o_OMSetDS(ctx, s, sr);
}
static void STDMETHODCALLTYPE hk_RSSetState(ID3D11DeviceContext* ctx, ID3D11RasterizerState* s) {
    if (ctx == g_immCtx) { if (g_opt.stateFilter && g_state.rs == s) { g_cnt.filteredState++; return; } g_state.rs = s; }
    o_RSSetState(ctx, s);
}
static void STDMETHODCALLTYPE hk_RSSetVP(ID3D11DeviceContext* ctx, UINT n, const D3D11_VIEWPORT* vp) {
    if (ctx == g_immCtx && n > 0 && vp) {
        g_state.origVp = vp[0];
        if (g_opt.dynShadowHalfRes && g_opt.directStaticShadow && g_state.curCascadeSlice >= 0 &&
            vp[0].Width == 4096.0f && vp[0].Height == 4096.0f && n == 1) {
            D3D11_VIEWPORT scaled = vp[0];
            scaled.TopLeftX *= 0.5f; scaled.TopLeftY *= 0.5f;
            scaled.Width = 2048.0f; scaled.Height = 2048.0f;
            g_state.vp = scaled;
            g_state.vpScaledForDynCsm = true;
            o_RSSetVP(ctx, 1, &scaled);
            return;
        }
        g_state.vp = vp[0];
        g_state.vpScaledForDynCsm = false;
    }
    o_RSSetVP(ctx, n, vp);
}

static void EnsureHiZSRV(void* rtv) {
    if (!rtv || !g_device) return;
    ViewInfo vi{};
    if (!GetViewInfo(rtv, vi)) return;
    if (vi.w == 320 && vi.h == 200 && vi.fmt == DXGI_FORMAT_R32_FLOAT && vi.resource) {
        if (vi.resource != g_hizRes) {
            if (g_hizSRV) { g_hizSRV->Release(); g_hizSRV = nullptr; }
            D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
            sd.Format = DXGI_FORMAT_R32_FLOAT;
            sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
            sd.Texture2D.MostDetailedMip = vi.mipSlice;
            sd.Texture2D.MipLevels = 1;
            if (SUCCEEDED(g_device->CreateShaderResourceView((ID3D11Resource*)vi.resource, &sd, &g_hizSRV))) {
                g_hizRes = vi.resource;
                Logf("[OPT] Captured Hi-Z 320x200 R32F SRV=%p (res=%p mip=%u)\n", g_hizSRV, g_hizRes, vi.mipSlice);
            }
        }
        g_hizReady = (g_hizSRV != nullptr);
    }
}

static void EnsureStaticShadowBoundForPS(ID3D11DeviceContext* ctx) {
    if (!g_state.curPsNeedsStaticShadow || g_staticBoundForPS) return;
    SyncCachedStaticCascades();
    bool anyValid = g_staticShadowValid[0] || g_staticShadowValid[1] || g_staticShadowValid[2];
    if (!anyValid) {
        for (int c = 0; c < 3; ++c) g_staticCBData.uvRowU[c][3] = 0.0f;
        g_staticCBDirty = true;
    }
    UploadStaticShadowCB(ctx);
    o_PSSetCB(ctx, 13, 1, &g_staticShadowCB);
    o_PSSetSRV(ctx, 28, 3, g_staticShadowSRV);
    g_staticBoundForPS = true;
}

static void UnbindStaticShadowForPS(ID3D11DeviceContext* ctx) {
    if (!g_staticBoundForPS || !ctx) return;
    ID3D11Buffer* nullCB = nullptr;
    ID3D11ShaderResourceView* nullSRVs[3] = { nullptr, nullptr, nullptr };
    o_PSSetCB(ctx, 13, 1, &nullCB);
    o_PSSetSRV(ctx, 28, 3, nullSRVs);
    g_staticBoundForPS = false;
}

static void STDMETHODCALLTYPE hk_OMSetRT(ID3D11DeviceContext* ctx, UINT n, ID3D11RenderTargetView* const* rtvs, ID3D11DepthStencilView* dsv) {
    if (ctx == g_immCtx) {
        if (!g_seenFirstDrawThisFrame && g_profMode.load(std::memory_order_relaxed) == (int)ProfMode::BenchClean) {
            g_seenFirstDrawThisFrame = true;
            g_firstDrawMs = QpcNowMs();
        }
        g_state.curDsvIsSkippedCascade = false;
        g_state.curCascadeSlice = -1;

        if (n == 1 && rtvs && rtvs[0] && !dsv) {
            EnsureHiZSRV(rtvs[0]);
        }

        if (dsv) {
            ViewInfo dvi{};
            if (GetViewInfo(dsv, dvi)) {
                if (dvi.w == 4096 && dvi.h == 4096) UnbindStaticShadowForPS(ctx);
                if (dvi.resource == g_csmTexRes && dvi.firstArraySlice < 4) {
                    g_state.curCascadeSlice = (int)dvi.firstArraySlice;
                    if (g_opt.shadowCascadeCache && g_cascadeSkipThisFrame[dvi.firstArraySlice]) {
                        g_state.curDsvIsSkippedCascade = true;
                    }
                } else if (dvi.w == 4096 && dvi.h == 4096 && dvi.resource) {
                    for (int c = 0; c < 3; ++c) {
                        if (g_staticTilesFrozen[c] && dvi.resource == g_staticScratchRes[c]) {
                            g_state.curDsvIsSkippedCascade = true;
                            break;
                        }
                    }
                }
                if (g_opt.shadowUnbindDummyRTV && n == 1 && rtvs && rtvs[0]) {
                    ViewInfo rvi{};
                    if (GetViewInfo(rtvs[0], rvi) && rvi.w == 4096 && rvi.h == 4096 && rvi.fmt == DXGI_FORMAT_R8_UNORM &&
                        (dvi.w == 4096 || dvi.resource == g_csmTexRes) && dvi.fmt == DXGI_FORMAT_D16_UNORM) {
                        n = 0; rtvs = nullptr;
                        g_cnt.unboundShadowRTV++;
                    }
                }
            }
        }
        // Keep viewport synced if RSSetViewports was called BEFORE OMSetRenderTargets for 2048x2048 dynamic CSM!
        if (g_opt.dynShadowHalfRes && g_opt.directStaticShadow) {
            if (g_state.curCascadeSlice >= 0 && !g_state.vpScaledForDynCsm &&
                g_state.origVp.Width == 4096.0f && g_state.origVp.Height == 4096.0f) {
                D3D11_VIEWPORT scaled = g_state.origVp;
                scaled.TopLeftX *= 0.5f; scaled.TopLeftY *= 0.5f;
                scaled.Width = 2048.0f; scaled.Height = 2048.0f;
                g_state.vp = scaled;
                g_state.vpScaledForDynCsm = true;
                o_RSSetVP(ctx, 1, &scaled);
            } else if (g_state.curCascadeSlice < 0 && g_state.vpScaledForDynCsm) {
                g_state.vp = g_state.origVp;
                g_state.vpScaledForDynCsm = false;
                o_RSSetVP(ctx, 1, &g_state.origVp);
            }
        }
        for (UINT i = 0; i < 8; ++i) {
            g_state.rtvs[i] = (i < n && rtvs) ? rtvs[i] : nullptr;
        }
        g_state.numRtvs = n;
        g_state.dsv = dsv;
        if (g_ppSwapped && n > 0 && n <= 8 && rtvs) {
            bool needSwap = false;
            for (UINT i = 0; i < n; ++i) {
                if (rtvs[i] == g_ppRtvA || rtvs[i] == g_ppRtvB) { needSwap = true; break; }
            }
            if (needSwap) {
                ID3D11RenderTargetView* tmp[8];
                for (UINT i = 0; i < n; ++i) {
                    if (rtvs[i] == g_ppRtvA) tmp[i] = g_ppRtvB;
                    else if (rtvs[i] == g_ppRtvB) tmp[i] = g_ppRtvA;
                    else tmp[i] = rtvs[i];
                }
                o_OMSetRT(ctx, n, tmp, dsv);
                return;
            }
        }
    }
    o_OMSetRT(ctx, n, rtvs, dsv);
}

static void STDMETHODCALLTYPE hk_OMSetRTUAV(ID3D11DeviceContext* ctx, UINT n, ID3D11RenderTargetView* const* rtvs, ID3D11DepthStencilView* dsv, UINT us, UINT un, ID3D11UnorderedAccessView* const* uavs, const UINT* init) {
    if (ctx == g_immCtx && n != D3D11_KEEP_RENDER_TARGETS_AND_DEPTH_STENCIL) {
        g_state.curDsvIsSkippedCascade = false; g_state.curCascadeSlice = -1;
        for (UINT i = 0; i < 8; ++i) g_state.rtvs[i] = (i < n && rtvs) ? rtvs[i] : nullptr;
        g_state.numRtvs = n; g_state.dsv = dsv;
    }
    o_OMSetRTUAV(ctx, n, rtvs, dsv, us, un, uavs, init);
}

// Diagnostic: log any shader that reads g_csmTexRes at t16
static void CheckCsmReader(void* shaderPtr, char type, void* srv16) {
    if (!g_csmTexRes || !srv16 || !shaderPtr) return;
    ViewInfo vi{};
    if (GetViewInfo(srv16, vi) && vi.resource == g_csmTexRes) {
        uint64_t h = GetShaderHash(shaderPtr);
        if (h && g_csmReaderShaders.insert(h).second) {
            Logf("[OPT] Shader reading 4096x4096 CSM (t16): %cS_%016llx\n", type, (unsigned long long)h);
        }
    }
}

static void TagCopyEvent(int evIdx, ID3D11Resource* d, ID3D11Resource* s);

static inline void InvalidateTrackedCopiesOnDraw() {
    if (g_state.curCascadeSlice >= 0 && g_state.curCascadeSlice < 3) {
        g_cascadeHasDynDraws[g_state.curCascadeSlice] = true;
    }
}

static void STDMETHODCALLTYPE hk_Draw(ID3D11DeviceContext* ctx, UINT vc, UINT sv) {
    if (ctx == g_immCtx && g_state.curDsvIsSkippedCascade) { g_cnt.skippedShadowDraws++; return; }

    if (ctx == g_immCtx) {
        // Optimization: Bit-exact Sun-Shaft Behind-Camera / Off-Screen Skip!
        if (g_opt.sunShaftOpt) {
            if (g_state.ps == g_psSunShaftExtract && g_state.psCB[2]) {
                int sidx = RegisterSunShaftCB(g_state.psCB[2]);
                g_sunShaftEmpty = false;
                if (sidx >= 0 && g_sunShaftCBFrame[sidx] == g_frameNum) {
                    const float* s = g_sunShaftCBData[sidx];
                    float dx = s[0] - 0.5f, dy = s[1] - 0.5f;
                    bool empty = (s[5] < 0.0f) || (dx * dx + dy * dy >= 1.0f);
                    if (!g_loggedSunShaft) {
                        g_loggedSunShaft = true;
                        Logf("[OPT] SunShaft cb2=%p uv=(%.3f,%.3f) zDot=%.3f depthMin=%.2f lumTh=%.3f pow=%.2f -> empty=%d\n",
                             g_state.psCB[2], s[0], s[1], s[5], s[4], s[6], s[7], (int)empty);
                    }
                    if (empty) {
                        g_sunShaftEmpty = true;
                        g_cnt.sunShaftSkips++;
                        return;
                    }
                }
            } else if (g_state.ps == g_psSunShaftBlur && g_sunShaftEmpty) {
                g_cnt.sunShaftSkips++;
                return;
            } else if (g_state.ps == g_psSunShaftComposite && g_sunShaftEmpty &&
                       g_state.numRtvs == 1 && !g_state.dsv && g_state.rtvs[0] && g_state.psSRV[0]) {
                // Zero-Copy Ping-Pong Swap: skip the 0.173ms 1280x800 RGBA16F identity copy completely!
                ViewInfo rvi{}, svi{};
                if (GetViewInfo(g_state.rtvs[0], rvi) && GetViewInfo(g_state.psSRV[0], svi) &&
                    rvi.w == 1280 && rvi.h == 800 && rvi.fmt == DXGI_FORMAT_R16G16B16A16_FLOAT &&
                    svi.w == 1280 && svi.h == 800 && svi.fmt == DXGI_FORMAT_R16G16B16A16_FLOAT &&
                    rvi.resource && svi.resource && rvi.resource != svi.resource) {
                    if (g_ppResA != svi.resource || g_ppResB != rvi.resource) {
                        std::lock_guard<std::mutex> lk(g_resMtx);
                        auto irA = g_hdrResToRTV.find(svi.resource), irB = g_hdrResToRTV.find(rvi.resource);
                        auto isA = g_hdrResToSRV.find(svi.resource), isB = g_hdrResToSRV.find(rvi.resource);
                        if (irA != g_hdrResToRTV.end() && irB != g_hdrResToRTV.end() &&
                            isA != g_hdrResToSRV.end() && isB != g_hdrResToSRV.end()) {
                            g_ppResA = svi.resource; g_ppResB = rvi.resource;
                            g_ppRtvA = irA->second;  g_ppRtvB = irB->second;
                            g_ppSrvA = isA->second;  g_ppSrvB = isB->second;
                            Logf("[OPT] ZeroCopyPingPong armed for PS_60600d84: A=%p <-> B=%p\n", g_ppResA, g_ppResB);
                        }
                    }
                    if ((g_ppResA == svi.resource && g_ppResB == rvi.resource) ||
                        (g_ppResA == rvi.resource && g_ppResB == svi.resource)) {
                        g_ppSwapped = !g_ppSwapped;
                        g_sunShaftEmpty = false;
                        g_cnt.sunShaftSkips++;
                        return;
                    }
                }
            }
        }

        InvalidateTrackedCopiesOnDraw();

        // Optimization: Replace PS_43ef2bbbfec75696 (4096x4096:D16 oDepth copy, 2.68ms spike) with CopySubresourceRegion!
        if (g_opt.shadowTileCopyOpt && g_state.ps == g_psDepthCopy4K && g_state.dsv && g_state.psSRV[0]) {
            ViewInfo dvi{}, svi{};
            if (GetViewInfo(g_state.dsv, dvi) && GetViewInfo(g_state.psSRV[0], svi) &&
                dvi.w == 4096 && dvi.h == 4096 && svi.w == 4096 && svi.h == 4096 &&
                dvi.resource && svi.resource && dvi.resource != svi.resource &&
                (UINT)g_state.vp.Width == 4096 && (UINT)g_state.vp.Height == 4096) {
                UINT dstMips = 1, srcMips = 1;
                {
                    std::lock_guard<std::mutex> lk(g_resMtx);
                    if (g_textures.count(dvi.resource)) dstMips = std::max(1u, g_textures[dvi.resource].mips);
                    if (g_textures.count(svi.resource)) srcMips = std::max(1u, g_textures[svi.resource].mips);
                }
                UnbindStaticShadowForPS(ctx);
                UINT dstSub = D3D11CalcSubresource(dvi.mipSlice, dvi.firstArraySlice, dstMips);
                UINT srcSub = D3D11CalcSubresource(svi.mipSlice, svi.firstArraySlice, srcMips);
                // Auto-discover per-cascade 4096x4096 scratch resource and skip redundant re-copy when frozen!
                for (int c = 0; c < 3; ++c) {
                    if (dvi.resource == g_staticArrayRes[c]) {
                        if (g_staticScratchRes[c] != svi.resource) {
                            g_staticScratchRes[c] = svi.resource;
                            Logf("[OPT] Mapped static shadow scratch casc=%d: scratch=%p -> arr=%p\n", c, svi.resource, dvi.resource);
                        }
                        if (g_staticTilesFrozen[c]) {
                            g_cnt.tileCopySkips++;
                            return;
                        }
                        break;
                    }
                }
                g_cnt.tileCopyBlts++;
                if (g_logTileCopyCadence < 20 && g_frameNum > 1500) {
                    g_logTileCopyCadence++;
                    Logf("[OPT] TileCopy f=%llu dst=%p(sl=%u) src=%p(sl=%u)\n",
                         (unsigned long long)g_frameNum, dvi.resource, dvi.firstArraySlice, svi.resource, svi.firstArraySlice);
                }
                int ev = BeginGpuEvent(ctx, GpuEvent::Copy);
                TagCopyEvent(ev, (ID3D11Resource*)dvi.resource, (ID3D11Resource*)svi.resource);
                o_CopySubres(ctx, (ID3D11Resource*)dvi.resource, dstSub, 0, 0, 0, (ID3D11Resource*)svi.resource, srcSub, nullptr);
                EndGpuEvent(ctx, ev);
                return;
            }
        }

        // Optimization: Replace same-size opaque PS_1764a423decb28bd color copies with CopySubresourceRegion!
        if (g_opt.colorBlitCopyOpt && g_state.ps == g_psCopyBlit && g_state.numRtvs == 1 && !g_state.dsv &&
            g_state.rtvs[0] && g_state.psSRV[0] && g_state.vp.TopLeftX == 0.0f && g_state.vp.TopLeftY == 0.0f) {
            bool isOpaque = (g_state.blend == nullptr);
            if (!isOpaque) {
                std::lock_guard<std::mutex> lk(g_resMtx);
                auto it = g_blendOpaque.find(g_state.blend);
                if (it != g_blendOpaque.end()) isOpaque = it->second;
            }
            if (isOpaque) {
                ViewInfo rvi{}, svi{};
                if (GetViewInfo(g_state.rtvs[0], rvi) && GetViewInfo(g_state.psSRV[0], svi) &&
                    rvi.w == svi.w && rvi.h == svi.h && rvi.fmt == svi.fmt &&
                    rvi.w > 0 && (UINT)g_state.vp.Width == rvi.w && (UINT)g_state.vp.Height == rvi.h &&
                    rvi.resource && svi.resource && rvi.resource != svi.resource) {
                    UINT dstMips = 1, srcMips = 1, dstSamp = 1, srcSamp = 1;
                    {
                        std::lock_guard<std::mutex> lk(g_resMtx);
                        if (g_textures.count(rvi.resource)) { dstMips = std::max(1u, g_textures[rvi.resource].mips); dstSamp = g_textures[rvi.resource].samples; }
                        if (g_textures.count(svi.resource)) { srcMips = std::max(1u, g_textures[svi.resource].mips); srcSamp = g_textures[svi.resource].samples; }
                    }
                    if (dstSamp == 1 && srcSamp == 1) {
                        UINT dstSub = D3D11CalcSubresource(rvi.mipSlice, rvi.firstArraySlice, dstMips);
                        UINT srcSub = D3D11CalcSubresource(svi.mipSlice, svi.firstArraySlice, srcMips);
                        g_cnt.colorCopyBlts++;
                        int ev = BeginGpuEvent(ctx, GpuEvent::Copy);
                        o_CopySubres(ctx, (ID3D11Resource*)rvi.resource, dstSub, 0, 0, 0, (ID3D11Resource*)svi.resource, srcSub, nullptr);
                        EndGpuEvent(ctx, ev);
                        return;
                    }
                }
            }
        }

        // Direct Static Shadow Sampling: replace 50.3M-pixel PS_3c8dd3deb5f3846c reprojection with fast HTILE ClearDSV!
        if (g_opt.directStaticShadow && g_psDeferredShadowReplaced && g_state.ps == g_psShadowBake && g_state.curCascadeSlice >= 0 && g_state.curCascadeSlice < 3) {
            if (CaptureDirectStaticShadowCascade(g_state.curCascadeSlice, vc, sv) && g_state.dsv) {
                g_cnt.directStaticSkips++;
                int ev = BeginGpuEvent(ctx, GpuEvent::Clear);
                o_ClearDSV(ctx, (ID3D11DepthStencilView*)g_state.dsv, D3D11_CLEAR_DEPTH, g_shadowClearDepth, 0);
                EndGpuEvent(ctx, ev);
                return;
            }
        }

        EnsureStaticShadowBoundForPS(ctx);
    }

    // Bind static shadow maps (t17..t19) + CB (b3) for Direct Deferred Shadow PS_643115454acf9b48!
    bool boundDirectStatic = false;
    ID3D11Buffer* savedCB3 = nullptr;
    ID3D11ShaderResourceView* savedSRV17[3] = {};
    if (ctx == g_immCtx && g_state.ps == g_psDeferredShadow) {
        // Auto-detect shadow clear depth from s13 ComparisonFunc!
        if (!g_shadowClearDetected && g_state.psSamplers[13]) {
            std::lock_guard<std::mutex> lk(g_resMtx);
            auto it = g_samplerCmpFunc.find(g_state.psSamplers[13]);
            if (it != g_samplerCmpFunc.end()) {
                D3D11_COMPARISON_FUNC fn = it->second;
                g_shadowClearDepth = (fn == D3D11_COMPARISON_GREATER || fn == D3D11_COMPARISON_GREATER_EQUAL) ? 0.0f : 1.0f;
                g_shadowClearDetected = true;
                Logf("[OPT] Detected shadow s13 cmpFunc=%d -> g_shadowClearDepth=%.1f\n", (int)fn, g_shadowClearDepth);
            }
        }
        if (g_opt.directStaticShadow && g_psDeferredShadowReplaced) {
            SyncCachedStaticCascades();
            bool anyValid = g_staticShadowValid[0] || g_staticShadowValid[1] || g_staticShadowValid[2];
            if (!anyValid) {
                for (int c = 0; c < 3; ++c) g_staticCBData.uvRowU[c][3] = 0.0f;
                g_staticCBDirty = true;
            }
            UploadStaticShadowCB(ctx);
            savedCB3 = (ID3D11Buffer*)g_state.psCB[3];
            for (int c = 0; c < 3; ++c) savedSRV17[c] = (ID3D11ShaderResourceView*)g_state.psSRV[17 + c];
            o_PSSetCB(ctx, 3, 1, &g_staticShadowCB);
            o_PSSetSRV(ctx, 17, 3, g_staticShadowSRV);
            boundDirectStatic = true;
        }
    }

    // Point sampler fallback if PS_3c8dd3deb5f3846c still runs (e.g. frame 1 discovery or disabled)
    ID3D11SamplerState* savedSamp = nullptr;
    bool swappedSamp = false;
    if (ctx == g_immCtx && g_opt.shadowBakePointSampler && g_state.ps == g_psShadowBake) {
        if (!g_pointSampler && g_device) {
            D3D11_SAMPLER_DESC sd{};
            sd.Filter = D3D11_FILTER_MIN_MAG_MIP_POINT;
            sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
            sd.MaxLOD = D3D11_FLOAT32_MAX;
            o_CreateSamplerState(g_device, &sd, &g_pointSampler);
        }
        if (g_pointSampler) {
            savedSamp = (ID3D11SamplerState*)g_state.psSamplers[0];
            o_PSSetSamplers(ctx, 0, 1, &g_pointSampler);
            swappedSamp = true;
        }
    }

    // Bind 1x1 black dummy SRV to t1 on PS_60600d846e2c0997 when sun-shafts were skipped (avoids stale temp buffer!)
    bool boundBlackSunShaft = false;
    ID3D11ShaderResourceView* savedSRV1 = nullptr;
    if (ctx == g_immCtx && g_opt.sunShaftOpt && g_sunShaftEmpty && g_state.ps == g_psSunShaftComposite) {
        ID3D11ShaderResourceView* blk = EnsureBlack1x1SRV();
        if (blk) {
            savedSRV1 = (ID3D11ShaderResourceView*)g_state.psSRV[1];
            o_PSSetSRV(ctx, 1, 1, &blk);
            boundBlackSunShaft = true;
        }
        g_sunShaftEmpty = false;
    }

    g_cnt.draws++;
    int ev = BeginGpuEvent(ctx, GpuEvent::Draw);
    o_Draw(ctx, vc, sv);
    EndGpuEvent(ctx, ev);

    if (boundBlackSunShaft) o_PSSetSRV(ctx, 1, 1, &savedSRV1);
    if (swappedSamp) o_PSSetSamplers(ctx, 0, 1, &savedSamp);
    if (boundDirectStatic) {
        o_PSSetCB(ctx, 3, 1, &savedCB3);
        o_PSSetSRV(ctx, 17, 3, savedSRV17);
    }
}

static void STDMETHODCALLTYPE hk_DrawIndexed(ID3D11DeviceContext* ctx, UINT ic, UINT si, INT bv) {
    if (ctx == g_immCtx && g_state.curDsvIsSkippedCascade) { g_cnt.skippedShadowDraws++; return; }
    if (ctx == g_immCtx) {
        InvalidateTrackedCopiesOnDraw();
        EnsureStaticShadowBoundForPS(ctx);
    }
    g_cnt.draws++;
    int ev = BeginGpuEvent(ctx, GpuEvent::Draw);
    o_DrawIndexed(ctx, ic, si, bv);
    EndGpuEvent(ctx, ev);
}
static void STDMETHODCALLTYPE hk_DrawIndexedInstanced(ID3D11DeviceContext* ctx, UINT ic, UINT instc, UINT si, INT bv, UINT sil) {
    if (ctx == g_immCtx && g_state.curDsvIsSkippedCascade) { g_cnt.skippedShadowDraws++; return; }
    if (ctx == g_immCtx) {
        InvalidateTrackedCopiesOnDraw();
        EnsureStaticShadowBoundForPS(ctx);
    }
    g_cnt.draws++;
    int ev = BeginGpuEvent(ctx, GpuEvent::Draw);
    o_DrawIndexedInstanced(ctx, ic, instc, si, bv, sil);
    EndGpuEvent(ctx, ev);
}
static void STDMETHODCALLTYPE hk_DrawInstanced(ID3D11DeviceContext* ctx, UINT vc, UINT instc, UINT sv, UINT sil) {
    if (ctx == g_immCtx && g_state.curDsvIsSkippedCascade) { g_cnt.skippedShadowDraws++; return; }
    if (ctx == g_immCtx) {
        InvalidateTrackedCopiesOnDraw();
        EnsureStaticShadowBoundForPS(ctx);
    }
    g_cnt.draws++;
    int ev = BeginGpuEvent(ctx, GpuEvent::Draw);
    o_DrawInstanced(ctx, vc, instc, sv, sil);
    EndGpuEvent(ctx, ev);
}
static void STDMETHODCALLTYPE hk_DrawIndexedInstancedIndirect(ID3D11DeviceContext* ctx, ID3D11Buffer* buf, UINT off) {
    if (ctx == g_immCtx && g_state.curDsvIsSkippedCascade) { g_cnt.skippedShadowDraws++; return; }
    if (ctx == g_immCtx) InvalidateTrackedCopiesOnDraw();
    g_cnt.draws++;
    int ev = BeginGpuEvent(ctx, GpuEvent::Draw);
    o_DrawIndexedInstancedIndirect(ctx, buf, off);
    EndGpuEvent(ctx, ev);
}
static void STDMETHODCALLTYPE hk_DrawInstancedIndirect(ID3D11DeviceContext* ctx, ID3D11Buffer* buf, UINT off) {
    if (ctx == g_immCtx && g_state.curDsvIsSkippedCascade) { g_cnt.skippedShadowDraws++; return; }
    if (ctx == g_immCtx) InvalidateTrackedCopiesOnDraw();
    g_cnt.draws++;
    int ev = BeginGpuEvent(ctx, GpuEvent::Draw);
    o_DrawInstancedIndirect(ctx, buf, off);
    EndGpuEvent(ctx, ev);
}

static void STDMETHODCALLTYPE hk_Dispatch(ID3D11DeviceContext* ctx, UINT x, UINT y, UINT z) {
    bool boundHiZ = false;
    bool boundStaticCS = false;
    ID3D11Buffer* savedCSCB3 = nullptr;
    ID3D11ShaderResourceView* savedCSSRV17[3] = {};

    if (ctx == g_immCtx) {
        if (g_state.cs == g_csVolFogInject) {
            if (g_state.csCB[0] && g_state.csCB[0] != g_cbScenePtr) { g_cbScenePtr = g_state.csCB[0]; RegisterWatchBuf(g_cbScenePtr, 1); }
            if (g_state.csCB[7] && g_state.csCB[7] != g_cbVolFogPtr) { g_cbVolFogPtr = g_state.csCB[7]; RegisterWatchBuf(g_cbVolFogPtr, 2); }
            if (g_opt.volFogInjectHiZ && g_csVolFogInjectReplaced) {
                ViewInfo uvi{};
                if (GetViewInfo(g_state.csUAV[0], uvi) && uvi.w > 0 && uvi.h > 0 && uvi.d > 0) {
                    x = (uvi.w + 7) / 8;
                    y = (uvi.h + 7) / 8;
                    z = 4; // 4 Z-chunks (64 slices/thread) -> 64x fewer threadgroups!
                }
                ID3D11ShaderResourceView* hiz = g_hizReady ? g_hizSRV : nullptr;
                o_CSSetSRV(ctx, 4, 1, &hiz);
                boundHiZ = true;

                // Bind Direct Static Shadow CB (b3) & SRVs (t17..t19) for VolFog injection too!
                SyncCachedStaticCascades();
                bool anyValid = g_staticShadowValid[0] || g_staticShadowValid[1] || g_staticShadowValid[2];
                if (!anyValid) {
                    for (int c = 0; c < 3; ++c) g_staticCBData.uvRowU[c][3] = 0.0f;
                    g_staticCBDirty = true;
                }
                UploadStaticShadowCB(ctx);
                savedCSCB3 = (ID3D11Buffer*)g_state.csCB[3];
                for (int c = 0; c < 3; ++c) savedCSSRV17[c] = (ID3D11ShaderResourceView*)g_state.csSRV[17 + c];
                o_CSSetCB(ctx, 3, 1, &g_staticShadowCB);
                o_CSSetSRV(ctx, 17, 3, g_staticShadowSRV);
                boundStaticCS = true;
            }
        } else if (g_state.cs == g_csVolFogScatter) {
            if (g_opt.volFogScatterHiZ && g_csVolFogScatterReplaced) {
                ViewInfo uvi{};
                if (GetViewInfo(g_state.csUAV[0], uvi) && uvi.w > 0 && uvi.h > 0) {
                    x = (uvi.w + 7) / 8;
                    y = (uvi.h + 7) / 8;
                    z = 1;
                }
                ID3D11ShaderResourceView* hiz = g_hizReady ? g_hizSRV : nullptr;
                o_CSSetSRV(ctx, 4, 1, &hiz);
                boundHiZ = true;
            }
        }
    }

    g_cnt.dispatches++;
    int ev = BeginGpuEvent(ctx, GpuEvent::Dispatch, x, y, z);
    o_Dispatch(ctx, x, y, z);
    EndGpuEvent(ctx, ev);

    if (boundHiZ) {
        ID3D11ShaderResourceView* nullSrv = nullptr;
        o_CSSetSRV(ctx, 4, 1, &nullSrv);
    }
    if (boundStaticCS) {
        o_CSSetCB(ctx, 3, 1, &savedCSCB3);
        o_CSSetSRV(ctx, 17, 3, savedCSSRV17);
    }
}

static void STDMETHODCALLTYPE hk_DispatchIndirect(ID3D11DeviceContext* ctx, ID3D11Buffer* buf, UINT off) {
    g_cnt.dispatches++;
    int ev = BeginGpuEvent(ctx, GpuEvent::Dispatch);
    o_DispatchIndirect(ctx, buf, off);
    EndGpuEvent(ctx, ev);
}

struct MappedSparseSlot { ID3D11Resource* res; int idx; uint8_t* ptr; };
static MappedSparseSlot g_mappedSparse[8] = {};
static int g_mappedSparseCount = 0;

static HRESULT STDMETHODCALLTYPE hk_Map(ID3D11DeviceContext* ctx, ID3D11Resource* res, UINT sr, D3D11_MAP mt, UINT mf, D3D11_MAPPED_SUBRESOURCE* mr) {
    if (res && mr) {
        int si = cpu_opt::FindSparseBuf(res);
        if (si >= 0) {
            size_t sz = 0;
            uint8_t* scratch = cpu_opt::GetSparseFallback(si, &sz);
            if (scratch) {
                if (!cpu_opt::g_sparseBufs[si].directMapWarned) {
                    cpu_opt::g_sparseBufs[si].directMapWarned = true;
                    Logf("[OPT] WARN: Direct Map on SparseBuf %p (sz=%zu, mt=%d) -> using fallback scratch\n", res, sz, (int)mt);
                }
                mr->pData = scratch;
                mr->RowPitch = (UINT)sz;
                mr->DepthPitch = (UINT)sz;
                if (g_mappedSparseCount < 8) g_mappedSparse[g_mappedSparseCount++] = { res, si, scratch };
                return S_OK;
            }
        }
    }
    bool prof = (ctx == g_immCtx && g_profMode.load(std::memory_order_relaxed) == (int)ProfMode::BenchClean);
    double t0 = prof ? QpcNowMs() : 0.0;
    HRESULT hr = o_Map(ctx, res, sr, mt, mf, mr);
    if (prof) {
        double dt = QpcNowMs() - t0;
        g_cpuStall.mapMs += dt; g_cpuStall.mapCalls++;
        if (mt == D3D11_MAP_READ || mt == D3D11_MAP_READ_WRITE) { g_cpuStall.mapReadMs += dt; g_cpuStall.mapReadCalls++; }
    }
    if (SUCCEEDED(hr) && ctx == g_immCtx && mr && mr->pData &&
        (mt == D3D11_MAP_WRITE_DISCARD || mt == D3D11_MAP_WRITE_NO_OVERWRITE || mt == D3D11_MAP_WRITE)) {
        int wi = FindWatchBuf(res);
        if (wi >= 0 && g_watchBufs[wi].bw > 0) {
            int slot = -1;
            for (int i = 0; i < g_mappedWatchCount; ++i) {
                if (g_mappedWatch[i].res == res) { slot = i; break; }
            }
            if (slot < 0 && g_mappedWatchCount < 8) slot = g_mappedWatchCount++;
            if (slot >= 0) g_mappedWatch[slot] = { res, mr->pData, g_watchBufs[wi].bw, g_watchBufs[wi].kind };
        }
    }
    return hr;
}

static HRESULT STDMETHODCALLTYPE hk_GetData(ID3D11DeviceContext* ctx, ID3D11Asynchronous* async, void* data, UINT sz, UINT fl) {
    bool prof = (ctx == g_immCtx && g_profMode.load(std::memory_order_relaxed) == (int)ProfMode::BenchClean);
    double t0 = prof ? QpcNowMs() : 0.0;
    HRESULT hr = o_GetData(ctx, async, data, sz, fl);
    if (prof) { g_cpuStall.getDataMs += (QpcNowMs() - t0); g_cpuStall.getDataCalls++; }
    return hr;
}
static void STDMETHODCALLTYPE hk_Flush(ID3D11DeviceContext* ctx) {
    bool prof = (ctx == g_immCtx && g_profMode.load(std::memory_order_relaxed) == (int)ProfMode::BenchClean);
    double t0 = prof ? QpcNowMs() : 0.0;
    o_Flush(ctx);
    if (prof) { g_cpuStall.flushMs += (QpcNowMs() - t0); g_cpuStall.flushCalls++; }
}

static void MirrorOrPatchBuffer(void* res, void* pData, UINT bw, uint8_t kind) {
    if (!pData || bw == 0) return;
    if (kind & 8) {
        for (int i = 0; i < g_sunShaftCBCount; ++i) {
            if (g_sunShaftCBs[i] == res && bw >= 32) {
                memcpy(g_sunShaftCBData[i], pData, 32);
                g_sunShaftCBFrame[i] = g_frameNum;
                break;
            }
        }
    }
    if (kind & 4) {
        size_t copySz = std::min<size_t>(bw, 4096);
        auto& vec = g_bufShadows[res];
        vec.resize(copySz);
        memcpy(vec.data(), pData, copySz);
    }
    float* fv = (float*)pData;
    if ((kind & 1) && res == g_cbScenePtr && bw >= 74 * 16) {
        if (!g_loggedCBs) {
            Logf("[OPT] cb_scene (bw=%u): cb0[49]=(%.3f,%.3f,%.3f,%.3f) cb0[57]=(%.2f,%.2f,%.2f,%.4f) csmCnt=%u\n",
                 bw, fv[49*4], fv[49*4+1], fv[49*4+2], fv[49*4+3],
                 fv[57*4], fv[57*4+1], fv[57*4+2], fv[57*4+3], *(uint32_t*)&fv[27*4+3]);
        }
        // Track camera position & sun rotation for instant StaticTileChurnFix unfreeze on movement/sun change!
        g_curCamPos[0] = fv[4*4+3]; g_curCamPos[1] = fv[5*4+3]; g_curCamPos[2] = fv[6*4+3];
        g_curSunDir[0] = fv[58*4+0]; g_curSunDir[1] = fv[58*4+1]; g_curSunDir[2] = fv[58*4+2];
        g_hasCamSun = true;
        for (int c = 0; c < 3; ++c) {
            if (g_staticTilesFrozen[c]) {
                float dSun = fabsf(g_curSunDir[0] - g_staticAnchorSun[c][0]) +
                             fabsf(g_curSunDir[1] - g_staticAnchorSun[c][1]) +
                             fabsf(g_curSunDir[2] - g_staticAnchorSun[c][2]);
                float dx = g_curCamPos[0] - g_staticAnchorPos[c][0];
                float dy = g_curCamPos[1] - g_staticAnchorPos[c][1];
                float dz = g_curCamPos[2] - g_staticAnchorPos[c][2];
                float maxMove = (c == 0) ? 2.5f : ((c == 1) ? 12.0f : 40.0f);
                if (dSun > 1e-4f || (dx*dx + dy*dy + dz*dz) > maxMove * maxMove) {
                    g_staticTilesFrozen[c] = false;
                    g_staticStableFrames[c] = 0;
                    for (int j = 0; j < 3; ++j) {
                        g_staticAnchorPos[c][j] = g_curCamPos[j];
                        g_staticAnchorSun[c][j] = g_curSunDir[j];
                    }
                }
            }
        }
        if (g_opt.shadowCascadeCache) {
            for (int c = 1; c < 3; ++c) {
                float* mat = &fv[(58 + c * 4) * 4];
                if (!g_cascadeSkipThisFrame[c] || !g_cascadeHasCachedMat[c]) {
                    memcpy(g_cascadeCachedMat[c], mat, 16 * sizeof(float));
                    g_cascadeHasCachedMat[c] = true;
                } else {
                    memcpy(mat, g_cascadeCachedMat[c], 16 * sizeof(float));
                }
            }
        }
    } else if (res == g_cbVolFogPtr && bw >= 6 * 16 && !g_loggedCBs) {
        Logf("[OPT] cb_volume_fog (bw=%u): cb7[0]=(%.4f,%.4f,%.4f,%.4f) cb7[1]=(%.4f,%.4f,%.4f,shapes=%u) cb7[3]=(%.4f,%.4f,blend=%.4f,alpha=%.4f)\n",
             bw, fv[0], fv[1], fv[2], fv[3], fv[4], fv[5], fv[6], *(uint32_t*)&fv[7], fv[12], fv[13], fv[14], fv[15]);
        g_loggedCBs = true;
    }
}

static void STDMETHODCALLTYPE hk_Unmap(ID3D11DeviceContext* ctx, ID3D11Resource* res, UINT sr) {
    if (g_mappedSparseCount > 0) {
        for (int i = 0; i < g_mappedSparseCount; ++i) {
            if (g_mappedSparse[i].res == res) {
                int si = g_mappedSparse[i].idx;
                uint8_t* ptr = g_mappedSparse[i].ptr;
                g_mappedSparse[i] = g_mappedSparse[--g_mappedSparseCount];
                o_UpdateSubres(ctx, res, sr, nullptr, ptr, 0, 0);
                cpu_opt::SyncSparsePrevCopy(si, ptr);
                return;
            }
        }
    }
    if (ctx == g_immCtx && g_mappedWatchCount > 0) {
        for (int i = 0; i < g_mappedWatchCount; ++i) {
            if (g_mappedWatch[i].res == res) {
                MirrorOrPatchBuffer(res, g_mappedWatch[i].pData, g_mappedWatch[i].byteWidth, g_mappedWatch[i].kind);
                g_mappedWatch[i] = g_mappedWatch[--g_mappedWatchCount];
                break;
            }
        }
    }
    o_Unmap(ctx, res, sr);
}

static void STDMETHODCALLTYPE hk_UpdateSubres(ID3D11DeviceContext* ctx, ID3D11Resource* d, UINT ds, const D3D11_BOX* b, const void* sd, UINT srp, UINT sdp) {
    if (ctx == g_immCtx && sd && !b) {
        int wi = FindWatchBuf(d);
        if (wi >= 0 && g_watchBufs[wi].bw > 0) {
            UINT bw = g_watchBufs[wi].bw;
            uint8_t kind = g_watchBufs[wi].kind;
            if ((kind & 1) && d == g_cbScenePtr && bw >= 74 * 16 && g_opt.shadowCascadeCache) {
                std::vector<uint8_t> tmp(bw);
                memcpy(tmp.data(), sd, bw);
                MirrorOrPatchBuffer(d, tmp.data(), bw, kind);
                o_UpdateSubres(ctx, d, ds, b, tmp.data(), srp, sdp);
                return;
            }
            MirrorOrPatchBuffer(d, (void*)sd, bw, kind);
        }
    }
    o_UpdateSubres(ctx, d, ds, b, sd, srp, sdp);
}

static void TagCopyEvent(int evIdx, ID3D11Resource* d, ID3D11Resource* s) {
    if (evIdx < 0) return;
    QueryFrame& qf = g_qframes[g_qWriteIdx];
    if (evIdx >= (int)qf.events.size()) return;
    auto& ev = qf.events[evIdx];
    ev.dsvW = ev.dsvH = 0; ev.dsvRes = nullptr;
    ev.rtvRes = d; ev.srv0Res = s;
    std::lock_guard<std::mutex> lk(g_resMtx);
    auto itd = g_textures.find(d);
    if (itd != g_textures.end()) { ev.rtvW = itd->second.w; ev.rtvH = itd->second.h; ev.rtvFmt = itd->second.fmt; }
    else { ev.rtvW = ev.rtvH = 0; ev.rtvFmt = DXGI_FORMAT_UNKNOWN; }
    auto its = g_textures.find(s);
    if (its != g_textures.end()) { ev.srv0W = its->second.w; ev.srv0H = its->second.h; ev.srv0Fmt = its->second.fmt; }
    else { ev.srv0W = ev.srv0H = 0; ev.srv0Fmt = DXGI_FORMAT_UNKNOWN; }
}
static void STDMETHODCALLTYPE hk_CopySubres(ID3D11DeviceContext* ctx, ID3D11Resource* d, UINT ds, UINT dx, UINT dy, UINT dz, ID3D11Resource* s, UINT ss, const D3D11_BOX* b) {
    if (ctx == g_immCtx && g_ppSwapped) {
        if (d == g_ppResA) d = (ID3D11Resource*)g_ppResB; else if (d == g_ppResB) d = (ID3D11Resource*)g_ppResA;
        if (s == g_ppResA) s = (ID3D11Resource*)g_ppResB; else if (s == g_ppResB) s = (ID3D11Resource*)g_ppResA;
    }
    g_cnt.copies++; int ev = BeginGpuEvent(ctx, GpuEvent::Copy); TagCopyEvent(ev, d, s); o_CopySubres(ctx, d, ds, dx, dy, dz, s, ss, b); EndGpuEvent(ctx, ev);
}
static void STDMETHODCALLTYPE hk_CopyRes(ID3D11DeviceContext* ctx, ID3D11Resource* d, ID3D11Resource* s) {
    if (ctx == g_immCtx && g_ppSwapped) {
        if (d == g_ppResA) d = (ID3D11Resource*)g_ppResB; else if (d == g_ppResB) d = (ID3D11Resource*)g_ppResA;
        if (s == g_ppResA) s = (ID3D11Resource*)g_ppResB; else if (s == g_ppResB) s = (ID3D11Resource*)g_ppResA;
    }
    g_cnt.copies++; int ev = BeginGpuEvent(ctx, GpuEvent::Copy); TagCopyEvent(ev, d, s); o_CopyRes(ctx, d, s); EndGpuEvent(ctx, ev);
}
static void STDMETHODCALLTYPE hk_ClearRTV(ID3D11DeviceContext* ctx, ID3D11RenderTargetView* v, const FLOAT c[4]) {
    if (ctx == g_immCtx && v && g_opt.shadowUnbindDummyRTV) {
        ViewInfo vi{};
        if (GetViewInfo(v, vi)) {
            if (vi.w == 4096 && vi.h == 4096 && vi.fmt == DXGI_FORMAT_R8_UNORM) return;
        }
    }
    g_cnt.clearsRTV++; int ev = BeginGpuEvent(ctx, GpuEvent::Clear); o_ClearRTV(ctx, v, c); EndGpuEvent(ctx, ev);
}
static void STDMETHODCALLTYPE hk_ClearDSV(ID3D11DeviceContext* ctx, ID3D11DepthStencilView* v, UINT f, FLOAT d, UINT8 s) {
    if (ctx == g_immCtx && v) {
        ViewInfo vi{};
        if (GetViewInfo(v, vi)) {
            if (vi.w == 4096 && vi.h == 4096 && vi.fmt == DXGI_FORMAT_D16_UNORM && !g_shadowClearDetected) {
                g_shadowClearDepth = d;
                g_shadowClearDetected = true;
                Logf("[OPT] Detected 4096x4096 D16 ClearDSV depth=%.3f (res=%p sl=%u)\n", d, vi.resource, vi.firstArraySlice);
            }
            if (g_opt.shadowCascadeCache && vi.resource == g_csmTexRes && vi.firstArraySlice < 4 && g_cascadeSkipThisFrame[vi.firstArraySlice]) return;
            if (vi.w == 4096 && vi.h == 4096 && vi.resource) {
                for (int c = 0; c < 3; ++c) {
                    if (g_staticTilesFrozen[c] && vi.resource == g_staticScratchRes[c]) return;
                }
            }
        }
    }
    g_cnt.clearsDSV++; int ev = BeginGpuEvent(ctx, GpuEvent::Clear); o_ClearDSV(ctx, v, f, d, s); EndGpuEvent(ctx, ev);
}
static void STDMETHODCALLTYPE hk_GenMips(ID3D11DeviceContext* ctx, ID3D11ShaderResourceView* v) {
    int ev = BeginGpuEvent(ctx, GpuEvent::GenMips); o_GenMips(ctx, v); EndGpuEvent(ctx, ev);
}
static void STDMETHODCALLTYPE hk_ResolveSubres(ID3D11DeviceContext* ctx, ID3D11Resource* d, UINT ds, ID3D11Resource* s, UINT ss, DXGI_FORMAT fmt) {
    int ev = BeginGpuEvent(ctx, GpuEvent::Resolve); o_ResolveSubres(ctx, d, ds, s, ss, fmt); EndGpuEvent(ctx, ev);
}

// ============================================================================
// SwapChain Present Hook + Command Control
// ============================================================================

static double g_lastPresentExit = 0.0, g_lastPresentEnter = 0.0;
static double g_liveAccumMs = 0.0, g_liveCpuMs = 0.0;
static int g_liveCount = 0;

static DWORD WINAPI CpuSamplerThread(LPVOID) {
    DWORD tids[2] = { g_mainTid, cpu_opt::g_parTid.load(std::memory_order_relaxed) };
    const char* names[2] = { "MAIN_THREAD", "PARALLEL_UPDATE_THREAD" };
    uintptr_t exeBase = (uintptr_t)GetModuleHandleA(nullptr);
    uintptr_t optBase = 0;
    GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                       (LPCSTR)&CpuSamplerThread, (HMODULE*)&optBase);
    FILE* f = fopen("Z:\\tmp\\sora_cpu_sample.txt", "w");
    if (!f) return 0;
    fprintf(f, "exeBase=0x%llx optBase=0x%llx mainTid=%lu parTid=%lu\n\n",
            (unsigned long long)exeBase, (unsigned long long)optBase, (unsigned long)tids[0], (unsigned long)tids[1]);
    for (int t = 0; t < 2; ++t) {
        if (!tids[t]) continue;
        HANDLE h = OpenThread(THREAD_GET_CONTEXT | THREAD_SUSPEND_RESUME, FALSE, tids[t]);
        if (!h) { fprintf(f, "=== %s: OpenThread failed ===\n", names[t]); continue; }
        std::unordered_map<uint64_t, uint32_t> buckets, mods;
        int total = 0;
        for (int s = 0; s < 1500; ++s) {
            if (SuspendThread(h) != (DWORD)-1) {
                CONTEXT ctx{}; ctx.ContextFlags = CONTEXT_CONTROL;
                if (GetThreadContext(h, &ctx)) {
                    uint64_t rip = ctx.Rip;
                    total++;
                    if (rip >= exeBase && rip < exeBase + 0xB00000ULL) {
                        uint64_t rva = (rip - exeBase) & ~0x3FULL;
                        buckets[rva]++;
                    } else if (optBase && rip >= optBase && rip < optBase + 0x400000ULL) {
                        uint64_t rva = 0x10000000ULL | ((rip - optBase) & ~0x3FULL);
                        buckets[rva]++;
                    } else {
                        mods[rip & ~0xFFFFULL]++;
                    }
                }
                ResumeThread(h);
            }
            Sleep(1);
        }
        CloseHandle(h);
        std::vector<std::pair<uint64_t, uint32_t>> bv(buckets.begin(), buckets.end());
        std::sort(bv.begin(), bv.end(), [](auto& a, auto& b){ return a.second > b.second; });
        uint32_t extSum = 0; for (auto& kv : mods) extSum += kv.second;
        fprintf(f, "=== %s (%d samples, external/kernel/dll=%u [%.1f%%]) ===\n",
                names[t], total, extSum, total ? 100.0 * extSum / total : 0.0);
        for (size_t i = 0; i < std::min<size_t>(bv.size(), 35); ++i) {
            bool isOpt = (bv[i].first & 0x10000000ULL) != 0;
            uint64_t rva = bv[i].first & 0xFFFFFFFULL;
            fprintf(f, "  %5.1f%% (%4u)  %s+0x%06llx\n",
                    100.0 * bv[i].second / std::max(1, total), bv[i].second,
                    isOpt ? "d3d11_opt" : "sora_1st", (unsigned long long)rva);
        }
        fprintf(f, "\n");
    }
    fclose(f);
    Logf("[OPT] Wrote CPU PC sample profile to Z:\\tmp\\sora_cpu_sample.txt\n");
    return 0;
}

static void PollCommandFile(IDXGISwapChain* sc) {
    FILE* f = fopen("Z:\\tmp\\sora_prof_cmd.txt", "r");
    if (!f) return;
    char line[256] = {0};
    if (fgets(line, sizeof(line), f)) {
        fclose(f);
        DeleteFileA("Z:\\tmp\\sora_prof_cmd.txt");
        size_t l = strlen(line);
        while (l > 0 && (line[l-1] == '\n' || line[l-1] == '\r' || line[l-1] == ' ')) line[--l] = 0;
        Logf("[OPT] Cmd: '%s'\n", line);
        if (strcmp(line, "sample") == 0) {
            HANDLE th = CreateThread(nullptr, 0, CpuSamplerThread, nullptr, 0, nullptr);
            if (th) CloseHandle(th);
        } else if (strncmp(line, "capture", 7) == 0) {
            g_captureTag = (line[7] == ' ' && line[8]) ? (line + 8) : "opt";
            g_benchFrames.clear(); g_benchFrames.reserve(BENCH_FRAME_TARGET);
            g_deepReport = DeepReport{}; g_deepFramesRecorded = 0;
            g_cpuStall = CpuStallStats{};
            cpu_opt::ResetPhaseProf();
            g_profMode.store((int)ProfMode::BenchClean);
        } else if (strncmp(line, "screenshot", 10) == 0) {
            SaveScreenshot(sc, (line[10] == ' ' && line[11]) ? (line + 11) : "shot");
        } else if (strncmp(line, "pad ", 4) == 0) {
            const char* btn = line + 4; uint16_t mask = 0; int16_t rx = 0, ly = 0; int frames = 10;
            if (strcmp(btn, "A") == 0) mask = XINPUT_GAMEPAD_A;
            else if (strcmp(btn, "B") == 0) mask = XINPUT_GAMEPAD_B;
            else if (strcmp(btn, "UP") == 0) mask = XINPUT_GAMEPAD_DPAD_UP;
            else if (strcmp(btn, "DOWN") == 0) mask = XINPUT_GAMEPAD_DPAD_DOWN;
            else if (strcmp(btn, "PAN") == 0) { rx = 14000; frames = 400; }
            else if (strcmp(btn, "WALK") == 0) { ly = 30000; frames = 250; }
            else if (strcmp(btn, "WALKPAN") == 0) { rx = 12000; ly = 28000; frames = 400; }
            g_padButtons.store(mask); g_padRX.store(rx); g_padLY.store(ly); g_padHoldFrames.store(frames);
        } else if (strcmp(line, "quit") == 0) {
            TerminateProcess(GetCurrentProcess(), 0);
        }
    } else fclose(f);
}

static HRESULT STDMETHODCALLTYPE hk_Present(IDXGISwapChain* sc, UINT syncInterval, UINT flags) {
    g_swapChain = sc;
    g_mainTid = GetCurrentThreadId();
    double nowEnter = QpcNowMs();
    double cpuMs = (g_lastPresentExit > 0.0) ? (nowEnter - g_lastPresentExit) : 0.0;
    if (g_profMode.load(std::memory_order_relaxed) == (int)ProfMode::BenchClean && g_lastPresentExit > 0.0 && g_seenFirstDrawThisFrame) {
        g_cpuStall.preDrawMs += (g_firstDrawMs - g_lastPresentExit);
        g_cpuStall.renderMs += (nowEnter - g_firstDrawMs);
        g_cpuStall.frames++;
    }
    g_seenFirstDrawThisFrame = false;

    int mode = g_profMode.load(std::memory_order_relaxed);
    if (mode == (int)ProfMode::DeepGPU && g_immCtx && g_queriesInited) {
        QueryFrame& qf = g_qframes[g_qWriteIdx];
        if (qf.active) {
            g_immCtx->End(qf.frameEnd);
            g_immCtx->End(qf.disjoint);
            qf.active = false; qf.pending = true;
            g_lastDeepCnt = g_cnt;
            g_deepFramesRecorded++;
            g_qWriteIdx = (g_qWriteIdx + 1) % QUERY_RING;
        }
    }

    cpu_opt::NotifyPresentEnter();
    HRESULT hr = o_Present(sc, syncInterval, flags);
    cpu_opt::NotifyPresentExit();

    double nowExit = QpcNowMs();
    double presentMs = nowExit - nowEnter;
    double totalMs = (g_lastPresentEnter > 0.0) ? (nowEnter - g_lastPresentEnter) : 0.0;
    g_lastPresentEnter = nowEnter; g_lastPresentExit = nowExit;
    g_frameNum++;

    // Reset per-frame state cleanly (no stale SRVs across map loads!)
    UnbindStaticShadowForPS(g_immCtx);
    g_sunShaftEmpty = false;
    g_ppSwapped = false;
    if (!g_staticShadowValid[0]) {
        for (int c = 0; c < 3; ++c) {
            g_cachedStaticValid[c] = false; g_cachedStaticSRV[c] = nullptr;
            g_staticTilesFrozen[c] = false; g_staticStableFrames[c] = 0; g_staticHasSig[c] = false;
        }
        for (int c = 0; c < 4; ++c) g_cascadeHasCachedMat[c] = false;
    }
    for (int c = 0; c < 3; ++c) {
        g_staticShadowValid[c] = false;
        g_staticShadowSRV[c] = nullptr;
        g_staticCBData.uvRowU[c][3] = 0.0f;
        g_cascadeHasDynDraws[c] = false;
    }

    g_cascadeSkipThisFrame[0] = false;
    g_cascadeSkipThisFrame[1] = g_opt.shadowCascadeCache && g_cascadeHasCachedMat[1] && ((g_frameNum % (uint64_t)g_opt.cascade1Period) != 0);
    g_cascadeSkipThisFrame[2] = g_opt.shadowCascadeCache && g_cascadeHasCachedMat[2] && (((g_frameNum + 1) % (uint64_t)g_opt.cascade2Period) != 0);
    g_cascadeSkipThisFrame[3] = g_opt.shadowCascadeCache && g_cascadeHasCachedMat[3] && (((g_frameNum + 2) % (uint64_t)g_opt.cascade2Period) != 0);

    int hold = g_padHoldFrames.load(std::memory_order_relaxed);
    if (hold > 0) g_padHoldFrames.store(hold - 1, std::memory_order_relaxed);

    if (totalMs > 0.0 && totalMs < 500.0) { g_liveAccumMs += totalMs; g_liveCpuMs += cpuMs; g_liveCount++; }
    if (g_liveCount >= 60) {
        double avgT = g_liveAccumMs / g_liveCount, avgC = g_liveCpuMs / g_liveCount;
        FILE* lf = fopen("Z:\\tmp\\sora_prof_live.txt", "w");
        if (lf) {
            fprintf(lf, "frame=%llu fps=%.2f avg_ms=%.3f cpu_ms=%.3f draws=%u dispatches=%u filtered=%u dirStat=%u hiz=%d\n",
                    (unsigned long long)g_frameNum, 1000.0 / avgT, avgT, avgC,
                    g_cnt.draws, g_cnt.dispatches, g_cnt.filteredState, g_cnt.directStaticSkips, (int)g_hizReady);
            fclose(lf);
        }
        g_liveAccumMs = 0; g_liveCpuMs = 0; g_liveCount = 0;
    }

    if (mode == (int)ProfMode::BenchClean) {
        if (totalMs > 0.0 && totalMs < 500.0) g_benchFrames.push_back({ totalMs, cpuMs, presentMs });
        if ((int)g_benchFrames.size() >= BENCH_FRAME_TARGET) {
            cpu_opt::StopPhaseProf();
            InitQueries(g_device);
            g_deepFramesRecorded = 0;
            g_profMode.store((int)ProfMode::DeepGPU);
        }
    } else if (mode == (int)ProfMode::DeepGPU) {
        int rIdx = (g_qWriteIdx + QUERY_RING - 2) % QUERY_RING;
        if (g_qframes[rIdx].pending) ConsumeQueryFrame(g_immCtx, g_qframes[rIdx]);
        if (g_deepFramesRecorded >= DEEP_FRAME_TARGET) {
            for (int i = 0; i < QUERY_RING; ++i) if (g_qframes[i].pending) ConsumeQueryFrame(g_immCtx, g_qframes[i]);
            WriteDeepReport();
            SaveScreenshot(sc, g_captureTag);
            g_profMode.store((int)ProfMode::Idle);
        } else if (g_queriesInited && g_immCtx) {
            QueryFrame& nqf = g_qframes[g_qWriteIdx];
            if (nqf.pending) ConsumeQueryFrame(g_immCtx, nqf);
            nqf.events.clear(); nqf.nextQ = 0; nqf.active = true;
            g_immCtx->Begin(nqf.disjoint);
            g_immCtx->End(nqf.frameStart);
        }
    } else if ((g_frameNum % 20) == 0) {
        PollCommandFile(sc);
    }

    g_cnt = ApiCounters{};
    return hr;
}

static void HookSwapChain(IDXGISwapChain* sc) {
    if (sc) PatchVtable(sc, 8, (void*)hk_Present, (void**)&o_Present);
}
static HRESULT STDMETHODCALLTYPE hk_CreateSwapChain(IDXGIFactory* fac, IUnknown* dev, DXGI_SWAP_CHAIN_DESC* desc, IDXGISwapChain** out) {
    HRESULT hr = o_CreateSwapChain(fac, dev, desc, out);
    if (SUCCEEDED(hr) && out && *out) HookSwapChain(*out);
    return hr;
}
static HRESULT STDMETHODCALLTYPE hk_CreateSwapChainForHwnd(IDXGIFactory2* fac, IUnknown* dev, HWND hwnd, const DXGI_SWAP_CHAIN_DESC1* desc, const DXGI_SWAP_CHAIN_FULLSCREEN_DESC* fsd, IDXGIOutput* outp, IDXGISwapChain1** out) {
    HRESULT hr = o_CreateSwapChainForHwnd(fac, dev, hwnd, desc, fsd, outp, out);
    if (SUCCEEDED(hr) && out && *out) HookSwapChain(*out);
    return hr;
}

static void HookDeviceAndContext(ID3D11Device* dev, ID3D11DeviceContext* ctx) {
    static bool s_cpuOptInstalled = false;
    if (!s_cpuOptInstalled) {
        s_cpuOptInstalled = true;
        cpu_opt::Install(g_opt.cpuSimdOpt, g_opt.cpuParallelCollect, g_opt.cpuParallelChars, g_opt.cpuParallelUpload, g_opt.enableProfiler);
        Logf("[OPT] CPU patches: Vec4Mat4=%d QuatMul=%d BvhAabb=%d ParCollect=%d ParChars=%d ParUpload=%d VtableProf=%d\n",
             (int)cpu_opt::g_patchedVec4Mat4, (int)cpu_opt::g_patchedQuatMul, (int)cpu_opt::g_patchedBvhAabb,
             (int)cpu_opt::g_patchedCollectNodes, (int)cpu_opt::g_patchedParallelChars,
             (int)cpu_opt::g_patchedParallelUpload, (int)cpu_opt::g_vtableHooksInstalled);
    }
    if (dev) {
        g_device = dev;
        PatchVtable(dev, 3,  (void*)hk_CreateBuffer,       (void**)&o_CreateBuffer);
        PatchVtable(dev, 5,  (void*)hk_CreateTexture2D,    (void**)&o_CreateTexture2D);
        PatchVtable(dev, 6,  (void*)hk_CreateTexture3D,    (void**)&o_CreateTexture3D);
        PatchVtable(dev, 7,  (void*)hk_CreateSRV,          (void**)&o_CreateSRV);
        PatchVtable(dev, 8,  (void*)hk_CreateUAV,          (void**)&o_CreateUAV);
        PatchVtable(dev, 9,  (void*)hk_CreateRTV,          (void**)&o_CreateRTV);
        PatchVtable(dev, 10, (void*)hk_CreateDSV,          (void**)&o_CreateDSV);
        PatchVtable(dev, 12, (void*)hk_CreateVS,           (void**)&o_CreateVS);
        PatchVtable(dev, 15, (void*)hk_CreatePS,           (void**)&o_CreatePS);
        PatchVtable(dev, 18, (void*)hk_CreateCS,           (void**)&o_CreateCS);
        PatchVtable(dev, 20, (void*)hk_CreateBlendState,        (void**)&o_CreateBlendState);
        PatchVtable(dev, 21, (void*)hk_CreateDepthStencilState, (void**)&o_CreateDepthStencilState);
        PatchVtable(dev, 23, (void*)hk_CreateSamplerState,      (void**)&o_CreateSamplerState);

        IDXGIDevice* dd = nullptr;
        if (SUCCEEDED(dev->QueryInterface(__uuidof(IDXGIDevice), (void**)&dd))) {
            IDXGIAdapter* ad = nullptr;
            if (SUCCEEDED(dd->GetAdapter(&ad))) {
                IDXGIFactory* fac = nullptr;
                if (SUCCEEDED(ad->GetParent(__uuidof(IDXGIFactory), (void**)&fac))) {
                    PatchVtable(fac, 10, (void*)hk_CreateSwapChain, (void**)&o_CreateSwapChain);
                    IDXGIFactory2* fac2 = nullptr;
                    if (SUCCEEDED(fac->QueryInterface(__uuidof(IDXGIFactory2), (void**)&fac2))) {
                        PatchVtable(fac2, 15, (void*)hk_CreateSwapChainForHwnd, (void**)&o_CreateSwapChainForHwnd);
                        fac2->Release();
                    }
                    fac->Release();
                }
                ad->Release();
            }
            dd->Release();
        }
    }
    if (ctx) {
        g_immCtx = ctx;
        PatchVtable(ctx, 7,   (void*)hk_VSSetCB,                    (void**)&o_VSSetCB);
        PatchVtable(ctx, 8,   (void*)hk_PSSetSRV,                   (void**)&o_PSSetSRV);
        PatchVtable(ctx, 9,   (void*)hk_PSSetShader,                (void**)&o_PSSetShader);
        PatchVtable(ctx, 10,  (void*)hk_PSSetSamplers,              (void**)&o_PSSetSamplers);
        PatchVtable(ctx, 11,  (void*)hk_VSSetShader,                (void**)&o_VSSetShader);
        PatchVtable(ctx, 12,  (void*)hk_DrawIndexed,                (void**)&o_DrawIndexed);
        PatchVtable(ctx, 13,  (void*)hk_Draw,                       (void**)&o_Draw);
        PatchVtable(ctx, 14,  (void*)hk_Map,                        (void**)&o_Map);
        PatchVtable(ctx, 15,  (void*)hk_Unmap,                      (void**)&o_Unmap);
        PatchVtable(ctx, 16,  (void*)hk_PSSetCB,                    (void**)&o_PSSetCB);
        PatchVtable(ctx, 17,  (void*)hk_IASetIL,                    (void**)&o_IASetIL);
        PatchVtable(ctx, 18,  (void*)hk_IASetVB,                    (void**)&o_IASetVB);
        PatchVtable(ctx, 20,  (void*)hk_DrawIndexedInstanced,       (void**)&o_DrawIndexedInstanced);
        PatchVtable(ctx, 21,  (void*)hk_DrawInstanced,              (void**)&o_DrawInstanced);
        if (g_opt.enableProfiler) PatchVtable(ctx, 29, (void*)hk_GetData, (void**)&o_GetData);
        PatchVtable(ctx, 33,  (void*)hk_OMSetRT,                    (void**)&o_OMSetRT);
        PatchVtable(ctx, 34,  (void*)hk_OMSetRTUAV,                 (void**)&o_OMSetRTUAV);
        PatchVtable(ctx, 35,  (void*)hk_OMSetBlend,                 (void**)&o_OMSetBlend);
        PatchVtable(ctx, 36,  (void*)hk_OMSetDS,                    (void**)&o_OMSetDS);
        PatchVtable(ctx, 39,  (void*)hk_DrawIndexedInstancedIndirect,(void**)&o_DrawIndexedInstancedIndirect);
        PatchVtable(ctx, 40,  (void*)hk_DrawInstancedIndirect,      (void**)&o_DrawInstancedIndirect);
        PatchVtable(ctx, 41,  (void*)hk_Dispatch,                   (void**)&o_Dispatch);
        PatchVtable(ctx, 42,  (void*)hk_DispatchIndirect,           (void**)&o_DispatchIndirect);
        PatchVtable(ctx, 43,  (void*)hk_RSSetState,                 (void**)&o_RSSetState);
        PatchVtable(ctx, 44,  (void*)hk_RSSetVP,                    (void**)&o_RSSetVP);
        PatchVtable(ctx, 46,  (void*)hk_CopySubres,                 (void**)&o_CopySubres);
        PatchVtable(ctx, 47,  (void*)hk_CopyRes,                    (void**)&o_CopyRes);
        PatchVtable(ctx, 48,  (void*)hk_UpdateSubres,               (void**)&o_UpdateSubres);
        cpu_opt::SetUpdateSubresFn((cpu_opt::FnUpdateSubresRaw)o_UpdateSubres);
        PatchVtable(ctx, 50,  (void*)hk_ClearRTV,                   (void**)&o_ClearRTV);
        PatchVtable(ctx, 53,  (void*)hk_ClearDSV,                   (void**)&o_ClearDSV);
        PatchVtable(ctx, 54,  (void*)hk_GenMips,                    (void**)&o_GenMips);
        PatchVtable(ctx, 57,  (void*)hk_ResolveSubres,              (void**)&o_ResolveSubres);
        PatchVtable(ctx, 67,  (void*)hk_CSSetSRV,                   (void**)&o_CSSetSRV);
        PatchVtable(ctx, 68,  (void*)hk_CSSetUAV,                   (void**)&o_CSSetUAV);
        PatchVtable(ctx, 69,  (void*)hk_CSSetShader,                (void**)&o_CSSetShader);
        PatchVtable(ctx, 71,  (void*)hk_CSSetCB,                    (void**)&o_CSSetCB);
        if (g_opt.enableProfiler) PatchVtable(ctx, 111, (void*)hk_Flush, (void**)&o_Flush);
    }
}

static void EnsureRealD3D11() {
    if (!g_realD3D11) g_realD3D11 = LoadLibraryA("C:\\windows\\system32\\d3d11.dll");
}

extern "C" HRESULT WINAPI D3D11CreateDevice(IDXGIAdapter* a, D3D_DRIVER_TYPE dt, HMODULE sw, UINT fl, const D3D_FEATURE_LEVEL* fls, UINT nfl, UINT sdk, ID3D11Device** ppD, D3D_FEATURE_LEVEL* pFL, ID3D11DeviceContext** ppC) {
    EnsureRealD3D11();
    auto fn = (PFN_D3D11_CREATE_DEVICE)GetProcAddress(g_realD3D11, "D3D11CreateDevice");
    HRESULT hr = fn(a, dt, sw, fl, fls, nfl, sdk, ppD, pFL, ppC);
    if (SUCCEEDED(hr)) {
        ID3D11Device* dev = ppD ? *ppD : nullptr;
        ID3D11DeviceContext* ctx = ppC ? *ppC : nullptr;
        if (dev && !ctx) { dev->GetImmediateContext(&ctx); if (ctx) { HookDeviceAndContext(dev, ctx); ctx->Release(); } }
        else HookDeviceAndContext(dev, ctx);
    }
    return hr;
}

extern "C" HRESULT WINAPI D3D11CreateDeviceAndSwapChain(IDXGIAdapter* a, D3D_DRIVER_TYPE dt, HMODULE sw, UINT fl, const D3D_FEATURE_LEVEL* fls, UINT nfl, UINT sdk, const DXGI_SWAP_CHAIN_DESC* scd, IDXGISwapChain** ppSC, ID3D11Device** ppD, D3D_FEATURE_LEVEL* pFL, ID3D11DeviceContext** ppC) {
    EnsureRealD3D11();
    auto fn = (PFN_D3D11_CREATE_DEVICE_AND_SWAP_CHAIN)GetProcAddress(g_realD3D11, "D3D11CreateDeviceAndSwapChain");
    HRESULT hr = fn(a, dt, sw, fl, fls, nfl, sdk, scd, ppSC, ppD, pFL, ppC);
    if (SUCCEEDED(hr)) {
        HookDeviceAndContext(ppD ? *ppD : nullptr, ppC ? *ppC : nullptr);
        if (ppSC && *ppSC) HookSwapChain(*ppSC);
    }
    return hr;
}

extern "C" HRESULT WINAPI D3D11CoreCreateDevice(IDXGIFactory* fac, IDXGIAdapter* a, UINT fl, const D3D_FEATURE_LEVEL* fls, UINT nfl, ID3D11Device** ppD) {
    EnsureRealD3D11();
    typedef HRESULT (WINAPI *PFN_Core)(IDXGIFactory*, IDXGIAdapter*, UINT, const D3D_FEATURE_LEVEL*, UINT, ID3D11Device**);
    return ((PFN_Core)GetProcAddress(g_realD3D11, "D3D11CoreCreateDevice"))(fac, a, fl, fls, nfl, ppD);
}

BOOL WINAPI DllMain(HINSTANCE hinst, DWORD reason, LPVOID) {
    if (reason == DLL_PROCESS_ATTACH) {
        DisableThreadLibraryCalls(hinst);
        LoadOptConfig();
        HookXInputIAT();
    }
    return TRUE;
}
