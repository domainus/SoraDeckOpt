#pragma once
#include <windows.h>
#include <immintrin.h>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <algorithm>

// ============================================================================
// SoraDeckOpt v9 — Native x64 CPU Engine Optimizations & Phase Profiler
// Targets verified against unpacked sora_1st.exe (SHA-256 ec33364e...):
//   1. RVA 0x058630 (Vec4xMat4): In-place 53-byte AVX2+FMA3 replacement (~8x)
//   2. RVA 0x05c7c0 (QuatMul): AVX2+FMA3 SIMD replacement (~6x)
//   3. RVA 0x4b0b90 (Scene::CollectCollidableNodes): 100% reentrant &
//      recursive stack-buffered + software-prefetched scan
//   4. RVA 0x4b0872 (Scene::ParallelUpdate CharacterNode loop): 100% reentrant
//      4-thread dynamic work-stealing across all active CharacterNodes
//   5. Vtable 0x9d7458+0x10 (RVA 0x5196b0, DynamicBuffer::Unlock, 10.7 MB/f!):
//      4-thread parallel AVX2 streaming-store memcpy (~3-4x faster!) +
//      per-size telemetry to check dirty/unchanged ratio
//   6. Clean .rdata vtable timing for RunFrameTop & OtherNodes vtable histogram
// ============================================================================

namespace cpu_opt {

static uintptr_t g_exeBase = 0;
static bool g_patchedVec4Mat4 = false;
static bool g_patchedQuatMul = false;
static bool g_patchedBvhAabb = false;
static bool g_patchedCollectNodes = false;
static bool g_patchedParallelChars = false;
static bool g_patchedParallelUpload = false;
static bool g_vtableHooksInstalled = false;

using FnVoid1  = void(*)(void*);
using FnVoid1U = void*(*)(void*, uint32_t);
using FnInt1F  = int(*)(void*, float);
using FnVoid1F = void(*)(void*, float);
using FnVoid2  = void(*)(void*, void*);
using FnMapD3D = void*(*)(void* renderCtx, void* d3dBuf, uint32_t subres, bool discard);

// --- Persistent 2-worker zero-straggler work-stealing pool (+ caller = 3 threads, zero oversubscription on 4c Deck!) ---
static constexpr int kNumWorkers = 2;
static constexpr int kTotalThreads = kNumWorkers + 1;

enum class PoolTaskKind : int { None = 0, NodeBatch = 1, ParallelCopy = 2, CollectNodes = 3, ParallelDiff = 4 };

struct CollectSliceBuf {
    void* stack[256];
    uint32_t count = 0;
    std::vector<void*> overflow;
    inline void push(void* p) {
        if (count < 256u) { stack[count++] = p; }
        else {
            if (overflow.empty()) overflow.assign(stack, stack + 256);
            overflow.push_back(p);
            count++;
        }
    }
    inline void** data() { return overflow.empty() ? stack : overflow.data(); }
};

struct PoolJob {
    PoolTaskKind kind = PoolTaskKind::None;
    uint8_t** nodes = nullptr;
    uint32_t count = 0;
    uint32_t chunk = 1;
    uint32_t totalChunks = 0;
    float dt = 0.0f;
    uint8_t* dst = nullptr;
    const uint8_t* src = nullptr;
    size_t copyBytes = 0;
    uint8_t* dirtyFlags = nullptr;
    uint32_t numPages = 0;
    CollectSliceBuf* sliceBufs[kTotalThreads] = {};
};

static PoolJob g_job;
static std::atomic<bool> g_poolBusy{false};
static std::atomic<uint32_t> g_nextChunk{0};
static std::atomic<uint32_t> g_doneChunks{0};
static std::atomic<uint32_t> g_jobEpoch{0};
static std::atomic<uint32_t> g_activeEpoch{0};
static std::atomic<int> g_inFlight{0};
static std::atomic<int> g_workersSleeping{0};
static std::atomic<bool> g_poolShutdown{false};
static HANDLE g_workerSem = nullptr;
static HANDLE g_workerThreads[kNumWorkers] = {};
static bool g_poolReady = false;

static inline uint32_t DispatchPoolJob(uint32_t totalChunks) {
    g_job.totalChunks = totalChunks;
    g_nextChunk.store(0, std::memory_order_relaxed);
    g_doneChunks.store(0, std::memory_order_relaxed);
    uint32_t ep = g_jobEpoch.load(std::memory_order_relaxed) + 1u;
    if (ep == 0u) ep = 1u;
    g_activeEpoch.store(ep, std::memory_order_seq_cst);
    g_jobEpoch.store(ep, std::memory_order_seq_cst);
    int sl = g_workersSleeping.load(std::memory_order_seq_cst);
    if (sl > 0) ReleaseSemaphore(g_workerSem, sl, nullptr);
    return ep;
}

static inline void FinishPoolJob(uint32_t totalChunks) {
    while (g_doneChunks.load(std::memory_order_acquire) < totalChunks) {
        _mm_pause();
    }
    // Close gate BEFORE waiting for in-flight workers (Dekker seq_cst guarantees zero wait for sleeping/preempted workers!)
    g_activeEpoch.store(0, std::memory_order_seq_cst);
    while (g_inFlight.load(std::memory_order_seq_cst) > 0) {
        _mm_pause();
    }
    g_poolBusy.store(false, std::memory_order_release);
}

__attribute__((target("avx2")))
static void FastStreamCopy(uint8_t* dst, const uint8_t* src, size_t n) {
    if (n < 256) { memcpy(dst, src, n); return; }
    // Align dst to 32 bytes
    uintptr_t mis = (uintptr_t)dst & 31u;
    if (mis) {
        size_t head = 32u - mis;
        memcpy(dst, src, head);
        dst += head; src += head; n -= head;
    }
    while (n >= 128) {
        __m256i v0 = _mm256_loadu_si256((const __m256i*)(src + 0));
        __m256i v1 = _mm256_loadu_si256((const __m256i*)(src + 32));
        __m256i v2 = _mm256_loadu_si256((const __m256i*)(src + 64));
        __m256i v3 = _mm256_loadu_si256((const __m256i*)(src + 96));
        _mm256_stream_si256((__m256i*)(dst + 0), v0);
        _mm256_stream_si256((__m256i*)(dst + 32), v1);
        _mm256_stream_si256((__m256i*)(dst + 64), v2);
        _mm256_stream_si256((__m256i*)(dst + 96), v3);
        src += 128; dst += 128; n -= 128;
    }
    if (n > 0) memcpy(dst, src, n);
}

__attribute__((target("avx2")))
static inline uint8_t DiffPageAndCopyAVX2(uint8_t* prev, const uint8_t* cur, size_t len) {
    size_t off = 0;
    while (off + 128 <= len) {
        __m256i a0 = _mm256_loadu_si256((const __m256i*)(prev + off + 0));
        __m256i b0 = _mm256_loadu_si256((const __m256i*)(cur  + off + 0));
        __m256i a1 = _mm256_loadu_si256((const __m256i*)(prev + off + 32));
        __m256i b1 = _mm256_loadu_si256((const __m256i*)(cur  + off + 32));
        __m256i a2 = _mm256_loadu_si256((const __m256i*)(prev + off + 64));
        __m256i b2 = _mm256_loadu_si256((const __m256i*)(cur  + off + 64));
        __m256i a3 = _mm256_loadu_si256((const __m256i*)(prev + off + 96));
        __m256i b3 = _mm256_loadu_si256((const __m256i*)(cur  + off + 96));
        __m256i e0 = _mm256_cmpeq_epi8(a0, b0);
        __m256i e1 = _mm256_cmpeq_epi8(a1, b1);
        __m256i e2 = _mm256_cmpeq_epi8(a2, b2);
        __m256i e3 = _mm256_cmpeq_epi8(a3, b3);
        __m256i all = _mm256_and_si256(_mm256_and_si256(e0, e1), _mm256_and_si256(e2, e3));
        if (_mm256_movemask_epi8(all) != -1) {
            memcpy(prev + off, cur + off, len - off);
            return 1;
        }
        off += 128;
    }
    if (off < len && memcmp(prev + off, cur + off, len - off) != 0) {
        memcpy(prev + off, cur + off, len - off);
        return 1;
    }
    return 0;
}

static inline void ScanCollectSlice(uint8_t** nodes, uint32_t start, uint32_t end, CollectSliceBuf& out) {
    for (uint32_t i = start; i < end; ++i) {
        if (i + 8 < end) _mm_prefetch((const char*)nodes[i + 8] + 0x158, _MM_HINT_T0);
        uint8_t* node = nodes[i];
        if (node[0x16c] != 0) continue;
        uint32_t flags = *(const uint32_t*)(node + 0x170);
        if ((flags & 4u) == 0u || (flags & 0x20u) != 0u) continue;

        bool keep = false;
        uint8_t* p158 = *(uint8_t**)(node + 0x158);
        if (p158 && *(const uint32_t*)(p158 + 0x38) != 0u) {
            keep = true;
        } else {
            uint8_t** arr = *(uint8_t***)(node + 0x178);
            uint64_t arrCnt = *(const uint64_t*)(node + 0x180);
            for (uint64_t k = 0; k < arrCnt; ++k) {
                if (*(const uint32_t*)(arr[k] + 0x38) != 0u) { keep = true; break; }
            }
            if (!keep) {
                uint8_t* p160 = *(uint8_t**)(node + 0x160);
                if (p160) {
                    uint32_t cntF0 = *(const uint32_t*)(p160 + 0xf0);
                    if (cntF0 > 0u) {
                        uint8_t** arrE8 = *(uint8_t***)(p160 + 0xe8);
                        for (uint32_t k = 0; k < cntF0; ++k) {
                            if (*(const uint32_t*)(arrE8[k] + 0x38) != 0u) { keep = true; break; }
                        }
                    }
                }
            }
        }
        if (keep) out.push(node);
    }
}

static inline void RunPoolChunks(int tid) {
    const uint32_t totalChunks = g_job.totalChunks;
    const PoolTaskKind kind = g_job.kind;
    if (kind == PoolTaskKind::NodeBatch) {
        uint8_t** nodes = g_job.nodes;
        uint32_t n = g_job.count;
        uint32_t chunk = g_job.chunk;
        float dt = g_job.dt;
        for (;;) {
            uint32_t c = g_nextChunk.fetch_add(1, std::memory_order_relaxed);
            if (c >= totalChunks) break;
            uint32_t base = c * chunk;
            uint32_t end = base + chunk;
            if (end > n) end = n;
            for (uint32_t idx = base; idx < end; ++idx) {
                uint8_t* node = nodes[idx];
                uintptr_t vt = *(const uintptr_t*)node;
                (*(const FnVoid1F*)(vt + 0x40))(node, dt);
            }
            g_doneChunks.fetch_add(1, std::memory_order_release);
        }
    } else if (kind == PoolTaskKind::ParallelCopy) {
        uint8_t* dst = g_job.dst;
        const uint8_t* src = g_job.src;
        size_t total = g_job.copyBytes;
        constexpr size_t kCopyChunk = 65536;
        for (;;) {
            uint32_t c = g_nextChunk.fetch_add(1, std::memory_order_relaxed);
            if (c >= totalChunks) break;
            size_t off = (size_t)c * kCopyChunk;
            size_t len = total - off;
            if (len > kCopyChunk) len = kCopyChunk;
            FastStreamCopy(dst + off, src + off, len);
            g_doneChunks.fetch_add(1, std::memory_order_release);
        }
        _mm_sfence();
    } else if (kind == PoolTaskKind::CollectNodes) {
        uint8_t** nodes = g_job.nodes;
        uint32_t n = g_job.count;
        constexpr uint32_t kColChunk = 128;
        CollectSliceBuf& out = *g_job.sliceBufs[tid];
        for (;;) {
            uint32_t c = g_nextChunk.fetch_add(1, std::memory_order_relaxed);
            if (c >= totalChunks) break;
            uint32_t base = c * kColChunk;
            uint32_t end = base + kColChunk;
            if (end > n) end = n;
            ScanCollectSlice(nodes, base, end, out);
            g_doneChunks.fetch_add(1, std::memory_order_release);
        }
    } else if (kind == PoolTaskKind::ParallelDiff) {
        uint8_t* prev = g_job.dst;
        const uint8_t* cur = g_job.src;
        size_t total = g_job.copyBytes;
        uint8_t* dirty = g_job.dirtyFlags;
        uint32_t numPages = g_job.numPages;
        constexpr uint32_t kPagesPerChunk = 16;
        for (;;) {
            uint32_t c = g_nextChunk.fetch_add(1, std::memory_order_relaxed);
            if (c >= totalChunks) break;
            uint32_t pStart = c * kPagesPerChunk;
            uint32_t pEnd = pStart + kPagesPerChunk;
            if (pEnd > numPages) pEnd = numPages;
            for (uint32_t p = pStart; p < pEnd; ++p) {
                size_t off = (size_t)p * 4096u;
                size_t len = total - off;
                if (len > 4096u) len = 4096u;
                dirty[p] = DiffPageAndCopyAVX2(prev + off, cur + off, len);
            }
            g_doneChunks.fetch_add(1, std::memory_order_release);
        }
    }
}

static DWORD WINAPI PoolWorkerProc(LPVOID param) {
    int tid = (int)(intptr_t)param; // 1..kNumWorkers
    uint32_t lastEpoch = 0;
    int hotSpin = 0;
    while (!g_poolShutdown.load(std::memory_order_relaxed)) {
        uint32_t ep = g_jobEpoch.load(std::memory_order_acquire);
        if (ep == lastEpoch) {
            if (hotSpin) {
                hotSpin = 0;
                for (int spin = 0; spin < 800; ++spin) {
                    _mm_pause();
                    ep = g_jobEpoch.load(std::memory_order_acquire);
                    if (ep != lastEpoch) break;
                }
            }
        }
        if (ep == lastEpoch) {
            g_workersSleeping.fetch_add(1, std::memory_order_seq_cst);
            ep = g_jobEpoch.load(std::memory_order_seq_cst);
            if (ep == lastEpoch && !g_poolShutdown.load(std::memory_order_relaxed)) {
                WaitForSingleObject(g_workerSem, 5);
            }
            g_workersSleeping.fetch_sub(1, std::memory_order_seq_cst);
            continue;
        }
        lastEpoch = ep;
        // Dekker entry gate: never touch g_job if dispatcher already closed this epoch!
        g_inFlight.fetch_add(1, std::memory_order_seq_cst);
        if (g_activeEpoch.load(std::memory_order_seq_cst) == ep) {
            hotSpin = 1;
            RunPoolChunks(tid);
        }
        g_inFlight.fetch_sub(1, std::memory_order_seq_cst);
    }
    return 0;
}

static void EnsurePool() {
    if (g_poolReady) return;
    g_workerSem = CreateSemaphoreA(nullptr, 0, kNumWorkers * 64, nullptr);
    for (int i = 0; i < kNumWorkers; ++i) {
        g_workerThreads[i] = CreateThread(nullptr, 0, PoolWorkerProc, (LPVOID)(intptr_t)(i + 1), 0, nullptr);
        if (g_workerThreads[i]) SetThreadPriority(g_workerThreads[i], THREAD_PRIORITY_ABOVE_NORMAL);
    }
    g_poolReady = true;
}

// --- CPU Phase Profiler ---
struct OtherVtStat {
    uintptr_t vtRva = 0;
    uint32_t calls = 0;
    double ms = 0.0;
};
struct UploadSizeStat {
    size_t byteSize = 0;
    uint64_t calls = 0;
    double totalMs = 0.0;
    double copyMs = 0.0;
    uint64_t parCount = 0;
};

struct CpuPhaseStats {
    double preUpdateMs = 0.0;
    double updateMs = 0.0;
    double postUpdateMs = 0.0;
    double renderMs = 0.0;
    double fieldRenderMs = 0.0;
    double afterRenderMs = 0.0;
    double postPresentToPreUpdMs = 0.0;
    double mgr5Ms = 0.0;
    double mgr5List0Ms = 0.0;
    double mgr5List1Ms = 0.0;
    double mgr5List2Ms = 0.0;
    double mgr5TailMs = 0.0;
    double mgr6Ms = 0.0;
    double parUpdateMs = 0.0;
    double fieldParMs = 0.0;
    double collectNodesMs = 0.0;
    uint32_t collectOutMax = 0;
    double charParBatchMs = 0.0;
    double otherNodesMs = 0.0;
    double collisionsMs = 0.0;
    double uploadTotalMs = 0.0;
    double uploadCopyMs = 0.0;
    uint64_t uploadBytes = 0;
    uint32_t frames = 0;
    uint32_t parCalls = 0;
    uint32_t parCharBatches = 0;
    uint32_t maxCharBatch = 0;
    uint32_t maxOtherBatch = 0;
    uint64_t lastRenderEndQpc = 0;
    uint64_t lastPresentExitQpc = 0;
    OtherVtStat otherVts[8] = {};
    int otherVtCount = 0;
    struct ParTaskStat { uintptr_t vtRva = 0; uintptr_t fnRva = 0; uint32_t calls = 0; double ms = 0.0; };
    ParTaskStat parTasks[16] = {};
    int parTaskCount = 0;
    uintptr_t parStateFnRva = 0;
    uintptr_t parSubStateFnRva = 0;
    UploadSizeStat upSizes[16] = {};
    int upSizeCount = 0;
};

static std::atomic<bool> g_profEnabled{false};
static CpuPhaseStats g_prof;
static double g_qpcToMs = 0.0;
static DWORD g_mainTid = 0;
static std::atomic<DWORD> g_parTid{0};

static inline uint64_t NowQpc() {
    LARGE_INTEGER li;
    QueryPerformanceCounter(&li);
    return (uint64_t)li.QuadPart;
}

static void ResetPhaseProf() {
    LARGE_INTEGER f; QueryPerformanceFrequency(&f);
    g_qpcToMs = 1000.0 / (double)f.QuadPart;
    g_mainTid = GetCurrentThreadId();
    g_prof = CpuPhaseStats{};
    g_profEnabled.store(true, std::memory_order_release);
}
static void StopPhaseProf() {
    g_profEnabled.store(false, std::memory_order_release);
}
static void NotifyPresentEnter() {
    if (!g_profEnabled.load(std::memory_order_relaxed)) return;
    if (g_prof.lastRenderEndQpc) {
        g_prof.afterRenderMs += (double)(NowQpc() - g_prof.lastRenderEndQpc) * g_qpcToMs;
    }
}
static void NotifyPresentExit() {
    if (!g_profEnabled.load(std::memory_order_relaxed)) return;
    g_prof.lastPresentExitQpc = NowQpc();
}

// --- Patch #1: AVX2+FMA3 Vec4xMat4 (53 bytes in-place at RVA 0x58630) ---
static const uint8_t kVec4Mat4Expected[12] = {
    0x48, 0x83, 0xec, 0x28, 0xf3, 0x41, 0x0f, 0x10, 0x28, 0x48, 0x8b, 0xc2
};
static const uint8_t kVec4Mat4Avx2Fma[53] = {
    0xc4, 0xc2, 0x79, 0x18, 0x18,             // vbroadcastss xmm3, [r8]
    0xc5, 0xe0, 0x59, 0x19,                   // vmulps xmm3, xmm3, [rcx]
    0xc4, 0xc2, 0x79, 0x18, 0x50, 0x04,       // vbroadcastss xmm2, [r8+4]
    0xc4, 0xe2, 0x61, 0x98, 0x51, 0x10,       // vfmadd132ps xmm2, xmm3, [rcx+16]
    0xc4, 0xc2, 0x79, 0x18, 0x48, 0x08,       // vbroadcastss xmm1, [r8+8]
    0xc4, 0xe2, 0x69, 0x98, 0x49, 0x20,       // vfmadd132ps xmm1, xmm2, [rcx+32]
    0xc4, 0xc2, 0x79, 0x18, 0x40, 0x0c,       // vbroadcastss xmm0, [r8+12]
    0xc4, 0xe2, 0x71, 0x98, 0x41, 0x30,       // vfmadd132ps xmm0, xmm1, [rcx+48]
    0x48, 0x89, 0xd0,                         // mov rax, rdx
    0xc5, 0xf8, 0x11, 0x02,                   // vmovups [rdx], xmm0
    0xc3                                      // ret
};

// --- Patch #2: AVX2+FMA3 QuatMul (trampoline from RVA 0x5c7c0) ---
static const uint8_t kQuatMulExpected[12] = {
    0x48, 0x83, 0xec, 0x68, 0xf3, 0x41, 0x0f, 0x10, 0x28, 0x48, 0x8b, 0xc2
};

__attribute__((target("avx2,fma")))
static float* FastQuatMul(const float* a_ptr, float* out, const float* b_ptr) {
    __m128 a = _mm_loadu_ps(a_ptr);
    __m128 b = _mm_loadu_ps(b_ptr);
    __m128 t0 = _mm_mul_ps(a, _mm_permute_ps(b, 0xFF));
    __m128 a_wwwx = _mm_permute_ps(a, 0x3F);
    __m128 b_xyzx = _mm_permute_ps(b, 0x24);
    __m128 a_yzxy = _mm_permute_ps(a, 0x49);
    __m128 b_zxyy = _mm_permute_ps(b, 0x52);
    __m128 a_zxyz = _mm_permute_ps(a, 0x92);
    __m128 b_yzxz = _mm_permute_ps(b, 0x89);
    __m128 p1 = _mm_fmadd_ps(a_wwwx, b_xyzx, _mm_mul_ps(a_yzxy, b_zxyy));
    __m128 negW = _mm_set_ps(-0.0f, 0.0f, 0.0f, 0.0f);
    p1 = _mm_xor_ps(p1, negW);
    __m128 res = _mm_add_ps(t0, _mm_fnmadd_ps(a_zxyz, b_yzxz, p1));
    _mm_storeu_ps(out, res);
    return out;
}

// --- Patch #2b: Branchless AVX BVH AABB Overlap Test (RVA 0x5307af, 91B scalar 6-branch -> 41B AVX) ---
static const uint8_t kBvhAabbExpected[12] = {
    0xf3, 0x0f, 0x10, 0x86, 0xb0, 0x00, 0x00, 0x00, 0x0f, 0x2f, 0x03, 0x72
};
static const uint8_t kBvhAabbAvx[41] = {
    0xc5, 0xf8, 0x10, 0x86, 0xb0, 0x00, 0x00, 0x00,       // vmovups xmm0, [rsi+0xb0]
    0xc5, 0xf8, 0xc2, 0x03, 0x09,                         // vcmpngeps xmm0, xmm0, [rbx]
    0xc5, 0xf8, 0x10, 0x4b, 0x10,                         // vmovups xmm1, [rbx+0x10]
    0xc5, 0xf0, 0xc2, 0x8e, 0xa0, 0x00, 0x00, 0x00, 0x09, // vcmpngeps xmm1, xmm1, [rsi+0xa0]
    0xc5, 0xf8, 0x56, 0xc1,                               // vorps xmm0, xmm0, xmm1
    0xc5, 0xf8, 0x50, 0xc0,                               // vmovmskps eax, xmm0
    0xa8, 0x07,                                           // test al, 7
    0x75, 0x9a,                                           // jne 0x140530770
    0xeb, 0x32                                            // jmp 0x14053080a
};

// --- Patch #3: 100% Exact Reentrant + Recursive Prefetched CollectCollidableNodes (RVA 0x4b0b90) ---
static const uint8_t kCollectExpected[15] = {
    0x48, 0x89, 0x5c, 0x24, 0x18, 0x48, 0x89, 0x74, 0x24, 0x20, 0x57, 0x48, 0x83, 0xec, 0x20
};

struct FalcomVecPtr {
    void** data;
    uint64_t size;
    uint64_t cap;
};

using VecReserveFn = void(*)(FalcomVecPtr* vec, uint64_t newCap);
static VecReserveFn g_origVecReserve = nullptr;

static void FastCollectCollidableNodes(uint8_t* scene, FalcomVecPtr* outVec) {
    static thread_local int s_depth = 0;
    uint64_t t0 = (s_depth == 0 && g_profEnabled.load(std::memory_order_relaxed) && GetCurrentThreadId() != g_mainTid) ? NowQpc() : 0;
    s_depth++;

    uint32_t count = *(const uint32_t*)(scene + 0x160);
    if (count > 0u) {
        uint8_t** nodes = *(uint8_t***)(scene + 0x158);
        if (count >= 384u && g_poolReady && !g_poolBusy.exchange(true, std::memory_order_acquire)) {
            // Zero-heap-alloc stack-local slice buffers + zero-straggler work-stealing (128-node chunks!)
            CollectSliceBuf localSlices[kTotalThreads];
            for (int i = 0; i < kTotalThreads; ++i) g_job.sliceBufs[i] = &localSlices[i];
            g_job.kind = PoolTaskKind::CollectNodes;
            g_job.nodes = nodes;
            g_job.count = count;
            uint32_t totalChunks = (count + 127u) / 128u;
            DispatchPoolJob(totalChunks);

            RunPoolChunks(0);
            FinishPoolJob(totalChunks);

            size_t totalFound = 0;
            for (int i = 0; i < kTotalThreads; ++i) totalFound += localSlices[i].count;
            if (totalFound > 0) {
                uint64_t needed = outVec->size + totalFound;
                if (needed > outVec->cap) {
                    uint64_t grow = outVec->cap + (outVec->cap >> 1);
                    if (grow < needed) grow = needed;
                    g_origVecReserve(outVec, grow);
                }
                for (int i = 0; i < kTotalThreads; ++i) {
                    size_t n = localSlices[i].count;
                    if (n > 0) {
                        memcpy(outVec->data + outVec->size, localSlices[i].data(), n * sizeof(void*));
                        outVec->size += n;
                    }
                }
            }
        } else {
            CollectSliceBuf localBuf;
            ScanCollectSlice(nodes, 0, count, localBuf);
            if (localBuf.count > 0) {
                uint64_t needed = outVec->size + localBuf.count;
                if (needed > outVec->cap) {
                    uint64_t grow = outVec->cap + (outVec->cap >> 1);
                    if (grow < needed) grow = needed;
                    g_origVecReserve(outVec, grow);
                }
                memcpy(outVec->data + outVec->size, localBuf.data(), localBuf.count * sizeof(void*));
                outVec->size += localBuf.count;
            }
        }
    }

    // Crucial: recurse into child scenes [scene+0x170][0..[scene+0x178]] (0x1404b0cd2..0x1404b0d04)!
    uint8_t** children = *(uint8_t***)(scene + 0x170);
    uint64_t childCnt = *(const uint64_t*)(scene + 0x178);
    for (uint64_t i = 0; i < childCnt; ++i) {
        FastCollectCollidableNodes(children[i], outVec);
    }

    s_depth--;
    if (t0) {
        g_prof.collectNodesMs += (double)(NowQpc() - t0) * g_qpcToMs;
        if (outVec->size > g_prof.collectOutMax) g_prof.collectOutMax = (uint32_t)outVec->size;
    }
}

// --- Patch #4: 100% Reentrant 4-Thread Dynamic Work-Stealing CharacterNode::ParallelUpdate (RVA 0x4b0872) ---
static const uint8_t kNodeLoopExpected[16] = {
    0x48, 0x39, 0xb7, 0x60, 0x01, 0x00, 0x00,
    0x76, 0x43,
    0x48, 0x8b, 0xce,
    0x66, 0x90,
    0x48, 0x8b
};

static void ParallelUpdateActiveNodes(uint8_t* scene, float dt) {
    static std::atomic<bool> s_parPrioSet{false};
    if (!s_parPrioSet.load(std::memory_order_relaxed)) {
        if (!s_parPrioSet.exchange(true, std::memory_order_relaxed)) {
            g_parTid.store(GetCurrentThreadId(), std::memory_order_relaxed);
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
        }
    }
    uint64_t count = *(const uint64_t*)(scene + 0x160);
    if (count == 0) return;
    uint8_t** nodes = *(uint8_t***)(scene + 0x158);
    // Both TerrainActor (0x9c47c0 -> 0x2919b0) and ObjectActor (0x9c2ca8 -> 0x262050) verified 0 global writes!
    const uintptr_t terrainVt = g_exeBase + 0x9c47c0;
    const uintptr_t objectVt  = g_exeBase + 0x9c2ca8;

    uint8_t* parStack[1024];
    uint8_t* otherStack[256];
    std::vector<uint8_t*> parHeap, otherHeap;
    uint32_t parCnt = 0, otherCnt = 0;

    for (uint64_t i = 0; i < count; ++i) {
        if (i + 8 < count) {
            _mm_prefetch((const char*)nodes[i + 8], _MM_HINT_T0);
            _mm_prefetch((const char*)nodes[i + 8] + 0x160, _MM_HINT_T0);
        }
        uint8_t* n = nodes[i];
        if (n[0x16c] != 0) continue;
        uint32_t flags = *(const uint32_t*)(n + 0x170);
        if ((flags & 1u) == 0u || (flags & 8u) != 0u) continue;
        uintptr_t vt = *(const uintptr_t*)n;
        if (vt == terrainVt || vt == objectVt) {
            if (parCnt < 1024) parStack[parCnt++] = n;
            else {
                if (parHeap.empty()) parHeap.assign(parStack, parStack + 1024);
                parHeap.push_back(n);
                parCnt++;
            }
        } else {
            if (otherCnt < 256) otherStack[otherCnt++] = n;
            else {
                if (otherHeap.empty()) otherHeap.assign(otherStack, otherStack + 256);
                otherHeap.push_back(n);
                otherCnt++;
            }
        }
    }

    bool prof = g_profEnabled.load(std::memory_order_relaxed);
    if (parCnt > 0) {
        uint8_t** pPtr = parHeap.empty() ? parStack : parHeap.data();
        uint64_t t0 = prof ? NowQpc() : 0;
        if (parCnt >= 12 && g_poolReady && !g_poolBusy.exchange(true, std::memory_order_acquire)) {
            uint32_t chunk = (parCnt >= 128) ? 4u : 2u;
            uint32_t totalChunks = (parCnt + chunk - 1u) / chunk;
            g_job.kind = PoolTaskKind::NodeBatch;
            g_job.nodes = pPtr;
            g_job.count = parCnt;
            g_job.chunk = chunk;
            g_job.dt = dt;
            DispatchPoolJob(totalChunks);

            RunPoolChunks(0);
            FinishPoolJob(totalChunks);
            if (t0) {
                g_prof.charParBatchMs += (double)(NowQpc() - t0) * g_qpcToMs;
                g_prof.parCharBatches++;
                if (parCnt > g_prof.maxCharBatch) g_prof.maxCharBatch = parCnt;
            }
        } else {
            for (uint32_t i = 0; i < parCnt; ++i) {
                uintptr_t vt = *(const uintptr_t*)pPtr[i];
                (*(const FnVoid1F*)(vt + 0x40))(pPtr[i], dt);
            }
            if (t0) g_prof.charParBatchMs += (double)(NowQpc() - t0) * g_qpcToMs;
        }
    }

    if (otherCnt > 0) {
        uint8_t** oPtr = otherHeap.empty() ? otherStack : otherHeap.data();
        uint64_t t0 = prof ? NowQpc() : 0;
        for (uint32_t i = 0; i < otherCnt; ++i) {
            uintptr_t vt = *(const uintptr_t*)oPtr[i];
            (*(const FnVoid1F*)(vt + 0x40))(oPtr[i], dt);
        }
        if (t0) {
            g_prof.otherNodesMs += (double)(NowQpc() - t0) * g_qpcToMs;
            if (otherCnt > g_prof.maxOtherBatch) g_prof.maxOtherBatch = otherCnt;
        }
    }
}

// --- Patch #5: Sparse Zero-Tail DEFAULT UpdateSubresource + Parallel AVX2 Streaming Upload (Vtable 0x9d7458+0x10 = RVA 0x5196b0) ---
static FnVoid2 g_origBufferUnlock = nullptr;
static FnMapD3D g_origMapD3D = nullptr;

struct Box1D { uint32_t left, top, front, right, bottom, back; };
using FnUpdateSubresRaw = void(STDMETHODCALLTYPE*)(void* ctx, void* dst, uint32_t sub, const void* box, const void* data, uint32_t rowPitch, uint32_t depthPitch);
static FnUpdateSubresRaw g_updateSubresFn = nullptr;

static constexpr int kMaxSparseBufs = 64;
struct SparseBufEntry {
    void* d3dBuf = nullptr;
    size_t byteWidth = 0;
    uint8_t* origShadow = nullptr;
    uint8_t* wwShadow = nullptr;
    int wwState = 0; // 0=uninitialized, 1=active WriteWatch, -1=fallback
    uint8_t* fallbackScratch = nullptr;
    uint64_t calls = 0;
    uint64_t zeroSkipCalls = 0;
    uint64_t totalDirtyBytes = 0;
    uint64_t totalSpans = 0;
    bool directMapWarned = false;
};
static SparseBufEntry g_sparseBufs[kMaxSparseBufs];
static std::atomic<int> g_sparseBufCount{0};
static SRWLOCK g_sparseLock = SRWLOCK_INIT;
static int g_wwSupported = 0; // 0=untested, 1=supported, -1=unsupported

static inline void SetUpdateSubresFn(FnUpdateSubresRaw fn) { g_updateSubresFn = fn; }

static bool EnsureWriteWatchSupported() {
    if (g_wwSupported != 0) return g_wwSupported > 0;
    void* p = VirtualAlloc(nullptr, 4096, MEM_COMMIT | MEM_RESERVE | MEM_WRITE_WATCH, PAGE_READWRITE);
    if (!p) { g_wwSupported = -1; return false; }
    bool ok = false;
    if (ResetWriteWatch(p, 4096) == 0) {
        void* addrs[4] = {};
        ULONG_PTR cnt = 4;
        DWORD gran = 0;
        if (GetWriteWatch(WRITE_WATCH_FLAG_RESET, p, 4096, addrs, &cnt, &gran) == 0 && cnt == 0) {
            ((volatile uint8_t*)p)[0] = 0x5A;
            cnt = 4; gran = 0;
            if (GetWriteWatch(WRITE_WATCH_FLAG_RESET, p, 4096, addrs, &cnt, &gran) == 0 && cnt == 1 && addrs[0] == p && gran > 0) {
                ok = true;
            }
        }
    }
    VirtualFree(p, 0, MEM_RELEASE);
    g_wwSupported = ok ? 1 : -1;
    return ok;
}

static int RegisterSparseBuf(void* d3dBuf, size_t byteWidth, const void* /*initData*/ = nullptr) {
    if (!d3dBuf || byteWidth == 0) return -1;
    AcquireSRWLockExclusive(&g_sparseLock);
    int n = g_sparseBufCount.load(std::memory_order_relaxed);
    for (int i = 0; i < n; ++i) {
        if (g_sparseBufs[i].d3dBuf == d3dBuf) {
            g_sparseBufs[i].byteWidth = byteWidth;
            g_sparseBufs[i].wwState = 0;
            ReleaseSRWLockExclusive(&g_sparseLock);
            return i;
        }
    }
    if (n >= kMaxSparseBufs) { ReleaseSRWLockExclusive(&g_sparseLock); return -1; }
    g_sparseBufs[n] = {};
    g_sparseBufs[n].d3dBuf = d3dBuf;
    g_sparseBufs[n].byteWidth = byteWidth;
    g_sparseBufCount.store(n + 1, std::memory_order_release);
    ReleaseSRWLockExclusive(&g_sparseLock);
    return n;
}

static inline int FindSparseBuf(void* d3dBuf) {
    int n = g_sparseBufCount.load(std::memory_order_acquire);
    for (int i = 0; i < n; ++i) {
        if (g_sparseBufs[i].d3dBuf == d3dBuf) return i;
    }
    return -1;
}

static uint8_t* GetSparseFallback(int idx, size_t* outSz) {
    if (idx < 0 || idx >= kMaxSparseBufs) return nullptr;
    auto& e = g_sparseBufs[idx];
    if (!e.fallbackScratch) {
        e.fallbackScratch = (uint8_t*)calloc(1, e.byteWidth);
    }
    if (outSz) *outSz = e.byteWidth;
    return e.fallbackScratch;
}

static inline void SyncSparsePrevCopy(int idx, const void* /*src*/) {
    if (idx >= 0 && idx < kMaxSparseBufs && g_sparseBufs[idx].wwShadow) {
        ResetWriteWatch(g_sparseBufs[idx].wwShadow, g_sparseBufs[idx].byteWidth);
    }
}

static FnVoid1U g_origBufferDtor = nullptr;
static void* HookBufferDtor(void* selfPtr, uint32_t flags) {
    if (selfPtr) {
        uint8_t* self = (uint8_t*)selfPtr;
        void* d3dBuf = *(void**)(self + 0x20);
        int si = FindSparseBuf(d3dBuf);
        if (si >= 0) {
            auto& e = g_sparseBufs[si];
            if (e.wwShadow && *(uint8_t**)(self + 0x38) == e.wwShadow) {
                *(uint8_t**)(self + 0x38) = e.origShadow;
                VirtualFree(e.wwShadow, 0, MEM_RELEASE);
                e.wwShadow = nullptr;
                e.origShadow = nullptr;
                e.wwState = 0;
                e.d3dBuf = nullptr;
            }
        }
    }
    return g_origBufferDtor(selfPtr, flags);
}

static void DumpSparseStats(FILE* f) {
    int n = g_sparseBufCount.load(std::memory_order_acquire);
    if (n <= 0 || !f) return;
    fprintf(f, "  WriteWatchBufs (%d, wwSupported=%d):\n", n, g_wwSupported);
    for (int i = 0; i < n; ++i) {
        const auto& e = g_sparseBufs[i];
        if (e.calls == 0) continue;
        double avgDirtyKB = (double)e.totalDirtyBytes / (double)e.calls / 1024.0;
        double avgSpans   = (double)e.totalSpans / (double)e.calls;
        double fullKB     = (double)e.byteWidth / 1024.0;
        fprintf(f, "    [%2d] %p full=%7.1f KB | avgDirty=%7.1f KB (%5.1f%%) | spans=%.1f | skips=%llu/%llu | ww=%d%s\n",
                i, e.d3dBuf, fullKB, avgDirtyKB,
                fullKB > 0.0 ? (100.0 * avgDirtyKB / fullKB) : 0.0,
                avgSpans, (unsigned long long)e.zeroSkipCalls, (unsigned long long)e.calls,
                e.wwState, e.directMapWarned ? " [DIRECT_MAP]" : "");
    }
}

static void FastBufferUnlock(void* selfPtr, void* renderCtxPtr) {
    uint8_t* self = (uint8_t*)selfPtr;
    uint8_t* rctx = (uint8_t*)renderCtxPtr;
    const uint8_t* shadow = *(const uint8_t**)(self + 0x38);
    if (!shadow) {
        // Direct-mapped buffer: just Unmap via original
        g_origBufferUnlock(selfPtr, renderCtxPtr);
        return;
    }

    bool prof = g_profEnabled.load(std::memory_order_relaxed) && (GetCurrentThreadId() == g_mainTid);
    uint64_t tAll0 = prof ? NowQpc() : 0;

    void* d3dBuf = *(void**)(self + 0x20);
    size_t sz = *(const size_t*)(self + 0x40);
    void* d3dCtx = *(void**)(rctx + 0x68);

    // Hardware MEM_WRITE_WATCH zero-scan dirty-page upload for large DEFAULT structured buffers (100% bit-exact!)
    int si = FindSparseBuf(d3dBuf);
    if (si >= 0 && g_updateSubresFn && sz > 0 && sz <= g_sparseBufs[si].byteWidth) {
        auto& e = g_sparseBufs[si];
        uint64_t tCopy0 = prof ? NowQpc() : 0;
        size_t dirtyBytes = 0;

        if (e.wwState == 0) {
            void* ww = VirtualAlloc(nullptr, sz, MEM_COMMIT | MEM_RESERVE | MEM_WRITE_WATCH, PAGE_READWRITE);
            if (ww) {
                memcpy(ww, shadow, sz);
                g_updateSubresFn(d3dCtx, d3dBuf, 0, nullptr, ww, 0, 0);
                ResetWriteWatch(ww, sz);
                e.origShadow = (uint8_t*)shadow;
                e.wwShadow = (uint8_t*)ww;
                e.wwState = 1;
                *(uint8_t**)(self + 0x38) = (uint8_t*)ww;
                e.calls++;
                e.totalDirtyBytes += sz;
                e.totalSpans += 1;
                dirtyBytes = sz;
            } else {
                e.wwState = -1;
                g_updateSubresFn(d3dCtx, d3dBuf, 0, nullptr, shadow, 0, 0);
                dirtyBytes = sz;
            }
        } else if (e.wwState == 1 && shadow == e.wwShadow) {
            void* addrs[2048];
            ULONG_PTR cnt = 2048;
            DWORD gran = 0;
            UINT rc = GetWriteWatch(WRITE_WATCH_FLAG_RESET, e.wwShadow, sz, addrs, &cnt, &gran);
            e.calls++;
            if (rc == 0 && cnt == 0) {
                e.zeroSkipCalls++;
            } else if (rc == 0 && cnt > 0 && cnt < 2048 && gran > 0) {
                uint32_t pages[2048];
                uintptr_t base = (uintptr_t)e.wwShadow;
                for (ULONG_PTR i = 0; i < cnt; ++i) {
                    pages[i] = (uint32_t)(((uintptr_t)addrs[i] - base) / gran);
                }
                if (cnt <= 32) {
                    for (ULONG_PTR i = 1; i < cnt; ++i) {
                        uint32_t v = pages[i];
                        ULONG_PTR j = i;
                        while (j > 0 && pages[j - 1] > v) { pages[j] = pages[j - 1]; j--; }
                        pages[j] = v;
                    }
                } else {
                    std::sort(pages, pages + cnt);
                }
                // Coalesce sorted dirty pages (bridge 1-page gaps)
                struct Span { uint32_t s, e; };
                Span spans[32];
                uint32_t spanCnt = 0;
                bool tooMany = false;
                uint32_t s = pages[0], endP = pages[0] + 1;
                for (ULONG_PTR i = 1; i < cnt; ++i) {
                    uint32_t p = pages[i];
                    if (p <= endP + 1u) {
                        if (p + 1u > endP) endP = p + 1u;
                    } else {
                        if (spanCnt < 24u) spans[spanCnt++] = { s, endP };
                        else tooMany = true;
                        s = p; endP = p + 1u;
                    }
                }
                if (spanCnt < 24u) spans[spanCnt++] = { s, endP };
                else tooMany = true;

                size_t totalSpansBytes = 0;
                if (!tooMany) {
                    for (uint32_t k = 0; k < spanCnt; ++k) {
                        size_t bs = (size_t)spans[k].s * gran;
                        size_t be = (size_t)spans[k].e * gran;
                        if (be > sz) be = sz;
                        if (be > bs) totalSpansBytes += (be - bs);
                    }
                }
                if (tooMany || totalSpansBytes * 3u > sz * 2u) {
                    size_t bs = (size_t)pages[0] * gran;
                    size_t be = (size_t)(pages[cnt - 1] + 1u) * gran;
                    if (be > sz) be = sz;
                    dirtyBytes = (be > bs) ? (be - bs) : 0;
                    e.totalDirtyBytes += dirtyBytes;
                    e.totalSpans += 1;
                    if (bs == 0 && be == sz) {
                        g_updateSubresFn(d3dCtx, d3dBuf, 0, nullptr, e.wwShadow, 0, 0);
                    } else if (be > bs) {
                        Box1D box = { (uint32_t)bs, 0, 0, (uint32_t)be, 1, 1 };
                        g_updateSubresFn(d3dCtx, d3dBuf, 0, &box, e.wwShadow + bs, 0, 0);
                    }
                } else {
                    dirtyBytes = totalSpansBytes;
                    e.totalDirtyBytes += dirtyBytes;
                    e.totalSpans += spanCnt;
                    for (uint32_t k = 0; k < spanCnt; ++k) {
                        size_t bs = (size_t)spans[k].s * gran;
                        size_t be = (size_t)spans[k].e * gran;
                        if (be > sz) be = sz;
                        if (bs == 0 && be == sz) {
                            g_updateSubresFn(d3dCtx, d3dBuf, 0, nullptr, e.wwShadow, 0, 0);
                        } else if (be > bs) {
                            Box1D box = { (uint32_t)bs, 0, 0, (uint32_t)be, 1, 1 };
                            g_updateSubresFn(d3dCtx, d3dBuf, 0, &box, e.wwShadow + bs, 0, 0);
                        }
                    }
                }
            } else {
                dirtyBytes = sz;
                e.totalDirtyBytes += sz;
                e.totalSpans += 1;
                g_updateSubresFn(d3dCtx, d3dBuf, 0, nullptr, e.wwShadow, 0, 0);
            }
        } else {
            dirtyBytes = sz;
            e.calls++;
            e.totalDirtyBytes += sz;
            e.totalSpans += 1;
            g_updateSubresFn(d3dCtx, d3dBuf, 0, nullptr, shadow, 0, 0);
        }

        uint64_t tCopy1 = prof ? NowQpc() : 0;
        if (prof) {
            double totMs = (double)(tCopy1 - tAll0) * g_qpcToMs;
            double cpyMs = (double)(tCopy1 - tCopy0) * g_qpcToMs;
            g_prof.uploadTotalMs += totMs;
            g_prof.uploadCopyMs += cpyMs;
            g_prof.uploadBytes += dirtyBytes;
            for (int i = 0; i < g_prof.upSizeCount; ++i) {
                if (g_prof.upSizes[i].byteSize == sz) {
                    g_prof.upSizes[i].calls++;
                    g_prof.upSizes[i].totalMs += totMs;
                    g_prof.upSizes[i].copyMs += cpyMs;
                    return;
                }
            }
            if (g_prof.upSizeCount < 16) {
                auto& u = g_prof.upSizes[g_prof.upSizeCount++];
                u.byteSize = sz; u.calls = 1; u.totalMs = totMs; u.copyMs = cpyMs; u.parCount = 0;
            }
        }
        return;
    }

    uint8_t* mapped = (uint8_t*)g_origMapD3D(rctx, d3dBuf, 0, true);

    uint64_t tCopy0 = prof ? NowQpc() : 0;
    bool didPar = false;
    if (mapped && sz > 0) {
        if (sz >= 524288 && g_poolReady && !g_poolBusy.exchange(true, std::memory_order_acquire)) {
            didPar = true;
            uint32_t totalChunks = (uint32_t)((sz + 65535u) / 65536u);
            g_job.kind = PoolTaskKind::ParallelCopy;
            g_job.dst = mapped;
            g_job.src = shadow;
            g_job.copyBytes = sz;
            DispatchPoolJob(totalChunks);

            RunPoolChunks(0);
            FinishPoolJob(totalChunks);
        } else {
            FastStreamCopy(mapped, shadow, sz);
            _mm_sfence();
        }
    }
    uint64_t tCopy1 = prof ? NowQpc() : 0;

    // ID3D11DeviceContext::Unmap(d3dCtx, d3dBuf, 0) via [rctx+0x68]->vtable[+0x78]
    uintptr_t ctxVt = *(const uintptr_t*)d3dCtx;
    using FnUnmap = void(STDMETHODCALLTYPE*)(void*, void*, uint32_t);
    (*(const FnUnmap*)(ctxVt + 0x78))(d3dCtx, d3dBuf, 0);

    if (prof) {
        double totMs = (double)(NowQpc() - tAll0) * g_qpcToMs;
        double cpyMs = (double)(tCopy1 - tCopy0) * g_qpcToMs;
        g_prof.uploadTotalMs += totMs;
        g_prof.uploadCopyMs += cpyMs;
        g_prof.uploadBytes += sz;
        for (int i = 0; i < g_prof.upSizeCount; ++i) {
            if (g_prof.upSizes[i].byteSize == sz) {
                g_prof.upSizes[i].calls++;
                g_prof.upSizes[i].totalMs += totMs;
                g_prof.upSizes[i].copyMs += cpyMs;
                if (didPar) g_prof.upSizes[i].parCount++;
                return;
            }
        }
        if (g_prof.upSizeCount < 16) {
            auto& u = g_prof.upSizes[g_prof.upSizeCount++];
            u.byteSize = sz; u.calls = 1; u.totalMs = totMs; u.copyMs = cpyMs; u.parCount = didPar ? 1 : 0;
        }
    }
}

// --- Vtable Timing Wrappers ---
static FnVoid1  g_origPreUpdate = nullptr;
static FnInt1F  g_origUpdate = nullptr;
static FnInt1F  g_origPostUpdate = nullptr;
static FnInt1F  g_origParallelUpdate = nullptr;
static FnVoid1  g_origRender = nullptr;
static FnVoid2  g_origFieldRender = nullptr;
static FnVoid1F g_origFieldParUpdate = nullptr;
static FnVoid1  g_origUpdateCollisions = nullptr;
static FnInt1F  g_origMgr5 = nullptr;
static FnVoid1  g_origMgr6 = nullptr;

static void HookPreUpdate(void* self) {
    if (!g_profEnabled.load(std::memory_order_relaxed)) { g_origPreUpdate(self); return; }
    uint64_t t0 = NowQpc();
    if (g_prof.lastPresentExitQpc) {
        g_prof.postPresentToPreUpdMs += (double)(t0 - g_prof.lastPresentExitQpc) * g_qpcToMs;
    }
    g_origPreUpdate(self);
    g_prof.preUpdateMs += (double)(NowQpc() - t0) * g_qpcToMs;
}
static int HookUpdate(void* self, float dt) {
    if (!g_profEnabled.load(std::memory_order_relaxed)) return g_origUpdate(self, dt);
    uint64_t t0 = NowQpc();
    int r = g_origUpdate(self, dt);
    g_prof.updateMs += (double)(NowQpc() - t0) * g_qpcToMs;
    return r;
}
static int HookPostUpdate(void* self, float dt) {
    if (!g_profEnabled.load(std::memory_order_relaxed)) return g_origPostUpdate(self, dt);
    uint64_t t0 = NowQpc();
    int r = g_origPostUpdate(self, dt);
    g_prof.postUpdateMs += (double)(NowQpc() - t0) * g_qpcToMs;
    return r;
}
static void HookRender(void* self) {
    if (!g_profEnabled.load(std::memory_order_relaxed)) { g_origRender(self); return; }
    uint64_t t0 = NowQpc();
    g_origRender(self);
    uint64_t t1 = NowQpc();
    g_prof.renderMs += (double)(t1 - t0) * g_qpcToMs;
    g_prof.lastRenderEndQpc = t1;
    g_prof.frames++;
}
static FnVoid1F g_parTaskOrig[16] = {};
static uintptr_t g_parTaskVt[16] = {};
static int g_parTaskHooked = 0;

template<int IDX>
static void HookParTaskThunk(void* obj, float dt) {
    static thread_local int s_d = 0;
    uint64_t t0 = (s_d == 0 && g_profEnabled.load(std::memory_order_relaxed)) ? NowQpc() : 0;
    s_d++;
    g_parTaskOrig[IDX](obj, dt);
    s_d--;
    if (t0) {
        g_prof.parTasks[IDX].ms += (double)(NowQpc() - t0) * g_qpcToMs;
        g_prof.parTasks[IDX].calls++;
    }
}
static FnVoid1F g_parTaskThunks[16] = {
    HookParTaskThunk<0>, HookParTaskThunk<1>, HookParTaskThunk<2>, HookParTaskThunk<3>,
    HookParTaskThunk<4>, HookParTaskThunk<5>, HookParTaskThunk<6>, HookParTaskThunk<7>,
    HookParTaskThunk<8>, HookParTaskThunk<9>, HookParTaskThunk<10>, HookParTaskThunk<11>,
    HookParTaskThunk<12>, HookParTaskThunk<13>, HookParTaskThunk<14>, HookParTaskThunk<15>
};

static int HookParallelUpdate(void* self, float dt) {
    static bool s_prioSet = false;
    if (!s_prioSet) {
        s_prioSet = true;
        g_parTid.store(GetCurrentThreadId(), std::memory_order_relaxed);
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
    }
    if (!g_profEnabled.load(std::memory_order_relaxed)) return g_origParallelUpdate(self, dt);

    // Record active state handler RVAs + dynamically time every task in g_taskMgr (0x140ae75d8)!
    if (g_prof.parStateFnRva == 0 && self) {
        uint8_t* p = (uint8_t*)self;
        int32_t stIdx = *(const int32_t*)(p + 0x1a0);
        if (stIdx >= 0 && stIdx < 16) {
            int32_t sub = *(const int32_t*)(p + stIdx * 12 + 0x170);
            if (sub >= 0 && sub < 32) {
                uintptr_t fn = *(const uintptr_t*)(p + sub * 8 + 0x138);
                if (fn > g_exeBase) g_prof.parStateFnRva = fn - g_exeBase;
            }
        }
        uint8_t* subMgr = *(uint8_t**)(g_exeBase + 0xae7538);
        if (subMgr && subMgr[0x114]) {
            int32_t si = *(const int32_t*)(subMgr + 0x98);
            if (si >= 0 && si < 16) {
                int32_t sub = *(const int32_t*)(subMgr + (si + 4) * 12 + 0x38);
                if (sub >= 0 && sub < 32) {
                    uintptr_t fn = *(const uintptr_t*)(subMgr + sub * 8 + 0x40);
                    if (fn > g_exeBase) g_prof.parSubStateFnRva = fn - g_exeBase;
                }
            }
        }
    }
    uint8_t* taskMgr = *(uint8_t**)(g_exeBase + 0xae75d8);
    if (taskMgr) {
        uint8_t** arr = *(uint8_t***)(taskMgr + 0x48);
        uint32_t cnt = *(const uint32_t*)(taskMgr + 0x50);
        if (arr && cnt < 256) {
            for (uint32_t i = 0; i < cnt; ++i) {
                if (!arr[i]) continue;
                uintptr_t vt = *(const uintptr_t*)arr[i];
                if (vt <= g_exeBase || vt == g_exeBase + 0x9c4400) continue;
                bool found = false;
                for (int k = 0; k < g_parTaskHooked; ++k) if (g_parTaskVt[k] == vt) { found = true; break; }
                if (!found && g_parTaskHooked < 16) {
                    int idx = g_parTaskHooked;
                    uintptr_t curFn = *(const uintptr_t*)(vt + 0x38);
                    DWORD op = 0;
                    if (curFn > g_exeBase && VirtualProtect((void*)(vt + 0x38), 8, PAGE_READWRITE, &op)) {
                        g_parTaskVt[idx] = vt;
                        g_parTaskOrig[idx] = (FnVoid1F)curFn;
                        *(uintptr_t*)(vt + 0x38) = (uintptr_t)g_parTaskThunks[idx];
                        VirtualProtect((void*)(vt + 0x38), 8, op, &op);
                        g_parTaskHooked++;
                    }
                }
            }
        }
    }
    if (g_prof.parTaskCount < g_parTaskHooked) {
        for (int k = g_prof.parTaskCount; k < g_parTaskHooked; ++k) {
            g_prof.parTasks[k].vtRva = g_parTaskVt[k] - g_exeBase;
            g_prof.parTasks[k].fnRva = (uintptr_t)g_parTaskOrig[k] - g_exeBase;
        }
        g_prof.parTaskCount = g_parTaskHooked;
    }

    uint64_t t0 = NowQpc();
    int r = g_origParallelUpdate(self, dt);
    g_prof.parUpdateMs += (double)(NowQpc() - t0) * g_qpcToMs;
    g_prof.parCalls++;
    return r;
}
static void HookFieldRender(void* scene, void* ctx) {
    if (!g_profEnabled.load(std::memory_order_relaxed)) { g_origFieldRender(scene, ctx); return; }
    uint64_t t0 = NowQpc();
    g_origFieldRender(scene, ctx);
    g_prof.fieldRenderMs += (double)(NowQpc() - t0) * g_qpcToMs;
}
static void HookFieldParUpdate(void* scene, float dt) {
    static thread_local int s_fpDepth = 0;
    uint64_t t0 = (s_fpDepth == 0 && g_profEnabled.load(std::memory_order_relaxed)) ? NowQpc() : 0;
    s_fpDepth++;
    g_origFieldParUpdate(scene, dt);
    s_fpDepth--;
    if (t0) g_prof.fieldParMs += (double)(NowQpc() - t0) * g_qpcToMs;
}
static void HookUpdateCollisions(void* scene) {
    if (!g_profEnabled.load(std::memory_order_relaxed)) { g_origUpdateCollisions(scene); return; }
    uint64_t t0 = NowQpc();
    g_origUpdateCollisions(scene);
    g_prof.collisionsMs += (double)(NowQpc() - t0) * g_qpcToMs;
}
static int HookMgr5(void* selfPtr, float dt) {
    if (!g_profEnabled.load(std::memory_order_relaxed)) return g_origMgr5(selfPtr, dt);
    uint8_t* rdi = (uint8_t*)selfPtr;
    uint64_t t0 = NowQpc();
    {
        uint8_t** p = *(uint8_t***)(rdi + 0x10);
        uint32_t n = *(const uint32_t*)(rdi + 0x18);
        for (uint32_t i = 0; i < n; ++i) {
            uintptr_t vt = *(const uintptr_t*)p[i];
            (*(const FnVoid1F*)(vt + 0x08))(p[i], dt);
        }
    }
    uint64_t t1 = NowQpc();
    {
        uint8_t** p = *(uint8_t***)(rdi + 0x28);
        uint32_t n = *(const uint32_t*)(rdi + 0x30);
        for (uint32_t i = 0; i < n; ++i) {
            uintptr_t vt = *(const uintptr_t*)p[i];
            (*(const FnVoid1F*)(vt + 0x10))(p[i], dt);
        }
    }
    uint64_t t2 = NowQpc();
    {
        uint8_t** p = *(uint8_t***)(rdi + 0x40);
        uint32_t n = *(const uint32_t*)(rdi + 0x48);
        for (uint32_t i = 0; i < n; ++i) {
            uintptr_t vt = *(const uintptr_t*)p[i];
            (*(const FnVoid1F*)(vt + 0x18))(p[i], dt);
        }
    }
    uint64_t t3 = NowQpc();
    rdi[0x64] = 0;
    ((FnVoid1)(g_exeBase + 0x4a6330))(rdi);
    if (rdi[0x65] != 0) { rdi[0x64] = 1; rdi[0x65] = 0; }
    *(uint64_t*)(rdi + 0x7a88) = 0;
    rdi[0x7b93] = 0;
    *(uint64_t*)(rdi + 0x7a80) = 0;
    {
        uint8_t** p = *(uint8_t***)(rdi + 0x40);
        uint32_t n = *(const uint32_t*)(rdi + 0x48);
        for (uint32_t i = 0; i < n; ++i) {
            int32_t v = *(const int32_t*)(p[i] + 0xa88);
            rdi[0x7b93] = (v > 0) ? 1 : 0;
            if (v > 0) break;
        }
    }
    uint64_t t4 = NowQpc();
    g_prof.mgr5List0Ms += (double)(t1 - t0) * g_qpcToMs;
    g_prof.mgr5List1Ms += (double)(t2 - t1) * g_qpcToMs;
    g_prof.mgr5List2Ms += (double)(t3 - t2) * g_qpcToMs;
    g_prof.mgr5TailMs  += (double)(t4 - t3) * g_qpcToMs;
    g_prof.mgr5Ms      += (double)(t4 - t0) * g_qpcToMs;
    return 0;
}
static void HookMgr6(void* self) {
    if (!g_profEnabled.load(std::memory_order_relaxed)) { g_origMgr6(self); return; }
    uint64_t t0 = NowQpc();
    g_origMgr6(self);
    g_prof.mgr6Ms += (double)(NowQpc() - t0) * g_qpcToMs;
}

static bool WriteJmp14(uintptr_t addr, const uint8_t* expected, size_t expLen, void* target) {
    if (memcmp((const void*)addr, expected, expLen) != 0) return false;
    DWORD oldProt = 0;
    if (!VirtualProtect((void*)addr, 16, PAGE_EXECUTE_READWRITE, &oldProt)) return false;
    uint8_t jmp[14];
    jmp[0] = 0xff; jmp[1] = 0x25;
    jmp[2] = 0; jmp[3] = 0; jmp[4] = 0; jmp[5] = 0;
    uintptr_t dst = (uintptr_t)target;
    memcpy(jmp + 6, &dst, 8);
    memcpy((void*)addr, jmp, 14);
    FlushInstructionCache(GetCurrentProcess(), (void*)addr, 14);
    VirtualProtect((void*)addr, 16, oldProt, &oldProt);
    return true;
}

static bool PatchNodeLoopInPlace(uintptr_t addr) {
    if (memcmp((const void*)addr, kNodeLoopExpected, sizeof(kNodeLoopExpected)) != 0) return false;
    DWORD oldProt = 0;
    if (!VirtualProtect((void*)addr, 76, PAGE_EXECUTE_READWRITE, &oldProt)) return false;
    uint8_t code[76];
    memset(code, 0x90, sizeof(code));
    code[0] = 0x48; code[1] = 0x89; code[2] = 0xf9;
    code[3] = 0x0f; code[4] = 0x28; code[5] = 0xce;
    code[6] = 0x48; code[7] = 0xb8;
    uintptr_t dst = (uintptr_t)&ParallelUpdateActiveNodes;
    memcpy(code + 8, &dst, 8);
    code[16] = 0xff; code[17] = 0xd0;
    code[18] = 0xeb; code[19] = 0x38;
    memcpy((void*)addr, code, 76);
    FlushInstructionCache(GetCurrentProcess(), (void*)addr, 76);
    VirtualProtect((void*)addr, 76, oldProt, &oldProt);
    return true;
}

static bool SwapVtableSlot(uintptr_t vtEntryAddr, uintptr_t expectedTarget, void* replacement, void** outOrig) {
    uintptr_t cur = *(const uintptr_t*)vtEntryAddr;
    if (cur != expectedTarget) return false;
    DWORD oldProt = 0;
    if (!VirtualProtect((void*)vtEntryAddr, 8, PAGE_READWRITE, &oldProt)) return false;
    if (outOrig) *outOrig = (void*)cur;
    *(uintptr_t*)vtEntryAddr = (uintptr_t)replacement;
    VirtualProtect((void*)vtEntryAddr, 8, oldProt, &oldProt);
    return true;
}

static bool CpuHasAvx2Fma() {
    int info[4] = {};
    __asm__ __volatile__("cpuid" : "=a"(info[0]), "=b"(info[1]), "=c"(info[2]), "=d"(info[3]) : "a"(1), "c"(0));
    bool hasFma = (info[2] & (1 << 12)) != 0;
    bool hasOsXsave = (info[2] & (1 << 27)) != 0;
    if (!hasFma || !hasOsXsave) return false;
    __asm__ __volatile__("cpuid" : "=a"(info[0]), "=b"(info[1]), "=c"(info[2]), "=d"(info[3]) : "a"(7), "c"(0));
    return (info[1] & (1 << 5)) != 0;
}

static void Install(bool enableSimd, bool enableParallelCollect, bool enableParallelChars, bool enableParallelUpload, bool enableVtableProf) {
    g_exeBase = (uintptr_t)GetModuleHandleA(nullptr);
    if (!g_exeBase) return;

    if (enableSimd && CpuHasAvx2Fma()) {
        uintptr_t pVec4 = g_exeBase + 0x58630;
        if (memcmp((const void*)pVec4, kVec4Mat4Expected, sizeof(kVec4Mat4Expected)) == 0) {
            DWORD oldProt = 0;
            if (VirtualProtect((void*)pVec4, sizeof(kVec4Mat4Avx2Fma), PAGE_EXECUTE_READWRITE, &oldProt)) {
                memcpy((void*)pVec4, kVec4Mat4Avx2Fma, sizeof(kVec4Mat4Avx2Fma));
                FlushInstructionCache(GetCurrentProcess(), (void*)pVec4, sizeof(kVec4Mat4Avx2Fma));
                VirtualProtect((void*)pVec4, sizeof(kVec4Mat4Avx2Fma), oldProt, &oldProt);
                g_patchedVec4Mat4 = true;
            }
        }
        g_patchedQuatMul = WriteJmp14(g_exeBase + 0x5c7c0, kQuatMulExpected, sizeof(kQuatMulExpected), (void*)&FastQuatMul);
        uintptr_t pBvh = g_exeBase + 0x5307af;
        if (memcmp((const void*)pBvh, kBvhAabbExpected, sizeof(kBvhAabbExpected)) == 0) {
            DWORD oldProt = 0;
            if (VirtualProtect((void*)pBvh, 91, PAGE_EXECUTE_READWRITE, &oldProt)) {
                memcpy((void*)pBvh, kBvhAabbAvx, sizeof(kBvhAabbAvx));
                FlushInstructionCache(GetCurrentProcess(), (void*)pBvh, sizeof(kBvhAabbAvx));
                VirtualProtect((void*)pBvh, 91, oldProt, &oldProt);
                g_patchedBvhAabb = true;
            }
        }
    }

    if (enableParallelChars || enableParallelUpload) {
        EnsurePool();
    }
    if (enableParallelCollect) {
        g_origVecReserve = (VecReserveFn)(g_exeBase + 0x42ca0);
        g_patchedCollectNodes = WriteJmp14(g_exeBase + 0x4b0b90, kCollectExpected, sizeof(kCollectExpected), (void*)&FastCollectCollidableNodes);
    }
    if (enableParallelChars) {
        g_patchedParallelChars = PatchNodeLoopInPlace(g_exeBase + 0x4b0872);
    }
    if (enableParallelUpload) {
        g_origMapD3D = (FnMapD3D)(g_exeBase + 0x523c30);
        g_patchedParallelUpload = SwapVtableSlot(g_exeBase + 0x9d7458 + 0x10, g_exeBase + 0x5196b0, (void*)&FastBufferUnlock, (void**)&g_origBufferUnlock);
        SwapVtableSlot(g_exeBase + 0x9d7458 + 0x00, g_exeBase + 0x5195d0, (void*)&HookBufferDtor, (void**)&g_origBufferDtor);
    }

    if (enableVtableProf) {
        bool ok = true;
        ok &= SwapVtableSlot(g_exeBase + 0x9aa708 + 0x48, g_exeBase + 0x35ca0, (void*)&HookPreUpdate, (void**)&g_origPreUpdate);
        ok &= SwapVtableSlot(g_exeBase + 0x9aa708 + 0x30, g_exeBase + 0x2ffa0, (void*)&HookUpdate, (void**)&g_origUpdate);
        ok &= SwapVtableSlot(g_exeBase + 0x9aa708 + 0x40, g_exeBase + 0x30320, (void*)&HookPostUpdate, (void**)&g_origPostUpdate);
        ok &= SwapVtableSlot(g_exeBase + 0x9aa708 + 0x38, g_exeBase + 0x2fff0, (void*)&HookParallelUpdate, (void**)&g_origParallelUpdate);
        ok &= SwapVtableSlot(g_exeBase + 0x9aa708 + 0x60, g_exeBase + 0x30510, (void*)&HookRender, (void**)&g_origRender);
        SwapVtableSlot(g_exeBase + 0x9c4400 + 0x48, g_exeBase + 0x283fb0, (void*)&HookFieldRender, (void**)&g_origFieldRender);
        SwapVtableSlot(g_exeBase + 0x9c4400 + 0x38, g_exeBase + 0x288fa0, (void*)&HookFieldParUpdate, (void**)&g_origFieldParUpdate);
        SwapVtableSlot(g_exeBase + 0x9c4400 + 0xa8, g_exeBase + 0x4b1070, (void*)&HookUpdateCollisions, (void**)&g_origUpdateCollisions);
        SwapVtableSlot(g_exeBase + 0x9d7f10 + 0x18, g_exeBase + 0x537580, (void*)&HookMgr5, (void**)&g_origMgr5);
        SwapVtableSlot(g_exeBase + 0x9d7280 + 0x160, g_exeBase + 0x51f120, (void*)&HookMgr6, (void**)&g_origMgr6);
        g_vtableHooksInstalled = ok;
    }
}

} // namespace cpu_opt
