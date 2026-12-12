#pragma once
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>

// ============================================================================
// Universal DXBC SM5.0 ShadowMap Patcher (SoraDeckOpt v4)
// Automatically patches ANY ps_5_0 shader that samples t16 (shadowMaps) with
// s13 so it also samples the static 3x3 shadow grids (t28, t29, t30) via cb13!
// Verified across all 3,249 shadowMaps shaders (19,459 sample_c_lz sites):
//   cb13 and t28..t30 are 100% unused in the entire game.
// ============================================================================

namespace dxbc_patcher {

// Microsoft DXBC modified-MD5 checksum (offsets 4..19 cover bytes 20..end)
static void ComputeDxbcMd5(const uint8_t* data, uint32_t len, uint8_t out16[16]) {
    static const uint32_t K[64] = {
        0xd76aa478,0xe8c7b756,0x242070db,0xc1bdceee,0xf57c0faf,0x4787c62a,0xa8304613,0xfd469501,
        0x698098d8,0x8b44f7af,0xffff5bb1,0x895cd7be,0x6b901122,0xfd987193,0xa679438e,0x49b40821,
        0xf61e2562,0xc040b340,0x265e5a51,0xe9b6c7aa,0xd62f105d,0x02441453,0xd8a1e681,0xe7d3fbc8,
        0x21e1cde6,0xc33707d6,0xf4d50d87,0x455a14ed,0xa9e3e905,0xfcefa3f8,0x676f02d9,0x8d2a4c8a,
        0xfffa3942,0x8771f681,0x6d9d6122,0xfde5380c,0xa4beea44,0x4bdecfa9,0xf6bb4b60,0xbebfbc70,
        0x289b7ec6,0xeaa127fa,0xd4ef3085,0x04881d05,0xd9d4d039,0xe6db99e5,0x1fa27cf8,0xc4ac5665,
        0xf4292244,0x432aff97,0xab9423a7,0xfc93a039,0x655b59c3,0x8f0ccc92,0xffeff47d,0x85845dd1,
        0x6fa87e4f,0xfe2ce6e0,0xa3014314,0x4e0811a1,0xf7537e82,0xbd3af235,0x2ad7d2bb,0xeb86d391
    };
    static const uint32_t S[64] = {
        7,12,17,22,7,12,17,22,7,12,17,22,7,12,17,22,
        5,9,14,20,5,9,14,20,5,9,14,20,5,9,14,20,
        4,11,16,23,4,11,16,23,4,11,16,23,4,11,16,23,
        6,10,15,21,6,10,15,21,6,10,15,21,6,10,15,21
    };

    uint32_t a0 = 0x67452301, b0 = 0xefcdab89, c0 = 0x98badcfe, d0 = 0x10325476;
    auto block = [&](const uint32_t M[16]) {
        uint32_t A = a0, B = b0, C = c0, D = d0;
        for (uint32_t i = 0; i < 64; ++i) {
            uint32_t F, g;
            if (i < 16)      { F = (B & C) | ((~B) & D); g = i; }
            else if (i < 32) { F = (D & B) | ((~D) & C); g = (5 * i + 1) & 15; }
            else if (i < 48) { F = B ^ C ^ D;            g = (3 * i + 5) & 15; }
            else             { F = C ^ (B | (~D));       g = (7 * i) & 15; }
            F += A + K[i] + M[g];
            A = D; D = C; C = B;
            B += (F << S[i]) | (F >> (32 - S[i]));
        }
        a0 += A; b0 += B; c0 += C; d0 += D;
    };

    uint32_t fullBlocks = len / 64;
    for (uint32_t i = 0; i < fullBlocks; ++i) {
        uint32_t M[16];
        memcpy(M, data + i * 64, 64);
        block(M);
    }

    uint32_t rem = len % 64;
    uint32_t M[16] = {};
    uint8_t* Mb = (uint8_t*)M;
    if (rem >= 56) {
        memcpy(Mb, data + fullBlocks * 64, rem);
        Mb[rem] = 0x80;
        block(M);
        memset(M, 0, sizeof(M));
        M[0]  = len * 8u;
        M[15] = (len >> 29) | (len << 1) | 1u;
    } else {
        M[0] = len * 8u;
        memcpy(Mb + 4, data + fullBlocks * 64, rem);
        Mb[4 + rem] = 0x80;
        M[15] = (len >> 29) | (len << 1) | 1u;
    }
    block(M);

    memcpy(out16 + 0,  &a0, 4);
    memcpy(out16 + 4,  &b0, 4);
    memcpy(out16 + 8,  &c0, 4);
    memcpy(out16 + 12, &d0, 4);
}

// SM5.0 operand token helpers
static inline uint32_t OpHdr(uint32_t op, uint32_t len, uint32_t flags = 0) {
    return (len << 24) | flags | op;
}
static inline uint32_t TempMask(uint32_t mask4) {
    // 4-comp (2), mask mode (0<<2), mask (mask4<<4), type=TEMP(0<<12), 1D(1<<20), IMM32(0<<22)
    return 0x00100002u | (mask4 << 4);
}
static inline uint32_t TempSwiz(uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
    // 4-comp (2), swizzle mode (1<<2), swiz (bits 4..11), type=TEMP(0<<12), 1D(1<<20)
    return 0x00100006u | ((x | (y << 2) | (z << 4) | (w << 6)) << 4);
}
static inline uint32_t TempSel(uint32_t c) {
    // 4-comp (2), select1 mode (2<<2), comp (c<<4), type=TEMP(0<<12), 1D(1<<20)
    return 0x0010000au | (c << 4);
}
static inline uint32_t CbRelSwiz(uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
    // 4-comp(2), swizzle(1<<2), type=CB(8<<12), 2D(2<<20), dim0=IMM32(0<<22), dim1=IMM32_PLUS_REL(3<<25)
    return 0x06208006u | ((x | (y << 2) | (z << 4) | (w << 6)) << 4);
}
static inline uint32_t CbRelSel(uint32_t c) {
    return 0x0620800au | (c << 4);
}
static inline uint32_t FloatBits(float f) {
    uint32_t u; memcpy(&u, &f, 4); return u;
}

static inline void Emit(std::vector<uint32_t>& out, std::initializer_list<uint32_t> words) {
    out.insert(out.end(), words.begin(), words.end());
}

// Convert a dst write-mask (1=x,2=y,4=z,8=w) to component index (0..3)
static inline uint32_t MaskToComp(uint32_t dstOp) {
    uint32_t m = (dstOp >> 4) & 0xf;
    if (m == 1) return 0;
    if (m == 2) return 1;
    if (m == 4) return 2;
    return 3;
}

static bool PatchShadowMapsDXBC(const void* bc, size_t len, std::vector<uint8_t>& out) {
    if (!bc || len < 36) return false;
    const uint8_t* src = (const uint8_t*)bc;
    if (memcmp(src, "DXBC", 4) != 0) return false;

    uint32_t numChunks = 0;
    memcpy(&numChunks, src + 28, 4);
    if (numChunks == 0 || numChunks > 32 || 32 + numChunks * 4 > len) return false;

    std::vector<uint32_t> chunkOffs(numChunks);
    memcpy(chunkOffs.data(), src + 32, numChunks * 4);

    int shexIdx = -1;
    for (uint32_t i = 0; i < numChunks; ++i) {
        if (chunkOffs[i] + 8 <= len && memcmp(src + chunkOffs[i], "SHEX", 4) == 0) {
            shexIdx = (int)i;
            break;
        }
    }
    if (shexIdx < 0) return false;

    uint32_t shexOff = chunkOffs[shexIdx];
    uint32_t shexBytes = 0;
    memcpy(&shexBytes, src + shexOff + 4, 4);
    if (shexOff + 8 + shexBytes > len || (shexBytes & 3) != 0 || shexBytes < 16) return false;

    uint32_t numDw = shexBytes / 4;
    std::vector<uint32_t> dw(numDw);
    memcpy(dw.data(), src + shexOff + 8, shexBytes);

    // Must be Pixel Shader 5.0 (type 0 = PS, major=5, minor=0 -> 0x00000050)
    if ((dw[0] >> 16) != 0) return false;

    // Pass 1: Verify t16 texture2darray exists, cb13 & t28..t30 are unused, find insert sites & sample_c_lz count
    bool hasT16 = false, conflict = false;
    int dclTempsPos = -1;
    int lastDclCbPos = -1;
    int t16DclPos = -1;
    uint32_t origTemps = 0;
    int patchSites = 0;

    for (uint32_t p = 2; p < numDw; ) {
        uint32_t tok = dw[p];
        uint32_t op = tok & 0x7ffu;
        uint32_t ilen = (op == 0x35u) ? dw[p + 1] : ((tok >> 24) & 0x7fu);
        if (ilen == 0 || p + ilen > numDw) return false;

        if (op == 0x59u && ilen >= 4) { // DCL_CONSTANT_BUFFER
            lastDclCbPos = (int)p;
            if (dw[p + 2] == 13u) conflict = true;
        } else if (op == 0x58u && ilen >= 4) { // DCL_RESOURCE
            uint32_t resIdx = dw[p + 2];
            uint32_t dim = (tok >> 11) & 0x1fu; // 8 = TEXTURE2DARRAY
            if (resIdx == 16u && dim == 8u) { hasT16 = true; t16DclPos = (int)p; }
            if (resIdx >= 28u && resIdx <= 30u) conflict = true;
        } else if (op == 0x68u && ilen == 2) { // DCL_TEMPS
            dclTempsPos = (int)p;
            origTemps = dw[p + 1];
        } else if (op == 0x47u && ilen == 13 &&
                   dw[p + 7] == 0x107006u && dw[p + 8] == 16u &&
                   dw[p + 9] == 0x106000u && dw[p + 10] == 13u &&
                   (dw[p + 3] & 0x803ff000u) == 0x100000u &&
                   (dw[p + 5] & 0x803ff000u) == 0x100000u &&
                   (dw[p + 11] & 0x803ff000u) == 0x100000u) {
            patchSites++;
        }
        p += ilen;
    }

    if (!hasT16 || conflict || dclTempsPos < 0 || lastDclCbPos < 0 || t16DclPos < 0 || patchSites == 0 || origTemps + 2 > 4096) return false;

    const uint32_t rA = origTemps + 0;
    const uint32_t rB = origTemps + 1;

    // Helper: emit static shadow lookup (assumes rA.xyz = uv, rA.w = refZ) and clamp targetReg by static * scaleVal
    auto emitStaticShadowClamp = [&](std::vector<uint32_t>& outDw, uint32_t targetOp, uint32_t targetIdx, float scaleVal) {
        uint32_t targetComp = MaskToComp(targetOp);
        uint32_t targetSel = TempSel(targetComp);

        // 3. Combined early-out: (target > 0.001) && (casc < 2.5)
        Emit(outDw, { OpHdr(0x31, 7), TempMask(0x1), rB, 0x4001u, FloatBits(0.001f), targetSel, targetIdx });
        Emit(outDw, { OpHdr(0x31, 7), TempMask(0x2), rB, TempSel(2), rA, 0x4001u, FloatBits(2.5f) });
        Emit(outDw, { OpHdr(0x01, 7), TempMask(0x1), rB, TempSel(0), rB, TempSel(1), rB });
        Emit(outDw, { OpHdr(0x1f, 3, 0x40000u), TempSel(0), rB });             // if_nz (target>0.001 && casc<2.5)

        // 4. Cascade index in rB.x + valid check
        Emit(outDw, { OpHdr(0x1c, 5), TempMask(0x1), rB, TempSel(2), rA });    // ftou rB.x, rA.z
        Emit(outDw, { OpHdr(0x31, 10), TempMask(0x2), rB, 0x4001u, FloatBits(0.5f), CbRelSel(3), 13u, 0u, TempSel(0), rB });
        Emit(outDw, { OpHdr(0x1f, 3, 0x40000u), TempSel(1), rB });             // if_nz valid

        // 5. Compute gridUV into rB.yz (rA.xyz free after this!)
        Emit(outDw, { OpHdr(0x36, 5), TempMask(0x4), rA, 0x4001u, FloatBits(1.0f) });
        Emit(outDw, { OpHdr(0x10, 10), TempMask(0x2), rB, TempSwiz(0,1,2,0), rA, CbRelSwiz(0,1,2,0), 13u, 0u, TempSel(0), rB });
        Emit(outDw, { OpHdr(0x10, 10), TempMask(0x4), rB, TempSwiz(0,1,2,0), rA, CbRelSwiz(0,1,2,0), 13u, 3u, TempSel(0), rB });

        // 6. Bounds check: guv in [0, 3)^2 -> rB.w
        Emit(outDw, { OpHdr(0x1d, 10), TempMask(0x3), rA, TempSwiz(1,2,0,0), rB, 0x4002u, FloatBits(0.0f), FloatBits(0.0f), 0u, 0u });
        Emit(outDw, { OpHdr(0x01, 7), TempMask(0x1), rA, TempSel(0), rA, TempSel(1), rA });
        Emit(outDw, { OpHdr(0x31, 7), TempMask(0x2), rA, TempSel(1), rB, 0x4001u, FloatBits(3.0f) });
        Emit(outDw, { OpHdr(0x01, 7), TempMask(0x1), rA, TempSel(0), rA, TempSel(1), rA });
        Emit(outDw, { OpHdr(0x31, 7), TempMask(0x2), rA, TempSel(2), rB, 0x4001u, FloatBits(3.0f) });
        Emit(outDw, { OpHdr(0x01, 7), TempMask(0x8), rB, TempSel(0), rA, TempSel(1), rA });
        Emit(outDw, { OpHdr(0x1f, 3, 0x40000u), TempSel(3), rB });             // if_nz inBounds

        // 7. Tile index in rB.w, frac(guv) in rA.xy, load td.xyz into rB.yzw (keeping rB.x = cascIdx!)
        Emit(outDw, { OpHdr(0x41, 5), TempMask(0x3), rA, TempSwiz(1,2,0,0), rB }); // round_ni rA.xy, rB.yz
        Emit(outDw, { OpHdr(0x1b, 5), TempMask(0x3), rA, TempSwiz(0,1,0,0), rA }); // ftoi rA.xy, rA.xy
        Emit(outDw, { OpHdr(0x23, 9), TempMask(0x8), rB, TempSel(1), rA, 0x4001u, 3u, TempSel(0), rA });
        Emit(outDw, { OpHdr(0x23, 9), TempMask(0x8), rB, TempSel(0), rB, 0x4001u, 9u, TempSel(3), rB });
        Emit(outDw, { OpHdr(0x1a, 5), TempMask(0x3), rA, TempSwiz(1,2,0,0), rB }); // frc rA.xy, rB.yz
        Emit(outDw, { OpHdr(0x36, 8), TempMask(0xe), rB, CbRelSwiz(0,0,1,2), 13u, 6u, TempSel(3), rB }); // mov rB.yzw, cb13[rB.w+6].xxyz

        // 8. Check td.x (rB.y) >= 0
        Emit(outDw, { OpHdr(0x1d, 7), TempMask(0x4), rA, TempSel(1), rB, 0x4001u, FloatBits(0.0f) });
        Emit(outDw, { OpHdr(0x1f, 3, 0x40000u), TempSel(2), rA });             // if_nz td.x >= 0

        // 9. rA.z = slice (rB.y), rA.w = sc.z * scale (rB.z) + bias (rB.w)
        Emit(outDw, { OpHdr(0x36, 5), TempMask(0x4), rA, TempSel(1), rB });
        Emit(outDw, { OpHdr(0x32, 9), TempMask(0x8), rA, TempSel(3), rA, TempSel(2), rB, TempSel(3), rB });

        // 10. Sample t28 / t29 / t30 based on rB.x into rB.z
        Emit(outDw, { OpHdr(0x20, 7), TempMask(0x2), rB, TempSel(0), rB, 0x4001u, 0u });
        Emit(outDw, { OpHdr(0x1f, 3, 0x40000u), TempSel(1), rB });
        Emit(outDw, { 0x8d000047u, 0x80000202u, 0x155543u, TempMask(0x4), rB, TempSwiz(0,1,2,0), rA, 0x107006u, 28u, 0x106000u, 13u, TempSel(3), rA });
        Emit(outDw, { OpHdr(0x12, 1) });
        Emit(outDw, { OpHdr(0x20, 7), TempMask(0x2), rB, TempSel(0), rB, 0x4001u, 1u });
        Emit(outDw, { OpHdr(0x1f, 3, 0x40000u), TempSel(1), rB });
        Emit(outDw, { 0x8d000047u, 0x80000202u, 0x155543u, TempMask(0x4), rB, TempSwiz(0,1,2,0), rA, 0x107006u, 29u, 0x106000u, 13u, TempSel(3), rA });
        Emit(outDw, { OpHdr(0x12, 1) });
        Emit(outDw, { 0x8d000047u, 0x80000202u, 0x155543u, TempMask(0x4), rB, TempSwiz(0,1,2,0), rA, 0x107006u, 30u, 0x106000u, 13u, TempSel(3), rA });
        Emit(outDw, { OpHdr(0x15, 1) });
        Emit(outDw, { OpHdr(0x15, 1) });

        // 11. Scale static shadow if hoisting out of an N-tap PCF accumulation loop
        if (scaleVal != 1.0f) {
            Emit(outDw, { OpHdr(0x38, 7), TempMask(0x4), rB, TempSel(2), rB, 0x4001u, FloatBits(scaleVal) });
        }

        // 12. Combine dynamic & static shadow: min target, target, rB.z
        Emit(outDw, { OpHdr(0x33, 7), targetOp, targetIdx, targetSel, targetIdx, TempSel(2), rB });

        Emit(outDw, { OpHdr(0x15, 1) }); // endif td.x >= 0
        Emit(outDw, { OpHdr(0x15, 1) }); // endif inBounds
        Emit(outDw, { OpHdr(0x15, 1) }); // endif valid
        Emit(outDw, { OpHdr(0x15, 1) }); // endif target && casc<2.5
    };

    // Pass 2: Build patched SHEX DWORD stream
    // Track recent `ige rTmp, rCnt, l(N)` so we can hoist static shadow lookup OUT of 10-tap PCF loops (10x faster!)
    std::vector<uint32_t> ndw;
    ndw.reserve(numDw + patchSites * 145 + 20);
    ndw.push_back(dw[0]);
    ndw.push_back(0); // patched total dword length filled at end

    uint32_t lastLoopCount = 0;
    for (uint32_t p = 2; p < numDw; ) {
        uint32_t tok = dw[p];
        uint32_t op = tok & 0x7ffu;
        uint32_t ilen = (op == 0x35u) ? dw[p + 1] : ((tok >> 24) & 0x7fu);

        if (op == 0x30u) {
            lastLoopCount = 0; // loop start
        } else if (op == 0x21u && ilen == 7 && dw[p + 5] == 0x4001u) {
            // ige rTmp, rCnt, l(N)
            lastLoopCount = dw[p + 6];
        }

        if ((int)p == lastDclCbPos) {
            for (uint32_t k = 0; k < ilen; ++k) ndw.push_back(dw[p + k]);
            Emit(ndw, { 0x04000859u, 0x00208e46u, 13u, 33u });       // dcl_constantBuffer cb13[33], dynamicIndexed
            p += ilen;
            continue;
        }
        if ((int)p == t16DclPos) {
            for (uint32_t k = 0; k < ilen; ++k) ndw.push_back(dw[p + k]);
            Emit(ndw, { 0x04004058u, 0x00107000u, 28u, 0x5555u });   // dcl_resource_texture2darray t28
            Emit(ndw, { 0x04004058u, 0x00107000u, 29u, 0x5555u });   // dcl_resource_texture2darray t29
            Emit(ndw, { 0x04004058u, 0x00107000u, 30u, 0x5555u });   // dcl_resource_texture2darray t30
            p += ilen;
            continue;
        }
        if ((int)p == dclTempsPos) {
            Emit(ndw, { 0x02000068u, origTemps + 2u });              // dcl_temps N+2 (minimal VGPR pressure!)
            p += ilen;
            continue;
        }

        if (op == 0x47u && ilen == 13 &&
            dw[p + 7] == 0x107006u && dw[p + 8] == 16u &&
            dw[p + 9] == 0x106000u && dw[p + 10] == 13u &&
            (dw[p + 3] & 0x803ff000u) == 0x100000u &&
            (dw[p + 5] & 0x803ff000u) == 0x100000u &&
            (dw[p + 11] & 0x803ff000u) == 0x100000u) {

            uint32_t dstOp  = dw[p + 3];
            uint32_t dstIdx = dw[p + 4];
            uint32_t uvOp   = dw[p + 5];
            uint32_t uvIdx  = dw[p + 6];
            uint32_t refOp  = dw[p + 11];
            uint32_t refIdx = dw[p + 12];

            // Detect Falcom's N-tap PCF accumulation loop:
            //   sample_c_lz rDst, rUV, t16, s13, rRef
            //   add rAcc, rAcc, rDst  (op=0x00, len=7, TEMP dst)
            //   iadd rCnt, rCnt, l(1) (op=0x1e, len=7)
            //   endloop               (op=0x16, len=1)
            bool isPcfLoop = false;
            uint32_t accOp = 0, accIdx = 0;
            uint32_t pAdd = p + 13;
            if (lastLoopCount >= 2u && lastLoopCount <= 64u && pAdd + 15 <= numDw) {
                uint32_t tAdd = dw[pAdd];
                uint32_t opAdd = tAdd & 0x7ffu, lenAdd = (tAdd >> 24) & 0x7fu;
                if (opAdd == 0x00u && lenAdd == 7u && (dw[pAdd + 1] & 0x803ff000u) == 0x100000u) {
                    uint32_t pIadd = pAdd + 7;
                    uint32_t tIadd = dw[pIadd];
                    uint32_t opIadd = tIadd & 0x7ffu, lenIadd = (tIadd >> 24) & 0x7fu;
                    if (opIadd == 0x1eu && lenIadd == 7u) {
                        uint32_t pEnd = pIadd + 7;
                        if (pEnd < numDw && (dw[pEnd] & 0x7ffu) == 0x16u && ((dw[pEnd] >> 24) & 0x7fu) == 1u) {
                            isPcfLoop = true;
                            accOp = dw[pAdd + 1];
                            accIdx = dw[pAdd + 2];
                        }
                    }
                }
            }

            // 1. Copy uv.xyz -> rA.xyz and refZ -> rA.w BEFORE original sample_c_lz
            Emit(ndw, { OpHdr(0x36, 5), TempMask(0x7), rA, uvOp, uvIdx });
            Emit(ndw, { OpHdr(0x36, 5), TempMask(0x8), rA, refOp, refIdx });

            // 2. Original sample_c_lz (dynamic shadow casters in t16)
            for (uint32_t k = 0; k < 13; ++k) ndw.push_back(dw[p + k]);

            if (isPcfLoop) {
                // Emit original add (7) + iadd (7)
                for (uint32_t k = 0; k < 14; ++k) ndw.push_back(dw[pAdd + k]);
                // 2-tap dynamic PCF early-out (t16 is 2048x2048 HW 2x2 bilinear PCF; ~96% of pixels have no dynamic caster -> 5x fewer fetches!)
                if (lastLoopCount == 10u && (dw[pAdd + 8] & 0x803ff000u) == 0x100000u) {
                    uint32_t cntOp = dw[pAdd + 8], cntIdx = dw[pAdd + 9];
                    uint32_t cntComp = 0; { uint32_t m = (cntOp >> 4) & 0xfu; while (cntComp < 3 && !(m & (1u << cntComp))) cntComp++; }
                    uint32_t accComp = 0; { uint32_t m = (accOp >> 4) & 0xfu; while (accComp < 3 && !(m & (1u << accComp))) accComp++; }
                    uint32_t cntSel = TempSel(cntComp), accSel = TempSel(accComp);
                    Emit(ndw, { OpHdr(0x20, 7), TempMask(0x1), rB, cntSel, cntIdx, 0x4001u, 2u });               // ieq rB.x, rCnt, l(2)
                    Emit(ndw, { OpHdr(0x1f, 3, 0x40000u), TempSel(0), rB });                                      // if_nz rB.x
                    Emit(ndw, { OpHdr(0x1d, 7), TempMask(0x2), rB, accSel, accIdx, 0x4001u, FloatBits(1.999f) }); // ge rB.y, rAcc, l(1.999)
                    Emit(ndw, { OpHdr(0x1d, 7), TempMask(0x4), rB, 0x4001u, FloatBits(0.001f), accSel, accIdx }); // ge rB.z, l(0.001), rAcc
                    Emit(ndw, { OpHdr(0x3c, 7), TempMask(0x2), rB, TempSel(1), rB, TempSel(2), rB });             // or rB.y, rB.y, rB.z
                    Emit(ndw, { OpHdr(0x1f, 3, 0x40000u), TempSel(1), rB });                                      // if_nz rB.y
                    Emit(ndw, { OpHdr(0x38, 7), accOp, accIdx, accSel, accIdx, 0x4001u, FloatBits(5.0f) });       // mul rAcc, rAcc, l(5.0)
                    Emit(ndw, { OpHdr(0x02, 1) });                                                                // break
                    Emit(ndw, { OpHdr(0x15, 1) });                                                                // endif
                    Emit(ndw, { OpHdr(0x15, 1) });                                                                // endif
                }
                // Emit original endloop (1), then sample static shadow ONCE after endloop!
                ndw.push_back(dw[pAdd + 14]);
                emitStaticShadowClamp(ndw, accOp, accIdx, (float)lastLoopCount);
                p = pAdd + 15;
                lastLoopCount = 0;
                continue;
            } else {
                emitStaticShadowClamp(ndw, dstOp, dstIdx, 1.0f);
                p += ilen;
                continue;
            }
        }

        for (uint32_t k = 0; k < ilen; ++k) ndw.push_back(dw[p + k]);
        p += ilen;
    }

    ndw[1] = (uint32_t)ndw.size();
    uint32_t newShexBytes = (uint32_t)(ndw.size() * 4);
    int64_t delta = (int64_t)newShexBytes - (int64_t)shexBytes;

    // Rebuild DXBC container with updated offsets, total size, and MD5 hash
    out.resize((size_t)((int64_t)len + delta));
    // Copy everything up to SHEX chunk header
    memcpy(out.data(), src, shexOff + 4);
    memcpy(out.data() + shexOff + 4, &newShexBytes, 4);
    memcpy(out.data() + shexOff + 8, ndw.data(), newShexBytes);
    // Copy remaining chunks after SHEX
    size_t tailSrcOff = shexOff + 8 + shexBytes;
    size_t tailDstOff = shexOff + 8 + newShexBytes;
    if (tailSrcOff < len) {
        memcpy(out.data() + tailDstOff, src + tailSrcOff, len - tailSrcOff);
    }
    // Update total file size at offset 24
    uint32_t newTotalSize = (uint32_t)out.size();
    memcpy(out.data() + 24, &newTotalSize, 4);
    // Update chunk offsets for any chunk located after SHEX
    for (uint32_t i = 0; i < numChunks; ++i) {
        if (chunkOffs[i] > shexOff) {
            uint32_t newOff = (uint32_t)((int64_t)chunkOffs[i] + delta);
            memcpy(out.data() + 32 + i * 4, &newOff, 4);
        }
    }
    // Recompute DXBC MD5 checksum over bytes [20..end)
    ComputeDxbcMd5(out.data() + 20, newTotalSize - 20, out.data() + 4);
    return true;
}

// Cap SMAA diagonal max search steps in PS_1d46381c901fc883 (15.0f Ultra -> 6.0f High) with exact DXBC MD5!
static bool PatchSmaaDiagStepsDXBC(const void* bc, size_t len, std::vector<uint8_t>& out, float maxSteps = 6.0f) {
    if (!bc || len < 64) return false;
    const uint8_t* src = (const uint8_t*)bc;
    if (memcmp(src, "DXBC", 4) != 0) return false;
    uint32_t numChunks = 0; memcpy(&numChunks, src + 28, 4);
    if (numChunks == 0 || numChunks > 64 || 32 + numChunks * 4 > len) return false;
    out.assign(src, src + len);
    int replaced = 0;
    uint32_t oldBits = FloatBits(15.0f), newBits = FloatBits(maxSteps);
    for (uint32_t i = 0; i < numChunks; ++i) {
        uint32_t off = 0; memcpy(&off, src + 32 + i * 4, 4);
        if (off + 8 <= len && memcmp(src + off, "SHEX", 4) == 0) {
            uint32_t sz = 0; memcpy(&sz, src + off + 4, 4);
            if (off + 8 + sz <= len) {
                uint32_t* dw = (uint32_t*)(out.data() + off + 8);
                uint32_t cnt = sz / 4;
                for (uint32_t k = 2; k < cnt; ++k) {
                    if (dw[k] == oldBits) { dw[k] = newBits; replaced++; }
                }
            }
        }
    }
    if (replaced != 4) { out.clear(); return false; }
    ComputeDxbcMd5(out.data() + 20, (uint32_t)(out.size() - 20), out.data() + 4);
    return true;
}

// Cap SMAA orthogonal search span in VS_2c7df075e024e0b7 (±64.0f = 32 steps Ultra -> ±24.0f = 12 steps High)
static bool PatchSmaaVsStepsDXBC(const void* bc, size_t len, std::vector<uint8_t>& out, float spanPx = 24.0f) {
    if (!bc || len < 64) return false;
    const uint8_t* src = (const uint8_t*)bc;
    if (memcmp(src, "DXBC", 4) != 0) return false;
    uint32_t numChunks = 0; memcpy(&numChunks, src + 28, 4);
    if (numChunks == 0 || numChunks > 64 || 32 + numChunks * 4 > len) return false;
    out.assign(src, src + len);
    int rNeg = 0, rPos = 0;
    uint32_t oldNeg = FloatBits(-64.0f), newNeg = FloatBits(-spanPx);
    uint32_t oldPos = FloatBits(64.0f),  newPos = FloatBits(spanPx);
    for (uint32_t i = 0; i < numChunks; ++i) {
        uint32_t off = 0; memcpy(&off, src + 32 + i * 4, 4);
        if (off + 8 <= len && memcmp(src + off, "SHEX", 4) == 0) {
            uint32_t sz = 0; memcpy(&sz, src + off + 4, 4);
            if (off + 8 + sz <= len) {
                uint32_t* dw = (uint32_t*)(out.data() + off + 8);
                uint32_t cnt = sz / 4;
                for (uint32_t k = 2; k < cnt; ++k) {
                    if (dw[k] == oldNeg) { dw[k] = newNeg; rNeg++; }
                    else if (dw[k] == oldPos) { dw[k] = newPos; rPos++; }
                }
            }
        }
    }
    if (rNeg != 2 || rPos != 2) { out.clear(); return false; }
    ComputeDxbcMd5(out.data() + 20, (uint32_t)(out.size() - 20), out.data() + 4);
    return true;
}

// Cap environment SSAO tap count in vanilla PS_c054ddc055104964 (keeps Falcom's low-VGPR 12KB shader, 4-frame temporal = 32 effective taps!)
static bool PatchSsaoTapCapDXBC(const void* bc, size_t len, std::vector<uint8_t>& out, uint32_t maxTaps = 8) {
    if (!bc || len < 64) return false;
    const uint8_t* src = (const uint8_t*)bc;
    if (memcmp(src, "DXBC", 4) != 0) return false;
    uint32_t numChunks = 0; memcpy(&numChunks, src + 28, 4);
    if (numChunks == 0 || numChunks > 64 || 32 + numChunks * 4 > len) return false;

    uint32_t shexOff = 0, shexBytes = 0;
    std::vector<uint32_t> chunkOffs(numChunks);
    for (uint32_t i = 0; i < numChunks; ++i) {
        memcpy(&chunkOffs[i], src + 32 + i * 4, 4);
        if (chunkOffs[i] + 8 <= len && memcmp(src + chunkOffs[i], "SHEX", 4) == 0) {
            shexOff = chunkOffs[i];
            memcpy(&shexBytes, src + shexOff + 4, 4);
        }
    }
    if (!shexOff || shexBytes < 16 || shexOff + 8 + shexBytes > len) return false;

    const uint32_t* dw = (const uint32_t*)(src + shexOff + 8);
    uint32_t cnt = shexBytes / 4;
    std::vector<uint32_t> ndw;
    ndw.reserve(cnt);
    ndw.push_back(dw[0]);
    ndw.push_back(0); // patched total dword count

    int patchedItof = 0, patchedIge = 0;
    uint32_t idx = 2;
    while (idx < cnt) {
        uint32_t tok = dw[idx];
        uint32_t op = tok & 0x7FFu;
        uint32_t ilen = (tok >> 24) & 0x7Fu;
        if (op == 0x35u && ilen == 0 && idx + 1 < cnt) {
            ilen = dw[idx + 1]; // CUSTOMDATA (e.g. dcl_immediateConstantBuffer)
        }
        if (ilen == 0 || idx + ilen > cnt) { out.clear(); return false; }

        if (op == 0x2Bu && ilen == 6 && dw[idx+1] == 0x00100042u && dw[idx+2] == 3u &&
            dw[idx+3] == 0x0020802Au && dw[idx+4] == 2u && dw[idx+5] == 1u) {
            // itof r3.z, cb2[1].z  -->  mov r3.z, l((float)maxTaps)
            ndw.push_back(0x05000036u);
            ndw.push_back(0x00100042u);
            ndw.push_back(3u);
            ndw.push_back(0x00004001u);
            ndw.push_back(FloatBits((float)maxTaps));
            patchedItof++;
        } else if (op == 0x21u && ilen == 8 && dw[idx+1] == 0x00100082u && dw[idx+2] == 6u &&
                   dw[idx+3] == 0x0010003Au && dw[idx+4] == 5u &&
                   dw[idx+5] == 0x0020802Au && dw[idx+6] == 2u && dw[idx+7] == 1u) {
            // ige r6.w, r5.w, cb2[1].z  -->  ige r6.w, r5.w, l(maxTaps)
            ndw.push_back(0x07000021u);
            ndw.push_back(0x00100082u);
            ndw.push_back(6u);
            ndw.push_back(0x0010003Au);
            ndw.push_back(5u);
            ndw.push_back(0x00004001u);
            ndw.push_back(maxTaps);
            patchedIge++;
        } else {
            ndw.insert(ndw.end(), dw + idx, dw + idx + ilen);
        }
        idx += ilen;
    }
    if (patchedItof != 1 || patchedIge != 1) { out.clear(); return false; }

    ndw[1] = (uint32_t)ndw.size();
    uint32_t newShexBytes = (uint32_t)(ndw.size() * 4);
    int64_t delta = (int64_t)newShexBytes - (int64_t)shexBytes;
    out.resize((size_t)((int64_t)len + delta));
    memcpy(out.data(), src, shexOff + 4);
    memcpy(out.data() + shexOff + 4, &newShexBytes, 4);
    memcpy(out.data() + shexOff + 8, ndw.data(), newShexBytes);
    size_t tailSrcOff = shexOff + 8 + shexBytes;
    size_t tailDstOff = shexOff + 8 + newShexBytes;
    if (tailSrcOff < len) memcpy(out.data() + tailDstOff, src + tailSrcOff, len - tailSrcOff);
    uint32_t newTotalSize = (uint32_t)out.size();
    memcpy(out.data() + 24, &newTotalSize, 4);
    for (uint32_t i = 0; i < numChunks; ++i) {
        if (chunkOffs[i] > shexOff) {
            uint32_t newOff = (uint32_t)((int64_t)chunkOffs[i] + delta);
            memcpy(out.data() + 32 + i * 4, &newOff, 4);
        }
    }
    ComputeDxbcMd5(out.data() + 20, newTotalSize - 20, out.data() + 4);
    return true;
}

// Universal GBuffer Optimizer (SoraDeckOpt v30):
// 1. POM Step & Mip-Cutoff Fix: caps Falcom's 8-20 step POM (which runs out to mip 10!) to 4-8 steps + secant interp, fading cleanly over mip 1.5..2.5.
// 2. Hardware Early-Z / Hi-Z Unlock: on opaque 5-RT GBuffer shaders (outs==5, zero oDepth, zero alpha-test texture discards, only clip-plane + distance-dither discard_nz),
//    NOPs the two discard_nz ops and enables forceEarlyDepthStencil so RDNA2 Early-Z & Hi-Z reject hidden overdraw before pixel shader execution!
static bool PatchGBufferPomAndEarlyZDXBC(const void* bc, size_t len, std::vector<uint8_t>& out, bool enablePom, bool enableEarlyZ, bool* outDidPom = nullptr, bool* outDidEarlyZ = nullptr) {
    if (outDidPom) *outDidPom = false;
    if (outDidEarlyZ) *outDidEarlyZ = false;
    if (!bc || len < 64) return false;
    const uint8_t* src = (const uint8_t*)bc;
    if (memcmp(src, "DXBC", 4) != 0) return false;
    uint32_t numChunks = 0; memcpy(&numChunks, src + 28, 4);
    if (numChunks == 0 || numChunks > 64 || 32 + numChunks * 4 > len) return false;

    uint32_t shexOff = 0, shexBytes = 0;
    for (uint32_t i = 0; i < numChunks; ++i) {
        uint32_t off = 0; memcpy(&off, src + 32 + i * 4, 4);
        if (off + 8 <= len && memcmp(src + off, "SHEX", 4) == 0) {
            shexOff = off;
            memcpy(&shexBytes, src + shexOff + 4, 4);
            break;
        }
    }
    if (!shexOff || shexBytes < 16 || shexOff + 8 + shexBytes > len) return false;

    const uint32_t* sdw = (const uint32_t*)(src + shexOff + 8);
    uint32_t cnt = shexBytes / 4;
    if (((sdw[0] >> 16) & 0xFFFFu) != 0u) return false; // ps_5_0 only (program type 0)

    // Pass 1: inspect instructions
    uint32_t outs = 0, discards = 0, samplesBeforeDisc = 0;
    bool hasODepth = false;
    uint32_t globalFlagsIdx = 0;
    uint32_t discIdx[4] = {};
    uint32_t pomMadIdx = 0, pomCapIdx = 0, pomMipHiIdx = 0, pomMipLoIdx = 0;
    int pomMadCnt = 0, pomCapCnt = 0, pomMipHiCnt = 0, pomMipLoCnt = 0;

    uint32_t fNeg12 = FloatBits(-12.0f), f20 = FloatBits(20.0f), f10 = FloatBits(10.0f), f9 = FloatBits(9.0f);
    uint32_t idx = 2;
    while (idx < cnt) {
        uint32_t tok = sdw[idx];
        uint32_t op = tok & 0x7FFu;
        uint32_t ilen = (tok >> 24) & 0x7Fu;
        if (op == 0x35u && ilen == 0 && idx + 1 < cnt) ilen = sdw[idx + 1];
        if (ilen == 0 || idx + ilen > cnt) return false;

        if (op == 0x6Au && ilen == 1) globalFlagsIdx = idx;
        else if (op == 0x65u && ilen >= 2) { // dcl_output
            uint32_t opType = (sdw[idx + 1] >> 12) & 0xFFu;
            if (opType == 12u || opType == 26u || opType == 27u) hasODepth = true;
            else outs++;
        } else if (op == 0x0Du) { // discard
            if (discards < 4) discIdx[discards] = idx;
            discards++;
        } else if (op >= 0x45u && op <= 0x4Au) { // sample / sample_c / sample_c_lz / sample_l / sample_d / sample_b (0x4B is sqrt!)
            if (discards < 2) samplesBeforeDisc++;
        } else if (op == 0x32u && ilen == 9 &&
                   sdw[idx + 5] == 0x00004001u && sdw[idx + 6] == fNeg12 &&
                   sdw[idx + 7] == 0x00004001u && sdw[idx + 8] == f20) {
            pomMadIdx = idx; pomMadCnt++;
        } else if (op == 0x31u && ilen == 7 &&
                   sdw[idx + 5] == 0x00004001u && sdw[idx + 6] == f20) {
            pomCapIdx = idx; pomCapCnt++;
        } else if (op == 0x1Du && ilen == 7 &&
                   sdw[idx + 3] == 0x00004001u && sdw[idx + 4] == f10) {
            pomMipHiIdx = idx; pomMipHiCnt++;
        } else if (op == 0x31u && ilen == 7 &&
                   sdw[idx + 3] == 0x00004001u && sdw[idx + 4] == f9) {
            pomMipLoIdx = idx; pomMipLoCnt++;
        }
        idx += ilen;
    }

    bool doPom = enablePom && (pomMadCnt == 1 && pomCapCnt == 1 && pomMipHiCnt == 1 && pomMipLoCnt == 1);
    bool doEarlyZ = enableEarlyZ && (outs == 5 && !hasODepth && discards == 2 && samplesBeforeDisc == 0 && globalFlagsIdx != 0);
    if (doEarlyZ) {
        // Ensure both discards are 3-dword instructions
        if (((sdw[discIdx[0]] >> 24) & 0x7Fu) != 3u || ((sdw[discIdx[1]] >> 24) & 0x7Fu) != 3u) doEarlyZ = false;
    }
    if (!doPom && !doEarlyZ) return false;

    out.assign(src, src + len);
    uint32_t* dw = (uint32_t*)(out.data() + shexOff + 8);

    if (doPom) {
        dw[pomMadIdx + 6] = FloatBits(-4.0f);
        dw[pomMadIdx + 8] = FloatBits(8.0f);
        dw[pomCapIdx + 6] = FloatBits(8.0f);
        dw[pomMipHiIdx + 4] = FloatBits(2.5f);
        dw[pomMipLoIdx + 4] = FloatBits(1.5f);
        if (outDidPom) *outDidPom = true;
    }
    if (doEarlyZ) {
        dw[globalFlagsIdx] |= 0x00008000u; // forceEarlyDepthStencil
        for (int k = 0; k < 2; ++k) {
            uint32_t di = discIdx[k];
            dw[di + 0] = 0x0100003Au; // nop (len=1)
            dw[di + 1] = 0x0100003Au;
            dw[di + 2] = 0x0100003Au;
        }
        if (outDidEarlyZ) *outDidEarlyZ = true;
    }

    ComputeDxbcMd5(out.data() + 20, (uint32_t)(out.size() - 20), out.data() + 4);
    return true;
}

// Per-tuft 6-plane frustum culling for procedural grass spawner CS_bcb631189d07ee09!
// Vanilla only frustum-culls giant 30m terrain triangles, spawning 50-70% of grass tufts behind the camera & off-screen!
// Injects 6-plane frustum test on exact tuft worldPos (r16.xzw) with conservative 2.0m margin right before `if_nz r14.w` -> continue.
static bool PatchGrassFrustumCullDXBC(const void* bc, size_t len, std::vector<uint8_t>& out, float margin = 2.0f) {
    if (!bc || len < 64) return false;
    const uint8_t* src = (const uint8_t*)bc;
    if (memcmp(src, "DXBC", 4) != 0) return false;
    uint32_t numChunks = 0; memcpy(&numChunks, src + 28, 4);
    if (numChunks == 0 || numChunks > 64 || 32 + numChunks * 4 > len) return false;

    uint32_t shexOff = 0, shexBytes = 0;
    std::vector<uint32_t> chunkOffs(numChunks);
    for (uint32_t i = 0; i < numChunks; ++i) {
        memcpy(&chunkOffs[i], src + 32 + i * 4, 4);
        if (chunkOffs[i] + 8 <= len && memcmp(src + chunkOffs[i], "SHEX", 4) == 0) {
            shexOff = chunkOffs[i];
            memcpy(&shexBytes, src + shexOff + 4, 4);
        }
    }
    if (!shexOff || shexBytes < 16 || shexOff + 8 + shexBytes > len) return false;

    const uint32_t* dw = (const uint32_t*)(src + shexOff + 8);
    uint32_t cnt = shexBytes / 4;
    if (((dw[0] >> 16) & 0xFFFFu) != 5u) return false; // cs_5_0 only

    std::vector<uint32_t> ndw;
    ndw.reserve(cnt + 200);
    ndw.push_back(dw[0]);
    ndw.push_back(0);

    int injected = 0;
    uint32_t idx = 2;
    while (idx < cnt) {
        uint32_t tok = dw[idx];
        uint32_t op = tok & 0x7FFu;
        uint32_t ilen = (tok >> 24) & 0x7Fu;
        if (op == 0x35u && ilen == 0 && idx + 1 < cnt) ilen = dw[idx + 1];
        if (ilen == 0 || idx + ilen > cnt) { out.clear(); return false; }

        ndw.insert(ndw.end(), dw + idx, dw + idx + ilen);

        // Match: lt r14.w, cb2[6].w, r12.w (followed by if_nz r14.w)
        if (op == 0x31u && ilen == 8 &&
            dw[idx + 1] == 0x00100082u && dw[idx + 2] == 14u &&
            dw[idx + 3] == 0x0020803Au && dw[idx + 4] == 2u && dw[idx + 5] == 6u &&
            dw[idx + 6] == 0x0010003Au && dw[idx + 7] == 12u) {
            for (uint32_t p = 0; p < 6u; ++p) {
                // dp3 r20.y, r16.xzww, cb2[p].xyzx
                Emit(ndw, { OpHdr(0x10u, 8u), TempMask(2u), 20u, TempSwiz(0u, 2u, 3u, 3u), 16u, 0x00208246u, 2u, p });
                // add r20.y, r20.y, cb2[p].w
                Emit(ndw, { OpHdr(0x00u, 8u), TempMask(2u), 20u, TempSel(1u), 20u, 0x0020803Au, 2u, p });
                // lt r20.y, r20.y, l(-margin)
                Emit(ndw, { OpHdr(0x31u, 7u), TempMask(2u), 20u, TempSel(1u), 20u, 0x00004001u, FloatBits(-margin) });
                // or r14.w, r14.w, r20.y
                Emit(ndw, { OpHdr(0x3Cu, 7u), TempMask(8u), 14u, TempSel(3u), 14u, TempSel(1u), 20u });
            }
            injected++;
        }
        idx += ilen;
    }
    if (injected != 1) { out.clear(); return false; }

    ndw[1] = (uint32_t)ndw.size();
    uint32_t newShexBytes = (uint32_t)(ndw.size() * 4);
    int64_t delta = (int64_t)newShexBytes - (int64_t)shexBytes;
    out.resize((size_t)((int64_t)len + delta));
    memcpy(out.data(), src, shexOff + 4);
    memcpy(out.data() + shexOff + 4, &newShexBytes, 4);
    memcpy(out.data() + shexOff + 8, ndw.data(), newShexBytes);
    size_t tailSrcOff = shexOff + 8 + shexBytes;
    size_t tailDstOff = shexOff + 8 + newShexBytes;
    if (tailSrcOff < len) memcpy(out.data() + tailDstOff, src + tailSrcOff, len - tailSrcOff);
    uint32_t newTotalSize = (uint32_t)out.size();
    memcpy(out.data() + 24, &newTotalSize, 4);
    for (uint32_t i = 0; i < numChunks; ++i) {
        if (chunkOffs[i] > shexOff) {
            uint32_t newOff = (uint32_t)((int64_t)chunkOffs[i] + delta);
            memcpy(out.data() + 32 + i * 4, &newOff, 4);
        }
    }
    ComputeDxbcMd5(out.data() + 20, newTotalSize - 20, out.data() + 4);
    return true;
}

} // namespace dxbc_patcher
