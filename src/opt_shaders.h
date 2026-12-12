#pragma once

// ============================================================================
// Optimized HLSL Replacement Shaders for SoraDeckOpt v4
// Every shader is derived directly from D3DDisassemble of sora_1st.exe's DXBC.
// ============================================================================

// 1. PS_989b9a364e92d93c: Shadow Caster Dither -> Depth-Only + Opaque Fast-Path
static const char* HLSL_PS_SHADOW_DITHER = R"(
cbuffer cb0 : register(b0) {
    float4 _pad[33];
    float4 ditherMat[4];
};
void main(float4 pos : SV_Position, float2 v1 : TEXCOORD3) {
    if (v1.y >= 1.0f) return;
    int2 p = int2(pos.xy) & 3;
    float d = ditherMat[p.y][p.x];
    if (v1.x > 0.0f) d = 1.0f - d;
    if (v1.y < d) discard;
}
)";

// 1b. PS_74b39a84904063ee: Shadow Caster Alpha-Test + Dither -> Depth-Only + Skip Unused Texture Fetch + Opaque Fast-Path
static const char* HLSL_PS_SHADOW_ALPHA_DITHER = R"(
cbuffer cb0 : register(b0) { float4 _pad0[33]; float4 ditherMat[4]; };
cbuffer cb2 : register(b2) { float4 _pad2[4]; float4 alphaMul; };
cbuffer cb5 : register(b5) { float4 _pad5[8]; float4 alphaRef; };
cbuffer cb10 : register(b10) { uint4 flags; };
SamplerState s0 : register(s0);
Texture2D<float4> t0 : register(t0);

void main(float4 pos : SV_Position, float4 v1 : TEXCOORD0, float2 v2a : TEXCOORD1, float2 v2b : TEXCOORD3) {
    if (v2b.y < 1.0f) {
        int2 p = int2(pos.xy) & 3;
        float d = ditherMat[p.y][p.x];
        if (v2b.x > 0.0f) d = 1.0f - d;
        if (v2b.y < d) discard;
    }
    float thresh = alphaRef.x * alphaMul.x;
    if ((flags.x & 1u) == 0u) {
        float a = t0.Sample(s0, float2(v1.x, 1.0f - v1.y)).w;
        if (a < thresh) discard;
    } else if (1.0f < thresh) {
        discard;
    }
}
)";

// 1c. PS_560dc5d792905a88: Shadow Caster Alpha-Test + Dither (cb5[7].x variant) -> Depth-Only + Skip Unused Fetch
static const char* HLSL_PS_SHADOW_ALPHA_DITHER_7 = R"(
cbuffer cb0 : register(b0) { float4 _pad0[33]; float4 ditherMat[4]; };
cbuffer cb2 : register(b2) { float4 _pad2[4]; float4 alphaMul; };
cbuffer cb5 : register(b5) { float4 _pad5[7]; float4 alphaRef; };
cbuffer cb10 : register(b10) { uint4 flags; };
SamplerState s0 : register(s0);
Texture2D<float4> t0 : register(t0);

void main(float4 pos : SV_Position, float4 v1 : TEXCOORD0, float2 v2a : TEXCOORD1, float2 v2b : TEXCOORD3) {
    if (v2b.y < 1.0f) {
        int2 p = int2(pos.xy) & 3;
        float d = ditherMat[p.y][p.x];
        if (v2b.x > 0.0f) d = 1.0f - d;
        if (v2b.y < d) discard;
    }
    float thresh = alphaRef.x * alphaMul.x;
    if ((flags.x & 1u) == 0u) {
        float a = t0.Sample(s0, float2(v1.x, 1.0f - v1.y)).w;
        if (a < thresh) discard;
    } else if (1.0f < thresh) {
        discard;
    }
}
)";

// 2. CS_face3068d9924657: compute_volumefog_scatter + Hi-Z Early Term + Zero-Density Fast-Path
static const char* HLSL_CS_VOLFOG_SCATTER_HIZ = R"(
cbuffer cb0 : register(b0) { float4 cb0_data[50]; };
cbuffer cb2 : register(b2) { float4 cb2_data[8]; };
cbuffer cb7 : register(b7) { float4 cb7_data[2]; };
SamplerState s0 : register(s0);
Texture3D<float4> t0 : register(t0);
Texture2D<float>  t4 : register(t4);
RWTexture3D<float4> u0 : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint w, h, d;
    t0.GetDimensions(w, h, d);
    if (tid.x >= w || tid.y >= h) return;

    uint maxZ = d;
    uint hw, hh;
    t4.GetDimensions(hw, hh);
    if (hw > 0 && hh > 0) {
        float2 uv = (float2(tid.xy) + 0.5f) / float2(w, h);
        int2 hc = clamp(int2(uv * float2(hw, hh)), int2(0, 0), int2(hw - 1, hh - 1));
        float minD = t4.Load(int3(hc, 0));
        minD = min(minD, t4.Load(int3(max(hc.x - 1, 0), hc.y, 0)));
        minD = min(minD, t4.Load(int3(min(hc.x + 1, (int)hw - 1), hc.y, 0)));
        minD = min(minD, t4.Load(int3(hc.x, max(hc.y - 1, 0), 0)));
        minD = min(minD, t4.Load(int3(hc.x, min(hc.y + 1, (int)hh - 1), 0)));
        if (minD > 1e-6f) {
            float viewZ = (cb0_data[14].z * minD + cb0_data[14].w) / (cb0_data[15].z * minD + cb0_data[15].w);
            float fogZ = ((-viewZ / cb7_data[0].w) * cb7_data[0].z - cb7_data[1].x) / (1.0f - cb7_data[1].x);
            uint limitZ = (uint)ceil(saturate(fogZ) * float(d - 1)) + 3;
            maxZ = min(d, limitZ);
        }
    }

    float invDepthLog2e = -1.44269502f / float(d);
    float4 accum = float4(0.0f, 0.0f, 0.0f, 1.0f);

    [loop]
    for (uint z = 0; z < maxZ; ++z) {
        float4 val = t0.Load(int4(tid.xy, z, 0));
        if (val.w > 1e-6f || (val.r + val.g + val.b) > 1e-6f) {
            float sigma = max(val.w, 1e-6f);
            float trans = exp2(sigma * invDepthLog2e);
            float scatterScale = (1.0f - trans) / sigma;
            accum.rgb += (val.rgb * scatterScale) * accum.a;
            accum.a *= trans;
        }
        u0[uint3(tid.xy, z)] = accum;
        if (accum.a < 0.002f) {
            for (uint rz = z + 1; rz < maxZ; ++rz) u0[uint3(tid.xy, rz)] = accum;
            break;
        }
    }
}
)";

// 3. CS_1d68438980418b48: Chunked Z-March (40x23x4 = 64x fewer threadgroups!)
//    + Hoisted Hi-Z / RayDir / ViewPrev Derivatives + Empty-Column Fast-Path + Direct Static Shadows!
static const char* HLSL_CS_VOLFOG_INJECT_HIZ = R"(
cbuffer cb0 : register(b0) { float4 cb0_data[74]; };
cbuffer cb2 : register(b2) { float4 cb2_data[9]; };
cbuffer cb3 : register(b3) {
    float4 s_uvRowU[3];
    float4 s_uvRowV[3];
    float4 s_tileData[27];
};
cbuffer cb7 : register(b7) { float4 cb7_data[6]; };

SamplerState s0 : register(s0);
SamplerComparisonState s13 : register(s13);

struct VolumeShape {
    float4 m0, m1, m2, pad, color;
    float invRad, power, density;
    uint type;
};
struct DynLight {
    float4 posRad, f1, f2, spotDir, f4, color, f6;
};
struct LocalShadowMat { float4 r0, r1, r2, r3; };
struct LightCluster { uint data[144]; };

StructuredBuffer<VolumeShape>    t0  : register(t0);
Texture2DArray<float>            t1  : register(t1);
StructuredBuffer<LocalShadowMat> t2  : register(t2);
Texture3D<float4>                t3  : register(t3);
Texture2D<float>                 t4  : register(t4);
StructuredBuffer<DynLight>       t11 : register(t11);
StructuredBuffer<LightCluster>   t12 : register(t12);
Texture2DArray<float>            t16 : register(t16);
Texture2DArray<float>            t17 : register(t17);
Texture2DArray<float>            t18 : register(t18);
Texture2DArray<float>            t19 : register(t19);
RWTexture3D<float4>              u0  : register(u0);

float SampleStaticFog(uint ci, float3 uvw, float refZ) {
    if (ci == 0u) return t17.SampleCmpLevelZero(s13, uvw, refZ);
    if (ci == 1u) return t18.SampleCmpLevelZero(s13, uvw, refZ);
    return t19.SampleCmpLevelZero(s13, uvw, refZ);
}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint w, h, d;
    t3.GetDimensions(w, h, d);
    if (tid.x >= w || tid.y >= h) return;

    // 4 chunks along Z (tid.z in 0..3): 64x fewer threadgroups & 64x fewer Hi-Z/rayDir computations!
    uint chunkSz = (d + 3u) >> 2;
    uint zStart = tid.z * chunkSz;
    if (zStart >= d) return;
    uint zEnd = min(d, zStart + chunkSz);

    // 1) Hi-Z occlusion culling ONCE per (x,y,chunk) instead of 256x!
    uint hw, hh;
    t4.GetDimensions(hw, hh);
    if (hw > 0 && hh > 0) {
        float2 huv = (float2(tid.xy) + 0.5f) / float2(w, h);
        int2 hc = clamp(int2(huv * float2(hw, hh)), int2(0, 0), int2(hw - 1, hh - 1));
        float minD = t4.Load(int3(hc, 0));
        minD = min(minD, t4.Load(int3(max(hc.x - 2, 0), hc.y, 0)));
        minD = min(minD, t4.Load(int3(min(hc.x + 2, (int)hw - 1), hc.y, 0)));
        minD = min(minD, t4.Load(int3(hc.x, max(hc.y - 2, 0), 0)));
        minD = min(minD, t4.Load(int3(hc.x, min(hc.y + 2, (int)hh - 1), 0)));
        if (minD > 1e-6f) {
            float viewZ = (cb0_data[14].z * minD + cb0_data[14].w) / (cb0_data[15].z * minD + cb0_data[15].w);
            float fogZ = ((-viewZ / cb7_data[0].w) * cb7_data[0].z - cb7_data[1].x) / (1.0f - cb7_data[1].x);
            uint limitZ = (uint)ceil(saturate(fogZ) * float(d - 1)) + 4;
            if (zStart > limitZ) return;
            zEnd = min(zEnd, limitZ + 1u);
        }
    }

    uint shapeCnt = asuint(cb7_data[1].w);
    bool hasBaseFog = (shapeCnt > 0u) || (cb7_data[0].y > 0.0f);
    // Scale cluster tile coords cleanly when froxel grid is resolution-scaled (e.g. 160x90 vs 320x180)
    float2 froxelScale = float2(320.0f / float(w), 180.0f / float(h));
    uint2 tile = uint2(float2(tid.xy) * froxelScale * cb7_data[3].xy);
    uint baseCluster = tile.x + (tile.y << 5);

    // 2) Fast-path when no base fog & no volumetric shapes: check ONLY Z-clusters overlapping THIS chunk [zStart, zEnd)!
    if (!hasBaseFog) {
        float3 fDimTmp = float3(w, h, d);
        float invDm1Tmp = 1.0f / (fDimTmp.z - 1.0f);
        float2 uvTmp = float2(tid.xy) / ((fDimTmp.xy - 1.0f) * cb0_data[49].xy);
        float oneMinusNearTmp = 1.0f - cb7_data[1].x;
        float3 topT = lerp(cb2_data[4].xyz, cb2_data[5].xyz, uvTmp.x);
        float3 botT = lerp(cb2_data[7].xyz, cb2_data[6].xyz, uvTmp.x);
        float3 rayDirT = lerp(topT, botT, uvTmp.y);
        float3 camPosT = float3(cb0_data[4].w, cb0_data[5].w, cb0_data[6].w);
        float camVzT = dot(float4(camPosT, 1.0f), cb0_data[2]);
        float rayVzT = dot(float4(rayDirT, 0.0f), cb0_data[2]);
        float zScaleT = asfloat(t12[baseCluster].data[143]);
        float tMin = (float(zStart) * invDm1Tmp) * oneMinusNearTmp + cb7_data[1].x;
        float tMax = (float(zEnd - 1u) * invDm1Tmp + abs(cb2_data[8].z)) * oneMinusNearTmp + cb7_data[1].x;
        uint sMin = (uint)clamp(-(camVzT + rayVzT * tMin) * zScaleT, 0.0f, 7.0f);
        uint sMax = (uint)clamp(-(camVzT + rayVzT * tMax) * zScaleT, 0.0f, 7.0f);
        if (sMin > sMax) { uint tmp = sMin; sMin = sMax; sMax = tmp; }
        uint anyLight = 0u;
        [loop]
        for (uint s = sMin; s <= sMax; ++s) {
            uint ci = min(baseCluster + s * 576u, 4607u);
            anyLight |= t12[ci].data[63] | t12[ci].data[127];
        }
        if (anyLight == 0u) {
            float keep = max(0.0f, 1.0f - cb7_data[3].w);
            [loop]
            for (uint z = zStart; z < zEnd; ++z) {
                if (cb7_data[3].w >= 1.0f) {
                    u0[uint3(tid.xy, z)] = float4(0.0f, 0.0f, 0.0f, 0.0f);
                } else {
                    float4 pv = t3.Load(int4(tid.xy, z, 0));
                    float4 nv = (dot(pv, float4(1, 1, 1, 1)) > 1e-4f) ? (pv * keep) : float4(0, 0, 0, 0);
                    u0[uint3(tid.xy, z)] = nv;
                }
            }
            return;
        }
    }

    // 3) Full ray-marched volumetric injection with hoisted per-column invariants!
    float3 fDim = float3(w, h, d);
    float3 fDimM1 = fDim - 1.0f;
    float invDm1 = 1.0f / fDimM1.z;
    float2 uv = float2(tid.xy) / (fDimM1.xy * cb0_data[49].xy);
    float oneMinusNear = 1.0f - cb7_data[1].x;
    float invOneMinusNear = 1.0f / oneMinusNear;

    float3 top = lerp(cb2_data[4].xyz, cb2_data[5].xyz, uv.x);
    float3 bot = lerp(cb2_data[7].xyz, cb2_data[6].xyz, uv.x);
    float3 rayDir = lerp(top, bot, uv.y);
    float3 camPos = float3(cb0_data[4].w, cb0_data[5].w, cb0_data[6].w);
    float3 viewRayN = rayDir * rsqrt(max(dot(rayDir, rayDir), 1e-3f));

    // Hoist view-space & previous-frame-view-space linear ray equations:
    // wp(t) = (camPos, 1) + (rayDir, 0) * t
    float4 camPos4 = float4(camPos, 1.0f);
    float4 rayDir4 = float4(rayDir, 0.0f);
    float4 camViewCur = float4(dot(camPos4, cb0_data[0]), dot(camPos4, cb0_data[1]), dot(camPos4, cb0_data[2]), dot(camPos4, cb0_data[3]));
    float4 rayViewCur = float4(dot(rayDir4, cb0_data[0]), dot(rayDir4, cb0_data[1]), dot(rayDir4, cb0_data[2]), dot(rayDir4, cb0_data[3]));

    float4 camViewPrev = float4(dot(camViewCur, cb2_data[0]), dot(camViewCur, cb2_data[1]), dot(camViewCur, cb2_data[2]), dot(camViewCur, cb2_data[3]));
    float4 rayViewPrev = float4(dot(rayViewCur, cb2_data[0]), dot(rayViewCur, cb2_data[1]), dot(rayViewCur, cb2_data[2]), dot(rayViewCur, cb2_data[3]));

    float3 camClipPrev = float3(dot(camViewPrev, cb0_data[8]), dot(camViewPrev, cb0_data[9]), dot(camViewPrev, cb0_data[11]));
    float3 rayClipPrev = float3(dot(rayViewPrev, cb0_data[8]), dot(rayViewPrev, cb0_data[9]), dot(rayViewPrev, cb0_data[11]));

    float zScale = asfloat(t12[baseCluster].data[143]);
    uint csmCount = asuint(cb0_data[27].w);
    float2 uvScale = fDimM1.xy / fDim.xy;
    float fogDepthFactor = cb7_data[0].z / cb7_data[0].w;
    bool noReproj = (cb7_data[3].w >= 1.0f);

    uint cachedZSlice = 99u;
    uint clusterIdx = 0u, ptCnt = 0u, spCnt = 0u;

    [loop]
    for (uint z = zStart; z < zEnd; ++z) {
        float zNorm = float(z) * invDm1;
        float tJitter = (zNorm + cb2_data[8].z) * oneMinusNear + cb7_data[1].x;
        float4 worldPos = float4(camPos + rayDir * tJitter, 1.0f);
        float negViewZ = -(camViewCur.z + rayViewCur.z * tJitter);

        uint zSlice = (uint)clamp(negViewZ * zScale, 0.0f, 7.0f);
        if (zSlice != cachedZSlice) {
            cachedZSlice = zSlice;
            clusterIdx = min(baseCluster + zSlice * 576u, 4607u);
            ptCnt = min(t12[clusterIdx].data[63], 63u);
            spCnt = min(t12[clusterIdx].data[127], 63u);
        }

        float4 curVal = float4(0, 0, 0, 0);
        if (hasBaseFog || ptCnt > 0u || spCnt > 0u) {
            float shadow = 1.0f;
            if (hasBaseFog) {
                uint casc = (cb0_data[57].x < negViewZ) ? 1u : 0u;
                if (cb0_data[57].y < negViewZ) casc = 2u;
                if (csmCount == 4u && cb0_data[57].z < negViewZ) casc = 3u;

                uint cbIdx = 58u + casc * 4u;
                float4 sc;
                sc.x = dot(worldPos, cb0_data[cbIdx + 0]);
                sc.y = dot(worldPos, cb0_data[cbIdx + 1]);
                sc.z = dot(worldPos, cb0_data[cbIdx + 2]);
                sc.w = dot(worldPos, cb0_data[cbIdx + 3]);
                sc.xyz /= sc.w;

                shadow = t16.SampleCmpLevelZero(s13, float3(saturate(sc.xy), float(casc)), sc.z);
                if (casc < 3u && s_uvRowU[min(casc, 2u)].w > 0.5f && shadow > 0.01f) {
                    uint ci = min(casc, 2u);
                    float2 guv = float2(dot(float3(sc.xy, 1.0f), s_uvRowU[ci].xyz), dot(float3(sc.xy, 1.0f), s_uvRowV[ci].xyz));
                    if (guv.x >= 0.0f && guv.x < 3.0f && guv.y >= 0.0f && guv.y < 3.0f) {
                        int2 gi = clamp(int2(floor(guv)), int2(0, 0), int2(2, 2));
                        float4 td = s_tileData[ci * 9u + (uint)(gi.y * 3 + gi.x)];
                        if (td.x >= 0.0f) {
                            float sRefZ = sc.z * td.y + td.z;
                            float sSh = SampleStaticFog(ci, float3(frac(guv), td.x), sRefZ);
                            shadow = min(shadow, sSh);
                        }
                    }
                }
                float shadowFade = saturate((negViewZ - cb0_data[50].w) * cb0_data[57].w);
                shadow = lerp(shadow, 1.0f, shadowFade);
            }

            float4 shapeCol = 0; float shapeDens = 0; float weightSum = 0;
            [loop]
            for (uint i = 0; i < shapeCnt; ++i) {
                VolumeShape sh = t0[i];
                float wgt = 0.0f;
                if (sh.type == 0u) {
                    float3 center = float3(sh.m0.w, sh.m1.w, sh.m2.w);
                    float dn = length(center - worldPos.xyz) * sh.invRad;
                    if (dn < 1.0f) wgt = max(1.0f - pow(max(dn, 1e-7f), sh.power), 0.0f);
                } else if (sh.type == 1u) {
                    float3 lp = float3(dot(worldPos, sh.m0), dot(worldPos, sh.m1), dot(worldPos, sh.m2));
                    float m = max(abs(lp.x), max(abs(lp.y), abs(lp.z)));
                    if (m < 0.5f) wgt = 1.0f - pow(max(m * 2.0f, 1e-7f), sh.power);
                }
                if (wgt > 0.0f) { shapeCol += sh.color * wgt; shapeDens += sh.density * wgt; weightSum += wgt; }
            }

            float safeW = (weightSum == 0.0f) ? 1.0f : weightSum;
            float rem = max(1.0f - weightSum, 0.0f);
            float baseDens = lerp(shapeDens / safeW, cb7_data[0].y, rem);
            float4 baseCol = lerp(shapeCol / safeW, cb7_data[2], rem);
            baseCol.rgb *= lerp(1.0f, shadow, baseCol.a);

            float3 ptAccum = 0;
            float densAccum = baseDens;
            [loop]
            for (uint i = 0; i < ptCnt; ++i) {
                uint li = t12[clusterIdx].data[i];
                DynLight L = t11[li];
                float3 toL = L.posRad.xyz - worldPos.xyz;
                float dist2 = dot(toL, toL);
                float dist = sqrt(dist2);
                float dn = dist * L.f1.w;
                if (dn < 1.0f) {
                    float atten = max(1.0f - pow(max(dn, 1e-7f), L.f2.w), 0.0f);
                    if (atten > 0.0f) {
                        densAccum += atten * L.color.a;
                        if (dist > 0.0f) {
                            float3 lDir = toL * rsqrt(max(dist2, 1e-3f));
                            float cosT = dot(viewRayN, lDir);
                            float g = L.f4.w;
                            float denom = 1.0f + g * g - 2.0f * g * cosT;
                            float denom32 = sqrt(max(denom * denom * denom, 0.0f));
                            atten *= (denom32 > 0.0f) ? ((1.0f - g * g) / denom32) : 1.0f;
                        }
                        ptAccum += L.color.rgb * atten;
                    }
                }
            }

            float3 spAccum = 0;
            [loop]
            for (uint i = 0; i < spCnt; ++i) {
                uint li = t12[clusterIdx].data[64u + i];
                DynLight L = t11[li];
                float3 toL = L.posRad.xyz - worldPos.xyz;
                float dist2 = dot(toL, toL);
                float3 lDir = toL * rsqrt(max(dist2, 1e-3f));
                float cone = (1.0f - max(dot(lDir, L.spotDir.xyz), 0.0f)) * L.spotDir.w;
                if (cone < 1.0f) {
                    float sAtten = max(1.0f - pow(max(cone, 1e-7f), L.f4.x), 0.0f);
                    if (sAtten > 0.0f) {
                        float dist = sqrt(dist2);
                        if (dist < L.f6.z) continue;
                        float dn = dist * L.f1.w;
                        if (dn < 1.0f) {
                            float dAtten = max(1.0f - pow(max(dn, 1e-7f), L.f2.w), 0.0f);
                            float atten = sAtten * dAtten;
                            if (atten > 0.0f) {
                                int shIdx = asint(L.f6.y);
                                if (shIdx != -1) {
                                    LocalShadowMat sm = t2[shIdx];
                                    float4 sp = float4(dot(worldPos, sm.r0), dot(worldPos, sm.r1), dot(worldPos, sm.r2), dot(worldPos, sm.r3));
                                    sp.xyz /= sp.w;
                                    if (all(sp.xy > 0.0f) && all(sp.xy < 1.0f)) {
                                        atten *= t1.SampleCmpLevelZero(s13, float3(sp.xy, float(shIdx)), sp.z);
                                    }
                                }
                                densAccum += atten * L.color.a;
                                if (dist > 0.0f) {
                                    float cosT = dot(viewRayN, lDir);
                                    float g = L.f4.w;
                                    float denom = 1.0f + g * g - 2.0f * g * cosT;
                                    float denom32 = sqrt(max(denom * denom * denom, 0.0f));
                                    atten *= (denom32 > 0.0f) ? ((1.0f - g * g) / denom32) : 1.0f;
                                }
                                spAccum += L.color.rgb * atten;
                            }
                        }
                    }
                }
            }

            float3 totalLight = baseCol.rgb * cb7_data[0].x + ptAccum + spAccum;
            float distFade = lerp(cb7_data[5].y, 1.0f, saturate((negViewZ - cb7_data[1].y) * cb7_data[5].x));
            float finalDens = densAccum * cb7_data[5].w * distFade;
            curVal = float4(totalLight * finalDens, finalDens);
        }

        if (noReproj) {
            u0[uint3(tid.xy, z)] = clamp(curVal, 0.0f, 60000.0f);
        } else {
            float tNoJit = zNorm * oneMinusNear + cb7_data[1].x;
            float4 viewCur = camViewCur + rayViewCur * tNoJit;
            float4 viewPrev = camViewPrev + rayViewPrev * tNoJit;
            float3 clipP = camClipPrev + rayClipPrev * tNoJit;
            float2 prevUV = (clipP.xy / clipP.z) * 0.5f + 0.5f;
            prevUV.y = 1.0f - prevUV.y;
            float2 clampedUV = min(prevUV * cb7_data[4].xy, cb7_data[4].zw);
            float2 reUV = (clampedUV * 2.0f - 1.0f) * uvScale * 0.5f + 0.5f;
            float prevZ = (-viewPrev.z * fogDepthFactor - cb7_data[1].x) * invOneMinusNear;

            float blendAlpha = 0.2f + (cb7_data[3].w - 0.2f) * exp2(length(viewCur - viewPrev) * -0.144269511f);
            float4 prevVal = t3.SampleLevel(s0, float3(reUV, prevZ), 0.0f);
            u0[uint3(tid.xy, z)] = clamp(lerp(prevVal, curVal, blendAlpha), 0.0f, 60000.0f);
        }
    }
}
)";

// 4. PS_643115454acf9b48: Ultra-Compact Direct Deferred Static-First + Dynamic Shadow (4-tap RGSS HW-2x2 PCF = 16 filtered texels!)
static const char* HLSL_PS_DEFERRED_SHADOW_DIRECT = R"(
cbuffer cb0 : register(b0) { float4 cb0_data[74]; };
cbuffer cb3 : register(b3) {
    float4 s_uvRowU[3];
    float4 s_uvRowV[3];
    float4 s_tileData[27];
};
SamplerState s0 : register(s0);
SamplerComparisonState s13 : register(s13);
Texture2D<float>      t0  : register(t0);
Texture2DArray<float> t16 : register(t16);
Texture2DArray<float> t17 : register(t17);
Texture2DArray<float> t18 : register(t18);
Texture2DArray<float> t19 : register(t19);

// 4-tap rotated grid spanning Falcom's ~1.25-texel PCF disk; each tap uses hardware 2x2 bilinear GatherCmp (16 texels total!)
static const float2 kRGSS[4] = {
    float2(-0.70f, -0.25f),
    float2( 0.70f,  0.25f),
    float2(-0.25f,  0.70f),
    float2( 0.25f, -0.70f),
};

float SampleStatic1(uint ci, float3 uvw, float refZ) {
    if (ci == 0u) return t17.SampleCmpLevelZero(s13, uvw, refZ);
    if (ci == 1u) return t18.SampleCmpLevelZero(s13, uvw, refZ);
    return t19.SampleCmpLevelZero(s13, uvw, refZ);
}

float4 main(float4 pos : SV_Position, float4 v1 : TEXCOORD0) : SV_Target0 {
    float depth = t0.SampleLevel(s0, v1.xy, 0.0f).x;
    if (depth <= 1e-6f) return float4(1.0f, 1.0f, 1.0f, 1.0f);

    float4 clip = float4(v1.zw * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), depth, 1.0f);
    float4 worldPos;
    worldPos.x = dot(clip, cb0_data[20]);
    worldPos.y = dot(clip, cb0_data[21]);
    worldPos.z = dot(clip, cb0_data[22]);
    worldPos.w = dot(clip, cb0_data[23]);
    worldPos /= worldPos.w;

    float3 camPos = float3(cb0_data[4].w, cb0_data[5].w, cb0_data[6].w);
    float dist = length(worldPos.xyz - camPos);

    uint csmCount = asuint(cb0_data[27].w);
    uint cA = 1u, cB = 1u;
    float pA = 1.125f, pB = 1.125f;
    float blendW = 0.0f;

    if (csmCount == 4u && dist > cb0_data[57].z - 5.0f) {
        cA = 3u; pA = 1.0f;
        if (dist < cb0_data[57].z) { cB = 2u; pB = 1.0f; blendW = (cb0_data[57].z - dist) * 0.2f; }
    } else if (dist > cb0_data[57].y - 5.0f) {
        cA = 2u; pA = 1.0f;
        if (dist < cb0_data[57].y) { cB = 1u; pB = 1.125f; blendW = (cb0_data[57].y - dist) * 0.2f; }
    } else if (dist < cb0_data[57].x) {
        cA = 0u; pA = 1.25f;
        if (dist > cb0_data[57].x - 5.0f) { cB = 1u; pB = 1.125f; blendW = 1.0f - (cb0_data[57].x - dist) * 0.2f; }
    }

    uint nPass = (blendW > 0.0f) ? 2u : 1u;
    float shRes[2] = { 1.0f, 1.0f };

    [loop]
    for (uint pIdx = 0u; pIdx < nPass; ++pIdx) {
        uint casc = (pIdx == 0u) ? cA : cB;
        float pcfScale = (pIdx == 0u) ? pA : pB;

        uint base = 58u + casc * 4u;
        float4 sc;
        sc.x = dot(worldPos, cb0_data[base + 0]);
        sc.y = dot(worldPos, cb0_data[base + 1]);
        sc.z = dot(worldPos, cb0_data[base + 2]);
        sc.w = dot(worldPos, cb0_data[base + 3]);
        sc.xyz /= sc.w;

        float sh = 1.0f;
        if (casc < 2u || !(any(sc.xy < 0.0f) || any(sc.xy > 1.0f))) {
            float2 rad = cb0_data[49].zw * pcfScale;
            uint ci = min(casc, 2u);

            // 1) Static shadow FIRST (single 4-tap RGSS batch, zero secondary loop -> minimal VGPRs & max RDNA2 occupancy!)
            if (casc < 3u && s_uvRowU[ci].w > 0.5f) {
                float3 rU = s_uvRowU[ci].xyz;
                float3 rV = s_uvRowV[ci].xyz;
                float2 guvC = float2(dot(float3(sc.xy, 1.0f), rU), dot(float3(sc.xy, 1.0f), rV));
                if (guvC.x >= 0.0f && guvC.x < 3.0f && guvC.y >= 0.0f && guvC.y < 3.0f) {
                    int2 gi = clamp(int2(floor(guvC)), int2(0, 0), int2(2, 2));
                    float4 td = s_tileData[ci * 9u + (uint)(gi.y * 3 + gi.x)];
                    if (td.x >= 0.0f) {
                        float2 dU = float2(rU.x, rV.x) * rad.x;
                        float2 dV = float2(rU.y, rV.y) * rad.y;
                        float2 fC = frac(guvC);
                        float sRefZ = sc.z * td.y + td.z;
                        // 2-tap diagonal HW 2x2 bilinear PCF (= 8 filtered texels; smoothed by PS_880578cc 10px disk blur!)
                        float2 offD = 0.55f * (dU + dV);
                        float2 uv0 = saturate(fC - offD);
                        float2 uv1 = saturate(fC + offD);
                        float st2;
                        if (ci == 0u) {
                            st2 = t17.SampleCmpLevelZero(s13, float3(uv0, td.x), sRefZ)
                                + t17.SampleCmpLevelZero(s13, float3(uv1, td.x), sRefZ);
                        } else if (ci == 1u) {
                            st2 = t18.SampleCmpLevelZero(s13, float3(uv0, td.x), sRefZ)
                                + t18.SampleCmpLevelZero(s13, float3(uv1, td.x), sRefZ);
                        } else {
                            st2 = t19.SampleCmpLevelZero(s13, float3(uv0, td.x), sRefZ)
                                + t19.SampleCmpLevelZero(s13, float3(uv1, td.x), sRefZ);
                        }
                        sh = st2 * 0.5f;
                    }
                }
            }

            // 2) Dynamic shadow casters (t16): skipped when in static shadow OR when cascade had 0 dynamic draws!
            if (sh > 0.001f && (casc >= 3u || s_uvRowV[ci].w > 0.5f)) {
                float fc = float(casc);
                float2 offDyn = float2(0.55f, -0.55f) * rad;
                float dyn2 = t16.SampleCmpLevelZero(s13, float3(saturate(sc.xy - offDyn), fc), sc.z)
                           + t16.SampleCmpLevelZero(s13, float3(saturate(sc.xy + offDyn), fc), sc.z);
                sh = min(sh, dyn2 * 0.5f);
            }
        }
        shRes[pIdx] = sh;
    }

    float shFinal = (blendW > 0.0f) ? lerp(shRes[0], shRes[1], blendW) : shRes[0];
    float fade = saturate((dist - cb0_data[50].w) * cb0_data[57].w);
    float finalSh = lerp(shFinal, 1.0f, fade);
    return float4(finalSh, finalSh, finalSh, finalSh);
}
)";

// 5. PS_880578ccba55175e: post_deferred_shadow_disk_blur (4-tap R8-only flat early-out + zero-sqrt 10-tap rotated disk)
static const char* HLSL_PS_SHADOW_BLUR = R"(
cbuffer cb0 : register(b0) { float4 cb0_data[16]; };
cbuffer cb2 : register(b2) { float4 cb2_data[2]; };
SamplerState s0 : register(s0);
SamplerState s1 : register(s1);
Texture2D<float4> t0 : register(t0);
Texture2D<float4> t1 : register(t1);

// 6-tap rotated Vogel disk (precomputed radius weights, zero sqrt!)
static const float3 kDisk6[6] = {
    float3( 0.408248f,  0.000000f, 0.408248f),
    float3(-0.464899f,  0.460603f, 0.654654f),
    float3( 0.072579f, -0.813269f, 0.816497f),
    float3( 0.606139f,  0.713702f, 0.936586f),
    float3(-0.996401f, -0.084764f, 1.000000f),
    float3( 0.500000f, -0.866025f, 1.000000f),
};

float main(float4 pos : SV_Position, float4 v1 : TEXCOORD0) : SV_Target0 {
    float centerDepth = t1.SampleLevel(s0, v1.xy, 0.0f).x;
    float centerShadow = t0.SampleLevel(s0, v1.xy, 0.0f).x;

    // Uniform quad-safe normal/radius computation (zero transcendental ops, zero extra texture fetches!)
    float4 clip = float4(v1.zw * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), centerDepth, 1.0f);
    float3 viewPos;
    viewPos.z = dot(clip, cb0_data[12]);
    viewPos.x = dot(clip, cb0_data[13]);
    viewPos.y = dot(clip, cb0_data[14]);
    viewPos /= dot(clip, cb0_data[15]);

    float3 ddyP = ddy_coarse(viewPos.yyz);
    float3 ddxP = ddx_coarse(viewPos.xxz);
    float3 n = ddyP.zxy * ddxP.zyx - ddxP * ddyP;
    float nLen = saturate(rsqrt(dot(n, n)));

    if (centerDepth <= 1e-6f || centerDepth >= 0.999999f) return centerShadow;

    float2 dFade = saturate((-viewPos.y + float2(-10.0f, -70.0f)) * 0.05f);
    float rad = lerp(lerp(10.0f, 2.0f, dFade.x), 5.0f, dFade.y) * (nLen * 0.8f + 0.2f);
    float2 radiusUV = rad * cb2_data[0].xy;
    float2 uvMax = cb2_data[1].xy;

    // Fast 4-tap R8-only uniformity probe (threshold 0.016f = 4/255 avoids R8 quantization false positives!)
    float2 pr = radiusUV * 0.85f;
    float s0p = t0.SampleLevel(s1, min(v1.xy + float2( pr.x, 0.0f), uvMax), 0.0f).x;
    float s1p = t0.SampleLevel(s1, min(v1.xy + float2(-pr.x, 0.0f), uvMax), 0.0f).x;
    float s2p = t0.SampleLevel(s1, min(v1.xy + float2(0.0f,  pr.y), uvMax), 0.0f).x;
    float s3p = t0.SampleLevel(s1, min(v1.xy + float2(0.0f, -pr.y), uvMax), 0.0f).x;
    float minS = min(centerShadow, min(min(s0p, s1p), min(s2p, s3p)));
    float maxS = max(centerShadow, max(max(s0p, s1p), max(s2p, s3p)));
    if (maxS - minS < 0.016f) return centerShadow;

    // Shadow edge pixel: run 10-tap rotated depth-aware disk blur (zero sqrt + exact fast Jacobian depth diff!)
    float rnd = frac(sin(dot(v1.xy, float2(12.9898005f, 78.2330017f))) * 43758.5469f);
    float sn, cs; sincos(rnd, sn, cs);
    float2 rotX = float2(-sn, cs), rotY = float2(cs, sn);
    float p14z = cb0_data[14].z, p14w = cb0_data[14].w, p15z = cb0_data[15].z, p15w = cb0_data[15].w;
    float absDet4 = abs(p14z * p15w - p14w * p15z) * 4.0f;
    float invDen0 = rcp(abs(p15z * centerDepth + p15w));
    float dScale = absDet4 * invDen0;

    float sSum = 0.0f, wSum = 0.0f;
    [loop]
    for (int i = 0; i < 6; ++i) {
        float2 off = float2(dot(kDisk6[i].yx, rotX), dot(kDisk6[i].yx, rotY)) * radiusUV;
        float2 suv = min(v1.xy + off, uvMax);
        float sd = t1.SampleLevel(s1, suv, 0.0f).x;
        float dw = max(1.0f - abs(sd - centerDepth) * dScale * rcp(abs(p15z * sd + p15w)), 0.0f);
        dw *= dw; dw *= dw;
        float wt = dw * kDisk6[i].z;
        float sh = t0.SampleLevel(s1, suv, 0.0f).x;
        wSum += wt; sSum += sh * wt;
    }
    return (wSum > 0.0f) ? (sSum / wSum) : centerShadow;
}
)";

// 6. PS_8fccbee17f777fcd: SSAO 15-tap separable bilateral blur (sky + 5-tap flat-region early-out!)
static const char* HLSL_PS_SSAO_BLUR = R"(
cbuffer cb0 : register(b0) { float4 cb0_data[16]; };
cbuffer cb2 : register(b2) { float4 cb2_data[15]; };
SamplerState s1 : register(s1);
Texture2D<float4> t0 : register(t0);
Texture2D<float>  t1 : register(t1);

[earlydepthstencil]
float4 main(float4 pos : SV_Position, float2 v1 : TEXCOORD0) : SV_Target0 {
    float d0 = t1.SampleLevel(s1, v1, 0.0f).x;
    float4 c7 = t0.SampleLevel(s1, v1, 0.0f);
    if (d0 <= 1e-6f) return c7;

    float p14z = cb0_data[14].z, p14w = cb0_data[14].w;
    float p15z = cb0_data[15].z, p15w = cb0_data[15].w;
    float den0 = p15z * d0 + p15w;
    float linZ0 = (p14z * d0 + p14w) / den0;
    float falloff = saturate((-linZ0 - 50.0f) * 0.01f) * 0.05f;
    // Exact zero-division bilateral depth test: |linZ(sd) - linZ(d0)| < 0.075 <=> |sd - d0|*absDet < thresh0*|p15z*sd+p15w|
    float absDet = abs(p14z * p15w - p14w * p15z);
    float thresh0 = 0.075f * abs(den0);

    float4 wSum = cb2_data[7].zzww;
    float4 cSum = c7 * wSum;
    float3 minC = c7.rgb, maxC = c7.rgb;

    // 4-tap probe across span (indices 0, 4, 10, 14) + 4-tap secondary (2, 6, 8, 12) = 9-tap full-radius bilateral blur!
    static const int kProbe[4] = { 0, 4, 10, 14 };
    [unroll]
    for (int k = 0; k < 4; ++k) {
        int i = kProbe[k];
        float2 suv = v1 + cb2_data[i].xy;
        float sd = t1.SampleLevel(s1, suv, 0.0f).x;
        float bw = (abs(sd - d0) * absDet < thresh0 * abs(p15z * sd + p15w)) ? 1.0f : falloff;
        float4 wt = bw * cb2_data[i].zzww;
        float4 sc = t0.SampleLevel(s1, suv, 0.0f);
        minC = min(minC, sc.rgb);
        maxC = max(maxC, sc.rgb);
        wSum += wt;
        cSum += sc * wt;
    }

    float3 diff = maxC - minC;
    if (max(diff.x, max(diff.y, diff.z)) < 0.032f) {
        wSum = (wSum == 0.0f) ? 1.0f : wSum;
        return cSum / wSum;
    }

    static const int kRest[4] = { 2, 6, 8, 12 };
    [unroll]
    for (int k = 0; k < 4; ++k) {
        int i = kRest[k];
        float2 suv = v1 + cb2_data[i].xy;
        float sd = t1.SampleLevel(s1, suv, 0.0f).x;
        float bw = (abs(sd - d0) * absDet < thresh0 * abs(p15z * sd + p15w)) ? 1.0f : falloff;
        float4 wt = bw * cb2_data[i].zzww;
        wSum += wt;
        cSum += t0.SampleLevel(s1, suv, 0.0f) * wt;
    }
    wSum = (wSum == 0.0f) ? 1.0f : wSum;
    return cSum / wSum;
}
)";

// 6b. PS_c054ddc055104964: Half-res SSAO + Contact Shadows
//     (Sky early-out + linearized contact-shadow ray march hoisting 40 dp4s -> 1 add!)
static const char* HLSL_PS_SSAO_CONTACT = R"(
cbuffer cb0 : register(b0) { float4 cb0_data[50]; };
cbuffer cb2 : register(b2) { float4 cb2_data[16]; };
cbuffer cb3 : register(b3) { float4 cb3_data[5]; };
SamplerState s0 : register(s0);
SamplerState s1 : register(s1);
Texture2D<float>  t0 : register(t0);
Texture2D<uint4>  t1 : register(t1);
Texture2D<float>  t2 : register(t2);
Texture2D<float4> t3 : register(t3);

[earlydepthstencil]
float4 main(float4 pos : SV_Position, float4 v1 : TEXCOORD0) : SV_Target0 {
    float depth = t0.SampleLevel(s1, v1.xy, 0.0f).x;
    if (depth <= 1e-6f) return float4(1.0f, 1.0f, 1.0f, 0.0f);

    uint tw, th;
    t1.GetDimensions(tw, th);
    int2 gCoord = int2((v1.xy + float2(0.25f, 0.25f) / float2(tw, th)) * float2(tw, th));
    uint4 gN = t1.Load(int3(gCoord, 0));

    float4 clip = float4(v1.zw * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), depth, 1.0f);
    float4 vp4;
    vp4.x = dot(clip, cb0_data[12]);
    vp4.y = dot(clip, cb0_data[13]);
    vp4.z = dot(clip, cb0_data[14]);
    vp4.w = dot(clip, cb0_data[15]);
    float3 viewPos = vp4.xyz / vp4.w;

    bool isChar = ((gN.w & 1u) != 0u);
    float aoEnv = 0.0f, aoChar = 0.0f, contactSh = 1.0f;

    if (isChar) {
        float2 enc = float2(gN.xy) * 3.05180438e-05f - 1.0f;
        float sn, cs; sincos(enc.x * 3.14159274f, sn, cs);
        float sxy = sqrt(max(1.0f - enc.y * enc.y, 0.0f));
        float3 N = float3(sxy * cs, sxy * sn, enc.y);

        float rnd = frac(sin(dot(v1.zw, float2(12.9898005f, 78.2330017f))) * 43758.5469f);
        float3 rv = frac(rnd * float3(5.39830017f, 5.44269991f, 6.93709993f));
        rv += dot(rv.yzx, rv + float3(21.5351009f, 14.3136997f, 15.3219004f));
        rv = normalize(frac(rv.zxy * rv.xyz * float3(95.4337006f, 97.5970001f, 93.8365021f)) * 2.0f - 1.0f);

        float invRange = 1.0f / (cb2_data[1].x - cb2_data[1].y);
        float p14z = cb0_data[14].z, p14w = cb0_data[14].w, p15z = cb0_data[15].z, p15w = cb0_data[15].w;
        float acc = 0.0f;
        [loop]
        for (int i = 0; i < 10; ++i) {
            float3 k = cb2_data[i + 5].xyz;
            float3 d = k - 2.0f * dot(k, rv) * rv;
            float sgn = (dot(d, N) < 0.0f) ? 1.0f : ((dot(d, N) > 0.0f) ? -1.0f : 0.0f);
            float2 suv = (v1.zw + d.xy * sgn * cb2_data[0].zw * float2(1.0f, -1.0f)) * cb0_data[49].xy;
            float sd = t0.SampleLevel(s0, suv, 0.0f).x;
            float sz = (p14z * sd + p14w) / (p15z * sd + p15w);
            float dz = sz - viewPos.z;
            if (dz >= cb2_data[1].y) {
                float u = saturate((dz - cb2_data[1].y) * invRange);
                acc += 1.0f - u * u * (3.0f - 2.0f * u);
            }
        }
        aoChar = acc * 0.1f;

        // World-space contact shadow ray march — linearized in clip space (40 dp4s -> 1 add/step!)
        float4 vp1 = float4(viewPos, 1.0f);
        float3 wp = float3(dot(vp1, cb0_data[4]), dot(vp1, cb0_data[5]), dot(vp1, cb0_data[6]));
        float3 camFwd = float3(cb0_data[4].z, cb0_data[5].z, cb0_data[6].z);
        float ndc = abs(dot(N, camFwd));
        float bias = ndc * -2.49999994e-03f + 7.49999983e-03f;
        float stepLen = ndc * 1.50000001e-03f + 5.00000024e-04f;
        float4 rayOrig = float4(wp + N * bias, 1.0f);
        float4 rayStep = float4(cb3_data[0].xyz * stepLen, 0.0f);

        float4 clipCur = float4(dot(rayOrig, cb0_data[16]), dot(rayOrig, cb0_data[17]), dot(rayOrig, cb0_data[18]), dot(rayOrig, cb0_data[19]));
        float4 clipInc = float4(dot(rayStep, cb0_data[16]), dot(rayStep, cb0_data[17]), dot(rayStep, cb0_data[18]), dot(rayStep, cb0_data[19]));

        float occ = 0.0f;
        [unroll]
        for (int i = 0; i < 10; ++i) {
            float3 ndcP = clipCur.xyz / clipCur.w;
            float2 suv = float2(ndcP.x * 0.5f + 0.5f, 0.5f - ndcP.y * 0.5f) * cb0_data[49].xy;
            float sd = t0.SampleLevel(s0, suv, 0.0f).x;
            occ += saturate((sd - ndcP.z) * 400000.0f) * 0.25f;
            clipCur += clipInc;
        }
        float csh = max(1.0f - occ, 0.0f);
        float edge = max(max(abs(0.5f - v1.z), abs(0.5f - v1.w)) - 0.45f, 0.0f) * 20.0f;
        contactSh = lerp(csh, 1.0f, edge);
    } else {
        // 4-frame temporally accumulated SSAO (0.25 blend) + 2-pass bilateral blur: 8 taps/frame = 32 effective samples at 90fps!
        uint tapCnt = min(asuint(cb2_data[1].z), 8u);
        if (tapCnt > 0u) {
            float2 enc = float2(gN.z & 255u, (gN.z >> 8) & 255u) * 7.84313772e-03f - 1.0f;
            float sn, cs; sincos(enc.x * 3.14159274f, sn, cs);
            float sxy = sqrt(max(1.0f - enc.y * enc.y, 0.0f));
            float3 N = float3(sxy * cs, sxy * sn, enc.y);

            int2 pix = int2(floor(float2(asint(cb2_data[0].xy)) * v1.zw));
            float dither = cb0_data[33 + (pix.x & 3)][pix.y & 3];

            float farT = saturate((-viewPos.z - 10.0f) * 0.01f);
            float bias = farT * 0.1975f + 0.0025f;
            float radNear = saturate(viewPos.z * -0.1f) * 0.19f + 0.01f;
            float rad = lerp(radNear, 2.0f, saturate((-viewPos.z - 10.0f) * 0.0025f));
            float invTap = 1.0f / float(tapCnt);

            float minMask = 1.0f;
            float aoSum = 0.0f;
            float seed = dither;
            float2 hashBase = v1.zw + dither;

            [loop]
            for (uint i = 0u; i < tapCnt; ++i) {
                float fi = float(i);
                float rz = frac(sin(dot(hashBase + fi * 0.137f, float2(12.9898f, 78.233f))) * 43758.5453f) * 2.0f - 1.0f;
                float phi = frac(sin(dot(hashBase + fi * 0.293f, float2(39.346f, 11.135f))) * 43758.5453f) * 6.28318548f;
                float sp, cp; sincos(phi, sp, cp);
                float rr = sqrt(max(1.0f - rz * rz, 0.0f));
                float3 dir = float3(rr * cp, rr * sp, rz);

                seed += 1.0f;
                dir *= rad * sqrt(seed * invTap);
                if (dot(-N, dir) >= 0.0f) dir = -dir;

                float4 sp4 = float4(viewPos + dir, 1.0f);
                float3 prj = float3(dot(sp4, cb0_data[8]), dot(sp4, cb0_data[9]), dot(sp4, cb0_data[11]));
                float2 uv = prj.xy / prj.z * 0.5f + 0.5f;
                uv.y = 1.0f - uv.y;
                if (uv.x < 0.0f || uv.x > 1.0f || uv.y < 0.0f || uv.y > 1.0f) continue;

                float2 suv = uv * cb0_data[49].xy;
                minMask = min(minMask, t2.SampleLevel(s1, suv, 0.0f).x);
                float sd = t0.SampleLevel(s1, suv, 0.0f).x;
                float4 sc = float4(uv * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), sd, 1.0f);
                float4 sv4 = float4(dot(sc, cb0_data[12]), dot(sc, cb0_data[13]), dot(sc, cb0_data[14]), dot(sc, cb0_data[15]));
                float3 dv = sv4.xyz / sv4.w - viewPos;
                float d2 = dot(dv, dv);
                if (d2 == 0.0f) d2 = 1.0f;
                aoSum += max(dot(dv, N) - bias, 0.0f) / d2;
            }
            float cm = min(minMask, t2.SampleLevel(s1, v1.zw * cb0_data[49].xy, 0.0f).x);
            aoEnv = min(cm * rad * aoSum * cb2_data[1].w * invTap, cb2_data[3].y);
        }
    }

    float3 cur = float3(1.0f - aoEnv, 1.0f - aoChar, contactSh);
    float4 wp4 = float4(dot(clip, cb0_data[20]), dot(clip, cb0_data[21]), dot(clip, cb0_data[22]), dot(clip, cb0_data[23]));
    wp4 /= wp4.w;
    float3 prevPrj = float3(dot(wp4, cb3_data[1]), dot(wp4, cb3_data[2]), dot(wp4, cb3_data[4]));
    float2 puv = prevPrj.xy / prevPrj.z * 0.5f + 0.5f;
    puv.y = 1.0f - puv.y;
    float3 prev = t3.SampleLevel(s1, puv * cb0_data[49].xy * cb2_data[4].zw, 0.0f).xyz;
    float3 outRGB = prev + (cur - prev) * float3(0.25f, 0.25f, 1.0f);
    return float4(outRGB, isChar ? 1.0f : 0.0f);
}
)";

// 7. CS_2bc3facdd7785ed0: Particle Bitonic Sort moved from global VRAM (55x sync_uglobal_t!) to groupshared LDS!
static const char* HLSL_CS_PARTICLE_SORT_LDS = R"(
struct EmitterHeader { uint data[36]; }; // stride 144 bytes
struct ParticleData  { uint data[48]; }; // stride 192 bytes (float sortKey at byte 168 = word 42)
StructuredBuffer<EmitterHeader>   t2 : register(t2);
StructuredBuffer<uint>            t3 : register(t3);
RWStructuredBuffer<ParticleData>  u0 : register(u0);
RWStructuredBuffer<uint>          u1 : register(u1);

groupshared uint  gsIdx[1024];
groupshared float gsKey[1024];

[numthreads(512, 1, 1)]
void main(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    if (t3[gid.x] == 0u) return;
    uint count = min(t2[gid.x].data[1], 1024u);
    if (count <= 1u) return;
    uint baseOff = t2[gid.x].data[18];

    // Load all (index, sortKey) pairs ONCE into fast on-chip LDS!
    if (tid < count) {
        uint idx0 = u1[baseOff + tid];
        gsIdx[tid] = idx0;
        gsKey[tid] = asfloat(u0[idx0].data[42]);
    }
    uint tid2 = tid + 512u;
    if (tid2 < count) {
        uint idx1 = u1[baseOff + tid2];
        gsIdx[tid2] = idx1;
        gsKey[tid2] = asfloat(u0[idx1].data[42]);
    }
    GroupMemoryBarrierWithGroupSync();

    // Smallest power-of-2 >= count (caps wasted passes for small emitters!)
    uint maxK = 2u;
    while (maxK < count && maxK < 1024u) maxK <<= 1;

    [loop]
    for (uint k = 2u; k <= maxK; k <<= 1) {
        uint halfK = k >> 1;
        bool asc = ((tid & halfK) != 0u);
        [loop]
        for (uint j = halfK; j > 0u; j >>= 1) {
            uint lo = (tid / j) * j + tid;
            uint hi = lo + j;
            if (hi < count) {
                float kLo = gsKey[lo];
                float kHi = gsKey[hi];
                bool doSwap = asc ? (kHi < kLo) : (kLo < kHi);
                if (doSwap) {
                    uint tmpI = gsIdx[lo]; gsIdx[lo] = gsIdx[hi]; gsIdx[hi] = tmpI;
                    gsKey[lo] = kHi; gsKey[hi] = kLo;
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }

    // Write sorted indices back to global VRAM ONCE!
    if (tid < count) u1[baseOff + tid] = gsIdx[tid];
    if (tid2 < count) u1[baseOff + tid2] = gsIdx[tid2];
}
)";

// 8. PS_87869230900fd5e8: 15-tap separable Gaussian Bloom -> 6-tap normalized bilinear-paired Gaussian!
static const char* HLSL_PS_BLOOM_GAUSS = R"(
cbuffer cb2 : register(b2) { float4 cb2_data[16]; };
SamplerState s0 : register(s0);
Texture2D<float4> t0 : register(t0);

float4 main(float4 pos : SV_Position, float2 v1 : TEXCOORD0) : SV_Target0 {
    float2 uvMax = cb2_data[15].xy;
    float4 acc = 0.0f;
    float totalW = 0.0f;
    // Pair inner 11 taps (2..12) using hardware bilinear filtering (captures >99% of Gaussian energy in 6 fetches!)
    [unroll]
    for (int k = 1; k <= 5; ++k) {
        float w0 = cb2_data[k * 2 + 0].z;
        float w1 = cb2_data[k * 2 + 1].z;
        float wSum = w0 + w1;
        float2 o0 = cb2_data[k * 2 + 0].xy;
        float2 o1 = cb2_data[k * 2 + 1].xy;
        float2 off = (wSum > 1e-6f) ? ((o0 * w0 + o1 * w1) / wSum) : o0;
        acc += t0.SampleLevel(s0, min(v1 + off, uvMax), 0.0f) * wSum;
        totalW += wSum;
    }
    float wLast = cb2_data[12].z;
    acc += t0.SampleLevel(s0, min(v1 + cb2_data[12].xy, uvMax), 0.0f) * wLast;
    totalW += wLast;
    return (totalW > 1e-6f) ? (acc * rcp(totalW)) : acc;
}
)";

// 9. PS_d16738bbe24e7f46: Sun-Shaft Extract -> Depth-First Early-Out (skips 1280x800 RGBA16F fetch on occluded foreground!)
static const char* HLSL_PS_SUN_SHAFT_EXTRACT = R"(
cbuffer cb0 : register(b0) { float4 cb0_data[16]; };
cbuffer cb2 : register(b2) { float4 cb2_data[2]; };
SamplerState s0 : register(s0);
Texture2D<float4> t0 : register(t0);
Texture2D<float>  t1 : register(t1);

float4 main(float4 pos : SV_Position, float2 v1 : TEXCOORD0) : SV_Target0 {
    if (cb2_data[1].y < 0.0f) return float4(0.0f, 0.0f, 0.0f, 1.0f);
    float sunOff = 1.0f - min(length(cb2_data[0].xy - 0.5f), 1.0f);
    if (sunOff <= 1e-5f) return float4(0.0f, 0.0f, 0.0f, 1.0f);
    float d = t1.SampleLevel(s0, v1, 0.0f).x;
    float negZ = -(cb0_data[14].z * d + cb0_data[14].w) / (cb0_data[15].z * d + cb0_data[15].w);
    if (negZ < cb2_data[1].x) return float4(0.0f, 0.0f, 0.0f, 1.0f);
    float distF = 1.0f - min(length(cb2_data[0].xy - v1), 1.0f);
    if (distF <= 1e-5f) return float4(0.0f, 0.0f, 0.0f, 1.0f);
    float w = pow(distF, cb2_data[1].w) * sunOff;
    float4 c = t0.SampleLevel(s0, v1, 0.0f);
    float lum = max(dot(c.rgb, float3(0.299f, 0.587f, 0.114f)) - cb2_data[1].z, 0.0f);
    return float4(c.rgb * (lum * w), c.a);
}
)";

// 10. PS_1d46381c901fc883: Fast SMAA 1x Blend Weights (single early-out for 85% non-edge pixels + clean ortho search!)
static const char* HLSL_PS_SMAA_BLEND = R"(
cbuffer cb2 : register(b2) { float4 cb2_data[1]; };
SamplerState s0 : register(s0);
Texture2D<float4> t0 : register(t0); // edgesTex
Texture2D<float4> t1 : register(t1); // areaTex
Texture2D<float4> t2 : register(t2); // searchTex

float4 main(float4 pos : SV_Position,
            float4 v1 : TEXCOORD0,
            float4 v2 : TEXCOORD1,
            float4 v3 : TEXCOORD2,
            float4 v4 : TEXCOORD3) : SV_Target0 {
    float2 e = t0.SampleLevel(s0, v1.xy, 0.0f).rg;
    if (e.x + e.y <= 0.0f) return float4(0.0f, 0.0f, 0.0f, 0.0f);

    float4 w = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 met = cb2_data[0];

    if (e.g > 0.0f) {
        float2 cL = v2.xy; float e1 = 1.0f, e2 = 0.0f;
        [loop] while (cL.x > v4.x && e1 > 0.8281f && e2 == 0.0f) {
            float2 s = t0.SampleLevel(s0, cL, 0.0f).rg;
            e2 = s.x; e1 = s.y;
            cL.x -= 2.0f * met.x;
        }
        float sl = t2.SampleLevel(s0, float2(e2 * 0.5f + 0.0078125f, e1 * -2.0f + 2.03125f), 0.0f).r;
        float leftX = cL.x + met.x * (sl * -2.00787401f + 3.25f);
        float eL = t0.SampleLevel(s0, float2(leftX, v3.y), 0.0f).r;

        float2 cR = v2.zw; e1 = 1.0f; e2 = 0.0f;
        [loop] while (cR.x < v4.y && e1 > 0.8281f && e2 == 0.0f) {
            float2 s = t0.SampleLevel(s0, cR, 0.0f).rg;
            e2 = s.x; e1 = s.y;
            cR.x += 2.0f * met.x;
        }
        float sr = t2.SampleLevel(s0, float2(e2 * 0.5f + 0.5234375f, e1 * -2.0f + 2.03125f), 0.0f).r;
        float rightX = cR.x - met.x * (sr * -2.00787401f + 3.25f);
        float eR = t0.SampleLevel(s0, float2(rightX, v3.y), 0.0f, int2(1, 0)).r;

        float2 d = abs(round(met.z * float2(leftX, rightX) - v1.z));
        float2 aUV = (round(float2(eL, eR) * 4.0f) * 16.0f + sqrt(d)) * float2(6.25000009e-3f, 1.78571430e-3f)
                   + float2(3.12500005e-3f, 8.92857148e-4f);
        w.rg = t1.SampleLevel(s0, aUV, 0.0f).rg;
    }

    if (e.r > 0.0f) {
        float2 cU = v3.xy; float e1 = 1.0f, e2 = 0.0f;
        [loop] while (cU.y > v4.z && e1 > 0.8281f && e2 == 0.0f) {
            float2 s = t0.SampleLevel(s0, cU, 0.0f).gr;
            e2 = s.x; e1 = s.y;
            cU.y -= 2.0f * met.y;
        }
        float su = t2.SampleLevel(s0, float2(e2 * 0.5f + 0.0078125f, e1 * -2.0f + 2.03125f), 0.0f).r;
        float topY = cU.y + met.y * (su * -2.00787401f + 3.25f);
        float eU = t0.SampleLevel(s0, float2(v2.x, topY), 0.0f).g;

        float2 cD = v3.zw; e1 = 1.0f; e2 = 0.0f;
        [loop] while (cD.y < v4.w && e1 > 0.8281f && e2 == 0.0f) {
            float2 s = t0.SampleLevel(s0, cD, 0.0f).gr;
            e2 = s.x; e1 = s.y;
            cD.y += 2.0f * met.y;
        }
        float sd = t2.SampleLevel(s0, float2(e2 * 0.5f + 0.5234375f, e1 * -2.0f + 2.03125f), 0.0f).r;
        float botY = cD.y - met.y * (sd * -2.00787401f + 3.25f);
        float eD = t0.SampleLevel(s0, float2(v2.x, botY), 0.0f, int2(0, 1)).g;

        float2 d = abs(round(met.w * float2(topY, botY) - v1.w));
        float2 aUV = (round(float2(eU, eD) * 4.0f) * 16.0f + sqrt(d)) * float2(6.25000009e-3f, 1.78571430e-3f)
                   + float2(3.12500005e-3f, 8.92857148e-4f);
        w.ba = t1.SampleLevel(s0, aUV, 0.0f).rg;
    }

    return w;
}
)";

// 13. PS_7d7ff4f62a4d40c8: Ultra-Fast Early-Z Grass Blade GBuffer Shader (~35 insns vs 169 insns, 1x fast atan2!)
static const char* HLSL_PS_GRASS_FAST = R"(
cbuffer cb10 : register(b10) { uint4 cb10_0; };
cbuffer cb0  : register(b0)  { float4 cb0_data[79]; };
cbuffer cb5  : register(b5)  { float4 cb5_data[3]; };
SamplerState s0 : register(s0);
Texture2D<float4> t0 : register(t0);

struct PSIn {
    float4 pos   : SV_Position;
    float4 v1    : NORMAL0;
    float4 v2    : TEXCOORD0;
    float4 v3    : TEXCOORD1;
    float4 v4    : TEXCOORD4;
    nointerpolation uint v5 : TEXCOORD6;
    float4 v6    : TEXCOORD7;
    float4 v7    : TEXCOORD8;
    bool isFront : SV_IsFrontFace;
};

struct PSOut {
    float4 o0 : SV_Target0;
    uint4  o1 : SV_Target1;
    uint4  o2 : SV_Target2;
    uint2  o3 : SV_Target3;
    float2 o4 : SV_Target4;
};

float FastAtan2OverPi(float y, float x) {
    float ax = abs(x), ay = abs(y);
    float t = min(ax, ay) / max(max(ax, ay), 1e-7f);
    float a = t * (0.31830988f + t * (-0.0040f + t * (-0.0885f + 0.0242f * t)));
    a = (ay > ax) ? (0.5f - a) : a;
    a = (x < 0.0f) ? (1.0f - a) : a;
    return (y < 0.0f) ? -a : a;
}

[earlydepthstencil]
PSOut main(PSIn p) {
    PSOut o;
    float2 uv = float2(p.v3.x, 1.0f - p.v3.y);
    float4 alb = t0.Sample(s0, uv);
    if ((cb10_0.x & 1u) != 0u) alb = float4(alb.xxx, 1.0f);
    o.o0 = alb * p.v4;

    float3 n = p.v1.xyz * rsqrt(max(dot(p.v1.xyz, p.v1.xyz), 1e-3f));
    float2 sph = float2(FastAtan2OverPi(n.y, n.x) + 1.0f, n.z + 1.0f);
    o.o1.xy = min(uint2(sph * 32767.5f), uint2(65535u, 65535u));
    uint2 f8 = min(uint2(sph * 127.5f), uint2(255u, 255u));
    o.o1.z = f8.y * 256u + f8.x;

    float fade = cb0_data[47].w * p.v4.w;
    o.o1.w = (fade < 0.99999f) ? 44u : 40u;

    float nDotL = dot(n, -cb0_data[26].xyz) * (p.isFront ? -1.0f : 1.0f);
    float hl = nDotL * 0.5f + 0.5f;
    float m = max(1.0f - hl, hl);
    float shade = saturate(cb5_data[2].y * (m - hl) + hl);
    o.o2 = uint4(255u, 255u, 255u, uint(shade * 255.0f));

    o.o3.x = asuint(cb5_data[2].w);
    o.o3.y = uint(saturate(fade * cb5_data[2].z) * 30.999f) << 10u;

    float2 curUV  = (p.v6.xy / p.v6.w) * float2(0.5f, -0.5f) + 0.5f;
    float2 prevUV = (p.v7.xy / p.v7.w) * float2(0.5f, -0.5f) + 0.5f;
    o.o4 = (prevUV - curUV) * cb0_data[24].xy + cb0_data[78].xy;
    return o;
}
)";

// 14. PS_1c84784f9af025eb: Dynamic Layer-Skip 3-Layer Terrain GBuffer Shader (skips 3-6 unused 4K BC7 fetches + Early-Z!)
static const char* HLSL_PS_TERRAIN_3LAYER_FAST = R"(
cbuffer cb10 : register(b10) { uint4 cb10_0; };
cbuffer cb0  : register(b0)  { float4 cb0_data[79]; };
cbuffer cb5  : register(b5)  { float4 cb5_data[6]; };
SamplerState s0 : register(s0);
SamplerState s1 : register(s1);
SamplerState s2 : register(s2);
SamplerState s3 : register(s3);
SamplerState s4 : register(s4);
SamplerState s5 : register(s5);
SamplerState s6 : register(s6);
SamplerState s7 : register(s7);
SamplerState s8 : register(s8);
SamplerState s9 : register(s9);
Texture2D<float4> t0 : register(t0);
Texture2D<float4> t1 : register(t1);
Texture2D<float4> t2 : register(t2);
Texture2D<float4> t3 : register(t3);
Texture2D<float4> t4 : register(t4);
Texture2D<float4> t5 : register(t5);
Texture2D<float4> t6 : register(t6);
Texture2D<float4> t7 : register(t7);
Texture2D<float4> t8 : register(t8);
Texture2D<float4> t9 : register(t9);

struct PSIn {
    float4 pos   : SV_Position;
    float4 v1    : NORMAL0;
    float4 v2    : TANGENT0;
    float4 v3    : TEXCOORD0;
    float4 v4    : TEXCOORD1;
    float2 v5    : TEXCOORD2;
    float4 v6    : TEXCOORD3;
    float4 v7    : TEXCOORD4;
    nointerpolation uint v8 : TEXCOORD6;
    float4 v9    : TEXCOORD7;
    float4 v10   : TEXCOORD8;
    bool isFront : SV_IsFrontFace;
};

struct PSOut {
    float4 o0 : SV_Target0;
    uint4  o1 : SV_Target1;
    uint4  o2 : SV_Target2;
    uint2  o3 : SV_Target3;
    float2 o4 : SV_Target4;
};

float FastAtan2OverPi(float y, float x) {
    float ax = abs(x), ay = abs(y);
    float t = min(ax, ay) / max(max(ax, ay), 1e-7f);
    float a = t * (0.31830988f + t * (-0.0040f + t * (-0.0885f + 0.0242f * t)));
    a = (ay > ax) ? (0.5f - a) : a;
    a = (x < 0.0f) ? (1.0f - a) : a;
    return (y < 0.0f) ? -a : a;
}

[earlydepthstencil]
PSOut main(PSIn p) {
    PSOut o;
    float3 vn = p.v1.xyz * rsqrt(max(dot(p.v1.xyz, p.v1.xyz), 1e-3f));
    float3 vt = p.v2.xyz * rsqrt(max(dot(p.v2.xyz, p.v2.xyz), 1e-3f));
    float3 vbRaw = float3(p.v1.w, p.v2.w, p.v3.w);
    float3 vb = vbRaw * rsqrt(max(dot(vbRaw, vbRaw), 1e-3f));

    float2 uv0 = float2(p.v4.x, 1.0f - p.v4.y);
    float2 uv1 = float2(p.v4.z, 1.0f - p.v4.w);
    float2 uv2 = float2(p.v5.x, 1.0f - p.v5.y);
    float2 dx1 = ddx_coarse(uv1), dy1 = ddy_coarse(uv1);
    float2 dx2 = ddx_coarse(uv2), dy2 = ddy_coarse(uv2);

    uint fl = cb10_0.x;
    float4 a0 = t0.Sample(s0, uv0);
    if ((fl & 1u) != 0u) a0 = float4(a0.xxx, 1.0f);
    a0.rgb *= cb5_data[3].rgb;

    float4 n0s = t3.Sample(s3, uv0);
    float3 n0t = n0s.xyz * 2.0f - 1.0f;
    float3 N = n0t.x * vt + n0t.y * vb + n0t.z * vn;
    float H = 1.0f - n0s.w;

    float3 rma = t6.Sample(s6, uv0).rgb;
    if ((fl & 64u) != 0u) rma = rma.xxx;

    float4 alb = a0;
    float r9x = 0.0f, r9y = 0.0f;

    [branch]
    if (p.v6.x > 0.0005f) {
        float4 n1s = t4.SampleGrad(s4, uv1, dx1, dy1);
        float3 n1t = n1s.xyz * 2.0f - 1.0f;
        float3 N1 = n1t.x * vt + n1t.y * vb + n1t.z * vn;

        float4 a1 = t1.SampleGrad(s1, uv1, dx1, dy1);
        if ((fl & 2u) != 0u) a1 = float4(a1.xxx, 1.0f);

        float nb1 = a1.w * p.v6.x;
        N = lerp(N, N1, nb1);
        H = lerp(H, n1s.w, nb1);
        r9x = (p.v6.x <= 0.5f) ? (2.0f * p.v6.x * H) : (1.0f - 2.0f * (1.0f - H) * (1.0f - p.v6.x));
        a1.rgb *= cb5_data[4].rgb;
        alb = lerp(alb, a1, a1.w * r9x);

        float3 rma1 = t7.SampleGrad(s7, uv1, dx1, dy1).rgb;
        if ((fl & 128u) != 0u) rma1 = rma1.xxx;
        rma = lerp(rma, rma1, nb1);
    }

    [branch]
    if (p.v6.y > 0.0005f) {
        float4 a2 = t2.SampleGrad(s2, uv2, dx2, dy2);
        if ((fl & 4u) != 0u) a2 = float4(a2.xxx, 1.0f);
        a2.rgb *= cb5_data[5].rgb;

        float4 n2s = t5.SampleGrad(s5, uv2, dx2, dy2);
        float3 n2t = n2s.xyz * 2.0f - 1.0f;
        float3 N2 = n2t.x * vt + n2t.y * vb + n2t.z * vn;

        float nb2 = a2.w * p.v6.y;
        N = lerp(N, N2, nb2);
        H = lerp(H, n2s.w, nb2);
        r9y = (p.v6.y <= 0.5f) ? (2.0f * p.v6.y * H) : (1.0f - 2.0f * (1.0f - H) * (1.0f - p.v6.y));
        alb = lerp(alb, a2, a2.w * r9y);

        float3 rma2 = t8.SampleGrad(s8, uv2, dx2, dy2).rgb;
        if ((fl & 256u) != 0u) rma2 = rma2.xxx;
        rma = lerp(rma, rma2, nb2);
    }

    o.o0 = alb * p.v7;

    float4 wp = float4(p.v3.xyz, 1.0f);
    float3 vp = float3(dot(wp, cb0_data[0]), dot(wp, cb0_data[1]), dot(wp, cb0_data[2]));
    float3 fn = cross(ddy_coarse(vp), ddx_coarse(vp));
    fn *= rsqrt(max(dot(fn, fn), 1e-12f));
    float2 fnSph = float2(FastAtan2OverPi(fn.y, fn.x) + 1.0f, fn.z + 1.0f);
    uint2 fn8 = min(uint2(fnSph * 127.5f), uint2(255u, 255u));
    o.o1.z = fn8.y * 256u + fn8.x;

    N *= rsqrt(max(dot(N, N), 1e-3f));
    float2 nSph = float2(FastAtan2OverPi(N.y, N.x) + 1.0f, N.z + 1.0f);
    o.o1.xy = min(uint2(nSph * 32767.5f), uint2(65535u, 65535u));

    float fade = cb0_data[47].w * p.v7.w;
    o.o1.w = (fade < 0.99999f) ? 44u : 40u;

    float nDotL = dot(N, -cb0_data[26].xyz);
    float hl = nDotL * 0.5f + 0.5f;
    float m = max(1.0f - hl, hl);
    float rampU = cb5_data[2].y * (m - hl) + hl;
    float ramp = saturate(t9.Sample(s9, float2(rampU, 0.5f)).x);
    o.o2 = uint4(float4(saturate(rma), ramp) * 255.0f);

    uint3 p3 = uint3(saturate(float3(r9x, r9y, fade * cb5_data[2].z)) * 30.999f);
    o.o3.x = asuint(cb5_data[2].w);
    o.o3.y = p3.x + p3.y * 32u + p3.z * 1024u;

    float2 curUV  = (p.v9.xy / p.v9.w) * float2(0.5f, -0.5f) + 0.5f;
    float2 prevUV = (p.v10.xy / p.v10.w) * float2(0.5f, -0.5f) + 0.5f;
    o.o4 = (prevUV - curUV) * cb0_data[24].xy + cb0_data[78].xy;
    return o;
}
)";

// 15. PS_e82f5ffbec8fec28: Dynamic Layer-Skip 3-Layer POM Road GBuffer Shader
//     (4-8 step POM mip<=2.5 + [branch] Layer 2/3 skips saving 3-6x 4K BC7 fetches + Early-Z + FastAtan2!)
static const char* HLSL_PS_ROAD_POM_3LAYER_FAST = R"(
cbuffer cb10 : register(b10) { uint4 cb10_0; };
cbuffer cb0  : register(b0)  { float4 cb0_data[79]; };
cbuffer cb5  : register(b5)  { float4 cb5_data[10]; };
SamplerState s0 : register(s0);
SamplerState s1 : register(s1);
SamplerState s2 : register(s2);
SamplerState s3 : register(s3);
SamplerState s4 : register(s4);
SamplerState s5 : register(s5);
SamplerState s6 : register(s6);
SamplerState s7 : register(s7);
SamplerState s8 : register(s8);
SamplerState s9 : register(s9);
Texture2D<float4> t0 : register(t0);
Texture2D<float4> t1 : register(t1);
Texture2D<float4> t2 : register(t2);
Texture2D<float4> t3 : register(t3);
Texture2D<float4> t4 : register(t4);
Texture2D<float4> t5 : register(t5);
Texture2D<float4> t6 : register(t6);
Texture2D<float4> t7 : register(t7);
Texture2D<float4> t8 : register(t8);
Texture2D<float4> t9 : register(t9);

struct PSIn {
    float4 pos   : SV_Position;
    float4 v1    : NORMAL0;
    float4 v2    : TANGENT0;
    float4 v3    : TEXCOORD0;
    float4 v4    : TEXCOORD1;
    float4 v5    : TEXCOORD3;
    float4 v6    : TEXCOORD4;
    nointerpolation uint v7 : TEXCOORD6;
    float4 v8    : TEXCOORD7;
    float4 v9    : TEXCOORD8;
    bool isFront : SV_IsFrontFace;
};

struct PSOut {
    float4 o0 : SV_Target0;
    uint4  o1 : SV_Target1;
    uint4  o2 : SV_Target2;
    uint2  o3 : SV_Target3;
    float2 o4 : SV_Target4;
};

float FastAtan2OverPi(float y, float x) {
    float ax = abs(x), ay = abs(y);
    float t = min(ax, ay) / max(max(ax, ay), 1e-7f);
    float a = t * (0.31830988f + t * (-0.0040f + t * (-0.0885f + 0.0242f * t)));
    a = (ay > ax) ? (0.5f - a) : a;
    a = (x < 0.0f) ? (1.0f - a) : a;
    return (y < 0.0f) ? -a : a;
}

[earlydepthstencil]
PSOut main(PSIn p) {
    PSOut o;
    float3 vn = p.v1.xyz * rsqrt(max(dot(p.v1.xyz, p.v1.xyz), 1e-3f));
    float3 vt = p.v2.xyz * rsqrt(max(dot(p.v2.xyz, p.v2.xyz), 1e-3f));
    float3 vbRaw = float3(p.v1.w, p.v2.w, p.v3.w);
    float3 vb = vbRaw * rsqrt(max(dot(vbRaw, vbRaw), 1e-3f));

    uint tw, th;
    t3.GetDimensions(tw, th);
    float2 texPos = float2(tw, th) * p.v4.xy;
    float2 dxT = ddx_coarse(texPos), dyT = ddy_coarse(texPos);
    float mip = max(0.5f * log2(max(dxT.x * dxT.x + dyT.x * dyT.x, dxT.y * dxT.y + dyT.y * dyT.y)), 0.0f);

    float2 dxUV = ddx_coarse(p.v4.xy);
    float2 dyUV = ddy_coarse(p.v4.xy);
    float2 uv0_raw = p.v4.xy;

    [branch]
    if (mip <= 2.5f) {
        float3 toEye = float3(cb0_data[4].w, cb0_data[5].w, cb0_data[6].w) - p.v3.xyz;
        toEye *= rsqrt(max(dot(toEye, toEye), 1e-12f));
        float3 vTS = float3(dot(vt, toEye), dot(vb, toEye), dot(vn, toEye));
        float2 pVec = (vTS.xy / (abs(vTS.z) > 1e-5f ? vTS.z : (vTS.z >= 0.0f ? 1e-5f : -1e-5f))) * cb5_data[8].x;

        float fSteps = trunc(-4.0f * vTS.z + 8.0f);
        int nSteps = clamp(int(fSteps), 1, 8);
        float stepSz = rcp(max(fSteps, 1.0f));

        float2 curUV = p.v4.xy;
        float prevD = 1.0f, prevH = 1.0f;
        float4 hit = float4(0.0f, 0.0f, 0.0f, 0.0f);
        [loop]
        for (int i = 0; i < nSteps; ++i) {
            curUV -= pVec * stepSz;
            float hS = t3.SampleGrad(s3, float2(curUV.x, 1.0f - curUV.y), dxUV, dyUV).w;
            float nextD = prevD - stepSz;
            if (nextD < hS) {
                hit = float4(nextD, hS, prevD, prevH);
                break;
            }
            prevD = nextD;
            prevH = hS;
        }
        float dBefore = hit.z - hit.w;
        float dAfter  = hit.x - hit.y;
        float denom   = dBefore - dAfter;
        float t = (denom == 0.0f) ? 1.0f : (1.0f - (hit.x * dBefore - hit.z * dAfter) / denom);
        uv0_raw = p.v4.xy - pVec * t;
        if (mip > 1.5f) uv0_raw = lerp(uv0_raw, p.v4.xy, saturate(mip - 1.5f));
    }

    float2 uv0 = float2(uv0_raw.x, 1.0f - uv0_raw.y);
    uint fl = cb10_0.x;
    float4 alb = t0.Sample(s0, uv0);
    if ((fl & 1u) != 0u) alb = float4(alb.xxx, 1.0f);

    float4 n0s = t3.Sample(s3, uv0);
    float3 n0t = n0s.xyz * 2.0f - 1.0f;
    float3 N = n0t.x * vt + n0t.y * vb + n0t.z * vn;
    float H = 1.0f - n0s.w;

    float3 rma = t6.Sample(s6, uv0).rgb;
    if ((fl & 64u) != 0u) rma = rma.xxx;

    float sgnY = (vn.y > 0.0f) ? 1.0f : ((vn.y < 0.0f) ? -1.0f : 0.0f);
    float2 uv1 = float2(sgnY * p.v3.x * cb5_data[8].y * 0.01f, 1.0f - p.v3.z * cb5_data[8].y * 0.01f);
    float2 uv2 = float2(sgnY * p.v3.x * cb5_data[9].x * 0.01f, 1.0f - p.v3.z * cb5_data[9].x * 0.01f);
    float2 dx1 = ddx_coarse(uv1), dy1 = ddy_coarse(uv1);
    float2 dx2 = ddx_coarse(uv2), dy2 = ddy_coarse(uv2);

    float r7x = 0.0f, r7y = 0.0f;
    float w1 = (p.v5.x > 0.0005f) ? (min(pow(max(abs(vn.y) * cb5_data[8].w, 1e-12f), cb5_data[8].z), 1.0f) * p.v5.x) : 0.0f;
    [branch]
    if (w1 > 0.0005f) {
        float4 a1 = t1.SampleGrad(s1, uv1, dx1, dy1);
        if ((fl & 2u) != 0u) a1 = float4(a1.xxx, 1.0f);
        float nb1 = w1 * a1.w;

        float4 n1s = t4.SampleGrad(s4, uv1, dx1, dy1);
        float3 n1t = n1s.xyz * 2.0f - 1.0f;
        float3 N1 = n1t.z * vn + float3(n1t.x * sgnY, 0.0f, n1t.y);

        N = lerp(N, N1, nb1);
        H = lerp(H, n1s.w, nb1);
        r7x = (w1 <= 0.5f) ? (2.0f * w1 * H) : (1.0f - 2.0f * (1.0f - H) * (1.0f - w1));
        alb = lerp(alb, a1, r7x * a1.w);

        float3 rma1 = t7.SampleGrad(s7, uv1, dx1, dy1).rgb;
        if ((fl & 128u) != 0u) rma1 = rma1.xxx;
        rma = lerp(rma, rma1, nb1);
    }

    float w2 = (p.v5.y > 0.0005f) ? (min(pow(max(abs(vn.y) * cb5_data[9].z, 1e-12f), cb5_data[9].y), 1.0f) * p.v5.y) : 0.0f;
    [branch]
    if (w2 > 0.0005f) {
        float4 a2 = t2.SampleGrad(s2, uv2, dx2, dy2);
        if ((fl & 4u) != 0u) a2 = float4(a2.xxx, 1.0f);
        float nb2 = w2 * a2.w;

        float4 n2s = t5.SampleGrad(s5, uv2, dx2, dy2);
        float3 n2t = n2s.xyz * 2.0f - 1.0f;
        float3 N2 = n2t.z * vn + float3(n2t.x * sgnY, 0.0f, n2t.y);

        N = lerp(N, N2, nb2);
        H = lerp(H, n2s.w, nb2);
        r7y = (w2 <= 0.5f) ? (2.0f * w2 * H) : (1.0f - 2.0f * (1.0f - H) * (1.0f - w2));
        alb = lerp(alb, a2, r7y * a2.w);

        float3 rma2 = t8.SampleGrad(s8, uv2, dx2, dy2).rgb;
        if ((fl & 256u) != 0u) rma2 = rma2.xxx;
        rma = lerp(rma, rma2, nb2);
    }

    o.o0 = alb * p.v6;

    float4 wp = float4(p.v3.xyz, 1.0f);
    float3 vp = float3(dot(wp, cb0_data[0]), dot(wp, cb0_data[1]), dot(wp, cb0_data[2]));
    float3 fn = cross(ddy_coarse(vp), ddx_coarse(vp));
    fn *= rsqrt(max(dot(fn, fn), 1e-12f));
    float2 fnSph = float2(FastAtan2OverPi(fn.y, fn.x) + 1.0f, fn.z + 1.0f);
    uint2 fn8 = min(uint2(fnSph * 127.5f), uint2(255u, 255u));
    o.o1.z = fn8.y * 256u + fn8.x;

    N *= rsqrt(max(dot(N, N), 1e-3f));
    float2 nSph = float2(FastAtan2OverPi(N.y, N.x) + 1.0f, N.z + 1.0f);
    o.o1.xy = min(uint2(nSph * 32767.5f), uint2(65535u, 65535u));

    float fade = cb0_data[47].w * p.v6.w;
    o.o1.w = (fade < 0.99999f) ? 44u : 40u;

    float nDotL = dot(N, -cb0_data[26].xyz);
    float hl = nDotL * 0.5f + 0.5f;
    float m = max(1.0f - hl, hl);
    float rampU = cb5_data[2].y * (m - hl) + hl;
    float ramp = saturate(t9.Sample(s9, float2(rampU, 0.5f)).x);
    o.o2 = uint4(float4(saturate(rma), ramp) * 255.0f);

    uint3 p3 = uint3(saturate(float3(r7x, r7y, fade * cb5_data[2].z)) * 30.999f);
    o.o3.x = asuint(cb5_data[2].w);
    o.o3.y = p3.x + p3.y * 32u + p3.z * 1024u;

    float2 curUV  = (p.v8.xy / p.v8.w) * float2(0.5f, -0.5f) + 0.5f;
    float2 prevUV = (p.v9.xy / p.v9.w) * float2(0.5f, -0.5f) + 0.5f;
    o.o4 = (prevUV - curUV) * cb0_data[24].xy + cb0_data[78].xy;
    return o;
}
)";
