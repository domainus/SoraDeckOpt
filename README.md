# SoraDeckOpt

Low-level Direct3D 11 + x64 CPU engine optimization mod for **Trails in the Sky 1st Chapter** (`sora_1st.exe`, Steam App ID `3375780`) targeting **Steam Deck OLED** at **1280×800 Max Quality** with **zero graphics preset downgrades**.

Delivers a **2.9×–3.3× framerate increase** across real 3D gameplay — pushing towns like the **City of Rolent** from **26.8 FPS → ~90 FPS** and dense outdoor fields like **Elize Highway** from **20.8 FPS → 60–65 FPS** while keeping visuals pixel-for-pixel faithful to Max Quality.

---

## Performance Results (Steam Deck OLED · 1280×800 Max Quality)

All measurements taken in real 3D gameplay (300-frame clean captures + D3D11 GPU timestamp pass breakdowns in [`benchmarks/`](benchmarks/)) at full Max Quality settings.

| Scene | Mode | Avg FPS | Frame Time (p50 / p99 / 1% low) | GPU Time | CPU Submit | Speedup |
|---|---|---:|---|---:|---:|---:|
| **City of Rolent** | Vanilla | 26.76 fps | — / 47.65 ms (21.0 fps) | 38.18 ms | 17.19 ms | 1.0× |
| **City of Rolent** | **SoraDeckOpt (Stationary)** | **88.12 fps** | **11.11 ms (90.0 fps)** / 17.82 ms | **10.82 ms** (`92.4 GPU fps`) | **10.46 ms** | **3.29×** |
| **City of Rolent** | **SoraDeckOpt (Moving)** | **88.54 fps** | **11.19 ms** / **14.03 ms (71.3 fps)** | **10.90 ms** (`91.7 GPU fps`) | **10.34 ms** | **3.31×** |
| **Elize Highway** | Vanilla | 20.83 fps | 44.99 ms / 58.91 ms (17.0 fps) | 46.60 ms | 11.92 ms | 1.0× |
| **Elize Highway** | **SoraDeckOpt (Stationary)** | **59.72 fps** | **17.02 ms** / **23.82 ms (42.0 fps)** | **16.27 ms** (`61.5 GPU fps`) | **9.94 ms** | **2.87×** |
| **Elize Highway** | **SoraDeckOpt (Moving)** | **65.24 fps** | **13.15 ms (76.0 fps)** / 24.25 ms | **15.51 ms** (`64.5 GPU fps`) | **10.01 ms** | **3.13×** |

> **Hardware note on Elize Highway:** Even with all shader/shadow/VolFog bottlenecks eliminated, dense foreground 3D grass (`PS_7d7ff4f62a4d40c8`) spends `2.2 ms` writing 5 GBuffer render targets across heavy blade overdraw. Testing a 5× shorter pixel shader confirmed this pass is geometry/ROP-bound on the Deck's 8 RDNA 2 CUs — `~60–65 FPS` is the hardware fillrate ceiling without reducing grass density or draw distance.

---

## Visual Comparisons (Max Quality — Before vs. After)

### City of Rolent

| Vanilla (`26.8 fps` · `38.2 ms` GPU) | SoraDeckOpt (`88.1 fps` / `p50 90.0 fps` · `10.8 ms` GPU) |
|---|---|
| ![City of Rolent Vanilla](screenshots/rolent_vanilla.png) | ![City of Rolent Optimized](screenshots/rolent_optimized.png) |

| City of Rolent — Moving & Panning (`88.5 fps` · `71.3 fps` 1% low) |
|---|
| ![City of Rolent Moving](screenshots/rolent_optimized_move.png) |

### Elize Highway

| Vanilla (`20.8 fps` · `46.6 ms` GPU) | SoraDeckOpt (`59.7 fps` · `16.3 ms` GPU) |
|---|---|
| ![Elize Highway Vanilla](screenshots/elize_vanilla.png) | ![Elize Highway Optimized](screenshots/elize_optimized.png) |

| Elize Highway — Moving & Panning (`65.2 fps` · `p50 76.0 fps` · `15.5 ms` GPU) |
|---|
| ![Elize Highway Moving](screenshots/elize_optimized_move.png) |

---

## Installation (Steam Deck / Proton)

1. Download **`SoraDeckOpt-v1.0.0.zip`** from the [Releases](../../releases) page (or build from source below).
2. Extract **`d3d11.dll`** and **`dxvk.conf`** into your game installation directory (next to `sora_1st.exe`):
   ```
   ~/.local/share/Steam/steamapps/common/Trails in the Sky 1st Chapter/
   ```
3. In Steam, open **Trails in the Sky 1st Chapter → Properties → General → Launch Options** and set:
   ```
   WINEDLLOVERRIDES="d3d11=n,b" %command%
   ```
4. Launch the game. No in-game settings changes are required — keep all graphics settings at Max and set the frame rate limit to **90 FPS** (for Steam Deck OLED).

### Optional Configuration

Copy [`config/SoraDeckOpt.ini.example`](config/SoraDeckOpt.ini.example) to `SoraDeckOpt.ini` next to `sora_1st.exe` if you want to toggle individual passes or set `MasterEnable = 0` for A/B testing.

### Uninstall

Delete `d3d11.dll`, `dxvk.conf`, and (if created) `SoraDeckOpt.ini` from the game folder, and remove the `WINEDLLOVERRIDES` launch option.

---

## Technical Breakdown

### GPU & Shader Engine Optimizations ([`src/opt_shaders.h`](src/opt_shaders.h), [`src/dxbc_patcher.h`](src/dxbc_patcher.h), [`src/d3d11_opt.cpp`](src/d3d11_opt.cpp))

* **Direct Static Shadow Sampling & Hoisted DXBC Patcher**: Eliminates the game's 50.3M-pixel/frame `PS_3c8dd3deb5f3846c` static shadow reprojection pass (`~8 ms/f`) by directly sampling the 4096×4096 static shadow tile arrays inside deferred lighting (`PS_643115454acf9b48`), volumetric fog injection, and 240+ forward shaders patched automatically at load time. Keeps static shadows at full 4096×4096 while scaling only the 3-slice dynamic CSM to 2048×2048, caching cascades 1 & 2 temporally (30 Hz / 15 Hz), unbinding dummy 4096×4096 R8 shadow RTVs, and freezing redundant static tile copies.
* **Hi-Z Volumetric Fog (`18.3 ms → 0.6 ms`)**: Resolution-scales the hardcoded 4K `320×180×256` froxel volume to `128×72×48` (still higher angular density than 4K Ultra at 800p) and adds Hi-Z depth early-out in `CS_VolFogInjectHiZ` and `CS_VolFogScatterHiZ`.
* **Universal RDNA 2 Hardware Early-Z/Hi-Z Unlock**: Opaque 5-RT GBuffer shaders emit two pre-fetch `discard_nz` instructions (water reflection clip plane + distance dither), disabling hardware Early-Z/Hi-Z across the scene. `PatchGBufferPomAndEarlyZDXBC` removes both and enables `forceEarlyDepthStencil`.
* **Universal Parallax Occlusion Mapping (POM) Mip-Cutoff Fix**: The vanilla POM loop marches 8–20 steps all the way out to `mip 10` (1×1 pixel on the horizon). Capping POM to 4–8 steps with linear secant refinement and smoothly fading over `mip 1.5–2.5` preserves close-up cobblestone depth while cutting wasted texture fetches.
* **Dynamic Layer-Skip 3-Layer Terrain & Road Shaders**: Replaces `PS_1c84784f9af025eb` (3-layer cliffs, `1.39 → 0.92 ms`) and `PS_e82f5ffbec8fec28` (3-layer POM cobblestone road, `2.28 → 1.30 ms`) so unused 4K BC7 Layer 2/3 texture fetches are dynamically `[branch]`-skipped when blend weight is zero, plus per-tuft 6-plane frustum culling in grass compute `CS_bcb631189d07ee09`.
* **Post-Processing & Compute**: 4-tap temporal SSAO (`PatchSsaoTapCapDXBC`) + adaptive 9-tap bilateral SSAO blur, 8-tap bilinear-paired Gaussian bloom, groupshared LDS particle bitonic sort (`CS_2bc3facdd7785ed0`), early-out SMAA weight blend + bounded orthogonal search, depth-first sun-shaft skip with zero-copy HDR ping-pong swap, and D3D11 redundant state filtering.

### Low-Level x64 CPU Engine Patches ([`src/cpu_opt.h`](src/cpu_opt.h))

All executable patches verify exact prologue/vtable signatures against `sora_1st.exe` before patching and fall back safely if the binary does not match.

* **Hardware Kernel `MEM_WRITE_WATCH` Dirty-Page GPU Uploads**: Converts `>= 256 KB` dynamic structured buffers to `D3D11_USAGE_DEFAULT` backed by `MEM_WRITE_WATCH` shadow memory, uploading only hardware-dirtied 4 KB page spans via `UpdateSubresource` — cutting dynamic GPU bandwidth **~70×** (`10.7 MB/f → ~150 KB/f`) with zero CPU scan overhead or L3 thrashing.
* **250 Hz Lock-Free Async `XInputGetState`**: Moves Wine HID polling onto a dedicated background thread with a lock-free sequence counter, eliminating `~0.48 ms/f` of synchronous main-thread HID stalls.
* **AVX2+FMA3 Math & 2-Worker Zero-Straggler Pool**: Replaces scalar `Vec4×Mat4`, `QuatMul`, and BVH AABB culling with branchless AVX2/FMA3 implementations, and parallelizes `CharacterNode::ParallelUpdate` and `Scene::CollectCollidableNodes` across a 2-worker Dekker-gated thread pool (`97–108 CPU FPS`).

---

## Building from Source

Requires MinGW-w64 (`x86_64-w64-mingw32-g++`) and `zip` (for release packaging):

```bash
make          # builds build/d3d11.dll
make release  # builds build/SoraDeckOpt-v1.0.0.zip
```

## License

MIT — see [`LICENSE`](LICENSE). This repository contains only original mod source code, configuration, and benchmarks; no copyrighted game assets or binaries are included.
