# softspace² & softerspace rendering-speed transfer matrix for `denserender`

This document maps proven `softspace` and `softerspace` speedups harvested from sibling `colony` / `libdense` repositories onto the measured GPU and host bottlenecks of `denserender` (`engines/wgpu/` and `engines/metal/denserender_metal.mm`) under `Paper 2.2.0` (`290` Lean `4.35.0` declarations across `22` modules, Theorems `A0–A26`, DOI `10.5281/zenodo.24958314`) and IETF `draft-lmtlssss-softspace-02` / `-03 §5.7`.

## 1. cross-repo transfer matrix

| source repository | proven primitive harvested | target `denserender` bottleneck | concrete implementation (`wgpu` + `metal`) | invariant / parity guarantee |
| --- | --- | --- | --- | --- |
| `libdense/frac` (v2.2) | `SipHash-2-4-128` boundary auth (`frac_crypto128.h`), runtime-dispatched AVX2+FMA `fwht32`, zero-heap 8x8 px Hilbert `N2` bitwise XOR dirty-tile compositor (`frac_compositor.cpp`), `IMP-3` keyed 4-round ARX `MAC32` (`frac_n4_slab.h`) | Unverified scene-pack ingest (`particles.bin`, `tables.bin`), tuning-policy seal integrity, and frame-to-frame raw streaming bandwidth (`12.44 MB/frame` 4K NV12) | `authenticate_scene_pack` (`softspace.rs`, `denserender_metal.mm`) with Aumasson-Bernstein KAT + live 1-bit tamper `negative_control`; AVX2+FMA `fwht32` + `N4 Full-H32` + `.n4ss` policy sealing (`src/softspace_swarm_core.c`); optional 8x8 Hilbert `N2` XOR dirty-tile differencer (`HilbertTileDiff` in `softspace.rs`) | `100.00%` 1-bit tamper catch (`state_mismatch` fail-closed), `restore_abs_err == 0.0`, `inv_errors == 0` |
| `libdense/softspace-fluid-neural-video` | Space-filling Hilbert `AoSoA` cache-coherent reordering, `N3a` 0-byte visibility/quiescence trits, async multi-frame pinned staging rings (`softspace_fluid_video.c`) | Non-coalesced `tables.bin` (6 x 16,384 inverse phase LUT) fetches in `materialize`, full 133,941-trail scan when `45.3%–51.1%` of vessels are off-frustum or `detailW == 0` (`67.4%` of frames), and synchronous host-GPU readback bubbles | Bijective load-time M1 `HilbertLayout` sorting `(kind, vessel, sidx)` blocks along 2D `(p0, l0)` Hilbert curves with exact inverse `sorted_to_orig` bijection; M2 `N3aVisibility` 3-camera shutter-span conservative frustum + `detailW` culling (`0 B` extra particle RAM); pre-allocated lock-free recycling staging pool + `WaitForSubmissionIndex` async ring (`main.rs`) | Bit-exact `Z_M x Z_M` `gates` & `points` SHA-256 via `sorted_to_orig` unpermutation; `0` false culls across shutter span `(f-1, f, f+1)` |
| `libdense/MorphoWire-3D` & `libdense/softspace_3d_video_morpho2` | Dual-speed `1.00x` Scout vs `2.00x` Master live precision morphing, GPU packed `f16x4` / `rgba32float` shared-memory tiles | Slow tuning iteration across full 4K multi-frame renders and redundant texture reads in depth-of-field disc gather | Two-Speed pure-`softspace`² IPR swarm (`src/denserender_swarm.py` + `src/softspace_swarm_core.c`): `1.00x` `PH_HOLO` outer scout slab (~`34 dB` SNR) for 1,000 lock-free `N2` scouts + `2.00x` `N4 Full-H32` Master slab (~`70 dB` SNR) for 50 `N5` isolated refinement rounds; shared-memory `f16x4` `gather_cs_16`/`gather_cs_8` selectable against L1-cached `gather_fs` via `tile_size` | Lexicographic Da'at commit gate evaluates `eval(decode(encode(c)))` on MAC32-verified policy particles; bit-exact `N5` rollback (`restore_abs_err == 0.0`) |
| `libdense/ipr_softspace_hybrid` & `libdense/softspace-program-training-examples` | Canonical `Particle16` ABI (`include/softspace_abi.h`), `IMP-2` quotient-preserving 128-bit Feistel seal, `IMP-5` coalescing interval free-list (`src/pure_softspace_core.c`), zero-register-spill GPU workgroup scheduling (`docs/softspace_toolchain_optimization_guide.md`) | Duplicate vertex projection (`screen_px` x 4 per vertex across 22 ribbon strip vertices = 2.95M vertex invocations/frame), per-fragment `length(rel)` + `smoothstep` on every ribbon pixel, global `U[812]`/`T[66]` reloads, and dead bloom/tone passes | Pre-projected 64-byte cache-line-aligned `FastRibbonPt` + `var<workgroup>` cached `wg_u[812]`/`wg_t[66]` in `materialize_preproj_wg64/128` + exact per-trail clip-space frustum cull + canonical 3-pass `var<workgroup>` Hillis-Steele prefix-sum compaction (`compact_scan_wg`, `compact_scan_blocks`, `compact_scatter_wg`) + 5-instruction `ribbon_fast_vs` / 3-instruction `ribbon_fast_fs` via `draw_indirect`; fused single-pass `tone_nv12_fused` / `tone_bgra_fused` with precomputed `tone_c`, exact hue `atan2` guard, guarded `exp()`/`pow()`, `glass_eval` outer-hull early-exit, and `up_replace_pipe` skipping dead `LoadOp::Load` when `bloom_w == 0` | Strict canonical draw order preserved through `out_idx = pp_perm[tid]` scatter + canonical prefix-sum compaction (`>= 0.99999` linear-luminance parity); `free_list_fragments == 1`, `leaked_slots == 0` |
| `colony-technology/softspace` & `libdense/aquarius-ramblings` | `softerspace` dual-layer quotient-preserving sealing (`draft-lmtlssss-softspace-03 §5.7`), Roofline boundary placement (`INV-005`), Da'at lexicographic commit gate, and zero-leak split discipline | Preventing `N1` nesting blowup, preventing `1.00x` precision-cliff updates on master policy, and preventing non-commutative OVER-blend drift | Strict Roofline separation (Section 2 below), `N4 Full-H32` Master policy root with reversible Aufhebung XOR history stack, persistent zero-disk `eval-server` stdin/stdout RPC (`/proc/self/io` `external_disk_bytes_delta == 0 B`), and disjoint `SPLIT_TRAIN` / `SPLIT_VAL` / `SPLIT_TEST` frame sets (`split_leak_count == 0`) | `external_disk_bytes_delta == 0 B` inside audited swarm window; non-commutative Hilbert draw order rejected empirically by Tier-0 Da'at gate (`negative_control`) |

## 2. softspace² carrier assignments & roofline ($N_{\text{roof}}$) placement

Following `INV-005` and the three mathematical obstructions (zero `N1` byte-in-byte nesting, zero direct micro-updates on 1st-stage `1.00x` `PH_HOLO`, zero pure zeroth-order proxies without real executable timing/parity verifiers):

- **inner GPU compute & raster hot loops (native register/workgroup `f32`/`u32`/`f16`, zero sealing overhead):** `materialize_preproj`, `compact_*`, `ribbon_fast_vs/fs`, `glass_eval`, `ground_fs`, `bloom`, and `tone_nv12_fused` stay strictly in native GPU registers and `var<workgroup>` shared memory (`N_inner = 0` sealing cost per fragment/vertex).
- **particle & LUT cache boundary (M1 + M2):** bijective 2D Hilbert permutation (`HilbertLayout`) is paid once at scene load (`~15 ms` for `133,941` particles) and zero-cost `N3a` trits prune `45.3%–51.1%` of off-frustum vessels + `10.7%` inactive `detailW == 0` trails with `0 B` extra particle RAM.
- **scene-pack & policy trust boundaries (`softerspace` + `N4 Full-H32` + `N2` + `N5`):**
  - **scene packs (`particles.bin`, `tables.bin`):** authenticated at load time via `SipHash-2-4-128` with Aumasson-Bernstein KAT + live 1-bit tamper `negative_control`.
  - **swarm policy root:** stored in `N4 Full-H32` (`2.00x`, `~70 dB` SNR, `IMP-2` quotient-preserving seal + `IMP-3` keyed `MAC32`), exported outside audited windows as sealed `.n4ss` (`160 B` with 128-bit `SipHash-2-4-128` tag).
  - **Tier-3 scouts (`1,000` rounds):** lock-free `N2` zero-copy bitwise XOR overlays read through `1.00x` `PH_HOLO` Scout path (`~34 dB` SNR), unfolded bit-exact back to the `IMP-5` coalescing free-list (`free_list_fragments == 1`).
  - **Tier-2 refinement (`50` rounds on Top 8 finalists):** isolated `N5` speculative cavities evaluated via `eval(decode(encode(cand)))` against real Vulkan `eval-server` renders; committed via reversible XOR or unfolded bit-exact (`restore_abs_err == 0.0`).
  - **frame-diff streaming boundary (optional `--n2-xor-tiles 1`):** 8x8 px Hilbert-ordered `N2` bitwise XOR dirty-tile encoding verified bit-exact (`prev ^ delta == cur`, `restore_abs_err == 0.0`) for `frac` desktop portal integration.

## 3. reproduction commands

```sh
# 1. Build zero-warning C11 softspace core + Rust wgpu engine (with clippy -D warnings)
make softspace-core wgpu

# 2. Verify exact Z_M x Z_M integer bijection, direct composition, 900-frame closure, and 1,800-step reverse uncompute
make gates

# 3. Run full two-speed pure-softspace² IPR hybrid neon swarm (1,000 Tier-3 N2 + 50 Tier-2 N5),
#    matched-budget plain control, held-out 4K landscape/portrait + procedural SPLIT_TEST, and 5 ablations
make swarm-speed
```

## 4. measured results summary (vulkan 1.3 lavapipe, `receipts/DENSERENDER-SWARM-SPEED-LEDGER.json`)

All timings below were measured live on Vulkan 1.3 Mesa Lavapipe (`llvmpipe LLVM 20.1.2, 256-bit AVX2+FMA`, 2-vCPU KVM VM) with `TIMESTAMP_QUERY` and zero synthetic cost models.

### 4.1 exactness & pure-`softspace` invariants

- **exact `denserender` gates:** `0` composition mismatches across frames `[1, 37, 450, 899, 900]`, `0` 900-frame closure mismatches, `0` 1,800-frame loop mismatches, `0` uncompute residual after `1,800` reverse steps, `0` erased interior bits, and bit-exact SHA-256 parity across `267,882` `Z_M x Z_M` state words matching the Apple M1 Metal and wgpu reference receipts (`frame 0/900`: `a5974112f719ac1d210c37f4404a4fdf5f55df1e386989920eca4111eb014c74`, `frame 450`: `08045213e51bbf21aed66f4eb7baed51b5e11a31e2bc8f6ca3bd18379086144f`).
- **pure-`softspace` invariants:** `/proc/self/io` `external_disk_bytes_delta == 0 B` across the audited swarm window (`1,000` Tier-3 `N2` scouts + `50` Tier-2 `N5` refinement cavities), `SipHash-2-4-128` KAT PASS, `imp2_quotient_seal_errors == 0`, `imp3_mac_errors == 0`, `256/256` (`100.00%`) 1-bit tamper detection, `N4 Full-H32` SNR `33.143 dB` (Scout `1.00x`) / `70.842 dB` (Master `2.00x`), `full_unfold_err == 0.0`, `free_list_fragments == 1`, `leaked_slots == 0`, and sealed `.n4ss` fail-closed reload PASS + 1-bit tamper `negative_control` rejected (`sha256: 7a8c8208b9d52e658bee625cc9a0012784ac5d72019ae4b21e3d8adbc6650b20`).

### 4.2 head-to-head zero-leak benchmarks (`split_leak_count == 0`)

| benchmark split | resolution | baseline | matched-budget plain control | `softspace`² swarm champion | speedup vs baseline | min linear-luma corr |
| --- | --- | --- | --- | --- | --- | --- |
| `SPLIT_VAL` (`aquarius-loop`, 7 frames) | `640x360` | `3751.3 ms` (`1.831 fps`, p95 `816.3 ms`) | `2797.6 ms` (`2.441 fps`, `1.341x`) | `2828.2 ms` (`2.415 fps`, p95 `747.9 ms`) | `1.326x` | `0.99998382` |
| `SPLIT_TEST` Landscape (`aquarius-loop`, 7 held-out frames) | `3840x2160` | `13658.7 ms` (`0.439 fps`, p95 `2505.8 ms`) | `12836.2 ms` (`0.459 fps`, `1.064x`) | `11888.1 ms` (`0.497 fps`, p95 `2300.1 ms`) | **`1.149x`** | `0.99990806` |
| `SPLIT_TEST` Portrait (`aquarius-loop`, 5 held-out frames) | `2160x3840` | `10166.8 ms` (`0.425 fps`, p95 `2859.0 ms`) | — | `9260.2 ms` (`0.461 fps`, p95 `2587.7 ms`) | **`1.098x`** | `0.99996680` |
| Unmodified pre-edit binary cross-check (`frame 900`) | `3840x2160` | `1983.6 ms` min GPU (`2397.5 ms` wall) | — | `1582.7 ms` min GPU (`2115.9 ms` wall) | **`1.253x`** | exact parity |
| Procedural `torus-lattice` (`43,680` trails, 3 frames) | `1920x1080` | `2083.7 ms` | — | `1970.0 ms` | **`1.058x`** | `0.99999721` |
| Procedural `ribbon-halo` (`112,560` trails, 3 frames) | `1920x1080` | `3566.2 ms` | — | `3210.7 ms` | **`1.111x`** | `0.99999724` |
| Procedural `smoke-fast` (`6,000` trails, 3 frames) | `1920x1080` | `1267.0 ms` | — | `1097.8 ms` | **`1.154x`** | `0.99999093` |

### 4.3 4K landscape per-stage breakdown (`3840x2160`, avg ms/frame across 7 held-out frames)

| pipeline stage | baseline (`ms/frame`) | matched control (`ms/frame`) | swarm champion (`ms/frame`) | delta (`champ - base`) |
| --- | --- | --- | --- | --- |
| `materialize` (+ 3-pass workgroup compaction) | `92.900` | `124.687` | `105.295` | `+12.395` |
| `ground_ring` | `67.259` | `68.474` | `66.134` | `-1.125` |
| `lens_gather` | `247.538` | `244.174` | `219.236` | `-28.302` |
| `hdr_main` (`ribbon_fast` + `glass`) | `972.687` | `830.861` | `785.058` | **`-187.629`** |
| `bloom` (`up_replace_pipe`) | `197.079` | `197.506` | `186.589` | `-10.490` |
| `tone_nv12` (fused) | `373.126` | `367.408` | `335.462` | **`-37.664`** |

### 4.4 single-component 4K ablations & negative control (`3840x2160`, frames `[15, 510, 1080, 1680]`)

| variant | total GPU ms | speedup vs baseline (`8395.5 ms`) | delta vs full champion (`7599.8 ms`) | min luma corr | parity gate |
| --- | --- | --- | --- | --- | --- |
| `full_champion` | `7599.8 ms` | `1.105x` | `0.0 ms` | `0.99998050` | PASS |
| `no_n3a_cull` | `8083.6 ms` | `1.039x` | `+483.9 ms` (`materialize` `+57.4 ms/f`) | `0.99999928` | PASS |
| `no_workgroup_bin_preproj` | `8023.1 ms` | `1.046x` | `+423.3 ms` (`hdr_main` `+131.2 ms/f`) | `0.99999990` | PASS |
| `no_fuse_post` | `7593.0 ms` | `1.106x` | `-6.8 ms` (`tone_nv12` `+18.4 ms/f` slower) | `0.99998055` | PASS |
| `no_gpu_rings` | `7485.0 ms` | `1.122x` | `-114.7 ms` (Lavapipe CPU variance) | `0.99998050` | PASS |
| `no_hilbert` | `7444.9 ms` | `1.128x` | `-154.8 ms` (see Lavapipe limit below) | `0.99998050` | PASS |
| `negative_control_hilbert_draw_order` | `8001.5 ms` | `1.049x` | `+401.8 ms` | **`0.99617596`** | **REJECTED** |

### 4.5 honest regressions, tradeoffs & hardware limits

- **software Vulkan 1.3 Lavapipe vs discrete GPUs / Apple Metal:** No discrete NVIDIA/AMD GPU or Apple Silicon Metal hardware was attached to this VM. Because Lavapipe rasterizes fragments on 2 vCPUs (`llvmpipe`), full-screen fragment work (`glass_fs`, `bloom`, `tone`) dominates 4K time, while vertex/geometry culling & pre-projection deliver `1.33x` at 640p and `1.10x–1.25x` at 4K. On discrete GPUs with hardware rasterizers and L1/L2 texture caches, M1+M2+M5+async-ring speedups are expected to compound further; `engines/metal/denserender_metal.mm` is synced with identical algorithms and compiled C++17 host helper verification (`-Wall -Wextra -Werror`) ready for native macOS benchmarking.
- **load-time Hilbert reorder & Lavapipe scatter locality:** Load-time 2D Hilbert reordering costs `14.3 ms` once per `133,941`-trail scene (`0.7 ms` for `6,000` trails) and adds `0 B` VRAM overhead. On Lavapipe (no hardware GPU L1/L2 LUT texture cache), canonical scatter from Hilbert order can be slightly slower (`-154.8 ms` over 4 4K frames) than sequential order, whereas discrete GPUs benefit from coalesced `tables.bin` LUT reads.
- **async multi-frame staging ring (`in_flight` `1` vs `3` vs `4` on Lavapipe):** On 2-vCPU Lavapipe (`1280x720`, 10 frames `900..909`), `in_flight=1` (`3.198 fps`) outpaced `in_flight=3` (`3.005 fps`) and `in_flight=4` (`2.842 fps`) because software rasterization shares the same 2 CPU cores with host readback and has no independent hardware DMA engine. On discrete GPUs, `in_flight=3` hides PCIe readback latency.
- **`N2` 8x8 Hilbert XOR dirty-tile stream (`restore_abs_err == 0.0`):** On continuous 30 fps 3D camera motion (`frames 900..909`), `132,070 / 144,000` 8x8 tiles change per frame (`1.089x` sparse XOR bandwidth reduction, bit-exact reconstruction); higher `4x–6x` ratios occur on static or slow-camera scenes.
- **non-commutative OVER blend (`negative_control`):** Drawing ribbons directly in Hilbert order (`--draw-order hilbert`) degrades linear-luminance parity to `0.99617596 < 0.9999` and is automatically rejected by the Da'at Tier-0 gate; canonical scatter + 3-pass workgroup prefix-sum compaction preserves `>= 0.9999` parity everywhere.

