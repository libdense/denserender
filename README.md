<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/mark-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/mark.svg">
  <img alt="denserender" src="assets/mark.svg" width="96">
</picture>

# denserender

**Native softspace GPU render engine for deterministic 4K analytic rendering, reversible integer phase manifolds, and cross-platform Vulkan / Metal / DirectX 12 execution.**

`denserender` holds every particle and trajectory coordinate directly on a bijective integer phase lattice ($\mathbb{Z}_M \times \mathbb{Z}_M$, $M = 22{,}500 \times 2^{16} = 1{,}474{,}560{,}000 = 2^{18} \cdot 3^2 \cdot 5^4$), evolves state through exact zero-erasure modular additions with $O(1)$ algebraic frame composition, and evaluates closed-form ribbon coverage, open-shutter motion convolution, analytic glass shells, optical depth-of-field layering, bloom, and film response in a single GPU boundary pass.

The package ships both native GPU backends, a declarative scene pack compiler (`src/scene_builder.py`), a unified CLI (`bin/denserender`), and a complete verified `5.16 MB` reference scene pack (`scenes/aquarius-loop/`) that expands deterministically into `59.7 GB` of 4K video per cut (`11,577x` expansion).

## Backends & Platform Support

- **Apple Silicon Metal (`engines/metal/denserender_metal.mm`):** Native Objective-C++ Metal compute and render pipeline coupled directly to hardware VideoToolbox HEVC/H.264 encoding (built strictly on macOS system frameworks).
- **Cross-Platform Rust / `wgpu` (`engines/wgpu/`):** Native Vulkan, Metal, and DirectX 12 engine with multi-frame-in-flight GPU scheduling, on-GPU BT.709 NV12 conversion (`12.44 MB/frame`), and direct `ffmpeg` NVENC / hardware encoder streaming across Linux, Windows, and macOS.
- **Universal Scene Pack Compiler (`src/scene_builder.py`):** Compiles custom declarative JSON specs or procedural presets (`torus-lattice`, `ribbon-halo`, `smoke-fast`) into binary softspace state packs (`consts.json`, `particles.bin`, `tables.bin`, `camera_<cut>.bin`) for arbitrary particle counts, winding numbers, Oklab palettes, focal/aperture curves, and resolutions.

## Quickstart

### macOS & Linux

```sh
git clone https://github.com/colony-technology/denserender && cd denserender
./install.sh
```

### Windows (PowerShell)

```powershell
git clone https://github.com/colony-technology/denserender; cd denserender
.\install.ps1
```

## CLI Usage

Verify reversible integer bijection, algebraic frame composition, 900-frame closure, and 1,800-step reverse uncompute (`0` residual, `0` erased interior bits):

```sh
denserender gates
denserender --backend wgpu gates
```

Render deterministic 4K frames with SHA-256 pixel digests:

```sh
denserender frames --frames 0,900,1140 --size 3840x2160 --out out/frames
```

Render and encode a full 60-second 4K HEVC film (`1,800` frames at `30 fps`):

```sh
denserender film --cut landscape --frames 0-1799 --movie out/film_4k.mp4 --bitrate 40 --receipt out/film_receipt.json
```

Build and render a custom procedural softspace scene at any particle count, frame count, and resolution:

```sh
denserender scene presets
denserender scene build --preset torus-lattice --particles 48000 --frames 300 --out out/my-scene
denserender frames --state out/my-scene --frames 0,60,120 --size 1920x1080 --out out/my-frames
```

## Measured Reference Performance

All measurements below correspond to the `1,800`-frame `60 s` 4K reference cut (`133,941` trails / `1,473,351` points per frame, `0.994` linear-luminance correlation against the 16-sample Unreal Engine 5.8.4 reference):

| Configuration | 4K Landscape (`3840x2160`) | 4K Portrait (`2160x3840`) | GPU / System Energy | Speed Ratio vs 4-GPU UE5 |
| --- | ---: | ---: | ---: | ---: |
| **Apple M1 (`8 GB` Mac mini, Metal + VideoToolbox)** | **`58.5 s`** (`30.8 fps`) | **`55.6 s`** (`32.4 fps`) | `0.36-0.41 Wh` whole system | **`106x-108x` faster** (`525x-608x` less energy) |
| **Single NVIDIA L4 (`wgpu` Vulkan + NVENC)** | **`19.0 s`** (`94.7 fps`) | **`18.6 s`** (`96.8 fps`) | `0.32-0.35 Wh` GPU | **`325x` faster** |
| **4-GPU Fleet (`2x L4 + 2x T4`, `wgpu` + NVENC + join)** | **`7.2 s`** (`250.1 fps`) | **`7.1 s`** (`252.8 fps`) | `0.38-0.41 Wh` 4-GPU sum | **`845x-859x` faster** (`538x-565x` less energy) |
| **Reference Baseline (Unreal Engine 5.8.4, same 4 GPUs)** | `1 h 43 min` steady (`5 h 20 min` wall) | `1 h 40 min` steady (`3 h 22 min` wall) | `213-219 Wh` GPUs alone | `1x` baseline |

Cross-backend verification across Apple Metal, NVIDIA L4, and Tesla T4 confirms identical `Z_M x Z_M` state SHA-256 digests (`0` mismatches across `267,882` state words, `0` uncompute residual after `1,800` reverse steps) and `0.99993+` linear-luminance parity between Metal and Vulkan `wgpu` outputs (`receipts/DENSERENDER-E2E-RECEIPT.json`).

## Scene Pack Layout

Any directory containing the following four binary/JSON artifacts executes directly in `denserender`:

```text
scene_dir/
├── consts.json            # Lattice modulus, shell windings, Oklab matrices, geometry parameters
├── particles.bin          # N x 32-byte records: (p0: u32, l0: u32, meta: u32, rad, a, b, c, d: f32)
├── tables.bin             # 6 x 16,384 float32 inverse phase lookup tables
└── camera_<cut>.bin       # (F + 1) x 20 float64 camera, lens, filmback, f-stop, and focus records
```

## Connected Softspace Stack

- **softspace** (Softspace & Softerspace, IETF `draft-lmtlssss-softspace-01` Submission `173836`, archival `-00` Zenodo DOI `10.5281/zenodo.24782017`): `https://github.com/colony-technology/softspace`
- **denserender** (native softspace 4K GPU render engine — Apple Metal + Rust `wgpu` Vulkan/Metal/DX12): `https://github.com/colony-technology/denserender`
- **particleaccelerator** (reversible GPU Pass H cavity engines and `SSTen-MCT21` accelerators): `https://github.com/colony-technology/particleaccelerator`
- **jolt** (native softspace open-weight runtime, Pass H resident memory, and water-particle GUI): `https://github.com/colony-technology/jolt`
- **frac** (bare-metal native Linux on softspace built on Omarchy): `https://github.com/colony-technology/frac`
- **minefield** (shared-state softspace soft-fork consensus ring and autonomous edge verifier): `https://github.com/colony-technology/minefield`
- **speedrunpapi** (universal engine for exact native softspace programs): `https://github.com/colony-technology/speedrunpapi`
- **httpc** (uniform `4,096`-byte conjugate state transfer): `https://github.com/colony-technology/httpc`
- **pricklypair** (keyless physical checkpoint boundary authority over BIP 360 `P2MR`): `https://github.com/colony-technology/pricklypair`
- **aquarius** (Paper `2.2.0`, `290` Lean `4.35.0` proofs across `22` modules, Theorems `A0-A26`): `https://github.com/aquariuslab/aquarius`

## License

MIT License (`LICENSE`). Copyright (c) 2026 colony.technology.
