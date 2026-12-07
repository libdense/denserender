#!/usr/bin/env python3
"""scene_builder.py — Universal Softspace Scene Pack Compiler for denserender.

Compiles declarative JSON scene specifications or built-in procedural presets into
binary Softspace state packs (`consts.json`, `particles.bin`, `tables.bin`, and
`camera_<cut>.bin`) directly executable by both the native Apple Silicon Metal
engine (`denserender_metal`) and the cross-platform Rust/wgpu Vulkan/Metal/DX12
engine (`denserender_wgpu`).

Every particle state lives on the exact integer modular lattice Z_M x Z_M
(M = 22,500 * 2^16 = 1,474,560,000 = 2^18 * 3^2 * 5^4), guaranteeing bijective
zero-erasure stepping, algebraic O(1) frame composition, and exact uncompute.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

UNITS_PER_PERIOD = 22500
LATTICE_SHIFT = 16
MMOD = UNITS_PER_PERIOD << LATTICE_SHIFT  # 1,474,560,000
TABLE_N = 16384

# Standard Oklab conversion matrices (Bjorn Ottosson)
OKLAB_M1 = [
    [0.4122214708, 0.5363325363, 0.0514459929],
    [0.2119034982, 0.6806995451, 0.1073969566],
    [0.0883024619, 0.2817188376, 0.6299787005],
]
OKLAB_M2 = [
    [0.2104542553, 0.793617785, -0.0040720468],
    [1.9779984951, -2.428592205, 0.4505937099],
    [0.0259040371, 0.7827717662, -0.808675766],
]
OKLAB_M1_INV = [
    [4.076741661347994, -3.3077115904081933, 0.23096992872942793],
    [-1.2684380040921763, 2.6097574006633715, -0.3413193963102196],
    [-0.004196086541837074, -0.7034186144594495, 1.7076147009309446],
]
OKLAB_M2_INV = [
    [0.9999999984505196, 0.3963377921737678, 0.21580375806075877],
    [1.0000000088817607, -0.10556134232365633, -0.0638541747717059],
    [1.0000000546724108, -0.08948418209496574, -1.2914855378640917],
]

PRESETS: Dict[str, Dict[str, Any]] = {
    "torus-lattice": {
        "description": "Balanced 12-vessel toroidal vortex lattice with orbital camera",
        "n_flow": 36000,
        "n_twins": 1440,
        "n_channels": 1440,
        "n_detail": 4800,
        "r_ring": 8.4,
        "r_vessel": 1.6,
        "h_vessel": 0.96,
        "shell_n_turns": [16, 15, 14, 13, 12],
        "shell_a": [0.13, 0.29, 0.37, 0.42, 0.455],
        "shell_warp": [0.22, 0.16, 0.11, 0.07, 0.04],
        "frames": 300,
        "camera_mode": "orbit",
        "orbit_radius": 21.0,
        "orbit_elevation_deg": [14.0, 56.0],
        "lens_mm": 38.0,
        "fstop": 4.0,
        "seed": 4201,
    },
    "ribbon-halo": {
        "description": "High-density fast-swirl halo lattice with low sweeping camera",
        "n_flow": 96000,
        "n_twins": 2160,
        "n_channels": 2400,
        "n_detail": 12000,
        "r_ring": 9.2,
        "r_vessel": 1.75,
        "h_vessel": 1.05,
        "shell_n_turns": [20, 18, 16, 14, 12],
        "shell_a": [0.15, 0.31, 0.39, 0.43, 0.46],
        "shell_warp": [0.26, 0.19, 0.13, 0.08, 0.05],
        "frames": 600,
        "camera_mode": "sweep",
        "orbit_radius": 18.5,
        "orbit_elevation_deg": [8.0, 34.0],
        "lens_mm": 32.0,
        "fstop": 5.6,
        "seed": 7711,
    },
    "smoke-fast": {
        "description": "Compact 6,000-particle scene for rapid shader and pipeline checks",
        "n_flow": 4800,
        "n_twins": 240,
        "n_channels": 480,
        "n_detail": 480,
        "r_ring": 8.4,
        "r_vessel": 1.6,
        "h_vessel": 0.96,
        "shell_n_turns": [16, 15, 14, 13, 12],
        "shell_a": [0.13, 0.29, 0.37, 0.42, 0.455],
        "shell_warp": [0.20, 0.15, 0.10, 0.06, 0.04],
        "frames": 90,
        "camera_mode": "orbit",
        "orbit_radius": 22.0,
        "orbit_elevation_deg": [18.0, 42.0],
        "lens_mm": 40.0,
        "fstop": 4.0,
        "seed": 1337,
    },
}


class SplitMix64:
    """Deterministic cross-platform PRNG for reproducible scene state compilation."""

    def __init__(self, seed: int) -> None:
        self.s = seed & 0xFFFFFFFFFFFFFFFF

    def next_u64(self) -> int:
        self.s = (self.s + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF

    def f01(self) -> float:
        return (self.next_u64() >> 11) * (1.0 / float(1 << 53))


def angle_to_lattice(rad: float) -> int:
    turns = (rad / math.tau) % 1.0
    return int(round(turns * MMOD)) % MMOD


def invert_vortex_phase_table(warp: float) -> List[float]:
    """Invert psi(theta) = theta + warp * sin(theta) onto the 16,384-sample uniform psi grid."""
    out: List[float] = []
    w = max(-0.85, min(0.85, float(warp)))
    for i in range(TABLE_N):
        psi = (i / float(TABLE_N)) * math.tau
        th = psi
        for _ in range(7):
            f = th + w * math.sin(th) - psi
            df = 1.0 + w * math.cos(th)
            th -= f / df
        g = ((th - psi + math.pi) % math.tau) - math.pi
        out.append(g)
    return out


def _norm3(v: Tuple[float, float, float]) -> Tuple[float, float, float]:
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if n < 1e-12:
        return (0.0, 1.0, 0.0)
    return (v[0] / n, v[1] / n, v[2] / n)


def _cross3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def build_camera_track(
    n_frames: int,
    r_ring: float,
    orbit_radius: float,
    elev_range_deg: List[float],
    lens_mm: float,
    fstop: float,
    mode: str,
    portrait: bool,
) -> bytes:
    """Generate smooth closed-loop C-infinity camera records (20 float64 per frame)."""
    buf = bytearray()
    el_lo = math.radians(float(elev_range_deg[0]))
    el_hi = math.radians(float(elev_range_deg[1]))
    fbw, fbh = (20.25, 36.0) if portrait else (36.0, 20.25)
    hero_x, hero_y = r_ring, 0.0

    for f in range(n_frames + 1):
        u = f / float(max(1, n_frames))
        az = math.tau * u
        if mode == "sweep":
            el = el_lo + (el_hi - el_lo) * (0.5 - 0.5 * math.cos(math.tau * u))
            rad = orbit_radius * (1.0 - 0.28 * math.sin(math.tau * u) ** 2)
        else:
            el = el_lo + (el_hi - el_lo) * (0.5 - 0.5 * math.cos(2.0 * math.tau * u))
            rad = orbit_radius * (1.0 + 0.12 * math.cos(math.tau * u))

        px = rad * math.cos(el) * math.cos(az)
        py = rad * math.cos(el) * math.sin(az)
        pz = rad * math.sin(el) + 0.35

        tx = 0.25 * r_ring * math.cos(az + 0.4)
        ty = 0.25 * r_ring * math.sin(az + 0.4)
        tz = 0.0

        fwd = _norm3((tx - px, ty - py, tz - pz))
        right = _norm3(_cross3(fwd, (0.0, 0.0, 1.0)))
        up = _norm3(_cross3(right, fwd))

        focus_dist = math.sqrt((tx - px) ** 2 + (ty - py) ** 2 + (tz - pz) ** 2)
        hero_dist = math.sqrt((hero_x - px) ** 2 + (hero_y - py) ** 2 + pz ** 2)

        buf.extend(
            struct.pack(
                "<20d",
                float(f),
                f / 30.0,
                px, py, pz,
                fwd[0], fwd[1], fwd[2],
                right[0], right[1], right[2],
                up[0], up[1], up[2],
                float(lens_mm),
                fbw,
                fbh,
                float(fstop),
                focus_dist,
                hero_dist,
            )
        )
    return bytes(buf)


def build_scene_pack(spec: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = SplitMix64(int(spec.get("seed", 4201)))

    n_flow = int(spec.get("n_flow", 36000))
    n_twins = int(spec.get("n_twins", 1440))
    n_channels = int(spec.get("n_channels", 1440))
    n_detail = int(spec.get("n_detail", 4800))
    n_total = n_flow + n_twins + n_channels + n_detail

    r_ring = float(spec.get("r_ring", 8.4))
    r_vessel = float(spec.get("r_vessel", 1.6))
    h_vessel = float(spec.get("h_vessel", 0.96))
    shell_n_turns = [int(x) for x in spec.get("shell_n_turns", [16, 15, 14, 13, 12])]
    shell_a = [float(x) for x in spec.get("shell_a", [0.13, 0.29, 0.37, 0.42, 0.455])]
    shell_warp = [float(x) for x in spec.get("shell_warp", [0.22, 0.16, 0.11, 0.07, 0.04])]
    frames = int(spec.get("frames", 300))

    # 1. Build 32-byte particle records: <3I5f -> (p0, l0, meta, rad, a, b, c, d)
    pbuf = bytearray(n_total * 32)
    off = 0

    def put(p0: int, l0: int, kind: int, vessel: int, sidx: int, chan: int, rad: float, a: float, b: float, c: float, d: float) -> None:
        nonlocal off
        meta = (kind & 3) | ((vessel & 15) << 2) | ((sidx & 7) << 6) | ((chan & 7) << 9)
        struct.pack_into("<3I5f", pbuf, off, p0 % MMOD, l0 % MMOD, meta, rad, a, b, c, d)
        off += 32

    for i in range(n_flow):
        v = i % 12
        sidx = i % 5
        chan = (i // 12) % 7
        p0 = angle_to_lattice(rng.f01() * math.tau)
        l0 = angle_to_lattice(rng.f01() * math.tau)
        rad = 0.0042 + 0.0048 * rng.f01()
        put(p0, l0, 0, v, sidx, chan, rad, 0.12 + 0.14 * rng.f01(), rng.f01() * math.tau, 0.0, 0.0)

    for i in range(n_twins):
        v = i % 12
        chan = (i // 12) % 7
        p0 = angle_to_lattice(rng.f01() * math.tau)
        l0 = angle_to_lattice(rng.f01() * math.tau)
        rad = 0.0055 + 0.0030 * rng.f01()
        put(p0, l0, 1, v, 1, chan, rad, 0.15 + 0.10 * rng.f01(), rng.f01() * math.tau, 0.0, 0.0)

    for i in range(n_channels):
        v = i % 12
        chan = (i // 12) % 7
        u0 = rng.f01()
        theta = rng.f01() * math.tau
        rr = 0.025 + 0.055 * math.sqrt(rng.f01())
        rad = 0.0036 + 0.0028 * rng.f01()
        put(0, 0, 2, v, 0, chan, rad, u0, rr * math.cos(theta), rr * math.sin(theta), 0.12 * rng.f01())

    for i in range(n_detail):
        v = 10  # hero vessel detail cluster
        sidx = i % 5
        chan = i % 7
        p0 = angle_to_lattice(rng.f01() * math.tau)
        l0 = angle_to_lattice(rng.f01() * math.tau)
        rad = 0.0032 + 0.0035 * rng.f01()
        put(p0, l0, 3, v, sidx, chan, rad, 0.14 + 0.12 * rng.f01(), rng.f01() * math.tau, 0.0, 0.0)

    (out_dir / "particles.bin").write_bytes(pbuf)

    # 2. Build 6 x 16,384 float32 inverse vortex phase tables
    tbuf = bytearray()
    for w in shell_warp[:5]:
        tab = invert_vortex_phase_table(w)
        tbuf.extend(struct.pack(f"<{TABLE_N}f", *tab))
    twin_tab = invert_vortex_phase_table(shell_warp[1])
    tbuf.extend(struct.pack(f"<{TABLE_N}f", *twin_tab))
    (out_dir / "tables.bin").write_bytes(tbuf)

    # 3. Write consts.json
    phi_table = [((i + 2) % 12) * (math.tau / 12.0) for i in range(12)]
    hue_rad = [float(x) for x in spec.get("harmonic_hue_rad", [0.4363323, 0.9599311, 1.7453293, 2.5307274, 3.4033920, 4.4505896, 5.2359878])]
    consts = {
        "units_per_period": UNITS_PER_PERIOD,
        "lattice_shift": LATTICE_SHIFT,
        "lattice_modulus": MMOD,
        "unit_seconds": "1/750",
        "units_per_frame": 25,
        "units_per_trail_step": 30,
        "units_per_channel_trail_step": 21,
        "table_n": TABLE_N,
        "n_flow": n_flow,
        "n_twins": n_twins,
        "n_channels": n_channels,
        "n_detail": n_detail,
        "n_total": n_total,
        "trail_points": 11,
        "shell_n_turns": shell_n_turns,
        "swirl_turns": 6,
        "shell_a": shell_a,
        "shell_c": shell_warp,
        "twin_a": shell_a[1],
        "twin_c": shell_warp[1],
        "twin_shell_idx": 1,
        "a17_norm_N": 1.198046575961994,
        "a17_j_max_flux": 0.22179155315900076,
        "a17_g1": 2.488033871712585,
        "a17_t_r_units": 3300,
        "tint_k": float(spec.get("tint_k", 0.35)),
        "interior_detail_scale": float(spec.get("interior_detail_scale", 1.5)),
        "r_ring": r_ring,
        "r_vessel": r_vessel,
        "h_vessel": h_vessel,
        "phi_table": phi_table,
        "hero_vessel": 10,
        "harmonic_hue_rad": hue_rad,
        "oklab_m1": OKLAB_M1,
        "oklab_m2": OKLAB_M2,
        "oklab_m1_inv": OKLAB_M1_INV,
        "oklab_m2_inv": OKLAB_M2_INV,
    }
    (out_dir / "consts.json").write_text(json.dumps(consts, indent=2) + "\n", encoding="utf-8")

    # 4. Write landscape & portrait camera tracks
    cam_mode = str(spec.get("camera_mode", "orbit"))
    orbit_r = float(spec.get("orbit_radius", 21.0))
    elev = list(spec.get("orbit_elevation_deg", [14.0, 56.0]))
    lens_mm = float(spec.get("lens_mm", 38.0))
    fstop = float(spec.get("fstop", 4.0))

    cam_l = build_camera_track(frames, r_ring, orbit_r, elev, lens_mm, fstop, cam_mode, portrait=False)
    cam_p = build_camera_track(frames, r_ring, orbit_r, elev, lens_mm, fstop, cam_mode, portrait=True)
    (out_dir / "camera_landscape.bin").write_bytes(cam_l)
    (out_dir / "camera_portrait.bin").write_bytes(cam_p)

    return {
        "ok": True,
        "scene_dir": str(out_dir),
        "n_total": n_total,
        "points_per_frame": n_total * 11,
        "frames": frames,
        "particles_bytes": len(pbuf),
        "tables_bytes": len(tbuf),
        "camera_landscape_bytes": len(cam_l),
        "particles_sha256": hashlib.sha256(pbuf).hexdigest(),
    }


def inspect_scene_pack(scene_dir: Path) -> Dict[str, Any]:
    consts = json.loads((scene_dir / "consts.json").read_text(encoding="utf-8"))
    pb = (scene_dir / "particles.bin").stat().st_size
    tb = (scene_dir / "tables.bin").stat().st_size
    cuts = sorted(p.stem.replace("camera_", "") for p in scene_dir.glob("camera_*.bin"))
    cam_counts = {c: (scene_dir / f"camera_{c}.bin").stat().st_size // 160 for c in cuts}
    return {
        "scene_dir": str(scene_dir),
        "lattice_modulus": consts["lattice_modulus"],
        "n_total": consts["n_total"],
        "points_per_frame": consts["n_total"] * consts.get("trail_points", 11),
        "particles_bytes": pb,
        "tables_bytes": tb,
        "total_pack_bytes": pb + tb + sum((scene_dir / f"camera_{c}.bin").stat().st_size for c in cuts),
        "cuts": cam_counts,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="denserender universal Softspace scene pack compiler")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("presets", help="List built-in procedural scene presets")

    b = sub.add_parser("build", help="Compile a declarative JSON spec or preset into a Softspace state pack")
    b.add_argument("--preset", default="torus-lattice", choices=sorted(PRESETS.keys()))
    b.add_argument("--spec", default="", help="Optional path to custom JSON scene specification")
    b.add_argument("--out", required=True, help="Output scene pack directory")
    b.add_argument("--particles", type=int, default=0, help="Override total flow particle count")
    b.add_argument("--frames", type=int, default=0, help="Override camera track frame count")
    b.add_argument("--seed", type=int, default=-1, help="Override deterministic PRNG seed")

    ins = sub.add_parser("inspect", help="Inspect an existing Softspace scene pack")
    ins.add_argument("scene_dir")

    args = ap.parse_args()
    if args.cmd == "presets":
        print(json.dumps(PRESETS, indent=2))
        return 0
    if args.cmd == "inspect":
        print(json.dumps(inspect_scene_pack(Path(args.scene_dir)), indent=2))
        return 0
    if args.cmd == "build":
        spec = dict(PRESETS[args.preset])
        if args.spec:
            custom = json.loads(Path(args.spec).read_text(encoding="utf-8"))
            spec.update(custom)
        if args.particles > 0:
            spec["n_flow"] = args.particles
        if args.frames > 0:
            spec["frames"] = args.frames
        if args.seed >= 0:
            spec["seed"] = args.seed
        print(json.dumps(build_scene_pack(spec, Path(args.out)), indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
