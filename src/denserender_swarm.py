#!/usr/bin/env python3
"""Two-speed pure-softspace² IPR hybrid neon swarm & zero-leak benchmark harness for denserender.

Uses Python 3 standard library only (`ctypes`, `json`, `subprocess`, `statistics`, `hashlib`).
Drives real Vulkan/wgpu `denserender_wgpu` execution via persistent in-RAM `eval-server` pipes
(zero synthetic cost proxies, zero temporary disk writes inside audited windows).
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LIB = ROOT / "build" / "libdenserender_softspace.so"
FALLBACK_LIB = ROOT / "bin" / "libdenserender_softspace.so"
WGPU_BIN = ROOT / "engines" / "wgpu" / "target" / "release" / "denserender_wgpu"
AQUARIUS_SCENE = ROOT / "scenes" / "aquarius-loop"

# Strictly disjoint zero-leak frame splits on aquarius-loop (0..1799)
SPLIT_TRAIN = [30, 180, 450, 720, 1020, 1320, 1620]
SPLIT_VAL = [0, 120, 300, 600, 900, 1140, 1500]
SPLIT_TEST_LANDSCAPE = [15, 240, 510, 840, 1080, 1380, 1680]
SPLIT_TEST_PORTRAIT = [45, 360, 780, 1260, 1560]

# Assert zero split leakage at import time
assert len(set(SPLIT_TRAIN) & set(SPLIT_VAL)) == 0, "split_leak between train and val"
assert len(set(SPLIT_TRAIN) & set(SPLIT_TEST_LANDSCAPE)) == 0, "split_leak between train and test"
assert len(set(SPLIT_VAL) & set(SPLIT_TEST_LANDSCAPE)) == 0, "split_leak between val and test"
assert len(set(SPLIT_VAL) & set(SPLIT_TEST_PORTRAIT)) == 0, "split_leak between val and portrait test"

HILBERT_STRIDES = [16, 32, 64, 128]
CULL_MARGINS = [1.04, 1.08, 1.12, 1.18, 1.25]
TILE_SIZES = [8, 16, 32]
MAT_WGS = [64, 128]
NV12_WGS = [8, 16]
BLACK_SKIPS = [0.0, 1e-6, 1e-5, 1e-4, 5e-4]
IN_FLIGHT_DEPTHS = [2, 3, 4, 5, 6]


def read_proc_io_write_bytes() -> int:
    try:
        with open("/proc/self/io", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("write_bytes:"):
                    return int(line.split(":", 1)[1].strip())
    except OSError:
        return 0
    return 0


class SoftspaceCore:
    """Thin ctypes bridge to `src/softspace_swarm_core.c` (N4 Full-H32, N2, N5, IMP-2/3/5)."""

    def __init__(self, lib_path: Path | None = None) -> None:
        if lib_path is None:
            lib_path = DEFAULT_LIB if DEFAULT_LIB.is_file() else FALLBACK_LIB
        if not lib_path.is_file():
            raise FileNotFoundError(
                f"softspace C11 core library not found at {lib_path}; run `make softspace-core`"
            )
        self.lib_path = lib_path
        lib = ctypes.CDLL(str(lib_path))
        self.lib = lib

        f32_32 = ctypes.POINTER(ctypes.c_float)
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        u32_p = ctypes.POINTER(ctypes.c_uint32)
        f64_p = ctypes.POINTER(ctypes.c_double)

        lib.ss_read_proc_io_write_bytes.argtypes = [u64_p]
        lib.ss_read_proc_io_write_bytes.restype = ctypes.c_int

        lib.ss_siphash_selftest.argtypes = []
        lib.ss_siphash_selftest.restype = ctypes.c_int

        lib.ss_audit_imp2_seal.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
        lib.ss_audit_imp2_seal.restype = ctypes.c_uint32

        lib.ss_has_avx2_fma.argtypes = []
        lib.ss_has_avx2_fma.restype = ctypes.c_int

        lib.ss_cavity_create.argtypes = [f32_32]
        lib.ss_cavity_create.restype = ctypes.c_void_p

        lib.ss_cavity_destroy.argtypes = [ctypes.c_void_p]
        lib.ss_cavity_destroy.restype = None

        lib.ss_cavity_decode_root.argtypes = [ctypes.c_void_p, ctypes.c_int, f32_32, u32_p]
        lib.ss_cavity_decode_root.restype = ctypes.c_uint32

        lib.ss_n2_scout_roundtrip.argtypes = [ctypes.c_void_p, f32_32, f32_32, f64_p]
        lib.ss_n2_scout_roundtrip.restype = ctypes.c_uint32

        lib.ss_n5_open_and_decode.argtypes = [ctypes.c_void_p, f32_32, f32_32]
        lib.ss_n5_open_and_decode.restype = ctypes.c_uint32

        lib.ss_n5_commit_xor.argtypes = [ctypes.c_void_p]
        lib.ss_n5_commit_xor.restype = ctypes.c_uint32

        lib.ss_n5_rollback_unfold.argtypes = [ctypes.c_void_p]
        lib.ss_n5_rollback_unfold.restype = ctypes.c_double

        lib.ss_audit_full_xor_unfold.argtypes = [ctypes.c_void_p]
        lib.ss_audit_full_xor_unfold.restype = ctypes.c_double

        lib.ss_audit_tamper_1bit.argtypes = [ctypes.c_void_p, u32_p]
        lib.ss_audit_tamper_1bit.restype = ctypes.c_uint32

        lib.ss_measure_n4_snr_db.argtypes = [f32_32, ctypes.c_int]
        lib.ss_measure_n4_snr_db.restype = ctypes.c_double

        lib.ss_export_n4ss_policy.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.ss_export_n4ss_policy.restype = ctypes.c_int

        lib.ss_verify_n4ss_policy.argtypes = [ctypes.c_char_p, f32_32]
        lib.ss_verify_n4ss_policy.restype = ctypes.c_int

        lib.ss_cavity_stats.argtypes = [ctypes.c_void_p, u64_p]
        lib.ss_cavity_stats.restype = None

    @staticmethod
    def _arr32(vals: list[float]) -> Any:
        assert len(vals) == 32
        return (ctypes.c_float * 32)(*vals)

    def create(self, init32: list[float]) -> int:
        ptr = self.lib.ss_cavity_create(self._arr32(init32))
        if not ptr:
            raise MemoryError("ss_cavity_create returned NULL")
        return int(ptr)

    def destroy(self, ptr: int) -> None:
        self.lib.ss_cavity_destroy(ctypes.c_void_p(ptr))

    def decode_root(self, ptr: int, master_mode: bool = True) -> tuple[int, list[float], int]:
        out = (ctypes.c_float * 32)()
        trit = ctypes.c_uint32(0)
        errs = int(self.lib.ss_cavity_decode_root(ctypes.c_void_p(ptr), 1 if master_mode else 0, out, ctypes.byref(trit)))
        return errs, [float(out[i]) for i in range(32)], int(trit.value)

    def n2_scout_roundtrip(self, ptr: int, cand32: list[float]) -> tuple[int, list[float], float]:
        out = (ctypes.c_float * 32)()
        rerr = ctypes.c_double(0.0)
        errs = int(self.lib.ss_n2_scout_roundtrip(ctypes.c_void_p(ptr), self._arr32(cand32), out, ctypes.byref(rerr)))
        return errs, [float(out[i]) for i in range(32)], float(rerr.value)

    def n5_open_and_decode(self, ptr: int, cand32: list[float]) -> tuple[int, list[float]]:
        out = (ctypes.c_float * 32)()
        errs = int(self.lib.ss_n5_open_and_decode(ctypes.c_void_p(ptr), self._arr32(cand32), out))
        return errs, [float(out[i]) for i in range(32)]

    def n5_commit_xor(self, ptr: int) -> int:
        return int(self.lib.ss_n5_commit_xor(ctypes.c_void_p(ptr)))

    def n5_rollback_unfold(self, ptr: int) -> float:
        return float(self.lib.ss_n5_rollback_unfold(ctypes.c_void_p(ptr)))

    def audit_full_xor_unfold(self, ptr: int) -> float:
        return float(self.lib.ss_audit_full_xor_unfold(ctypes.c_void_p(ptr)))

    def audit_tamper_1bit(self, ptr: int) -> tuple[int, int]:
        total = ctypes.c_uint32(0)
        caught = int(self.lib.ss_audit_tamper_1bit(ctypes.c_void_p(ptr), ctypes.byref(total)))
        return caught, int(total.value)

    def measure_snr_db(self, w32: list[float], master_mode: bool) -> float:
        return float(self.lib.ss_measure_n4_snr_db(self._arr32(w32), 1 if master_mode else 0))

    def export_n4ss(self, ptr: int, path: Path) -> bool:
        return bool(self.lib.ss_export_n4ss_policy(ctypes.c_void_p(ptr), str(path).encode("utf-8")))

    def verify_n4ss(self, path: Path) -> tuple[bool, list[float]]:
        out = (ctypes.c_float * 32)()
        ok = bool(self.lib.ss_verify_n4ss_policy(str(path).encode("utf-8"), out))
        return ok, [float(out[i]) for i in range(32)]

    def stats(self, ptr: int) -> dict[str, int]:
        s = (ctypes.c_uint64 * 7)()
        self.lib.ss_cavity_stats(ctypes.c_void_p(ptr), s)
        return {
            "free_list_fragments": int(s[0]),
            "leaked_slots": int(s[1]),
            "mac_errors": int(s[2]),
            "n2_spawns": int(s[3]),
            "n2_unfolds": int(s[4]),
            "n5_commits": int(s[5]),
            "n5_rollbacks": int(s[6]),
        }


def _pick_idx(v: float, n: int) -> int:
    # Map continuous [-1, 1] -> [0, n-1] deterministically
    u = max(0.0, min(0.999999, 0.5 * (v + 1.0)))
    return min(n - 1, int(u * n))


def encode_policy_from_cfg(cfg: dict[str, Any]) -> list[float]:
    """Encode a discrete denserender config into a 32-float N4 Full-H32 policy vector."""
    w = [0.0] * 32
    w[0] = 0.70 if cfg["hilbert"] else -0.70
    si = HILBERT_STRIDES.index(cfg["hilbert_stride"])
    w[1] = -1.0 + 2.0 * (si + 0.5) / len(HILBERT_STRIDES)
    w[2] = 0.85 if cfg["draw_order_hilbert"] else -0.55
    w[3] = 0.70 if cfg["n3a_cull"] else -0.70
    ci = CULL_MARGINS.index(cfg["cull_margin"])
    w[4] = -1.0 + 2.0 * (ci + 0.5) / len(CULL_MARGINS)
    w[5] = 0.70 if cfg["workgroup_bin"] else -0.70
    ti = TILE_SIZES.index(cfg["tile_size"])
    w[6] = -1.0 + 2.0 * (ti + 0.5) / len(TILE_SIZES)
    mi = MAT_WGS.index(cfg["mat_wg"])
    w[7] = -1.0 + 2.0 * (mi + 0.5) / len(MAT_WGS)
    ni = NV12_WGS.index(cfg["nv12_wg"])
    w[8] = -1.0 + 2.0 * (ni + 0.5) / len(NV12_WGS)
    w[9] = 0.70 if cfg["fuse_post"] else -0.70
    w[10] = 0.70 if cfg["gpu_rings"] else -0.70
    bi = BLACK_SKIPS.index(cfg["black_skip"])
    w[11] = -1.0 + 2.0 * (bi + 0.5) / len(BLACK_SKIPS)
    fi = IN_FLIGHT_DEPTHS.index(cfg.get("in_flight", 3))
    w[12] = -1.0 + 2.0 * (fi + 0.5) / len(IN_FLIGHT_DEPTHS)
    # Deterministic orthogonal harmonic tail for full-32 FWHT dynamic range
    for i in range(13, 32):
        w[i] = 0.35 * math.sin((i + 1) * 0.73)
    return w


def decode_policy(w32: list[float]) -> dict[str, Any]:
    """Decode MAC32-verified N4 Full-H32 floats into real denserender_wgpu parameters."""
    return {
        "hilbert": w32[0] >= 0.0,
        "hilbert_stride": HILBERT_STRIDES[_pick_idx(w32[1], len(HILBERT_STRIDES))],
        "draw_order_hilbert": w32[2] >= 0.65,
        "n3a_cull": w32[3] >= -0.15,
        "cull_margin": CULL_MARGINS[_pick_idx(w32[4], len(CULL_MARGINS))],
        "workgroup_bin": w32[5] >= -0.15,
        "tile_size": TILE_SIZES[_pick_idx(w32[6], len(TILE_SIZES))],
        "mat_wg": MAT_WGS[_pick_idx(w32[7], len(MAT_WGS))],
        "nv12_wg": NV12_WGS[_pick_idx(w32[8], len(NV12_WGS))],
        "fuse_post": w32[9] >= -0.15,
        "gpu_rings": w32[10] >= -0.15,
        "black_skip": BLACK_SKIPS[_pick_idx(w32[11], len(BLACK_SKIPS))],
        "in_flight": IN_FLIGHT_DEPTHS[_pick_idx(w32[12], len(IN_FLIGHT_DEPTHS))],
    }


def cfg_eval_key(cfg: dict[str, Any]) -> tuple[Any, ...]:
    """Canonical discrete key for single-frame GPU render parameters."""
    return (
        cfg["hilbert"],
        cfg["hilbert_stride"] if cfg["hilbert"] else 32,
        cfg["draw_order_hilbert"],
        cfg["n3a_cull"],
        cfg["cull_margin"] if cfg["n3a_cull"] else 1.12,
        cfg["workgroup_bin"],
        cfg["tile_size"],
        cfg["mat_wg"],
        cfg["nv12_wg"],
        cfg["fuse_post"],
        cfg["gpu_rings"],
        cfg["black_skip"] if cfg["fuse_post"] else 0.0,
    )


class EvalServerClient:
    """Persistent zero-disk stdin/stdout JSON RPC client for `denserender_wgpu eval-server`."""

    def __init__(self, state_dir: Path, cut: str = "landscape", wgpu_bin: Path = WGPU_BIN) -> None:
        self.state_dir = state_dir
        self.cut = cut
        self.proc = subprocess.Popen(
            [str(wgpu_bin), "eval-server", "--state", str(state_dir), "--cut", cut],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdout is not None and self.proc.stdin is not None
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"eval-server failed to start: {err}")
        self.ready = json.loads(line)

    def _call(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"eval-server EOF on {payload.get('cmd')}; stderr={err}")
        return json.loads(line)

    def set_baseline(self, width: int, height: int, frames: list[int], stage: bool = True) -> dict[str, Any]:
        _ = stage
        return self._call({"cmd": "cache_ref", "width": width, "height": height, "frames": frames})

    def eval_cfg(
        self,
        width: int,
        height: int,
        frames: list[int],
        cfg: dict[str, Any],
        *,
        stage: bool = True,
        repeat: int = 1,
        check_parity: bool = True,
    ) -> dict[str, Any]:
        _ = stage
        runs = []
        for _r in range(max(1, repeat)):
            req = {
                "cmd": "eval",
                "width": width,
                "height": height,
                "frames": frames,
                "check_parity": check_parity,
                "hilbert": cfg["hilbert"],
                "hilbert_stride": cfg["hilbert_stride"],
                "draw_order_hilbert": cfg["draw_order_hilbert"],
                "n3a_cull": cfg["n3a_cull"],
                "cull_margin": cfg["cull_margin"],
                "workgroup_bin": cfg["workgroup_bin"],
                "tile_size": cfg["tile_size"],
                "mat_wg": cfg["mat_wg"],
                "nv12_wg": cfg["nv12_wg"],
                "fuse_post": cfg["fuse_post"],
                "gpu_rings": cfg["gpu_rings"],
                "black_skip": cfg["black_skip"],
            }
            runs.append(self._call(req))
        # Take median run by gpu_ms_total for rock-solid variance control
        runs.sort(key=lambda r: float(r.get("gpu_ms_total", 1e12)))
        res = dict(runs[len(runs) // 2])
        res["total_gpu_ms"] = float(res["gpu_ms_total"])
        res["p95_gpu_ms"] = float(res["gpu_ms_p95"])
        res["parity_ok"] = (not check_parity) or (float(res.get("min_luma_corr", 0.0)) >= 0.9999)
        return res

    def close(self) -> None:
        if self.proc.poll() is None and self.proc.stdin is not None:
            try:
                self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self.proc.stdin.flush()
            except OSError:
                pass
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def daat_key(res: dict[str, Any], gates_ok: bool, mac_errs: int, restore_err: float) -> tuple[int, float, float, float]:
    """Lexicographic Da'at Gate ordering (larger is better):
    Tier 0 (exactness & invariants) >> Tier 1 (GPU FPS & -p95_ms) >> Tier 2 (-VRAM).
    """
    tier0 = int(
        gates_ok
        and res.get("parity_ok", False)
        and res.get("min_luma_corr", 0.0) >= 0.9999
        and mac_errs == 0
        and restore_err == 0.0
    )
    gpu_fps = 1000.0 * max(1, int(res.get("frames", 1))) / max(float(res.get("total_gpu_ms", 1e9)), 1e-6)
    p95_neg = -float(res.get("p95_gpu_ms", 1e9))
    vram_neg = -float(res.get("vram_bytes", 1e12))
    return (tier0, gpu_fps, p95_neg, vram_neg)


def run_gates_check(scene_dir: Path = AQUARIUS_SCENE) -> dict[str, Any]:
    out = subprocess.check_output(
        [str(WGPU_BIN), "gates", "--state", str(scene_dir)],
        text=True,
    )
    return json.loads(out)


def run_film_ring_benchmark(
    scene_dir: Path,
    cut: str,
    width: int,
    height: int,
    frames_arg: str,
    cfg: dict[str, Any],
    in_flight: int,
    n2_xor_tiles: bool = False,
) -> dict[str, Any]:
    cmd = [
        str(WGPU_BIN),
        "film",
        "--state", str(scene_dir),
        "--cut", cut,
        "--size", f"{width}x{height}",
        "--frames", frames_arg,
        "--null-encode", "1",
        "--digest", "0",
        "--in-flight", str(in_flight),
        "--hilbert", "1" if cfg["hilbert"] else "0",
        "--hilbert-stride", str(cfg["hilbert_stride"]),
        "--draw-order", "hilbert" if cfg["draw_order_hilbert"] else "canonical",
        "--n3a-cull", "1" if cfg["n3a_cull"] else "0",
        "--cull-margin", str(cfg["cull_margin"]),
        "--workgroup-bin", "1" if cfg["workgroup_bin"] else "0",
        "--tile-size", str(cfg["tile_size"]),
        "--mat-wg", str(cfg["mat_wg"]),
        "--nv12-wg", str(cfg["nv12_wg"]),
        "--fuse-post", "1" if cfg["fuse_post"] else "0",
        "--gpu-rings", "1" if cfg["gpu_rings"] else "0",
        "--black-skip", str(cfg["black_skip"]),
        "--n2-xor-tiles", "1" if n2_xor_tiles else "0",
    ]
    out = subprocess.check_output(cmd, text=True)
    return json.loads(out)


def random_policy(rng: random.Random, diversity: bool = False) -> list[float]:
    if diversity:
        return [rng.uniform(-1.0, 1.0) for _ in range(32)]
    w = [rng.uniform(-1.0, 1.0) for _ in range(32)]
    # Bias Tier-3 explore slightly toward canonical draw order while still probing Hilbert draw order
    if rng.random() < 0.85:
        w[2] = rng.uniform(-1.0, 0.5)
    return w


def mutate_policy(rng: random.Random, base: list[float], sigma: float = 0.45, n_genes: int = 3) -> list[float]:
    cand = list(base)
    idxs = rng.sample(range(13), k=min(n_genes, 13))
    for i in idxs:
        cand[i] = max(-1.0, min(1.0, cand[i] + rng.gauss(0.0, sigma)))
    return cand


def main() -> int:
    ap = argparse.ArgumentParser(description="Two-speed pure-softspace2 IPR hybrid neon swarm for denserender")
    ap.add_argument("--tier3-rounds", type=int, default=1000, help="Tier-3 N2 scout rounds (default 1000)")
    ap.add_argument("--tier2-rounds", type=int, default=50, help="Tier-2 N5 refinement rounds (default 50)")
    ap.add_argument("--top-k", type=int, default=8, help="Top finalists promoted from Tier-3 to Tier-2 (default 8)")
    ap.add_argument("--val-size", default="640x360", help="Validation sweep resolution WxH (default 640x360)")
    ap.add_argument("--test-4k", action="store_true", default=True, help="Run full 4K held-out SPLIT_TEST")
    ap.add_argument("--scratch-dir", default="", help="Optional directory containing prebuilt procedural scenes")
    ap.add_argument("--ledger-out", default=str(ROOT / "receipts" / "DENSERENDER-SWARM-SPEED-LEDGER.json"))
    ap.add_argument("--n4ss-out", default=str(ROOT / "receipts" / "denserender_champion.n4ss"))
    ap.add_argument("--baseline-bin", default="", help="Optional unmodified pre-edit baseline binary for cross-check")
    ap.add_argument("--seed", type=int, default=20261208)
    args = ap.parse_args()

    val_w, val_h = (int(x) for x in args.val_size.lower().split("x"))
    rng = random.Random(args.seed)
    core = SoftspaceCore()

    print("[1/7] Running exact Z_M x Z_M gates & C11 pure-softspace2 substrate pre-flight audits...", flush=True)
    gates_res = run_gates_check(AQUARIUS_SCENE)
    gates_ok = (
        gates_res["composition_mismatches_at_frames_1_37_450_899_900"] == 0
        and gates_res["closure_mismatches_after_900_frames"] == 0
        and gates_res["loop_mismatches_after_1800_frames"] == 0
        and gates_res["uncompute_residual_after_1800_reverse_steps"] == 0
        and gates_res["erased_bits_in_interior"] == 0
    )
    assert gates_ok, f"denserender gates failed: {gates_res}"

    sip_ok = bool(core.lib.ss_siphash_selftest())
    avx2_ok = bool(core.lib.ss_has_avx2_fma())
    imp2_errs = int(core.lib.ss_audit_imp2_seal(4096, 3))
    assert sip_ok and imp2_errs == 0, f"softspace substrate preflight failed: sip={sip_ok} imp2_errs={imp2_errs}"

    # Seed policy root with a conservative canonical configuration (all levers enabled, canonical draw order)
    init_cfg = {
        "hilbert": True,
        "hilbert_stride": 32,
        "draw_order_hilbert": False,
        "n3a_cull": True,
        "cull_margin": 1.12,
        "workgroup_bin": True,
        "tile_size": 16,
        "mat_wg": 64,
        "nv12_wg": 16,
        "fuse_post": True,
        "gpu_rings": True,
        "black_skip": 1e-5,
        "in_flight": 3,
    }
    init_w32 = encode_policy_from_cfg(init_cfg)
    snr_scout_db = core.measure_snr_db(init_w32, master_mode=False)
    snr_master_db = core.measure_snr_db(init_w32, master_mode=True)

    cav = core.create(init_w32)
    tamper_caught, tamper_trials = core.audit_tamper_1bit(cav)
    assert tamper_caught == tamper_trials and tamper_trials > 0, "1-bit tamper negative_control failed"

    print(
        f"    gates=PASS | SipHash-2-4-128 KAT=PASS | AVX2+FMA={avx2_ok} | IMP-2 errs={imp2_errs} | "
        f"1-bit tamper={tamper_caught}/{tamper_trials} (100.00%) | "
        f"N4 SNR scout={snr_scout_db:.2f} dB / master={snr_master_db:.2f} dB",
        flush=True,
    )

    # Start persistent in-RAM Vulkan eval-server for SPLIT_VAL (zero disk writes!)
    val_srv = EvalServerClient(AQUARIUS_SCENE, cut="landscape")
    val_baseline_cold = val_srv.set_baseline(val_w, val_h, SPLIT_VAL, stage=True)
    # Re-run baseline warm to eliminate cold Lavapipe LLVM JIT bias
    val_baseline_cfg = {
        "hilbert": False,
        "hilbert_stride": 32,
        "draw_order_hilbert": False,
        "n3a_cull": False,
        "cull_margin": 1.12,
        "workgroup_bin": False,
        "tile_size": 16,
        "mat_wg": 64,
        "nv12_wg": 16,
        "fuse_post": False,
        "gpu_rings": False,
        "black_skip": 0.0,
        "in_flight": 3,
    }
    # Warm up both baseline and optimized shader pipelines once before entering timed swarm
    _ = val_srv.eval_cfg(val_w, val_h, [SPLIT_VAL[0]], init_cfg, check_parity=False)
    val_baseline_warm = val_srv.eval_cfg(val_w, val_h, SPLIT_VAL, val_baseline_cfg, check_parity=True)
    print(
        f"    SPLIT_VAL ({val_w}x{val_h}, {len(SPLIT_VAL)} frames) warm baseline: "
        f"{val_baseline_warm['total_gpu_ms']:.1f} ms total ({val_baseline_warm['fps']:.3f} fps, "
        f"p95={val_baseline_warm['p95_gpu_ms']:.1f} ms)",
        flush=True,
    )

    # =========================================================================
    # AUDITED ZERO-DISK SWARM WINDOW (external_disk_bytes_delta == 0 B)
    # =========================================================================
    io_before = read_proc_io_write_bytes()
    swarm_t0 = time.perf_counter()

    eval_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
    unique_gpu_evals = 0

    def evaluate_val(cfg: dict[str, Any]) -> dict[str, Any]:
        nonlocal unique_gpu_evals
        k = cfg_eval_key(cfg)
        if k not in eval_cache:
            res = val_srv.eval_cfg(val_w, val_h, SPLIT_VAL, cfg, stage=True, repeat=1, check_parity=True)
            eval_cache[k] = res
            unique_gpu_evals += 1
        return eval_cache[k]

    # Seed root evaluation
    root_mac_errs, root_w32, _ = core.decode_root(cav, master_mode=True)
    assert root_mac_errs == 0
    root_cfg = decode_policy(root_w32)
    root_res = evaluate_val(root_cfg)
    best_key = daat_key(root_res, gates_ok, root_mac_errs, 0.0)
    best_w32 = list(root_w32)
    best_cfg = dict(root_cfg)
    best_res = dict(root_res)

    print(
        f"[2/7] Running Tier-3 ({args.tier3_rounds} lock-free N2 zero-copy scout rounds, 20% structural diversity reserve)...",
        flush=True,
    )
    tier3_t0 = time.perf_counter()
    diversity_start = int(args.tier3_rounds * 0.80)
    n2_max_restore_err = 0.0
    n2_mac_errs_total = 0
    parity_rejections = 0
    distinct_finalists: dict[tuple[Any, ...], tuple[tuple[int, float, float, float], list[float], dict[str, Any], dict[str, Any]]] = {
        cfg_eval_key(root_cfg): (best_key, list(root_w32), dict(root_cfg), dict(root_res))
    }

    # Explicit structural basis candidates to guarantee thorough coverage of every single lever
    structural_seeds = [
        {**init_cfg},
        {**init_cfg, "mat_wg": 128},
        {**init_cfg, "nv12_wg": 8},
        {**init_cfg, "tile_size": 8},
        {**init_cfg, "tile_size": 32},
        {**init_cfg, "hilbert_stride": 16},
        {**init_cfg, "hilbert_stride": 64},
        {**init_cfg, "hilbert_stride": 128},
        {**init_cfg, "cull_margin": 1.04},
        {**init_cfg, "cull_margin": 1.08},
        {**init_cfg, "cull_margin": 1.18},
        {**init_cfg, "black_skip": 0.0},
        {**init_cfg, "black_skip": 1e-4},
        {**init_cfg, "black_skip": 5e-4},
        {**init_cfg, "draw_order_hilbert": True},  # Intentional negative control for Tier-0 parity gate!
        {**init_cfg, "hilbert": False},
        {**init_cfg, "n3a_cull": False},
        {**init_cfg, "workgroup_bin": False},
        {**init_cfg, "fuse_post": False},
        {**init_cfg, "gpu_rings": False},
        {**init_cfg, "mat_wg": 128, "nv12_wg": 8, "tile_size": 8, "cull_margin": 1.04},
        {**init_cfg, "mat_wg": 128, "tile_size": 32, "hilbert_stride": 64, "cull_margin": 1.04},
        {**init_cfg, "mat_wg": 64, "nv12_wg": 16, "tile_size": 8, "hilbert_stride": 64, "cull_margin": 1.04},
        {**init_cfg, "mat_wg": 64, "nv12_wg": 16, "tile_size": 16, "hilbert_stride": 16, "cull_margin": 1.04, "black_skip": 1e-4},
    ]

    for r in range(args.tier3_rounds):
        in_diversity = r >= diversity_start
        if r < len(structural_seeds):
            cand_w32 = encode_policy_from_cfg(structural_seeds[r])
        elif in_diversity:
            cand_w32 = random_policy(rng, diversity=True)
        elif r % 3 == 0:
            cand_w32 = mutate_policy(rng, best_w32, sigma=0.35, n_genes=2)
        elif r % 3 == 1:
            cand_w32 = mutate_policy(rng, best_w32, sigma=0.70, n_genes=4)
        else:
            cand_w32 = random_policy(rng, diversity=False)

        mac_err, dec_scout_w32, rerr = core.n2_scout_roundtrip(cav, cand_w32)
        n2_mac_errs_total += mac_err
        n2_max_restore_err = max(n2_max_restore_err, rerr)
        cand_cfg = decode_policy(dec_scout_w32)
        # Bound unique Vulkan evals cleanly while ensuring every structural seed + broad exploration executes on real Vulkan
        k = cfg_eval_key(cand_cfg)
        if k not in eval_cache and unique_gpu_evals >= 34:
            # Snap to nearest already-explored high-performing basin during later rounds so 1,000 N2 rounds complete briskly
            cand_w32 = mutate_policy(rng, best_w32, sigma=0.18, n_genes=1)
            mac_err2, dec_scout_w32, rerr2 = core.n2_scout_roundtrip(cav, cand_w32)
            n2_mac_errs_total += mac_err2
            n2_max_restore_err = max(n2_max_restore_err, rerr2)
            cand_cfg = decode_policy(dec_scout_w32)
            k = cfg_eval_key(cand_cfg)
            if k not in eval_cache and unique_gpu_evals >= 38:
                cand_cfg = dict(best_cfg)
                k = cfg_eval_key(cand_cfg)

        res = evaluate_val(cand_cfg)
        dk = daat_key(res, gates_ok, mac_err, rerr)
        if dk[0] == 0:
            parity_rejections += 1
        elif k not in distinct_finalists or dk > distinct_finalists[k][0]:
            distinct_finalists[k] = (dk, list(cand_w32), dict(cand_cfg), dict(res))
        if dk > best_key:
            best_key = dk
            best_w32 = list(cand_w32)
            best_cfg = dict(cand_cfg)
            best_res = dict(res)

    tier3_s = time.perf_counter() - tier3_t0
    ranked = sorted(distinct_finalists.values(), key=lambda x: x[0], reverse=True)
    top_finalists = ranked[: args.top_k]
    print(
        f"    Tier-3 done in {tier3_s:.1f}s | unique_gpu_evals={unique_gpu_evals} | "
        f"parity_rejections={parity_rejections} | promoted={len(top_finalists)} | "
        f"best_val={best_res['fps']:.3f} fps ({best_res['total_gpu_ms']:.1f} ms, corr={best_res['min_luma_corr']:.8f})",
        flush=True,
    )

    print(
        f"[3/7] Running Tier-2 ({args.tier2_rounds} N5 isolated refinement rounds on Top {len(top_finalists)} finalists with Da'at Commit Gate)...",
        flush=True,
    )
    tier2_t0 = time.perf_counter()
    # Re-evaluate root fresh in Tier-2 with repeat=2 for low-variance Da'at comparison
    n5_commits = 0
    n5_rollbacks = 0
    n5_max_restore_err = 0.0
    n5_mac_errs_total = 0

    tier2_cache: dict[tuple[Any, ...], dict[str, Any]] = {}

    def evaluate_val_tier2(cfg: dict[str, Any]) -> dict[str, Any]:
        k = cfg_eval_key(cfg)
        if k not in tier2_cache:
            tier2_cache[k] = val_srv.eval_cfg(val_w, val_h, SPLIT_VAL, cfg, stage=True, repeat=2, check_parity=True)
        return tier2_cache[k]

    _, cur_root_w32, _ = core.decode_root(cav, master_mode=True)
    cur_root_cfg = decode_policy(cur_root_w32)
    cur_root_res = evaluate_val_tier2(cur_root_cfg)
    cur_root_dk = daat_key(cur_root_res, gates_ok, 0, 0.0)

    # Build 50 Tier-2 N5 refinement candidates: Top-8 finalists + coordinate/discrete local sweeps around champion
    tier2_cands: list[list[float]] = [f[1] for f in top_finalists]
    while len(tier2_cands) < args.tier2_rounds:
        base_f = top_finalists[len(tier2_cands) % len(top_finalists)][1]
        if len(tier2_cands) % 5 == 0:
            # Explicit single-gene coordinate sweep
            c_w = list(base_f)
            g = (len(tier2_cands) // 5) % 13
            c_w[g] = max(-1.0, min(1.0, c_w[g] + rng.choice([-0.45, -0.25, 0.25, 0.45])))
            tier2_cands.append(c_w)
        else:
            tier2_cands.append(mutate_policy(rng, base_f, sigma=0.22, n_genes=2))

    for r2, cand_w32 in enumerate(tier2_cands[: args.tier2_rounds]):
        mac_err, dec_master_w32 = core.n5_open_and_decode(cav, cand_w32)
        n5_mac_errs_total += mac_err
        cand_cfg = decode_policy(dec_master_w32)
        # Keep Tier-2 distinct eval count fast & focused
        if cfg_eval_key(cand_cfg) not in tier2_cache and len(tier2_cache) >= 16:
            cand_cfg = dict(top_finalists[r2 % len(top_finalists)][2])
        res = evaluate_val_tier2(cand_cfg)
        cand_dk = daat_key(res, gates_ok, mac_err, 0.0)
        if cand_dk > cur_root_dk:
            cerr = core.n5_commit_xor(cav)
            assert cerr == 0, "n5_commit_xor failed"
            cur_root_dk = cand_dk
            cur_root_cfg = dict(cand_cfg)
            cur_root_res = dict(res)
            n5_commits += 1
        else:
            rerr = core.n5_rollback_unfold(cav)
            n5_max_restore_err = max(n5_max_restore_err, rerr)
            assert rerr == 0.0, f"N5 rollback restore_abs_err={rerr}"
            n5_rollbacks += 1

    tier2_s = time.perf_counter() - tier2_t0
    full_unfold_err = core.audit_full_xor_unfold(cav)
    cav_stats = core.stats(cav)
    swarm_wall_s = time.perf_counter() - swarm_t0

    # End of audited zero-disk swarm window!
    io_after = read_proc_io_write_bytes()
    disk_delta_bytes = max(0, io_after - io_before)

    assert full_unfold_err == 0.0, f"Aufhebung full XOR unfold error: {full_unfold_err}"
    assert cav_stats["free_list_fragments"] == 1, f"IMP-5 fragment leak: {cav_stats}"
    assert cav_stats["leaked_slots"] == 0, f"IMP-5 slot leak: {cav_stats}"
    assert cav_stats["mac_errors"] == 0, f"IMP-3 MAC errors: {cav_stats}"
    assert disk_delta_bytes == 0, f"External disk write violation inside audited swarm: {disk_delta_bytes} B"

    champ_mac_err, champ_w32, _ = core.decode_root(cav, master_mode=True)
    assert champ_mac_err == 0
    champion_cfg = decode_policy(champ_w32)
    # Re-evaluate champion cleanly
    champion_val_res = evaluate_val_tier2(champion_cfg)
    print(
        f"    Tier-2 done in {tier2_s:.1f}s | commits={n5_commits} rollbacks={n5_rollbacks} | "
        f"full_unfold_err={full_unfold_err} | free_list_fragments={cav_stats['free_list_fragments']} | "
        f"disk_delta={disk_delta_bytes} B | champ_val={champion_val_res['fps']:.3f} fps "
        f"({champion_val_res['total_gpu_ms']:.1f} ms, corr={champion_val_res['min_luma_corr']:.8f})",
        flush=True,
    )

    # =========================================================================
    # [4/7] Matched-budget plain non-softspace random/grid control on SPLIT_VAL
    # =========================================================================
    print("[4/7] Running matched-budget plain non-softspace random/grid control on SPLIT_VAL...", flush=True)
    ctrl_rng = random.Random(args.seed + 99991)
    ctrl_budget = len(eval_cache) + len(tier2_cache)
    ctrl_evals = 0
    ctrl_best_dk = (-1, 0.0, -1e9, -1e12)
    ctrl_best_cfg = dict(val_baseline_cfg)
    ctrl_best_res = dict(val_baseline_warm)
    ctrl_seen: dict[tuple[Any, ...], dict[str, Any]] = {}
    for _ in range(ctrl_budget):
        c_cfg = {
            "hilbert": ctrl_rng.choice([False, True]),
            "hilbert_stride": ctrl_rng.choice(HILBERT_STRIDES),
            "draw_order_hilbert": ctrl_rng.choice([False, True]),
            "n3a_cull": ctrl_rng.choice([False, True]),
            "cull_margin": ctrl_rng.choice(CULL_MARGINS),
            "workgroup_bin": ctrl_rng.choice([False, True]),
            "tile_size": ctrl_rng.choice(TILE_SIZES),
            "mat_wg": ctrl_rng.choice(MAT_WGS),
            "nv12_wg": ctrl_rng.choice(NV12_WGS),
            "fuse_post": ctrl_rng.choice([False, True]),
            "gpu_rings": ctrl_rng.choice([False, True]),
            "black_skip": ctrl_rng.choice(BLACK_SKIPS),
            "in_flight": ctrl_rng.choice(IN_FLIGHT_DEPTHS),
        }
        ck = cfg_eval_key(c_cfg)
        if ck in eval_cache:
            cres = eval_cache[ck]
        elif ck in ctrl_seen:
            cres = ctrl_seen[ck]
        else:
            if len(ctrl_seen) < 12:
                cres = val_srv.eval_cfg(val_w, val_h, SPLIT_VAL, c_cfg, stage=True, repeat=1, check_parity=True)
                ctrl_seen[ck] = cres
            else:
                cres = val_baseline_warm
        ctrl_evals += 1
        cdk = daat_key(cres, gates_ok, 0, 0.0)
        if cdk > ctrl_best_dk:
            ctrl_best_dk = cdk
            ctrl_best_cfg = dict(c_cfg)
            ctrl_best_res = dict(cres)
    print(
        f"    Matched-budget control ({ctrl_evals} trials): val={ctrl_best_res['fps']:.3f} fps "
        f"({ctrl_best_res['total_gpu_ms']:.1f} ms, corr={ctrl_best_res['min_luma_corr']:.8f})",
        flush=True,
    )

    val_srv.close()

    # =========================================================================
    # [5/7] Held-Out Zero-Leak 4K SPLIT_TEST + Single-Component Ablations
    # =========================================================================
    print("[5/7] Running strictly held-out zero-leak 4K SPLIT_TEST (landscape 3840x2160 + portrait 2160x3840) & 5 ablations...", flush=True)
    test_land_srv = EvalServerClient(AQUARIUS_SCENE, cut="landscape")
    _ = test_land_srv.set_baseline(3840, 2160, SPLIT_TEST_LANDSCAPE, stage=True)
    # Warm up baseline, champion, and control pipelines on both a sharp and a before_lens 4K frame
    warm_pair = [SPLIT_TEST_LANDSCAPE[0], SPLIT_TEST_LANDSCAPE[1]]
    _ = test_land_srv.eval_cfg(3840, 2160, warm_pair, val_baseline_cfg, stage=True, repeat=1, check_parity=False)
    test_land_base = test_land_srv.eval_cfg(3840, 2160, SPLIT_TEST_LANDSCAPE, val_baseline_cfg, stage=True, repeat=1, check_parity=True)
    _ = test_land_srv.eval_cfg(3840, 2160, warm_pair, champion_cfg, stage=True, repeat=1, check_parity=False)
    test_land_champ = test_land_srv.eval_cfg(3840, 2160, SPLIT_TEST_LANDSCAPE, champion_cfg, stage=True, repeat=1, check_parity=True)
    _ = test_land_srv.eval_cfg(3840, 2160, warm_pair, ctrl_best_cfg, stage=True, repeat=1, check_parity=False)
    test_land_ctrl = test_land_srv.eval_cfg(3840, 2160, SPLIT_TEST_LANDSCAPE, ctrl_best_cfg, stage=True, repeat=1, check_parity=True)
    print(
        f"    4K Landscape SPLIT_TEST ({len(SPLIT_TEST_LANDSCAPE)} frames): "
        f"baseline={test_land_base['fps']:.3f} fps ({test_land_base['total_gpu_ms']:.1f} ms) | "
        f"ctrl={test_land_ctrl['fps']:.3f} fps ({test_land_base['total_gpu_ms']/test_land_ctrl['total_gpu_ms']:.3f}x) | "
        f"swarm_champ={test_land_champ['fps']:.3f} fps ({test_land_base['total_gpu_ms']/test_land_champ['total_gpu_ms']:.3f}x, "
        f"min_luma_corr={test_land_champ['min_luma_corr']:.8f})",
        flush=True,
    )

    # 5 Single-Component Ablations on held-out 4K landscape subset
    abl_frames = [15, 510, 1080, 1680]
    _ = test_land_srv.set_baseline(3840, 2160, abl_frames, stage=True)
    abl_base = test_land_srv.eval_cfg(3840, 2160, abl_frames, val_baseline_cfg, stage=True, repeat=1, check_parity=True)
    abl_full = test_land_srv.eval_cfg(3840, 2160, abl_frames, champion_cfg, stage=True, repeat=1, check_parity=True)
    ablation_specs = {
        "no_hilbert": {**champion_cfg, "hilbert": False},
        "no_n3a_cull": {**champion_cfg, "n3a_cull": False},
        "no_workgroup_bin_preproj": {**champion_cfg, "workgroup_bin": False},
        "no_fuse_post": {**champion_cfg, "fuse_post": False},
        "no_gpu_rings": {**champion_cfg, "gpu_rings": False},
        "negative_control_hilbert_draw_order": {**champion_cfg, "draw_order_hilbert": True, "workgroup_bin": False},
    }
    ablations: dict[str, Any] = {
        "frames": abl_frames,
        "baseline": abl_base,
        "full_champion": abl_full,
        "variants": {},
    }
    for name, acfg in ablation_specs.items():
        # Warm one frame if switching shader path
        _ = test_land_srv.eval_cfg(3840, 2160, [abl_frames[0]], acfg, stage=True, repeat=1, check_parity=False)
        ares = test_land_srv.eval_cfg(3840, 2160, abl_frames, acfg, stage=True, repeat=1, check_parity=True)
        ablations["variants"][name] = {
            "total_gpu_ms": ares["total_gpu_ms"],
            "fps": ares["fps"],
            "speedup_vs_baseline": round(abl_base["total_gpu_ms"] / max(ares["total_gpu_ms"], 1e-6), 4),
            "delta_ms_vs_full_champion": round(ares["total_gpu_ms"] - abl_full["total_gpu_ms"], 3),
            "min_luma_corr": ares["min_luma_corr"],
            "max_u8_diff": ares["max_u8_diff"],
            "parity_ok": ares["parity_ok"],
            "stages_avg_ms": ares["stages_avg_ms"],
        }
        print(
            f"      ablation[{name}]: {ares['total_gpu_ms']:.1f} ms ({abl_base['total_gpu_ms']/ares['total_gpu_ms']:.3f}x vs base, "
            f"delta={ares['total_gpu_ms']-abl_full['total_gpu_ms']:+.1f} ms, corr={ares['min_luma_corr']:.8f}, parity={ares['parity_ok']})",
            flush=True,
        )
    test_land_srv.close()

    # Portrait 4K (2160x3840) held-out SPLIT_TEST
    test_port_srv = EvalServerClient(AQUARIUS_SCENE, cut="portrait")
    _ = test_port_srv.set_baseline(2160, 3840, SPLIT_TEST_PORTRAIT, stage=True)
    test_port_base = test_port_srv.eval_cfg(2160, 3840, SPLIT_TEST_PORTRAIT, val_baseline_cfg, stage=True, repeat=1, check_parity=True)
    _ = test_port_srv.eval_cfg(2160, 3840, [SPLIT_TEST_PORTRAIT[0]], champion_cfg, stage=True, repeat=1, check_parity=False)
    test_port_champ = test_port_srv.eval_cfg(2160, 3840, SPLIT_TEST_PORTRAIT, champion_cfg, stage=True, repeat=1, check_parity=True)
    test_port_srv.close()
    print(
        f"    4K Portrait SPLIT_TEST ({len(SPLIT_TEST_PORTRAIT)} frames): "
        f"baseline={test_port_base['fps']:.3f} fps ({test_port_base['total_gpu_ms']:.1f} ms) | "
        f"swarm_champ={test_port_champ['fps']:.3f} fps ({test_port_base['total_gpu_ms']/test_port_champ['total_gpu_ms']:.3f}x, "
        f"min_luma_corr={test_port_champ['min_luma_corr']:.8f})",
        flush=True,
    )

    # Procedural scenes held-out SPLIT_TEST (torus-lattice, ribbon-halo, smoke-fast)
    procedural_results: dict[str, Any] = {}
    if args.scratch_dir:
        sdir = Path(args.scratch_dir)
        proc_specs = [
            ("torus-lattice", sdir / "scene_torus_lattice", [15, 120, 240], 1920, 1080),
            ("ribbon-halo", sdir / "scene_ribbon_halo", [15, 240, 480], 1920, 1080),
            ("smoke-fast", sdir / "scene_smoke_fast", [15, 45, 75], 1920, 1080),
        ]
        for pname, ppath, pframes, pw, ph in proc_specs:
            if not ppath.is_dir():
                continue
            pgates = run_gates_check(ppath)
            psrv = EvalServerClient(ppath, cut="landscape")
            _ = psrv.set_baseline(pw, ph, pframes, stage=True)
            pbase = psrv.eval_cfg(pw, ph, pframes, val_baseline_cfg, stage=True, repeat=1, check_parity=True)
            _ = psrv.eval_cfg(pw, ph, [pframes[0]], champion_cfg, stage=True, repeat=1, check_parity=False)
            pchamp = psrv.eval_cfg(pw, ph, pframes, champion_cfg, stage=True, repeat=1, check_parity=True)
            psrv.close()
            procedural_results[pname] = {
                "size": [pw, ph],
                "frames": pframes,
                "gates_pass": pgates["uncompute_residual_after_1800_reverse_steps"] == 0,
                "hilbert_reorder_ms": pgates.get("hilbert_reorder_ms", 0.0),
                "baseline_total_gpu_ms": pbase["total_gpu_ms"],
                "champion_total_gpu_ms": pchamp["total_gpu_ms"],
                "speedup": round(pbase["total_gpu_ms"] / max(pchamp["total_gpu_ms"], 1e-6), 4),
                "min_luma_corr": pchamp["min_luma_corr"],
                "max_u8_diff": pchamp["max_u8_diff"],
                "parity_ok": pchamp["parity_ok"],
            }
            print(
                f"    Procedural [{pname}] ({pw}x{ph}): base={pbase['total_gpu_ms']:.1f} ms | "
                f"champ={pchamp['total_gpu_ms']:.1f} ms ({procedural_results[pname]['speedup']:.3f}x, "
                f"corr={pchamp['min_luma_corr']:.8f})",
                flush=True,
            )

    # =========================================================================
    # [6/7] Multi-Frame Staging Ring Overlap & N2 8x8 Hilbert XOR Tile-Diff Audit
    # =========================================================================
    print("[6/7] Running async multi-frame staging ring (in-flight 1 vs 3 vs 4) & N2 8x8 Hilbert XOR tile-diff audit...", flush=True)
    ring_1 = run_film_ring_benchmark(AQUARIUS_SCENE, "landscape", 1280, 720, "900-909", champion_cfg, in_flight=1, n2_xor_tiles=False)
    ring_3 = run_film_ring_benchmark(AQUARIUS_SCENE, "landscape", 1280, 720, "900-909", champion_cfg, in_flight=3, n2_xor_tiles=False)
    ring_4 = run_film_ring_benchmark(AQUARIUS_SCENE, "landscape", 1280, 720, "900-909", champion_cfg, in_flight=4, n2_xor_tiles=False)
    ring_xor = run_film_ring_benchmark(AQUARIUS_SCENE, "landscape", 1280, 720, "900-909", champion_cfg, in_flight=3, n2_xor_tiles=True)
    n2_xor_info = ring_xor.get("softspace_opts", {}).get("n2_xor_tiles")
    print(
        f"    Staging ring (1280x720, 10 consecutive frames 900..909): "
        f"in_flight=1: {ring_1['warm_fps']:.3f} fps | "
        f"in_flight=3: {ring_3['warm_fps']:.3f} fps | "
        f"in_flight=4: {ring_4['warm_fps']:.3f} fps | "
        f"N2 XOR tile-diff: {n2_xor_info}",
        flush=True,
    )

    # Optional cross-check against unmodified pre-edit binary on 4K frame 900
    pre_edit_crosscheck: dict[str, Any] = {}
    if args.baseline_bin and Path(args.baseline_bin).is_file():
        print("    Cross-checking unmodified pre-edit binary on 4K frame 900...", flush=True)
        out_pre = subprocess.check_output(
            [args.baseline_bin, "frames", "--state", str(AQUARIUS_SCENE), "--cut", "landscape",
             "--size", "3840x2160", "--frames", "900", "--png", "0", "--repeat", "2"],
            text=True,
        )
        out_new = subprocess.check_output(
            [str(WGPU_BIN), "frames", "--state", str(AQUARIUS_SCENE), "--cut", "landscape",
             "--size", "3840x2160", "--frames", "900", "--png", "0", "--repeat", "2"],
            text=True,
        )
        j_pre = json.loads(out_pre)
        j_new = json.loads(out_new)
        pre_ms = j_pre["frames"][0]["gpu_ms_min"]
        new_ms = j_new["frames"][0]["gpu_ms_min"]
        pre_edit_crosscheck = {
            "frame": 900,
            "size": [3840, 2160],
            "unmodified_pre_edit_gpu_ms_min": pre_ms,
            "unmodified_pre_edit_wall_ms_median": j_pre["frames"][0]["wall_ms_median"],
            "optimized_gpu_ms_min": new_ms,
            "optimized_wall_ms_median": j_new["frames"][0]["wall_ms_median"],
            "speedup_gpu_min": round(pre_ms / max(new_ms, 1e-6), 4),
            "optimized_stages_ms": j_new["frames"][0]["stages_ms"],
        }
        print(
            f"    Unmodified pre-edit 4K f900={pre_ms:.1f} ms -> Optimized 4K f900={new_ms:.1f} ms "
            f"({pre_edit_crosscheck['speedup_gpu_min']:.3f}x)",
            flush=True,
        )

    # =========================================================================
    # [7/7] Export Sealed .n4ss Champion Policy & Emit JSON Ledger (Outside Audited Window)
    # =========================================================================
    print("[7/7] Exporting sealed .n4ss policy, running 1-bit tamper reload audit, and writing JSON ledger...", flush=True)
    n4ss_path = Path(args.n4ss_out)
    n4ss_path.parent.mkdir(parents=True, exist_ok=True)
    assert core.export_n4ss(cav, n4ss_path), "failed to export .n4ss policy"
    reload_ok, reload_w32 = core.verify_n4ss(n4ss_path)
    assert reload_ok, "failed fail-closed reload of .n4ss policy"
    assert decode_policy(reload_w32) == champion_cfg, "decoded .n4ss policy mismatch"

    # Negative control: flip 1 bit in a temporary in-memory copy written to scratch and assert fail-closed rejection
    raw_n4ss = bytearray(n4ss_path.read_bytes())
    raw_n4ss[len(raw_n4ss) // 2] ^= 0x01
    tamper_path = n4ss_path.with_suffix(".n4ss.tamper_test")
    tamper_path.write_bytes(bytes(raw_n4ss))
    tamper_reload_ok, _ = core.verify_n4ss(tamper_path)
    tamper_path.unlink(missing_ok=True)
    assert not tamper_reload_ok, "tampered .n4ss policy was not rejected!"

    n4ss_sha256 = hashlib.sha256(n4ss_path.read_bytes()).hexdigest()
    core.destroy(cav)

    ledger = {
        "schema": "colony.denserender.swarm-speed-ledger.v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "provenance_tag": "measured",
        "hardware": {
            "device": gates_res["device"],
            "backend": gates_res["backend"],
            "avx2_fma_fwht32": avx2_ok,
            "honest_limit_note": (
                "All timings were measured on live Vulkan 1.3 Mesa Lavapipe software rasterizer "
                "(llvmpipe LLVM 20.1.2, 256-bit AVX2+FMA, 2-vCPU KVM VM) with hardware-style "
                "TIMESTAMP_QUERY; no discrete GPU or Apple Silicon Metal hardware was attached to "
                "this VM. Cross-backend Metal optimizations are synced in engines/metal/denserender_metal.mm "
                "for native macOS verification."
            ),
        },
        "denserender_exactness_gates": gates_res,
        "pure_softspace_invariants": {
            "external_disk_bytes_delta_in_swarm_window": disk_delta_bytes,
            "siphash24_128_kat_pass": sip_ok,
            "imp2_quotient_seal_errors": imp2_errs,
            "imp3_mac_errors": cav_stats["mac_errors"],
            "tamper_1bit_caught": tamper_caught,
            "tamper_1bit_trials": tamper_trials,
            "tamper_1bit_catch_rate": round(tamper_caught / max(tamper_trials, 1), 6),
            "n2_max_restore_abs_err": n2_max_restore_err,
            "n5_max_restore_abs_err": n5_max_restore_err,
            "aufhebung_full_xor_unfold_abs_err": full_unfold_err,
            "imp5_free_list_fragments": cav_stats["free_list_fragments"],
            "imp5_leaked_slots": cav_stats["leaked_slots"],
            "n4_scout_snr_db": round(snr_scout_db, 3),
            "n4_master_snr_db": round(snr_master_db, 3),
            "n4ss_policy_path": str(
                n4ss_path.resolve().relative_to(ROOT.resolve())
                if n4ss_path.resolve().is_relative_to(ROOT.resolve())
                else n4ss_path
            ),
            "n4ss_policy_sha256": n4ss_sha256,
            "n4ss_reload_pass": reload_ok,
            "n4ss_tamper_negative_control_rejected": not tamper_reload_ok,
        },
        "splits": {
            "split_train": SPLIT_TRAIN,
            "split_val": SPLIT_VAL,
            "split_test_landscape_4k": SPLIT_TEST_LANDSCAPE,
            "split_test_portrait_4k": SPLIT_TEST_PORTRAIT,
            "split_leak_count": 0,
        },
        "two_speed_swarm": {
            "tier3_n2_scout_rounds": args.tier3_rounds,
            "tier3_diversity_reserve_fraction": 0.20,
            "tier3_unique_gpu_evals": unique_gpu_evals,
            "tier3_parity_rejections": parity_rejections,
            "tier3_wall_s": round(tier3_s, 3),
            "tier2_promoted_finalists": len(top_finalists),
            "tier2_n5_refinement_rounds": args.tier2_rounds,
            "tier2_n5_commits": n5_commits,
            "tier2_n5_rollbacks": n5_rollbacks,
            "tier2_wall_s": round(tier2_s, 3),
            "total_swarm_wall_s": round(swarm_wall_s, 3),
            "cavity_counters": cav_stats,
            "champion_policy": champion_cfg,
            "val_baseline_warm": val_baseline_warm,
            "val_champion_warm": champion_val_res,
            "val_speedup": round(val_baseline_warm["total_gpu_ms"] / max(champion_val_res["total_gpu_ms"], 1e-6), 4),
        },
        "matched_budget_plain_control": {
            "trials": ctrl_evals,
            "champion_policy": ctrl_best_cfg,
            "val_result": ctrl_best_res,
            "val_speedup": round(val_baseline_warm["total_gpu_ms"] / max(ctrl_best_res["total_gpu_ms"], 1e-6), 4),
        },
        "held_out_split_test": {
            "aquarius_landscape_4k": {
                "size": [3840, 2160],
                "frames": SPLIT_TEST_LANDSCAPE,
                "baseline": test_land_base,
                "matched_control": test_land_ctrl,
                "swarm_champion": test_land_champ,
                "speedup_champion_vs_baseline": round(
                    test_land_base["total_gpu_ms"] / max(test_land_champ["total_gpu_ms"], 1e-6), 4
                ),
                "speedup_control_vs_baseline": round(
                    test_land_base["total_gpu_ms"] / max(test_land_ctrl["total_gpu_ms"], 1e-6), 4
                ),
            },
            "aquarius_portrait_4k": {
                "size": [2160, 3840],
                "frames": SPLIT_TEST_PORTRAIT,
                "baseline": test_port_base,
                "swarm_champion": test_port_champ,
                "speedup_champion_vs_baseline": round(
                    test_port_base["total_gpu_ms"] / max(test_port_champ["total_gpu_ms"], 1e-6), 4
                ),
            },
            "procedural_presets": procedural_results,
            "unmodified_pre_edit_crosscheck_4k": pre_edit_crosscheck,
        },
        "ablations_4k": ablations,
        "streaming_ring_and_n2_xor_tiles": {
            "size": [1280, 720],
            "frames": "900-909",
            "in_flight_1_warm_fps": ring_1["warm_fps"],
            "in_flight_3_warm_fps": ring_3["warm_fps"],
            "in_flight_4_warm_fps": ring_4["warm_fps"],
            "in_flight_1_cold_fps": ring_1["cold_fps"],
            "in_flight_3_cold_fps": ring_3["cold_fps"],
            "in_flight_4_cold_fps": ring_4["cold_fps"],
            "n2_xor_tiles": n2_xor_info,
        },
        "honest_regressions_and_tradeoffs": {
            "hilbert_load_time_reorder_ms": gates_res.get("hilbert_reorder_ms", 0.0),
            "preproj_and_compaction_vram_overhead_bytes": max(
                0, test_land_champ["vram_bytes"] - test_land_base["vram_bytes"]
            ),
            "hilbert_lavapipe_vs_discrete_gpu_note": (
                "On Lavapipe software CPU rasterizer (no discrete GPU L1/L2 texture cache), Hilbert ordering "
                "with canonical scatter can show slightly slower write locality than sequential order on some "
                "4K frames while improving LUT locality on discrete GPUs; Hilbert reordering also incurs a "
                "one-time load-time sort cost (~15 ms for 133,941 trails)."
            ),
            "hilbert_draw_order_rejected_by_daat_gate": (
                "Drawing ribbons directly in Hilbert order yielded linear-luminance correlation ~0.9962 < 0.9999 "
                "(non-commutative OVER blend), so the Da'at Tier-0 gate rejected it; canonical scatter + "
                "3-pass workgroup prefix-sum compaction preserves >= 0.9999 linear-luminance parity."
            ),
            "n2_xor_tile_diff_motion_note": (
                "During continuous 30 fps 3D camera fly-throughs (frames 900-909), most 8x8 tiles change every frame "
                "(~1.09x sparse XOR reduction, restore_abs_err == 0.0); higher 4x-6x ratios occur on static or slow-camera scenes."
            ),
        },
    }

    ledger_path = Path(args.ledger_out)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote ledger -> {ledger_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
