use bytemuck::{Pod, Zeroable};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::f64::consts::PI;
use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

pub const UNITS: u32 = 22500;
pub const MSHIFT: u32 = 16;
pub const MMOD: u32 = UNITS << MSHIFT; // 1,474,560,000
pub const UNITS_PER_FRAME: i64 = 25;
pub const UNITS_PER_TRAIL_STEP: i64 = 30;
pub const UNITS_PER_CH_STEP: i64 = 21;
pub const TR_UNITS: i64 = 3300;
pub const K: usize = 11;
pub const NV: usize = 12;
pub const RING_SEG: usize = 400;
pub const RING_TRAILS: usize = RING_SEG / 10;
pub const R_CORE: f64 = 1.60 / std::f64::consts::SQRT_2;
pub const CORE_TUBE: f64 = 0.0044;
pub const SLEEVE_TUBE: f64 = 0.0155;

pub const U_BSWIRL: usize = 0;
pub const U_BBRIGHT: usize = U_BSWIRL + 132;
pub const U_STAB: usize = U_BBRIGHT + 132;
pub const U_SLABEXT: usize = U_STAB + 84;
pub const U_CAMDIRX: usize = U_SLABEXT + 12;
pub const U_CAMDIRY: usize = U_CAMDIRX + 12;
pub const U_CN: usize = U_CAMDIRY + 12;
pub const U_SN: usize = U_CN + 12;
pub const U_CHFN: usize = U_SN + 12;
pub const U_CHDISP: usize = U_CHFN + 132;
pub const U_CHTX: usize = U_CHDISP + 132;
pub const U_CHTY: usize = U_CHTX + 12;
pub const U_RADT: usize = U_CHTY + 12;
pub const U_LUMT: usize = U_RADT + 11;
pub const U_CHRADT: usize = U_LUMT + 11;
pub const U_CHLUMT: usize = U_CHRADT + 11;
pub const U_SHELLA: usize = U_CHLUMT + 11;
pub const U_HUE: usize = U_SHELLA + 5;
pub const U_OK: usize = U_HUE + 7;
pub const U_SCAL: usize = U_OK + 36;
pub const U_COUNT: usize = U_SCAL + 24;

pub const S_LOOP2: usize = 0;
pub const S_DETAILW: usize = 1;
pub const S_RRING: usize = 2;
pub const S_TINTK: usize = 3;
pub const S_GLINT: usize = 4;
pub const S_CAPPX: usize = 5;
pub const S_TWINA: usize = 6;
pub const S_TWINSC: usize = 7;
pub const S_CAMX: usize = 8;
pub const S_CAMY: usize = 9;
pub const S_CAMZ: usize = 10;
pub const S_GIN: usize = 11;
pub const S_HEROCX: usize = 12;
pub const S_HEROCY: usize = 13;
pub const S_CHLSPAN: usize = 14;
pub const S_CHSSTART: usize = 15;

pub const T_MSTEP: usize = 0;
pub const T_LSTEP: usize = 55;
pub const T_COUNT: usize = 66;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct Particle {
    pub p0: u32,
    pub l0: u32,
    pub meta: u32,
    pub rad: f32,
    pub a: f32,
    pub b: f32,
    pub c: f32,
    pub d: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct TrailPoint {
    pub pos: [f32; 3],
    pub opac: f32,
    pub side: [f32; 3],
    pub col: [f32; 3],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct RenderU {
    pub cam_pos: [f32; 4],
    pub right: [f32; 4],
    pub up: [f32; 4],
    pub fwd: [f32; 4],
    pub p0: [f32; 4],
    pub p1: [f32; 4],
    pub p2: [f32; 4],
    pub lens: [f32; 4],
    pub a_pos: [f32; 4],
    pub a_right: [f32; 4],
    pub a_up: [f32; 4],
    pub a_fwd: [f32; 4],
    pub b_pos: [f32; 4],
    pub b_right: [f32; 4],
    pub b_up: [f32; 4],
    pub b_fwd: [f32; 4],
    pub ring: [f32; 4],
    pub ringp: [f32; 4],
    pub dof: [f32; 4],
    pub tone_c: [f32; 4],  // precomputed (toeMatch, straightMatch, shoulderMatch, invMatchSpan)
    pub opt_cfg: [f32; 4], // (black_skip_thr, n3a_lod_px, stage_flag, flags)
}

#[derive(Copy, Clone, Debug, Default)]
pub struct StageTimings {
    pub materialize_ms: f64,
    pub ground_ring_ms: f64,
    pub lens_gather_ms: f64,
    pub hdr_main_ms: f64,
    pub bloom_ms: f64,
    pub tone_nv12_ms: f64,
    pub total_ms: f64,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct LensState {
    pub trails: i32,
    pub vessels: i32,
    pub glass: i32,
    pub layer: i32,
}

pub struct FrameRenderPack {
    pub lens_state: LensState,
    pub trails_b: bool,
    pub mask_b: i32,
    pub n_glass_b: i32,
    pub any_b: bool,
    pub li: usize,
    pub shell_b: [bool; NV],
    pub chan_bf: [bool; NV],
    pub ru: RenderU,
    pub ru_ring: RenderU,
    pub ru_lens: RenderU,
    pub ru_layer: RenderU,
    pub ru_core: RenderU,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct StageU {
    pub cam_pos: [f32; 4],
    pub right: [f32; 4],
    pub up: [f32; 4],
    pub fwd: [f32; 4],
    pub vessel: [[f32; 4]; 12],
    pub chan_a: [[f32; 4]; 12],
    pub chan_b: [[f32; 4]; 12],
    pub order: [[f32; 4]; 3],
    pub params: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct Camera {
    pub frame: f64,
    pub t: f64,
    pub pos: [f64; 3],
    pub fwd: [f64; 3],
    pub right: [f64; 3],
    pub up: [f64; 3],
    pub lens: f64,
    pub fbw: f64,
    pub fbh: f64,
    pub fstop: f64,
    pub focus: f64,
    pub hero_dist: f64,
}

#[derive(Deserialize)]
struct ConstsJson {
    #[serde(rename = "a17_norm_N")]
    a17_norm_n: f64,
    a17_j_max_flux: f64,
    a17_g1: f64,
    tint_k: f64,
    twin_a: f64,
    twin_c: f64,
    r_ring: f64,
    n_total: usize,
    n_flow: usize,
    n_twins: usize,
    n_channels: usize,
    n_detail: usize,
    shell_a: [f64; 5],
    shell_n_turns: [i64; 5],
    phi_table: [f64; 12],
    harmonic_hue_rad: [f64; 7],
    oklab_m1: [[f64; 3]; 3],
    oklab_m2: [[f64; 3]; 3],
    oklab_m1_inv: [[f64; 3]; 3],
    oklab_m2_inv: [[f64; 3]; 3],
    lattice_modulus: u32,
}

pub struct Consts {
    pub norm_n: f64,
    pub jmax: f64,
    pub g1: f64,
    pub tint_k: f64,
    pub twin_a: f64,
    pub twin_c: f64,
    pub r_ring: f64,
    pub shell_a: [f64; 5],
    pub phi: [f64; 12],
    pub hue: [f64; 7],
    pub ok: [f64; 36],
    pub n_total: usize,
    pub _n_flow: usize,
    pub _n_tw: usize,
    pub _n_ch: usize,
    pub _n_det: usize,
    pub n_turns: [i64; 5],
}

pub fn load_consts(state_dir: &str) -> Consts {
    let raw = std::fs::read_to_string(format!("{}/consts.json", state_dir))
        .expect("failed to read consts.json");
    let j: ConstsJson = serde_json::from_str(&raw).expect("failed to parse consts.json");
    assert_eq!(j.lattice_modulus, MMOD, "lattice modulus mismatch");
    let mut ok = [0.0f64; 36];
    let mats = [j.oklab_m1, j.oklab_m2, j.oklab_m1_inv, j.oklab_m2_inv];
    for m in 0..4 {
        for r in 0..3 {
            for k in 0..3 {
                ok[m * 9 + r * 3 + k] = mats[m][r][k];
            }
        }
    }
    Consts {
        norm_n: j.a17_norm_n,
        jmax: j.a17_j_max_flux,
        g1: j.a17_g1,
        tint_k: j.tint_k,
        twin_a: j.twin_a,
        twin_c: j.twin_c,
        r_ring: j.r_ring,
        shell_a: j.shell_a,
        phi: j.phi_table,
        hue: j.harmonic_hue_rad,
        ok,
        n_total: j.n_total,
        _n_flow: j.n_flow,
        _n_tw: j.n_twins,
        _n_ch: j.n_channels,
        _n_det: j.n_detail,
        n_turns: j.shell_n_turns,
    }
}

#[inline]
pub fn smooth01(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
pub fn posmod(a: i64, m: i64) -> i64 {
    let r = a % m;
    if r < 0 { r + m } else { r }
}

#[inline]
fn sin_h(h: i64, u: i64) -> f64 {
    (2.0 * PI * posmod(h * (u - TR_UNITS), UNITS as i64) as f64 / UNITS as f64).sin()
}

#[inline]
fn cos_h(h: i64, u: i64) -> f64 {
    (2.0 * PI * posmod(h * (u - TR_UNITS), UNITS as i64) as f64 / UNITS as f64).cos()
}

pub struct RingModes {
    pub cosjm: [[f64; 7]; 12],
    pub dcos: [[f64; 7]; 12],
    pub wm: [f64; 7],
    pub h: [i64; 7],
    pub norm_n: f64,
    pub jmax: f64,
    pub g1: f64,
}

impl RingModes {
    pub fn new(c: &Consts) -> Self {
        let mut h = [0i64; 7];
        let mut wm = [0.0f64; 7];
        for m in 0..7 {
            h[m] = (2 * m + 1) as i64;
            wm[m] = 1.0 / ((h[m] as f64) * (h[m] as f64));
        }
        let mut cosjm = [[0.0f64; 7]; 12];
        for (j, row) in cosjm.iter_mut().enumerate() {
            for (m, cell) in row.iter_mut().enumerate() {
                *cell = (2.0 * PI * (((j as i64 - 10) * (m as i64)) as f64) / 12.0).cos();
            }
        }
        let mut dcos = [[0.0f64; 7]; 12];
        for j in 0..12 {
            for m in 0..7 {
                dcos[j][m] = cosjm[j][m] - cosjm[(j + 1) % 12][m];
            }
        }
        Self { cosjm, dcos, wm, h, norm_n: c.norm_n, jmax: c.jmax, g1: c.g1 }
    }

    pub fn q(&self, u: i64) -> [f64; 12] {
        let mut sm = [0.0f64; 7];
        for m in 0..7 {
            sm[m] = self.wm[m] * sin_h(self.h[m], u);
        }
        let mut out = [0.0f64; 12];
        for j in 0..12 {
            let mut s = 0.0;
            for m in 0..7 {
                s += self.cosjm[j][m] * sm[m];
            }
            out[j] = s / self.norm_n;
        }
        out
    }

    pub fn flux(&self, u: i64) -> [f64; 12] {
        let qv = self.q(u);
        let mut out = [0.0f64; 12];
        for j in 0..12 {
            out[j] = self.g1 * (qv[j] - qv[(j + 1) % 12]);
        }
        out
    }

    pub fn flux_integral(&self, u: i64) -> [f64; 12] {
        let w0 = 2.0 * PI / 30.0;
        let mut cm = [0.0f64; 7];
        for m in 0..7 {
            cm[m] = (self.wm[m] / (self.h[m] as f64 * w0)) * cos_h(self.h[m], u);
        }
        let mut out = [0.0f64; 12];
        for j in 0..12 {
            let mut s = 0.0;
            for m in 0..7 {
                s += self.dcos[j][m] * cm[m];
            }
            out[j] = -(self.g1 / self.norm_n) * s;
        }
        out
    }
}

#[derive(Clone)]
pub struct Args {
    pub mode: String,
    pub state: String,
    pub cut: String,
    pub out: String,
    pub movie: String,
    pub codec: String,
    pub receipt: String,
    pub width: u32,
    pub height: u32,
    pub frames: Vec<usize>,
    pub repeat: usize,
    pub bitrate_mbps: u32,
    pub digest: bool,
    pub stage: bool,
    pub png: bool,
    pub nv12: bool,
    pub null_encode: bool,
    pub in_flight: usize,
    pub nvenc_preset: String,
    pub start_at_epoch: f64,
    pub exposure: f32,
    pub gain: f32,
    pub bloom: f32,
    pub bloom_thr: f32,
    pub sat: f32,
    pub vignette: f32,
    pub slope: f32,
    pub grain: f32,
    pub glass_lit: f32,
    pub ground_gain: f32,
    pub shutter: f32,
    pub soft: f32,
    pub lens_on: f32,
    pub lens_scale: f32,
    pub lens_quarter: f32,
    pub lens_kernel: f32,
    pub lens_round: f32,
    pub kernel_cap: f32,
    pub resolve: f32,
    pub shutter_samples: f32,
    pub bloom_w: [f32; 9],
    // Softspace + Softerspace acceleration levers (all independently toggleable for ablations)
    pub hilbert: bool,
    pub hilbert_stride: u32,
    pub draw_order_hilbert: bool,
    pub n3a_cull: bool,
    pub cull_margin: f32,
    pub n3a_lod_px: f32,
    pub workgroup_bin: bool,
    pub tile_size: u32,
    pub mat_wg: u32,
    pub nv12_wg: u32,
    pub fuse_post: bool,
    pub gpu_rings: bool,
    pub black_skip: f32,
    pub n2_xor_tiles: bool,
    pub verify_pack: bool,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            mode: String::new(),
            state: "state".into(),
            cut: "landscape".into(),
            out: "out".into(),
            movie: String::new(),
            codec: "hevc".into(),
            receipt: String::new(),
            width: 3840,
            height: 2160,
            frames: Vec::new(),
            repeat: 1,
            bitrate_mbps: 11,
            digest: false,
            stage: true,
            png: true,
            nv12: true,
            null_encode: false,
            in_flight: 3,
            nvenc_preset: "p4".into(),
            start_at_epoch: 0.0,
            exposure: 0.9013,
            gain: 1.72,
            bloom: 0.06,
            bloom_thr: 2.6,
            sat: 0.84,
            vignette: 0.28,
            slope: 0.82,
            grain: 0.0,
            glass_lit: 0.0,
            ground_gain: 1.0,
            shutter: 0.45,
            soft: 0.58,
            lens_on: 1.0,
            lens_scale: 1.0,
            lens_quarter: 11.0,
            lens_kernel: 1.0,
            lens_round: 1.0,
            kernel_cap: 96.0,
            resolve: 1.0,
            shutter_samples: 4.0,
            bloom_w: [0.0, 0.0, 0.3465, 0.069, 0.069, 0.1176, 0.0, 0.066, 0.127],
            hilbert: true,
            hilbert_stride: 32,
            draw_order_hilbert: false,
            n3a_cull: true,
            cull_margin: 1.12,
            n3a_lod_px: 0.0,
            workgroup_bin: true,
            tile_size: 16,
            mat_wg: 64,
            nv12_wg: 16,
            fuse_post: true,
            gpu_rings: true,
            black_skip: 1e-5,
            n2_xor_tiles: false,
            verify_pack: true,
        }
    }
}

pub fn parse_args() -> Args {
    let raw: Vec<String> = std::env::args().collect();
    if raw.len() < 2 {
        eprintln!("usage: denserender_wgpu gates|points|frames|film|lens|eval-server [options]");
        std::process::exit(2);
    }
    let mut a = Args { mode: raw[1].clone(), ..Args::default() };
    let mut i = 2;
    while i < raw.len() {
        let k = raw[i].as_str();
        let next = |idx: &mut usize| -> String {
            *idx += 1;
            if *idx >= raw.len() {
                eprintln!("missing value for {}", k);
                std::process::exit(2);
            }
            raw[*idx].clone()
        };
        match k {
            "--state" => a.state = next(&mut i),
            "--cut" => a.cut = next(&mut i),
            "--out" => a.out = next(&mut i),
            "--movie" => a.movie = next(&mut i),
            "--codec" => a.codec = next(&mut i),
            "--receipt" => a.receipt = next(&mut i),
            "--bitrate" => a.bitrate_mbps = next(&mut i).parse().unwrap(),
            "--digest" => a.digest = next(&mut i).parse::<i32>().unwrap() != 0,
            "--stage" => a.stage = next(&mut i).parse::<i32>().unwrap() != 0,
            "--png" => a.png = next(&mut i).parse::<i32>().unwrap() != 0,
            "--nv12" => a.nv12 = next(&mut i).parse::<i32>().unwrap() != 0,
            "--null-encode" => a.null_encode = next(&mut i).parse::<i32>().unwrap() != 0,
            "--in-flight" => a.in_flight = next(&mut i).parse::<usize>().unwrap().max(1),
            "--preset" => a.nvenc_preset = next(&mut i),
            "--start-at-epoch" => a.start_at_epoch = next(&mut i).parse().unwrap(),
            "--size" => {
                let v = next(&mut i);
                let parts: Vec<&str> = v.split('x').collect();
                a.width = parts[0].parse().unwrap();
                a.height = parts[1].parse().unwrap();
            }
            "--repeat" => a.repeat = next(&mut i).parse().unwrap(),
            "--exposure" => a.exposure = next(&mut i).parse().unwrap(),
            "--gain" => a.gain = next(&mut i).parse().unwrap(),
            "--bloom" => a.bloom = next(&mut i).parse().unwrap(),
            "--bloom-thr" => a.bloom_thr = next(&mut i).parse().unwrap(),
            "--sat" => a.sat = next(&mut i).parse().unwrap(),
            "--vignette" => a.vignette = next(&mut i).parse().unwrap(),
            "--slope" => a.slope = next(&mut i).parse().unwrap(),
            "--grain" => a.grain = next(&mut i).parse().unwrap(),
            "--glass-lit" => a.glass_lit = next(&mut i).parse().unwrap(),
            "--shutter" => a.shutter = next(&mut i).parse().unwrap(),
            "--soft" => a.soft = next(&mut i).parse().unwrap(),
            "--lens" => a.lens_on = next(&mut i).parse().unwrap(),
            "--lens-scale" => a.lens_scale = next(&mut i).parse().unwrap(),
            "--lens-quarter" => a.lens_quarter = next(&mut i).parse().unwrap(),
            "--lens-kernel" => a.lens_kernel = next(&mut i).parse().unwrap(),
            "--lens-round" => a.lens_round = next(&mut i).parse().unwrap(),
            "--resolve" => a.resolve = next(&mut i).parse().unwrap(),
            "--shutter-samples" => a.shutter_samples = next(&mut i).parse().unwrap(),
            "--kernel-cap" => a.kernel_cap = next(&mut i).parse().unwrap(),
            "--ground" => a.ground_gain = next(&mut i).parse().unwrap(),
            "--hilbert" => a.hilbert = next(&mut i).parse::<i32>().unwrap() != 0,
            "--hilbert-stride" => a.hilbert_stride = next(&mut i).parse::<u32>().unwrap().clamp(1, 64),
            "--draw-order" => a.draw_order_hilbert = next(&mut i) != "canonical",
            "--n3a-cull" => a.n3a_cull = next(&mut i).parse::<i32>().unwrap() != 0,
            "--cull-margin" => a.cull_margin = next(&mut i).parse().unwrap(),
            "--n3a-lod-px" => a.n3a_lod_px = next(&mut i).parse().unwrap(),
            "--workgroup-bin" => a.workgroup_bin = next(&mut i).parse::<i32>().unwrap() != 0,
            "--tile-size" => a.tile_size = next(&mut i).parse::<u32>().unwrap(),
            "--mat-wg" => a.mat_wg = next(&mut i).parse::<u32>().unwrap(),
            "--nv12-wg" => a.nv12_wg = next(&mut i).parse::<u32>().unwrap(),
            "--fuse-post" => a.fuse_post = next(&mut i).parse::<i32>().unwrap() != 0,
            "--gpu-rings" => a.gpu_rings = next(&mut i).parse::<i32>().unwrap() != 0,
            "--black-skip" => a.black_skip = next(&mut i).parse().unwrap(),
            "--n2-xor-tiles" => a.n2_xor_tiles = next(&mut i).parse::<i32>().unwrap() != 0,
            "--verify-pack" => a.verify_pack = next(&mut i).parse::<i32>().unwrap() != 0,
            "--baseline-mode" => {
                if next(&mut i).parse::<i32>().unwrap() != 0 {
                    a.hilbert = false;
                    a.draw_order_hilbert = false;
                    a.n3a_cull = false;
                    a.workgroup_bin = false;
                    a.fuse_post = false;
                    a.gpu_rings = false;
                    a.black_skip = 0.0;
                    a.n2_xor_tiles = false;
                }
            }
            "--bloom-w" => {
                let v = next(&mut i);
                for (bi, s) in v.split(',').take(9).enumerate() {
                    a.bloom_w[bi] = s.parse().unwrap();
                }
            }
            "--frames" => {
                let v = next(&mut i);
                if v.contains('-') && !v.contains(',') {
                    let p: Vec<&str> = v.split('-').collect();
                    let lo: usize = p[0].parse().unwrap();
                    let hi: usize = p[1].parse().unwrap();
                    for f in lo..=hi {
                        a.frames.push(f);
                    }
                } else {
                    for s in v.split(',') {
                        a.frames.push(s.parse().unwrap());
                    }
                }
            }
            _ => {
                eprintln!("unknown option {}", k);
                std::process::exit(2);
            }
        }
        i += 1;
    }
    if a.frames.is_empty() {
        a.frames.push(0);
    }
    if a.cut == "portrait" && a.width > a.height {
        std::mem::swap(&mut a.width, &mut a.height);
    }
    a
}

pub fn fill_frame(c: &Consts, rm: &RingModes, cam: &Camera, frame: usize, u_out: &mut [f32], t_out: &mut [u32]) {
    let u = UNITS_PER_FRAME * frame as i64;
    for k in 0..K {
        let uk = u - UNITS_PER_TRAIL_STEP * (10 - k as i64);
        let tk = posmod(uk, UNITS as i64);
        for s in 0..5 {
            t_out[T_MSTEP + s * 11 + k] = (((c.n_turns[s] * tk) % UNITS as i64) as u32) << MSHIFT;
        }
        t_out[T_LSTEP + k] = (((6 * tk) % UNITS as i64) as u32) << MSHIFT;
        let qv = rm.q(uk);
        for j in 0..12 {
            u_out[U_BSWIRL + j * 11 + k] = (0.15 * qv[j]) as f32;
            u_out[U_BBRIGHT + j * 11 + k] = (1.0 + 0.16 * qv[j]) as f32;
        }
        let sf = k as f64 / 10.0;
        u_out[U_RADT + k] = (0.18 + 0.82 * sf.powf(1.25) * (1.0 - 0.16 * sf.powf(6.0))) as f32;
        u_out[U_LUMT + k] = (0.04 + 0.96 * sf.powf(1.85)) as f32;
        u_out[U_CHRADT + k] = (0.20 + 0.80 * sf.powf(1.25)) as f32;
        u_out[U_CHLUMT + k] = (0.08 + 0.92 * sf * sf) as f32;
        let uc = u - UNITS_PER_CH_STEP * (10 - k as i64);
        let fl = rm.flux(uc);
        let fi = rm.flux_integral(uc);
        let jm = rm.jmax.max(1e-12);
        for j in 0..12 {
            u_out[U_CHFN + j * 11 + k] = (fl[j] / jm) as f32;
            u_out[U_CHDISP + j * 11 + k] = ((1.85 / jm) * fi[j]) as f32;
        }
    }
    for j in 0..12 {
        for m in 0..7 {
            u_out[U_STAB + j * 7 + m] = (rm.cosjm[j][m] * sin_h(rm.h[m], u)).abs() as f32;
        }
    }
    let mut cx = [0.0f64; 12];
    let mut cy = [0.0f64; 12];
    for j in 0..12 {
        let cn = c.phi[j].cos();
        let sn = c.phi[j].sin();
        cx[j] = c.r_ring * cn;
        cy[j] = c.r_ring * sn;
        u_out[U_CN + j] = cn as f32;
        u_out[U_SN + j] = sn as f32;
        let vx = cam.pos[0] - cx[j];
        let vy = cam.pos[1] - cy[j];
        let d = (vx * vx + vy * vy).sqrt();
        u_out[U_CAMDIRX + j] = (vx / (d + 1e-12)) as f32;
        u_out[U_CAMDIRY + j] = (vy / (d + 1e-12)) as f32;
        u_out[U_SLABEXT + j] = smooth01(0.8, 2.5, d) as f32;
    }
    let mut lcc = 0.0;
    for j in 0..12 {
        let j1 = (j + 1) % 12;
        let dx = cx[j1] - cx[j];
        let dy = cy[j1] - cy[j];
        let l = (dx * dx + dy * dy).sqrt();
        if j == 0 {
            lcc = l;
        }
        u_out[U_CHTX + j] = (dx / l) as f32;
        u_out[U_CHTY + j] = (dy / l) as f32;
    }
    for s in 0..5 {
        u_out[U_SHELLA + s] = c.shell_a[s] as f32;
    }
    for m in 0..7 {
        u_out[U_HUE + m] = c.hue[m] as f32;
    }
    for i in 0..36 {
        u_out[U_OK + i] = c.ok[i] as f32;
    }
    let s = &mut u_out[U_SCAL..U_SCAL + 24];
    let loop2 = 2.0 * (2.0 * PI * posmod(u, UNITS as i64) as f64 / UNITS as f64);
    s[S_LOOP2] = (loop2 % (2.0 * PI)) as f32;
    let dw = smooth01(1.80, 1.00, cam.hero_dist);
    s[S_DETAILW] = dw as f32;
    s[S_GIN] = dw as f32;
    s[S_RRING] = c.r_ring as f32;
    s[S_TINTK] = c.tint_k as f32;
    let tsec = frame as f64 / 30.0;
    let dt = ((tsec - 4.4 + 7.5).rem_euclid(15.0)) - 7.5;
    s[S_GLINT] = (1.0 + 0.25 * (-0.5 * (dt / 0.35) * (dt / 0.35)).exp()) as f32;
    s[S_CAPPX] = if (857..=1755).contains(&frame) { 5.0 } else { 0.0 };
    s[S_TWINA] = c.twin_a as f32;
    s[S_TWINSC] = c.twin_c.sqrt() as f32;
    s[S_CAMX] = cam.pos[0] as f32;
    s[S_CAMY] = cam.pos[1] as f32;
    s[S_CAMZ] = cam.pos[2] as f32;
    s[S_HEROCX] = cx[10] as f32;
    s[S_HEROCY] = cy[10] as f32;
    let sstart = 1.60 + 0.03;
    let send = lcc - (1.60 + 0.03);
    s[S_CHSSTART] = sstart as f32;
    s[S_CHLSPAN] = (send - sstart) as f32;
}

pub fn fill_rings(c: &Consts, cam: &Camera, out: &mut [TrailPoint], half_width: f64, col: [f32; 3]) {
    for j in 0..NV {
        let cx = c.r_ring * c.phi[j].cos();
        let cy = c.r_ring * c.phi[j].sin();
        for m in 0..RING_TRAILS {
            for k in 0..K {
                let s_ang = 2.0 * PI * ((m * 10 + k) % RING_SEG) as f64 / RING_SEG as f64;
                let px = cx + R_CORE * s_ang.cos();
                let py = cy + R_CORE * s_ang.sin();
                let pz = 0.0;
                let tx = -s_ang.sin();
                let ty = s_ang.cos();
                let tz = 0.0;
                let vx = cam.pos[0] - px;
                let vy = cam.pos[1] - py;
                let vz = cam.pos[2] - pz;
                let sx = ty * vz - tz * vy;
                let sy = tz * vx - tx * vz;
                let sz = tx * vy - ty * vx;
                let sl = (sx * sx + sy * sy + sz * sz).sqrt() + 1e-12;
                out[(j * RING_TRAILS + m) * K + k] = TrailPoint {
                    pos: [px as f32, py as f32, pz as f32],
                    opac: 1.0,
                    side: [
                        (sx / sl * half_width) as f32,
                        (sy / sl * half_width) as f32,
                        (sz / sl * half_width) as f32,
                    ],
                    col,
                };
            }
        }
    }
}

pub fn fill_stage(
    c: &Consts,
    rm: &RingModes,
    cam: &Camera,
    frame: usize,
    a: &Args,
    shell_b: &[bool; NV],
    chan_bf: &[bool; NV],
) -> StageU {
    let u = UNITS_PER_FRAME * frame as i64;
    let thx = (cam.fbw * 0.5) / cam.lens;
    let thy = (cam.fbh * 0.5) / cam.lens;
    let qv = rm.q(u);
    let fl = rm.flux(u);
    let tsec = frame as f64 / 30.0;
    let dt = ((tsec - 4.4 + 7.5).rem_euclid(15.0)) - 7.5;
    let glint = 1.0 + 0.25 * (-0.5 * (dt / 0.35) * (dt / 0.35)).exp();
    let mut cx = [0.0f64; 12];
    let mut cy = [0.0f64; 12];
    let mut dist = [0.0f64; 12];
    let mut vessel = [[0.0f32; 4]; 12];
    for j in 0..12 {
        cx[j] = c.r_ring * c.phi[j].cos();
        cy[j] = c.r_ring * c.phi[j].sin();
        vessel[j] = [cx[j] as f32, cy[j] as f32, 0.0, (26.0 * (1.0 + 0.16 * qv[j])) as f32];
        let dx = cam.pos[0] - cx[j];
        let dy = cam.pos[1] - cy[j];
        let dz = cam.pos[2];
        dist[j] = (dx * dx + dy * dy + dz * dz).sqrt();
    }
    let mut chan_a = [[0.0f32; 4]; 12];
    let mut chan_b = [[0.0f32; 4]; 12];
    let jmax = rm.jmax.max(1e-12);
    for j in 0..12 {
        let j1 = (j + 1) % 12;
        let jn = fl[j] / jmax;
        let jm = jn.abs();
        let (inten, code) = if jm > 0.10 || glint > 1.02 {
            let code = if jm <= 0.10 { 0.0 } else if jn >= 0.0 { 1.0 } else { 2.0 };
            ((2.0 + 24.0 * jm.powf(1.35)) * glint, code)
        } else {
            (0.0, 0.0)
        };
        chan_a[j] = [(0.5 * (cx[j] + cx[j1])) as f32, (0.5 * (cy[j] + cy[j1])) as f32, inten as f32, code as f32];
        let dx = cx[j1] - cx[j];
        let dy = cy[j1] - cy[j];
        let l = (dx * dx + dy * dy).sqrt();
        chan_b[j] = [
            (dx / l) as f32,
            (dy / l) as f32,
            if shell_b[j] { 1.0 } else { 0.0 },
            if chan_bf[j] { 1.0 } else { 0.0 },
        ];
    }
    let mut idx = [0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    idx.sort_by(|&x, &y| dist[y].partial_cmp(&dist[x]).unwrap());
    let mut order = [[0.0f32; 4]; 3];
    for i in 0..12 {
        order[i >> 2][i & 3] = idx[i] as f32;
    }
    StageU {
        cam_pos: [cam.pos[0] as f32, cam.pos[1] as f32, cam.pos[2] as f32, 0.0],
        right: [cam.right[0] as f32, cam.right[1] as f32, cam.right[2] as f32, thx as f32],
        up: [cam.up[0] as f32, cam.up[1] as f32, cam.up[2] as f32, thy as f32],
        fwd: [cam.fwd[0] as f32, cam.fwd[1] as f32, cam.fwd[2] as f32, 0.0],
        vessel,
        chan_a,
        chan_b,
        order,
        params: [-1.30, a.glass_lit, a.ground_gain, 1.0],
    }
}

pub fn build_render_u(c: &Consts, cams: &[Camera], f: usize, a: &Args) -> FrameRenderPack {
    let cam = &cams[f];
    let thx = (cam.fbw * 0.5) / cam.lens;
    let thy = (cam.fbh * 0.5) / cam.lens;
    let cp = &cams[if f > 0 { f - 1 } else { (cams.len() - 1).min(1799) }];
    let cn = &cams[if f + 1 < cams.len() { f + 1 } else { 1 }];
    let h = 0.5 * a.shutter as f64;
    let mix_cam = |o: &Camera| -> ([f32; 4], [f32; 4], [f32; 4], [f32; 4]) {
        let mut pp = [0.0f64; 3];
        let mut ff = [0.0f64; 3];
        let mut rr = [0.0f64; 3];
        let mut uu = [0.0f64; 3];
        let (mut lf, mut lr, mut lu) = (0.0, 0.0, 0.0);
        for i in 0..3 {
            pp[i] = cam.pos[i] + h * (o.pos[i] - cam.pos[i]);
            ff[i] = cam.fwd[i] + h * (o.fwd[i] - cam.fwd[i]);
            lf += ff[i] * ff[i];
            rr[i] = cam.right[i] + h * (o.right[i] - cam.right[i]);
            lr += rr[i] * rr[i];
            uu[i] = cam.up[i] + h * (o.up[i] - cam.up[i]);
            lu += uu[i] * uu[i];
        }
        lf = lf.sqrt();
        lr = lr.sqrt();
        lu = lu.sqrt();
        (
            [pp[0] as f32, pp[1] as f32, pp[2] as f32, 0.0],
            [(rr[0] / lr) as f32, (rr[1] / lr) as f32, (rr[2] / lr) as f32, (1.0 / thx) as f32],
            [(uu[0] / lu) as f32, (uu[1] / lu) as f32, (uu[2] / lu) as f32, (1.0 / thy) as f32],
            [(ff[0] / lf) as f32, (ff[1] / lf) as f32, (ff[2] / lf) as f32, 0.0],
        )
    };
    let (a_pos, a_right, a_up, a_fwd) = mix_cam(cp);
    let (b_pos, b_right, b_up, b_fwd) = mix_cam(cn);

    // Unreal's lens rule (r.Translucency.AutoBeforeDOF, default 0.5) in exact double precision
    let z_ground: f64 = -1.30;
    let fm = cam.lens / 1000.0;
    let coc_k = (a.lens_scale as f64) * fm * fm / (cam.fstop * (cam.focus - fm)) / (cam.fbw / 1000.0) * (a.width as f64);
    let ground_coc = |qx: f64, qy: f64| -> f64 {
        let dz = cam.fwd[2] + cam.right[2] * qx * thx + cam.up[2] * qy * thy;
        let hg = z_ground - cam.pos[2];
        let zg = if dz < -1e-6 && hg < 0.0 { hg / dz } else { 1e9 };
        coc_k * (zg - cam.focus).abs() / zg
    };
    let mut trails_b = false;
    let mut shell_b = [false; NV];
    let mut chan_bf = [false; NV];
    let mut mask_b: i32 = 0;
    let mut n_glass_b: i32 = 0;
    let mut m_b: i32 = 2;
    if a.lens_on > 0.5 {
        let lim = 2.0 * cam.focus;
        let depth = |x: f64, y: f64, z: f64| -> f64 {
            (x - cam.pos[0]) * cam.fwd[0] + (y - cam.pos[1]) * cam.fwd[1] + (z - cam.pos[2]) * cam.fwd[2]
        };
        trails_b = depth(0.00334, 0.00032, 0.0) > lim;
        if a.stage {
            for j in 0..NV {
                let j1 = (j + 1) % NV;
                let x0 = c.r_ring * c.phi[j].cos();
                let y0 = c.r_ring * c.phi[j].sin();
                let x1 = c.r_ring * c.phi[j1].cos();
                let y1 = c.r_ring * c.phi[j1].sin();
                if depth(x0, y0, 0.0) > lim {
                    shell_b[j] = true;
                    mask_b |= 1 << j;
                    n_glass_b += 1;
                }
                if depth(0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.0) > lim {
                    chan_bf[j] = true;
                    n_glass_b += 1;
                }
            }
        }
        let mut coc_min: f64 = 1e9;
        for iy in 0..=32 {
            for ix in -1..=1 {
                coc_min = coc_min.min(ground_coc(ix as f64, -1.0 + iy as f64 / 16.0));
            }
        }
        m_b = if coc_min >= a.lens_quarter as f64 { 4 } else { 2 };
    }
    let any_b = trails_b || mask_b != 0 || n_glass_b != 0;
    let li = if m_b == 4 { 1 } else { 0 };
    let lens_state = LensState {
        trails: if trails_b { 1 } else { 0 },
        vessels: mask_b,
        glass: n_glass_b,
        layer: if any_b { m_b } else { 0 },
    };
    let layer_up: f64 = if m_b == 4 { 2.75 } else { 0.75 };
    let layer_var: f64 = (a.lens_kernel as f64) * ((m_b * m_b - 1) as f64) / 12.0;
    let layer_sig: f32 = ((a.soft as f64) * (a.soft as f64) + layer_var).sqrt() as f32;

    let slope_d = a.slope as f64;
    let toe_scale: f64 = 1.0 - 0.55;
    let bt: f64 = 0.18 / toe_scale - 1.0;
    let toe_match = 0.18f64.log10() - 0.5 * ((1.0 + bt) / (1.0 - bt)).ln() * (toe_scale / slope_d);
    let straight_match = (1.0 - 0.55) / slope_d - toe_match;
    let shoulder_match = 0.26 / slope_d - straight_match;
    let inv_match_span = 1.0 / (shoulder_match - toe_match);

    let ru = RenderU {
        cam_pos: [cam.pos[0] as f32, cam.pos[1] as f32, cam.pos[2] as f32, 0.0],
        right: [cam.right[0] as f32, cam.right[1] as f32, cam.right[2] as f32, (1.0 / thx) as f32],
        up: [cam.up[0] as f32, cam.up[1] as f32, cam.up[2] as f32, (1.0 / thy) as f32],
        fwd: [cam.fwd[0] as f32, cam.fwd[1] as f32, cam.fwd[2] as f32, (a.width as f64 / (2.0 * thx)) as f32],
        p0: [a.gain, a.exposure, 0.02, 400.0],
        p1: [a.bloom, a.bloom_thr, a.sat, a.vignette],
        p2: [a.slope, a.width as f32, a.height as f32, a.grain],
        lens: [0.0, cam.focus as f32, a.soft, a.kernel_cap],
        a_pos, a_right, a_up, a_fwd,
        b_pos, b_right, b_up, b_fwd,
        ring: [76.0, 76.0 * 0.93, 76.0 * 0.78, a.resolve],
        ringp: [a.shutter_samples, (CORE_TUBE / SLEEVE_TUBE) as f32, 4095.0, RING_TRAILS as f32],
        dof: [
            coc_k as f32,
            z_ground as f32,
            m_b as f32,
            (16.0 * (layer_var + layer_up - a.lens_round as f64)) as f32,
        ],
        tone_c: [
            toe_match as f32,
            straight_match as f32,
            shoulder_match as f32,
            inv_match_span as f32,
        ],
        opt_cfg: [
            a.black_skip,
            a.n3a_lod_px,
            if a.stage { 1.0 } else { 0.0 },
            if a.n3a_cull { 1.0 } else { 0.0 },
        ],
    };
    let mut ru_ring = ru;
    ru_ring.p0[0] = 1.0;
    ru_ring.ringp[2] = (4095 & !mask_b) as f32;
    ru_ring.dof[0] = 0.0;

    let mut ru_lens = ru;
    ru_lens.p0[0] = 1.0;
    ru_lens.ringp[2] = mask_b as f32;
    ru_lens.lens[2] = layer_sig;
    ru_lens.dof[0] = 0.0;

    let mut ru_layer = ru;
    ru_layer.lens[2] = layer_sig;

    let mut ru_core = ru;
    ru_core.p0[0] = 1.0;
    ru_core.ringp[2] = mask_b as f32;

    FrameRenderPack {
        lens_state,
        trails_b,
        mask_b,
        n_glass_b,
        any_b,
        li,
        shell_b,
        chan_bf,
        ru,
        ru_ring,
        ru_lens,
        ru_layer,
        ru_core,
    }
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut s = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut s, "{:02x}", b);
    }
    s
}

pub fn write_png_from_bgra(path: &str, bgra: &[u8], w: u32, h: u32) {
    if let Some(parent) = Path::new(path).parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let f = File::create(path).expect("create png");
    let wtr = BufWriter::new(f);
    let mut enc = png::Encoder::new(wtr, w, h);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.set_compression(png::Compression::Fast);
    let mut writer = enc.write_header().expect("png header");
    let mut rgb = vec![0u8; (w as usize) * (h as usize) * 3];
    for i in 0..(w as usize * h as usize) {
        rgb[i * 3] = bgra[i * 4 + 2];
        rgb[i * 3 + 1] = bgra[i * 4 + 1];
        rgb[i * 3 + 2] = bgra[i * 4];
    }
    writer.write_image_data(&rgb).expect("png data");
}
