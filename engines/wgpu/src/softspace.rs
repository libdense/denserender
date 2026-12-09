use crate::state::{Camera, Consts, Particle, NV};
use std::f64::consts::PI;

// ============================================================================
// 1. SipHash-2-4-128 Boundary Authentication (exact parity with frac_crypto128.h)
// ============================================================================

#[inline]
fn rotl64(x: u64, b: u32) -> u64 {
    x.rotate_left(b)
}

#[inline]
fn sipround(v0: &mut u64, v1: &mut u64, v2: &mut u64, v3: &mut u64) {
    *v0 = v0.wrapping_add(*v1);
    *v1 = rotl64(*v1, 13);
    *v1 ^= *v0;
    *v0 = rotl64(*v0, 32);
    *v2 = v2.wrapping_add(*v3);
    *v3 = rotl64(*v3, 16);
    *v3 ^= *v2;
    *v0 = v0.wrapping_add(*v3);
    *v3 = rotl64(*v3, 21);
    *v3 ^= *v0;
    *v2 = v2.wrapping_add(*v1);
    *v1 = rotl64(*v1, 17);
    *v1 ^= *v2;
    *v2 = rotl64(*v2, 32);
}

pub fn siphash24_128(key: &[u8; 16], data: &[u8]) -> [u8; 16] {
    let k0 = u64::from_le_bytes(key[0..8].try_into().unwrap());
    let k1 = u64::from_le_bytes(key[8..16].try_into().unwrap());
    let mut v0 = 0x736f6d6570736575u64 ^ k0;
    let mut v1 = 0x646f72616e646f6du64 ^ k1 ^ 0xeeu64;
    let mut v2 = 0x6c7967656e657261u64 ^ k0;
    let mut v3 = 0x7465646279746573u64 ^ k1;

    let n_blocks = data.len() / 8;
    for i in 0..n_blocks {
        let m = u64::from_le_bytes(data[i * 8..i * 8 + 8].try_into().unwrap());
        v3 ^= m;
        sipround(&mut v0, &mut v1, &mut v2, &mut v3);
        sipround(&mut v0, &mut v1, &mut v2, &mut v3);
        v0 ^= m;
    }

    let rem = &data[n_blocks * 8..];
    let mut b = ((data.len() as u64) & 0xff) << 56;
    for (idx, &byte) in rem.iter().enumerate() {
        b |= (byte as u64) << (idx * 8);
    }

    v3 ^= b;
    sipround(&mut v0, &mut v1, &mut v2, &mut v3);
    sipround(&mut v0, &mut v1, &mut v2, &mut v3);
    v0 ^= b;

    v2 ^= 0xeeu64;
    for _ in 0..4 {
        sipround(&mut v0, &mut v1, &mut v2, &mut v3);
    }
    let h0 = v0 ^ v1 ^ v2 ^ v3;

    v1 ^= 0xddu64;
    for _ in 0..4 {
        sipround(&mut v0, &mut v1, &mut v2, &mut v3);
    }
    let h1 = v0 ^ v1 ^ v2 ^ v3;

    let mut out = [0u8; 16];
    out[0..8].copy_from_slice(&h0.to_le_bytes());
    out[8..16].copy_from_slice(&h1.to_le_bytes());
    out
}

pub fn ct_eq16(a: &[u8; 16], b: &[u8; 16]) -> bool {
    let mut diff = 0u8;
    for i in 0..16 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

/// Official Aumasson-Bernstein SipHash-2-4-128 Known-Answer Test (len=0 and len=15).
pub fn siphash24_128_selftest() -> bool {
    let key: [u8; 16] = [
        0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
        0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f,
    ];
    let in15: [u8; 15] = [
        0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
        0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e,
    ];
    let exp0: [u8; 16] = [
        0xa3, 0x81, 0x7f, 0x04, 0xba, 0x25, 0xa8, 0xe6,
        0x6d, 0xf6, 0x72, 0x14, 0xc7, 0x55, 0x02, 0x93,
    ];
    let exp15: [u8; 16] = [
        0x54, 0x93, 0xe9, 0x99, 0x33, 0xb0, 0xa8, 0x11,
        0x7e, 0x08, 0xec, 0x0f, 0x97, 0xcf, 0xc3, 0xd9,
    ];
    let got0 = siphash24_128(&key, &[]);
    let got15 = siphash24_128(&key, &in15);
    ct_eq16(&got0, &exp0) && ct_eq16(&got15, &exp15)
}

pub fn hex16(b: &[u8; 16]) -> String {
    let mut s = String::with_capacity(32);
    for &byte in b {
        use std::fmt::Write;
        let _ = write!(&mut s, "{:02x}", byte);
    }
    s
}

/// Keyed 4-round ARX MAC32 matching `frac_n4_slab.h` / IMP-3.
#[inline]
#[allow(dead_code)]
pub fn mac32_keyed(m0: u32, m1: u32, m2: u32, gidx: u32, key: u32) -> u32 {
    let mut a = m0 ^ key.wrapping_add(0x9E37_79B9u32);
    let mut b = m1 ^ gidx.wrapping_mul(2654435761u32).wrapping_add(0x85EB_CA6Bu32);
    let mut c = m2 ^ (key ^ gidx).wrapping_mul(2246822519u32).wrapping_add(0xC2B2_AE35u32);
    a = a.wrapping_add(b);
    c = (c ^ a).rotate_right(13);
    b = b.wrapping_add(c);
    a = (a ^ b).rotate_right(7);
    c = c.wrapping_add(a);
    b = (b ^ c).rotate_right(17);
    a = a.wrapping_add(b);
    c = (c ^ a).rotate_right(11);
    (a ^ b ^ c).wrapping_mul(0x27D4_EB2Fu32)
}

pub const SOFTERSPACE_PACK_KEY: [u8; 16] = [
    0x64, 0x65, 0x6e, 0x73, 0x65, 0x72, 0x65, 0x6e,
    0x73, 0x6f, 0x66, 0x74, 0x73, 0x70, 0x30, 0x33,
];

pub struct ScenePackAuth {
    pub siphash_kat_ok: bool,
    pub particles_tag_hex: String,
    pub tables_tag_hex: String,
    pub tamper_negative_control_ok: bool,
}

/// Seal and verify scene pack buffers (`particles.bin` and `tables.bin`) with
/// SipHash-2-4-128 + live 1-bit tamper negative control (`state_mismatch` catch).
pub fn authenticate_scene_pack(part_bytes: &[u8], tab_bytes: &[u8]) -> ScenePackAuth {
    let kat = siphash24_128_selftest();
    let p_tag = siphash24_128(&SOFTERSPACE_PACK_KEY, part_bytes);
    let t_tag = siphash24_128(&SOFTERSPACE_PACK_KEY, tab_bytes);

    // Live 1-bit negative control on a tiny stack copy of the first 64 bytes
    let mut probe = [0u8; 64];
    let n = part_bytes.len().min(64);
    probe[..n].copy_from_slice(&part_bytes[..n]);
    let tag_clean = siphash24_128(&SOFTERSPACE_PACK_KEY, &probe[..n]);
    if n > 0 {
        probe[n / 2] ^= 0x01;
    }
    let tag_altered = siphash24_128(&SOFTERSPACE_PACK_KEY, &probe[..n]);
    let tamper_ok = n == 0 || !ct_eq16(&tag_clean, &tag_altered);

    ScenePackAuth {
        siphash_kat_ok: kat,
        particles_tag_hex: hex16(&p_tag),
        tables_tag_hex: hex16(&t_tag),
        tamper_negative_control_ok: tamper_ok,
    }
}

// ============================================================================
// 2. M1 — Bijective 2D Hilbert AoSoA Particle Reordering (Exact Inverse Map)
// ============================================================================

#[inline]
pub fn hilbert2d_xy_to_d(n_pow2: u32, mut x: u32, mut y: u32) -> u32 {
    let mut d: u32 = 0;
    let mut s = n_pow2 >> 1;
    while s > 0 {
        let rx = u32::from((x & s) != 0);
        let ry = u32::from((y & s) != 0);
        d += s * s * ((3 * rx) ^ ry);
        if ry == 0 {
            if rx == 1 {
                x = n_pow2 - 1 - x;
                y = n_pow2 - 1 - y;
            }
            std::mem::swap(&mut x, &mut y);
        }
        s >>= 1;
    }
    d
}

#[derive(Copy, Clone, Debug)]
pub struct ParticleSpan {
    pub kind: u8,
    pub vessel: u8,
    #[allow(dead_code)]
    pub sidx: u8,
    pub start: u32,
    pub count: u32,
}

pub struct HilbertLayout {
    pub sorted_parts: Vec<Particle>,
    pub sorted_to_orig: Vec<u32>,
    #[allow(dead_code)]
    pub orig_to_sorted: Vec<u32>,
    pub spans: Vec<ParticleSpan>,
    pub reordered: bool,
    pub stride: u32,
    pub reorder_ms: f64,
}

impl HilbertLayout {
    pub fn build(parts: &[Particle], enable_hilbert: bool, hilbert_stride: u32) -> Self {
        let t0 = std::time::Instant::now();
        let n = parts.len();
        let stride = hilbert_stride.clamp(1, 64);

        if !enable_hilbert {
            let sorted_to_orig: Vec<u32> = (0..n as u32).collect();
            let orig_to_sorted = sorted_to_orig.clone();
            let spans = Self::extract_spans(parts);
            return Self {
                sorted_parts: parts.to_vec(),
                sorted_to_orig,
                orig_to_sorted,
                spans,
                reordered: false,
                stride,
                reorder_ms: t0.elapsed().as_secs_f64() * 1e3,
            };
        }

        // Build bijective permutation grouping strictly by (kind, vessel, sidx)
        // and ordering within each (kind, vessel, sidx) tile by 2D Hilbert key
        // over quantized phase coordinates (p0, l0) for L1 LUT cache coherence.
        // For kind == 2 (channels, p0=l0=0), order by quantized channel coords (d, b).
        let grid_n: u32 = 256; // 256x256 Hilbert space -> 16-bit key
        let mut keys: Vec<(u64, u32)> = Vec::with_capacity(n);
        for (orig_idx, p) in parts.iter().enumerate() {
            let kind = (p.meta & 3) as u64;
            let vessel = ((p.meta >> 2) & 15) as u64;
            let sidx = ((p.meta >> 6) & 7) as u64;
            let hkey: u32 = if kind == 2 {
                let hx = ((p.d.rem_euclid(1.0) * 255.0) as u32).min(255);
                let hy = (((p.b / (2.0 * std::f32::consts::PI)).rem_euclid(1.0) * 255.0) as u32).min(255);
                hilbert2d_xy_to_d(grid_n, hx, hy)
            } else {
                // LUT index = p0 / 90000 in [0..16383]; top 8 bits give 64-entry LUT blocks
                let hx = ((p.p0 / 90000) >> 6).min(255);
                let hy = ((p.l0 / 90000) >> 6).min(255);
                hilbert2d_xy_to_d(grid_n, hx, hy)
            };
            // Coarsen Hilbert key by stride to trade fine LUT locality vs preserving
            // canonical index locality within AoSoA tiles.
            let qkey = (hkey / stride.max(1)) as u64;
            // Pack sort key: [kind:2 | vessel:4 | sidx:3 | qkey:20 | orig_idx:32]
            let packed = (kind << 59) | (vessel << 55) | (sidx << 52) | (qkey << 32) | (orig_idx as u64);
            keys.push((packed, orig_idx as u32));
        }
        keys.sort_unstable_by_key(|&(k, _)| k);

        let mut sorted_parts = Vec::with_capacity(n);
        let mut sorted_to_orig = Vec::with_capacity(n);
        let mut orig_to_sorted = vec![0u32; n];
        for (s_idx, &(_, o_idx)) in keys.iter().enumerate() {
            sorted_parts.push(parts[o_idx as usize]);
            sorted_to_orig.push(o_idx);
            orig_to_sorted[o_idx as usize] = s_idx as u32;
        }
        // Verify exact bijection
        debug_assert!((0..n).all(|i| orig_to_sorted[sorted_to_orig[i] as usize] == i as u32));

        let spans = Self::extract_spans(&sorted_parts);
        Self {
            sorted_parts,
            sorted_to_orig,
            orig_to_sorted,
            spans,
            reordered: true,
            stride,
            reorder_ms: t0.elapsed().as_secs_f64() * 1e3,
        }
    }

    fn extract_spans(parts: &[Particle]) -> Vec<ParticleSpan> {
        let mut spans = Vec::new();
        if parts.is_empty() {
            return spans;
        }
        let mut cur_k = (parts[0].meta & 3) as u8;
        let mut cur_v = ((parts[0].meta >> 2) & 15) as u8;
        let mut cur_s = ((parts[0].meta >> 6) & 7) as u8;
        let mut start = 0u32;
        for (i, p) in parts.iter().enumerate().skip(1) {
            let k = (p.meta & 3) as u8;
            let v = ((p.meta >> 2) & 15) as u8;
            let s = ((p.meta >> 6) & 7) as u8;
            if k != cur_k || v != cur_v || s != cur_s {
                spans.push(ParticleSpan {
                    kind: cur_k,
                    vessel: cur_v,
                    sidx: cur_s,
                    start,
                    count: i as u32 - start,
                });
                cur_k = k;
                cur_v = v;
                cur_s = s;
                start = i as u32;
            }
        }
        spans.push(ParticleSpan {
            kind: cur_k,
            vessel: cur_v,
            sidx: cur_s,
            start,
            count: parts.len() as u32 - start,
        });
        spans
    }
}

// ============================================================================
// 3. M2 — N3a 0-Byte Exact Conservative Frustum & detailW Visibility Trits
// ============================================================================

#[derive(Clone, Debug)]
pub struct N3aVisibility {
    pub vis_vessel_mask: u32,
    #[allow(dead_code)]
    pub vis_channel_mask: u32,
    #[allow(dead_code)]
    pub detail_active: bool,
    pub active_ranges: Vec<(u32, u32)>, // merged (start, count) in sorted_parts
    pub trit_counts: [u32; 3],          // [0=culled, 1=distant/fast, 2=near-focus]
}

fn sphere_visible_in_cam(cx: f64, cy: f64, cz: f64, radius: f64, cam: &Camera, margin: f64) -> bool {
    let thx = (cam.fbw * 0.5) / cam.lens;
    let thy = (cam.fbh * 0.5) / cam.lens;
    let rx = cx - cam.pos[0];
    let ry = cy - cam.pos[1];
    let rz = cz - cam.pos[2];
    let zv = rx * cam.fwd[0] + ry * cam.fwd[1] + rz * cam.fwd[2];
    let xv = rx * cam.right[0] + ry * cam.right[1] + rz * cam.right[2];
    let yv = rx * cam.up[0] + ry * cam.up[1] + rz * cam.up[2];
    let r = radius * margin;
    // Near plane check (near = 0.02, far = 400.0)
    if zv + r < 0.02 || zv - r > 400.0 {
        return false;
    }
    let z_eff = zv.max(0.02);
    // Exact conservative frustum plane distance test with open-shutter + kernel margin
    let sx = (1.0 + thx * thx).sqrt();
    let sy = (1.0 + thy * thy).sqrt();
    // Add extra margin for open-shutter ribbon expansion (kernel_cap <= 96 px)
    let pad_x = r * sx + 0.08 * z_eff * thx;
    let pad_y = r * sy + 0.08 * z_eff * thy;
    xv.abs() <= z_eff * thx + pad_x && yv.abs() <= z_eff * thy + pad_y
}

pub fn compute_n3a_visibility(
    c: &Consts,
    cams: &[Camera],
    f: usize,
    layout: &HilbertLayout,
    enable_cull: bool,
    cull_margin: f32,
    before_lens_trails: bool,
) -> N3aVisibility {
    let n_total = layout.sorted_parts.len() as u32;
    if !enable_cull {
        return N3aVisibility {
            vis_vessel_mask: 0x0FFF,
            vis_channel_mask: 0x0FFF,
            detail_active: true,
            active_ranges: vec![(0, n_total)],
            trit_counts: [0, 0, n_total],
        };
    }

    let cam = &cams[f];
    let cp = &cams[if f > 0 { f - 1 } else { (cams.len() - 1).min(1799) }];
    let cn = &cams[if f + 1 < cams.len() { f + 1 } else { 1 }];
    let margin = (cull_margin as f64).max(1.02);

    // Exact detailW check matching state.rs:610: smooth01(1.80, 1.00, cam.hero_dist)
    let detail_active = cam.hero_dist < 1.80;

    let mut cx = [0.0f64; NV];
    let mut cy = [0.0f64; NV];
    let mut vis_vessel_mask = 0u32;
    let mut vessel_near_mask = 0u32;
    let v_rad = 1.65f64; // RV=1.60 + max trail radius + ribbon expansion

    for j in 0..NV {
        cx[j] = c.r_ring * c.phi[j].cos();
        cy[j] = c.r_ring * c.phi[j].sin();
        // A vessel is conservatively visible if visible in ANY of (prev, cur, next) shutter cameras
        let vis = sphere_visible_in_cam(cx[j], cy[j], 0.0, v_rad, cam, margin)
            || sphere_visible_in_cam(cx[j], cy[j], 0.0, v_rad, cp, margin)
            || sphere_visible_in_cam(cx[j], cy[j], 0.0, v_rad, cn, margin);
        if vis {
            vis_vessel_mask |= 1u32 << j;
            let dx = cx[j] - cam.pos[0];
            let dy = cy[j] - cam.pos[1];
            let dz = -cam.pos[2];
            let dist = (dx * dx + dy * dy + dz * dz).sqrt();
            if dist <= 2.0 * cam.focus {
                vessel_near_mask |= 1u32 << j;
            }
        }
    }

    let mut vis_channel_mask = 0u32;
    for j in 0..NV {
        let j1 = (j + 1) % NV;
        let mx = 0.5 * (cx[j] + cx[j1]);
        let my = 0.5 * (cy[j] + cy[j1]);
        let chord = ((cx[j1] - cx[j]).powi(2) + (cy[j1] - cy[j]).powi(2)).sqrt();
        let c_rad = 0.5 * chord + 0.25;
        let vis = sphere_visible_in_cam(mx, my, 0.0, c_rad, cam, margin)
            || sphere_visible_in_cam(mx, my, 0.0, c_rad, cp, margin)
            || sphere_visible_in_cam(mx, my, 0.0, c_rad, cn, margin);
        if vis {
            vis_channel_mask |= 1u32 << j;
        }
    }

    let mut active_ranges: Vec<(u32, u32)> = Vec::new();
    let mut trit_counts = [0u32; 3];

    for sp in &layout.spans {
        let keep = match sp.kind {
            3 => detail_active && ((vis_vessel_mask >> sp.vessel) & 1) != 0,
            2 => ((vis_channel_mask >> sp.vessel) & 1) != 0,
            _ => ((vis_vessel_mask >> sp.vessel) & 1) != 0,
        };
        if !keep {
            trit_counts[0] += sp.count;
            continue;
        }
        let is_near = !before_lens_trails && ((vessel_near_mask >> sp.vessel) & 1) != 0;
        if is_near {
            trit_counts[2] += sp.count;
        } else {
            trit_counts[1] += sp.count;
        }
        // Merge contiguous active spans to minimize draw calls
        if let Some(last) = active_ranges.last_mut() {
            if last.0 + last.1 == sp.start {
                last.1 += sp.count;
                continue;
            }
        }
        active_ranges.push((sp.start, sp.count));
    }

    N3aVisibility {
        vis_vessel_mask,
        vis_channel_mask,
        detail_active,
        active_ranges,
        trit_counts,
    }
}

// ============================================================================
// 4. M3 — N2 Sparse 8x8 Hilbert Bitwise XOR Dirty-Tile Frame Differencer
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct TileDiffStats {
    pub total_tiles: u64,
    pub dirty_tiles: u64,
    pub raw_bytes: u64,
    pub xor_sparse_bytes: u64,
    pub restore_abs_err: f64,
}

pub struct HilbertTileDiff {
    width: usize,
    height: usize,
    tiles_x: usize,
    tiles_y: usize,
    order: Vec<(usize, usize)>,
    prev_frame: Vec<u8>,
    has_prev: bool,
    pub stats: TileDiffStats,
}

impl HilbertTileDiff {
    pub fn new(width: u32, height: u32) -> Self {
        let w = width as usize;
        let h = height as usize;
        let tx = w.div_ceil(8);
        let ty = h.div_ceil(8);
        let n_pow2 = tx.max(ty).next_power_of_two().max(2) as u32;
        let mut indexed: Vec<(u32, usize, usize)> = Vec::with_capacity(tx * ty);
        for y in 0..ty {
            for x in 0..tx {
                let d = hilbert2d_xy_to_d(n_pow2, x as u32, y as u32);
                indexed.push((d, x, y));
            }
        }
        indexed.sort_unstable_by_key(|&(d, _, _)| d);
        let order = indexed.into_iter().map(|(_, x, y)| (x, y)).collect();
        Self {
            width: w,
            height: h,
            tiles_x: tx,
            tiles_y: ty,
            order,
            prev_frame: Vec::new(),
            has_prev: false,
            stats: TileDiffStats::default(),
        }
    }

    /// Computes exact involutory N2 bitwise XOR dirty-tile diff over an NV12 or BGRA frame.
    /// Verifies bit-exact `prev ^ delta == cur` (`restore_abs_err == 0.0`).
    pub fn push_frame(&mut self, frame: &[u8], is_nv12: bool) {
        let n_tiles = (self.tiles_x * self.tiles_y) as u64;
        self.stats.total_tiles += n_tiles;
        self.stats.raw_bytes += frame.len() as u64;

        if !self.has_prev {
            self.prev_frame = frame.to_vec();
            self.has_prev = true;
            self.stats.dirty_tiles += n_tiles;
            self.stats.xor_sparse_bytes += frame.len() as u64;
            return;
        }

        let mut dirty = 0u64;
        let mut sparse_bytes = n_tiles.div_ceil(8); // 1-bit Hilbert dirty bitmap header
        let mut restore_err = 0u32;

        if is_nv12 {
            let y_size = self.width * self.height;
            let mut tile_delta = [0u8; 96]; // 8x8 Y (64 B) + 4x4 UV*2 (32 B) = 96 B
            for &(tx, ty) in &self.order {
                let x0 = tx * 8;
                let y0 = ty * 8;
                let mut any_diff = 0u8;
                let mut pos = 0usize;
                for dy in 0..8 {
                    let y = y0 + dy;
                    if y >= self.height {
                        break;
                    }
                    let row = y * self.width;
                    for dx in 0..8 {
                        let x = x0 + dx;
                        if x >= self.width {
                            break;
                        }
                        let idx = row + x;
                        let d = frame[idx] ^ self.prev_frame[idx];
                        any_diff |= d;
                        tile_delta[pos] = d;
                        pos += 1;
                    }
                }
                for dy in 0..4 {
                    let cy = y0 / 2 + dy;
                    if cy >= self.height / 2 {
                        break;
                    }
                    let crow = y_size + cy * self.width;
                    for dx in 0..8 {
                        let x = x0 + dx;
                        if x >= self.width {
                            break;
                        }
                        let idx = crow + x;
                        let d = frame[idx] ^ self.prev_frame[idx];
                        any_diff |= d;
                        tile_delta[pos] = d;
                        pos += 1;
                    }
                }
                if any_diff != 0 {
                    dirty += 1;
                    sparse_bytes += pos as u64;
                    // Apply involutory XOR delta in-place and verify bit-exact restoration
                    let mut p2 = 0usize;
                    for dy in 0..8 {
                        let y = y0 + dy;
                        if y >= self.height {
                            break;
                        }
                        let row = y * self.width;
                        for dx in 0..8 {
                            let x = x0 + dx;
                            if x >= self.width {
                                break;
                            }
                            let idx = row + x;
                            self.prev_frame[idx] ^= tile_delta[p2];
                            restore_err |= u32::from(self.prev_frame[idx] ^ frame[idx]);
                            p2 += 1;
                        }
                    }
                    for dy in 0..4 {
                        let cy = y0 / 2 + dy;
                        if cy >= self.height / 2 {
                            break;
                        }
                        let crow = y_size + cy * self.width;
                        for dx in 0..8 {
                            let x = x0 + dx;
                            if x >= self.width {
                                break;
                            }
                            let idx = crow + x;
                            self.prev_frame[idx] ^= tile_delta[p2];
                            restore_err |= u32::from(self.prev_frame[idx] ^ frame[idx]);
                            p2 += 1;
                        }
                    }
                }
            }
        } else {
            // BGRA8 8x8 tiles (256 B/tile)
            let mut tile_delta = [0u8; 256];
            for &(tx, ty) in &self.order {
                let x0 = tx * 8;
                let y0 = ty * 8;
                let mut any_diff = 0u8;
                let mut pos = 0usize;
                for dy in 0..8 {
                    let y = y0 + dy;
                    if y >= self.height {
                        break;
                    }
                    let row = y * self.width * 4;
                    for dx in 0..8 {
                        let x = x0 + dx;
                        if x >= self.width {
                            break;
                        }
                        let base = row + x * 4;
                        for c in 0..4 {
                            let d = frame[base + c] ^ self.prev_frame[base + c];
                            any_diff |= d;
                            tile_delta[pos] = d;
                            pos += 1;
                        }
                    }
                }
                if any_diff != 0 {
                    dirty += 1;
                    sparse_bytes += pos as u64;
                    let mut p2 = 0usize;
                    for dy in 0..8 {
                        let y = y0 + dy;
                        if y >= self.height {
                            break;
                        }
                        let row = y * self.width * 4;
                        for dx in 0..8 {
                            let x = x0 + dx;
                            if x >= self.width {
                                break;
                            }
                            let base = row + x * 4;
                            for c in 0..4 {
                                self.prev_frame[base + c] ^= tile_delta[p2];
                                restore_err |= u32::from(self.prev_frame[base + c] ^ frame[base + c]);
                                p2 += 1;
                            }
                        }
                    }
                }
            }
        }

        self.stats.dirty_tiles += dirty;
        self.stats.xor_sparse_bytes += sparse_bytes;
        if restore_err != 0 {
            self.stats.restore_abs_err = 1.0;
        }
    }
}

// ============================================================================
// 5. Linear-Luminance Parity & /proc/self/io Disk-Write Auditor
// ============================================================================

#[inline]
fn srgb_u8_to_linear(v: u8) -> f64 {
    let s = v as f64 / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

/// Computes exact BT.709 linear-luminance Pearson correlation and max abs diff
/// between two tightly packed BGRA8 frames (zero temp disk!).
pub fn linear_luminance_parity_bgra(a: &[u8], b: &[u8]) -> (f64, f64, u8) {
    assert_eq!(a.len(), b.len());
    let mut lut = [0.0f64; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        *slot = srgb_u8_to_linear(i as u8);
    }
    let n_px = a.len() / 4;
    let mut sum_a = 0.0f64;
    let mut sum_b = 0.0f64;
    let mut sum_aa = 0.0f64;
    let mut sum_bb = 0.0f64;
    let mut sum_ab = 0.0f64;
    let mut mae = 0.0f64;
    let mut max_u8_diff = 0u8;

    for i in 0..n_px {
        let off = i * 4;
        let la = 0.0722 * lut[a[off] as usize]
            + 0.7152 * lut[a[off + 1] as usize]
            + 0.2126 * lut[a[off + 2] as usize];
        let lb = 0.0722 * lut[b[off] as usize]
            + 0.7152 * lut[b[off + 1] as usize]
            + 0.2126 * lut[b[off + 2] as usize];
        sum_a += la;
        sum_b += lb;
        sum_aa += la * la;
        sum_bb += lb * lb;
        sum_ab += la * lb;
        mae += (la - lb).abs();
        for c in 0..3 {
            let d = a[off + c].abs_diff(b[off + c]);
            if d > max_u8_diff {
                max_u8_diff = d;
            }
        }
    }

    let nf = n_px.max(1) as f64;
    let num = nf * sum_ab - sum_a * sum_b;
    let den_a = (nf * sum_aa - sum_a * sum_a).max(0.0);
    let den_b = (nf * sum_bb - sum_b * sum_b).max(0.0);
    let corr = if den_a > 1e-18 && den_b > 1e-18 {
        (num / (den_a * den_b).sqrt()).clamp(-1.0, 1.0)
    } else if mae < 1e-12 {
        1.0
    } else {
        0.0
    };
    (corr, mae / nf, max_u8_diff)
}

/// Read Linux `/proc/self/io` `write_bytes` for zero-disk execution audits.
pub fn read_proc_io_write_bytes() -> Option<u64> {
    let raw = std::fs::read_to_string("/proc/self/io").ok()?;
    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("write_bytes:") {
            return rest.trim().parse::<u64>().ok();
        }
    }
    None
}

/// Precompute static unit core-ring geometry once on startup (avoids 10,560 CPU trigs/frame).
pub fn build_static_ring_geom(c: &Consts, ring_trails: usize, k_pts: usize, ring_seg: usize, r_core: f64) -> Vec<[f32; 8]> {
    let mut out = Vec::with_capacity(NV * ring_trails * k_pts);
    for j in 0..NV {
        let cx = c.r_ring * c.phi[j].cos();
        let cy = c.r_ring * c.phi[j].sin();
        for m in 0..ring_trails {
            for k in 0..k_pts {
                let s_ang = 2.0 * PI * ((m * 10 + k) % ring_seg) as f64 / ring_seg as f64;
                let px = cx + r_core * s_ang.cos();
                let py = cy + r_core * s_ang.sin();
                let tx = -s_ang.sin();
                let ty = s_ang.cos();
                out.push([px as f32, py as f32, 0.0, 0.0, tx as f32, ty as f32, 0.0, 0.0]);
            }
        }
    }
    out
}
