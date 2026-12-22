//! Wave E Pillar 5: Exact-Integer Projective Geometric Algebra (PGA R_{3,0,1})
//!
//! Bit-exact Rust twin of `softspace-algebra-foundry/src/alg_pga301.c` and
//! `engines/metal/pga301.h`:
//!   - 64-byte (16-blade Q12 i32) multivector motor (`e_0^2 = 0`, `e_1^2 = e_2^2 = e_3^2 = +1`)
//!   - Zero-division motor sandwich `M * x * ~M` unifying 3D translation, rotation, reflection
//!   - Zero floating-point ops, zero FMA, deterministic across x86_64 / ARM64 / WASM / GPU

#![allow(dead_code)]

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pga16 {
    pub b: [i32; 16],
}

const _: () = assert!(std::mem::size_of::<Pga16>() == 64);

#[inline]
fn pga_mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

#[inline]
fn pga_blade_sign(a: usize, b: usize) -> i32 {
    if (a & b & 1) != 0 {
        return 0;
    }
    let mut swaps: u32 = 0;
    for i in 1..4 {
        if ((a >> i) & 1) != 0 {
            let lower = (b & ((1 << i) - 1)) as u32;
            swaps += lower.count_ones();
        }
    }
    if (swaps & 1) != 0 { -1 } else { 1 }
}

#[inline]
fn pga_rev_sign(m: usize) -> i32 {
    let g = (m as u32).count_ones();
    if (((g * g.wrapping_sub(1)) >> 1) & 1) != 0 { -1 } else { 1 }
}

impl Pga16 {
    #[inline]
    pub const fn zero() -> Self {
        Self { b: [0; 16] }
    }

    #[inline]
    pub const fn point(x_q12: i32, y_q12: i32, z_q12: i32) -> Self {
        let mut r = Self::zero();
        r.b[14] = 4096;
        r.b[13] = -x_q12;
        r.b[11] = y_q12;
        r.b[7] = -z_q12;
        r
    }

    #[inline]
    pub const fn translator(dx_q12: i32, dy_q12: i32, dz_q12: i32) -> Self {
        let mut r = Self::zero();
        r.b[0] = 4096;
        r.b[3] = -(dx_q12 >> 1);
        r.b[5] = -(dy_q12 >> 1);
        r.b[9] = -(dz_q12 >> 1);
        r
    }

    #[inline]
    pub const fn rotor_z(c_q12: i32, s_q12: i32) -> Self {
        let mut r = Self::zero();
        r.b[0] = c_q12;
        r.b[6] = s_q12;
        r
    }

    #[inline]
    pub const fn rotor_x(c_q12: i32, s_q12: i32) -> Self {
        let mut r = Self::zero();
        r.b[0] = c_q12;
        r.b[12] = s_q12;
        r
    }

    #[inline]
    pub const fn rotor_y(c_q12: i32, s_q12: i32) -> Self {
        let mut r = Self::zero();
        r.b[0] = c_q12;
        r.b[10] = -s_q12;
        r
    }

    #[inline]
    pub fn mul(self, rhs: Self) -> Self {
        let mut acc = [0i64; 16];
        for ia in 0..16 {
            let va = self.b[ia];
            if va == 0 {
                continue;
            }
            for ib in 0..16 {
                let vb = rhs.b[ib];
                if vb == 0 {
                    continue;
                }
                let sgn = pga_blade_sign(ia, ib);
                if sgn != 0 {
                    acc[ia ^ ib] += (sgn as i64) * (va as i64) * (vb as i64);
                }
            }
        }
        let mut r = Self::zero();
        for i in 0..16 {
            r.b[i] = (acc[i] >> 12) as i32;
        }
        r
    }

    #[inline]
    pub fn rev(self) -> Self {
        let mut r = Self::zero();
        for i in 0..16 {
            r.b[i] = self.b[i] * pga_rev_sign(i);
        }
        r
    }

    #[inline]
    pub fn sandwich(self, x: Self) -> Self {
        self.mul(x).mul(self.rev())
    }

    #[inline]
    pub fn motor_valid(self) -> bool {
        self.mul(self.rev()).b[0] > 2048
    }
}

pub fn selfcheck_digest() -> Option<u64> {
    let mut digest: u64 = 0x5047413330315200;

    let mut e0 = Pga16::zero();
    e0.b[1] = 4096;
    if e0.mul(e0) != Pga16::zero() {
        return None;
    }

    let p = Pga16::point(4096, 8192, -4096);
    let t = Pga16::translator(12288, -4096, 8192);
    let pt = t.sandwich(p);
    if pt.b[14] != 4096 || pt.b[13] != -16384 || pt.b[11] != 4096 || pt.b[7] != -4096 {
        return None;
    }

    let r180 = Pga16::rotor_z(0, 4096);
    let pr = r180.sandwich(pt);
    if pr.b[14] != 4096 || pr.b[13] != 16384 || pr.b[11] != -4096 || pr.b[7] != -4096 {
        return None;
    }

    let m = r180.mul(t);
    if !m.motor_valid() {
        return None;
    }
    let pm = m.sandwich(p);
    if pm != pr {
        return None;
    }
    for i in 0..16 {
        digest = pga_mix64(digest ^ (pm.b[i] as u32 as u64));
    }

    let mut bad_m = Pga16::zero();
    bad_m.b[3] = 4096;
    bad_m.b[5] = -4096;
    if bad_m.motor_valid() {
        return None;
    }

    Some(digest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wave_e_pga301_bit_exact_parity() {
        let dig = selfcheck_digest().expect("PGA R_{3,0,1} selfcheck must pass");
        assert_ne!(dig, 0);
        // Must match C11 / 0-import WASM / Metal PGA digest bit-for-bit!
        assert_eq!(dig, 0x6a79fa876c063a60);
    }
}
