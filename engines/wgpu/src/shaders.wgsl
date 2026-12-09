// WGSL port of softspace_film.mm (kMetalBody) — line-by-line specification match.

const TWO_PI: f32 = 6.283185307179586;
const PI_F: f32 = 3.141592653589793;
const INV_LN10: f32 = 0.4342944819032518;
const MMOD: u32 = 1474560000u;
const TAB_DIV: u32 = 90000u;
const TAB_N: u32 = 16384u;
const RV: f32 = 1.60;
const HV: f32 = 0.96;
const TPS: f32 = 2.4;
const OSW: f32 = 0.5235987755982988;

const U_BSWIRL: u32 = 0u;
const U_BBRIGHT: u32 = 132u;
const U_STAB: u32 = 264u;
const U_SLABEXT: u32 = 348u;
const U_CAMDIRX: u32 = 360u;
const U_CAMDIRY: u32 = 372u;
const U_CN: u32 = 384u;
const U_SN: u32 = 396u;
const U_CHFN: u32 = 408u;
const U_CHDISP: u32 = 540u;
const U_CHTX: u32 = 672u;
const U_CHTY: u32 = 684u;
const U_RADT: u32 = 696u;
const U_LUMT: u32 = 707u;
const U_CHRADT: u32 = 718u;
const U_CHLUMT: u32 = 729u;
const U_SHELLA: u32 = 740u;
const U_HUE: u32 = 745u;
const U_OK: u32 = 752u;
const U_SCAL: u32 = 788u;

const S_LOOP2: u32 = 0u;
const S_DETAILW: u32 = 1u;
const S_RRING: u32 = 2u;
const S_TINTK: u32 = 3u;
const S_GLINT: u32 = 4u;
const S_CAPPX: u32 = 5u;
const S_TWINA: u32 = 6u;
const S_TWINSC: u32 = 7u;
const S_CAMX: u32 = 8u;
const S_CAMY: u32 = 9u;
const S_CAMZ: u32 = 10u;
const S_GIN: u32 = 11u;
const S_HEROCX: u32 = 12u;
const S_HEROCY: u32 = 13u;
const S_CHLSPAN: u32 = 14u;
const S_CHSSTART: u32 = 15u;

const T_MSTEP: u32 = 0u;
const T_LSTEP: u32 = 55u;

struct Particle {
    p0: u32,
    l0: u32,
    pmeta: u32,
    rad: f32,
    a: f32,
    b: f32,
    c: f32,
    d: f32,
};

// Exact 40-byte packed layout matching Metal's packed_float3 TrailPoint
struct Point {
    px: f32,
    py: f32,
    pz: f32,
    opac: f32,
    sx: f32,
    sy: f32,
    sz: f32,
    cr: f32,
    cg: f32,
    cb: f32,
};

struct RenderU {
    camPos: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    fwd: vec4<f32>,
    p0: vec4<f32>,
    p1: vec4<f32>,
    p2: vec4<f32>,
    lens: vec4<f32>,
    aPos: vec4<f32>,
    aRight: vec4<f32>,
    aUp: vec4<f32>,
    aFwd: vec4<f32>,
    bPos: vec4<f32>,
    bRight: vec4<f32>,
    bUp: vec4<f32>,
    bFwd: vec4<f32>,
    ring: vec4<f32>,
    ringp: vec4<f32>,
    dof: vec4<f32>,
    tone_c: vec4<f32>,
    opt_cfg: vec4<f32>,
};

struct StageU {
    camPos: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    fwd: vec4<f32>,
    vessel: array<vec4<f32>, 12>,
    chanA: array<vec4<f32>, 12>,
    chanB: array<vec4<f32>, 12>,
    order: array<vec4<f32>, 3>,
    params: vec4<f32>,
};

fn addmod(a: u32, b: u32) -> u32 {
    let s = a + b;
    return select(s, s - MMOD, s >= MMOD);
}

fn safe_pow(x: f32, y: f32) -> f32 {
    return select(pow(x, y), 0.0, x <= 0.0);
}

fn safe_pow3(v: vec3<f32>, y: f32) -> vec3<f32> {
    return vec3<f32>(safe_pow(v.x, y), safe_pow(v.y, y), safe_pow(v.z, y));
}

fn log10_f32(x: f32) -> f32 {
    return log(x) * INV_LN10;
}

fn log10_vec3(v: vec3<f32>) -> vec3<f32> {
    return log(v) * INV_LN10;
}

// ------------------------------------------------------------------ advance compute (G1 state gate)
@group(0) @binding(0) var<storage, read_write> adv_state: array<u32>;
@group(0) @binding(1) var<storage, read> adv_parts: array<Particle>;
@group(0) @binding(2) var<storage, read> adv_inc: array<u32>;

@compute @workgroup_size(64)
fn advance(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    if (tid >= arrayLength(&adv_parts)) {
        return;
    }
    let pmeta = adv_parts[tid].pmeta;
    let kind = pmeta & 3u;
    let sidx = (pmeta >> 6u) & 7u;
    if (kind == 2u) {
        return;
    }
    let mi = select(adv_inc[sidx], adv_inc[1u], kind == 1u);
    adv_state[2u * tid] = addmod(adv_state[2u * tid], mi);
    adv_state[2u * tid + 1u] = addmod(adv_state[2u * tid + 1u], adv_inc[5u]);
}

// ------------------------------------------------------------------ materialize compute
@group(0) @binding(0) var<storage, read> mat_parts: array<Particle>;
@group(0) @binding(1) var<storage, read> mat_tab: array<f32>;
@group(0) @binding(2) var<storage, read> mat_U: array<f32>;
@group(0) @binding(3) var<storage, read> mat_T: array<u32>;
@group(0) @binding(4) var<storage, read_write> mat_out: array<Point>;

fn phase_cs(P: u32, row: u32) -> vec2<f32> {
    let idx = P / TAB_DIV;
    let rem = P - idx * TAB_DIV;
    let fr = f32(rem) * (1.0 / 90000.0);
    let g0 = mat_tab[row * TAB_N + idx];
    let g1 = mat_tab[row * TAB_N + ((idx + 1u) & (TAB_N - 1u))];
    let g = g0 + (g1 - g0) * fr;
    var turn = (f32(idx) + fr) * (1.0 / 16384.0);
    turn = select(turn, turn - 1.0, turn >= 0.5);
    let th = turn * TWO_PI + g;
    return vec2<f32>(cos(th), sin(th));
}

fn lattice_angle(L: u32) -> f32 {
    let s = select(i32(L), i32(L) - i32(MMOD), L >= (MMOD >> 1u));
    return f32(s) * (TWO_PI / 1474560000.0);
}

fn mul3_u(off: u32, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        mat_U[off + 0u] * v.x + mat_U[off + 1u] * v.y + mat_U[off + 2u] * v.z,
        mat_U[off + 3u] * v.x + mat_U[off + 4u] * v.y + mat_U[off + 5u] * v.z,
        mat_U[off + 6u] * v.x + mat_U[off + 7u] * v.y + mat_U[off + 8u] * v.z
    );
}

fn pack_point(pos: vec3<f32>, opac: f32, side: vec3<f32>, col: vec3<f32>) -> Point {
    return Point(pos.x, pos.y, pos.z, opac, side.x, side.y, side.z, col.x, col.y, col.z);
}

@compute @workgroup_size(64)
fn materialize(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    if (tid >= arrayLength(&mat_parts)) {
        return;
    }
    let p = mat_parts[tid];
    let kind = p.pmeta & 3u;
    let vessel = (p.pmeta >> 2u) & 15u;
    let sidx = (p.pmeta >> 6u) & 7u;
    let chan = (p.pmeta >> 9u) & 7u;

    let rr = mat_U[U_SCAL + S_RRING];
    let cam = vec3<f32>(mat_U[U_SCAL + S_CAMX], mat_U[U_SCAL + S_CAMY], mat_U[U_SCAL + S_CAMZ]);
    let detailW = mat_U[U_SCAL + S_DETAILW];

    if (kind == 3u && detailW <= 0.0) {
        let zero_pt = pack_point(vec3<f32>(rr, 0.0, 0.0), 0.0, vec3<f32>(0.0), vec3<f32>(0.0));
        for (var k: u32 = 0u; k < 11u; k = k + 1u) {
            mat_out[tid * 11u + k] = zero_pt;
        }
        return;
    }

    var pos: array<vec3<f32>, 11>;
    var col: array<vec3<f32>, 11>;
    var rad: array<f32, 11>;
    var opac: array<f32, 11>;

    if (kind == 0u || kind == 3u) {
        let a = mat_U[U_SHELLA + sidx];
        let cn = mat_U[U_CN + vessel];
        let sn = mat_U[U_SN + vessel];
        let cdx = mat_U[U_CAMDIRX + vessel];
        let cdy = mat_U[U_CAMDIRY + vessel];
        let se = mat_U[U_SLABEXT + vessel];
        let tintw = mat_U[U_SCAL + S_TINTK] * mat_U[U_STAB + vessel * 7u + chan];
        let htarget = mat_U[U_HUE + chan];
        let shimmer = p.a * (0.85 + 0.15 * sin(mat_U[U_SCAL + S_LOOP2] + p.b));
        let mult = select(1.0, detailW, kind == 3u);

        for (var k: u32 = 0u; k < 11u; k = k + 1u) {
            let P = addmod(p.p0, mat_T[T_MSTEP + sidx * 11u + k]);
            let cs = phase_cs(P, sidx);
            let u = 0.5 - a * cs.x;
            let su = sqrt(u);
            let w = a * cs.y / su;
            let L = addmod(p.l0, mat_T[T_LSTEP + k]);
            let lam = lattice_angle(L) + mat_U[U_BSWIRL + vessel * 11u + k];
            let sl = sin(lam);
            let cl = cos(lam);
            let X = su * sl;
            let Y = su * cl;
            let xl = RV * X;
            let yl = RV * Y;
            let zl = HV * w;
            let vzh = 1.0 - 2.0 * u - w * w;
            let vx = (RV * TPS) * (X * w + OSW * Y);
            let vy = (RV * TPS) * (Y * w - OSW * X);
            let vz = (HV * TPS) * vzh;
            let speed = sqrt(vx * vx + vy * vy + vz * vz);
            let relx = xl * cn - yl * sn;
            let rely = xl * sn + yl * cn;
            pos[k] = vec3<f32>(rr * cn + relx, rr * sn + rely, zl);

            let svz = tanh(6.2 * vzh);
            let pw = max(0.0, svz);
            let nw = max(0.0, -svz);
            let neu = 1.0 - abs(svz);
            let base = pw * vec3<f32>(1.00, 0.29, 0.014) * 2.15
                     + neu * vec3<f32>(0.74, 0.80, 0.88) * 0.14
                     + nw * vec3<f32>(0.012, 0.21, 1.00) * 1.12;

            var lms = mul3_u(U_OK, base);
            lms = safe_pow3(max(lms, vec3<f32>(0.0)), 1.0 / 3.0);
            let lab = mul3_u(U_OK + 9u, lms);
            let C0 = length(lab.yz);
            let h0 = atan2(lab.z, lab.y);
            var dh = htarget - h0 + PI_F;
            dh = dh - TWO_PI * floor(dh / TWO_PI) - PI_F;
            let drot = clamp(tintw * dh, -0.6981317007977318, 0.6981317007977318);
            let h1 = h0 + drot;
            let lab1 = vec3<f32>(lab.x, C0 * cos(h1), C0 * sin(h1));
            let lc = mul3_u(U_OK + 27u, lab1);
            let rgb = max(mul3_u(U_OK + 18u, lc * lc * lc), vec3<f32>(0.0));

            let speedn = clamp(speed / 2.2, 0.22, 2.3);
            let vzc = 0.12 + 0.88 * safe_pow(abs(svz), 1.15);
            let dp = abs(relx * cdx + rely * cdy) / RV;
            let inslab = exp(-(dp / 0.24) * (dp / 0.24));
            let sgain = se * (0.50 + 1.05 * inslab) + (1.0 - se) * 1.05;
            let sopac = se * (0.42 + 0.72 * inslab) + (1.0 - se) * 0.85;
            let inten = safe_pow(speedn, 1.45) * vzc * shimmer * mat_U[U_LUMT + k] * mat_U[U_BBRIGHT + vessel * 11u + k] * sgain;
            col[k] = rgb * (inten * mult);
            opac[k] = clamp((0.48 * pw + 0.14 * nw + 0.16 * neu) * sopac, 0.05, 0.65) * mult;
            rad[k] = p.rad * mat_U[U_RADT + k] * (1.12 * pw + 0.64 * nw + 0.78 * neu);
        }
    } else if (kind == 1u) {
        let a = mat_U[U_SCAL + S_TWINA];
        let sc = mat_U[U_SCAL + S_TWINSC];
        let cn = mat_U[U_CN + vessel];
        let sn = mat_U[U_SN + vessel];
        for (var k: u32 = 0u; k < 11u; k = k + 1u) {
            let P = addmod(p.p0, mat_T[T_MSTEP + 11u + k]);
            let cs = phase_cs(P, 5u);
            let da = sqrt(0.25 - (a * cs.x) * (a * cs.x));
            let u = sc * (1.0 - 2.0 * a * cs.x) / (2.0 * da);
            let w = a * cs.y / sqrt(da * (da + sc));
            let su = sqrt(u);
            let L = addmod(p.l0, mat_T[T_LSTEP + k]);
            let lam = lattice_angle(L) + mat_U[U_BSWIRL + vessel * 11u + k];
            let xl = RV * su * sin(lam);
            let yl = RV * su * cos(lam);
            let zl = HV * w;
            pos[k] = vec3<f32>(rr * cn + xl * cn - yl * sn, rr * sn + xl * sn + yl * cn, zl);
            let vzh = 1.0 - 2.0 * u - w * w;
            let st = tanh(3.2 * vzh);
            let base = max(0.0, st) * vec3<f32>(1.00, 0.78, 0.45)
                     + (1.0 - abs(st)) * vec3<f32>(0.88, 0.94, 1.00)
                     + max(0.0, -st) * vec3<f32>(0.48, 0.76, 1.00);
            let pulse = 0.60 + 2.00 * exp(-(cs.x / 0.16) * (cs.x / 0.16));
            col[k] = base * (1.25 * pulse * mat_U[U_LUMT + k] * mat_U[U_BBRIGHT + vessel * 11u + k]);
            rad[k] = p.rad * mat_U[U_RADT + k];
            opac[k] = 0.42;
        }
    } else {
        let c = vessel;
        let p0 = rr * vec2<f32>(mat_U[U_CN + c], mat_U[U_SN + c]);
        let tg = vec2<f32>(mat_U[U_CHTX + c], mat_U[U_CHTY + c]);
        let ro = vec2<f32>(tg.y, -tg.x);
        let lspan = mat_U[U_SCAL + S_CHLSPAN];
        let sstart = mat_U[U_SCAL + S_CHSSTART];
        let pois = 0.45 + 0.55 * (1.0 - p.c * p.c);
        let glint = mat_U[U_SCAL + S_GLINT];
        var upos: array<f32, 11>;
        for (var k: u32 = 0u; k < 11u; k = k + 1u) {
            let v = p.d + mat_U[U_CHDISP + c * 11u + k] * pois / lspan;
            upos[k] = v - floor(v);
        }
        let uhead = upos[10];
        for (var k: u32 = 0u; k < 11u; k = k + 1u) {
            var du = upos[k] - uhead + 0.5;
            du = du - floor(du) - 0.5;
            let uu = clamp(uhead + du, 0.0, 1.0);
            let salong = sstart + uu * lspan;
            let ang = p.b + 1.4 * uu;
            let rrad = p.c * 0.105;
            let xy = p0 + tg * salong + ro * (rrad * cos(ang));
            pos[k] = vec3<f32>(xy.x, xy.y, rrad * sin(ang));
            let fn_v = mat_U[U_CHFN + c * 11u + k];
            let mag = abs(fn_v);
            let wp = 0.5 * (1.0 + tanh(12.0 * fn_v));
            let base = wp * vec3<f32>(1.00, 0.44, 0.045) * 1.85 + (1.0 - wp) * vec3<f32>(0.07, 0.50, 1.00) * 2.05;
            let edge = safe_pow(max(sin(PI_F * uu), 0.0), 0.72);
            let inten = (0.14 + 7.60 * safe_pow(mag, 1.32)) * edge * mat_U[U_CHLUMT + k] * p.a * glint;
            col[k] = base * inten;
            rad[k] = p.rad * mat_U[U_CHRADT + k] * (0.42 + 1.25 * mag);
            opac[k] = clamp((0.26 + 0.62 * safe_pow(mag, 0.85)) * edge * (1.0 + 0.12 * (glint - 1.0) / 0.25), 0.12, 0.90);
        }
    }

    let gin = mat_U[U_SCAL + S_GIN];
    if (gin > 0.0 && ((kind == 0u && vessel == 10u) || kind == 3u)) {
        let hc = vec3<f32>(mat_U[U_SCAL + S_HEROCX], mat_U[U_SCAL + S_HEROCY], 0.0);
        for (var k: u32 = 0u; k < 11u; k = k + 1u) {
            let q = pos[k] - hc;
            let uu = (q.x * q.x + q.y * q.y) / (RV * RV);
            let ww = q.z / HV;
            let du = 1.0 - 2.0 * uu - ww * ww;
            let dw = -2.0 * uu * ww;
            var n = vec3<f32>(du * 2.0 * q.x / (RV * RV), du * 2.0 * q.y / (RV * RV), dw / HV);
            n = n / (length(n) + 1e-12);
            var v = pos[k] - cam;
            v = v / (length(v) + 1e-12);
            let t = clamp(abs(dot(n, v)) / 0.5, 0.0, 1.0);
            let soft = t * t * (3.0 - 2.0 * t);
            opac[k] = opac[k] * (1.0 - gin * (1.0 - soft));
        }
    }

    var side: array<vec3<f32>, 11>;
    var hw: array<f32, 11>;
    var maxratio: f32 = 1.0;
    let cappx = mat_U[U_SCAL + S_CAPPX];
    for (var k: u32 = 0u; k < 11u; k = k + 1u) {
        var tg: vec3<f32>;
        if (k == 0u) {
            tg = pos[1] - pos[0];
        } else if (k == 10u) {
            tg = pos[10] - pos[9];
        } else {
            tg = pos[k + 1u] - pos[k - 1u];
        }
        tg = tg / (length(tg) + 1e-9);
        let tocam = cam - pos[k];
        let sd = cross(tg, tocam);
        side[k] = sd / (length(sd) + 1e-9);
        hw[k] = rad[k] * 1.85;
        if (cappx > 0.0) {
            let lim = 0.5 * cappx * 1.875e-4 * length(tocam);
            maxratio = max(maxratio, hw[k] / max(lim, 1e-12));
        }
    }
    for (var k: u32 = 0u; k < 11u; k = k + 1u) {
        mat_out[tid * 11u + k] = pack_point(pos[k], opac[k], side[k] * (hw[k] / maxratio), col[k]);
    }
}

// ------------------------------------------------------------------ ribbons & halos
@group(0) @binding(0) var<storage, read> rib_pts: array<Point>;
@group(0) @binding(1) var<uniform> rib_ru: RenderU;

struct RibbonV {
    @builtin(position) position: vec4<f32>,
    @location(0) rel: vec3<f32>,
    @location(1) col: vec4<f32>,
    @location(2) @interpolate(linear, center) d: f32,
    @location(3) @interpolate(linear, center) w: f32,
    @location(4) @interpolate(linear, center) a: f32,
};

fn screen_px(pw: vec3<f32>, camPos: vec4<f32>, right: vec4<f32>, up: vec4<f32>, fwd: vec4<f32>, halfSize: vec2<f32>) -> vec2<f32> {
    let r = pw - camPos.xyz;
    let z = max(dot(r, fwd.xyz), 0.02);
    return vec2<f32>(dot(r, right.xyz) * right.w, dot(r, up.xyz) * up.w) / z * halfSize;
}

fn ribbon_cov(d: f32, w: f32, a: f32) -> f32 {
    return smoothstep(-a, a, d + w) - smoothstep(-a, a, d - w);
}

fn ground_coc(s: vec2<f32>, ru: RenderU) -> f32 {
    let q = s / (vec2<f32>(ru.p2.y, ru.p2.z) * 0.5);
    let dz = ru.fwd.z + ru.right.z * (q.x / ru.right.w) + ru.up.z * (q.y / ru.up.w);
    let h = ru.dof.y - ru.camPos.z;
    let zg = select(1e9, h / dz, dz < -1e-6 && h < 0.0);
    return ru.dof.x * abs(zg - ru.lens.y) / zg;
}

@vertex
fn ribbon_vs(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> RibbonV {
    let k = vid >> 1u;
    let sgn = select(-1.0, 1.0, (vid & 1u) != 0u);
    let p = rib_pts[iid * 11u + k];
    let c = vec3<f32>(p.px, p.py, p.pz);
    let sd = vec3<f32>(p.sx, p.sy, p.sz);
    let hwm = length(sd);
    let relc = c - rib_ru.camPos.xyz;
    let zv = dot(relc, rib_ru.fwd.xyz);
    let pxPerM = rib_ru.fwd.w / max(abs(zv), 0.02);
    let wpx = hwm * pxPerM;
    let dir = select(vec3<f32>(0.0), sd / hwm, hwm > 0.0);
    let hs = vec2<f32>(rib_ru.p2.y, rib_ru.p2.z) * 0.5;
    let s0 = screen_px(c, rib_ru.camPos, rib_ru.right, rib_ru.up, rib_ru.fwd, hs);
    let s1 = screen_px(c + dir * (4.0 / pxPerM), rib_ru.camPos, rib_ru.right, rib_ru.up, rib_ru.fwd, hs);
    var nrm = s1 - s0;
    let nl = length(nrm);
    nrm = select(vec2<f32>(0.0), nrm / nl, nl > 1e-5);
    let mv = screen_px(c, rib_ru.bPos, rib_ru.bRight, rib_ru.bUp, rib_ru.bFwd, hs)
           - screen_px(c, rib_ru.aPos, rib_ru.aRight, rib_ru.aUp, rib_ru.aFwd, hs);
    let lperp = dot(mv, nrm);
    let sig2 = rib_ru.lens.z * rib_ru.lens.z + lperp * lperp * (1.0 / 12.0);
    let ka = min(sqrt(5.0 * sig2), rib_ru.lens.w);
    let we = wpx + ka;
    let rel = relc + dir * (sgn * we / pxPerM);
    let xv = dot(rel, rib_ru.right.xyz);
    let yv = dot(rel, rib_ru.up.xyz);
    let z2 = dot(rel, rib_ru.fwd.xyz);
    let n = rib_ru.p0.z;
    let f = rib_ru.p0.w;
    var o: RibbonV;
    var pos4 = vec4<f32>(xv * rib_ru.right.w, yv * rib_ru.up.w, (z2 - n) * f / (f - n), z2);
    if (hwm <= 0.0) {
        pos4 = vec4<f32>(0.0, 0.0, -1.0, 1.0);
    }
    o.position = pos4;
    o.rel = rel;
    o.col = vec4<f32>(p.cr, p.cg, p.cb, p.opac);
    o.d = sgn * we;
    o.w = wpx;
    o.a = ka;
    return o;
}

@fragment
fn ribbon_fs(in: RibbonV) -> @location(0) vec4<f32> {
    let cov = ribbon_cov(in.d, in.w, in.a);
    let fade = smoothstep(0.10, 0.45, length(in.rel));
    let a = in.col.a * fade * cov;
    return vec4<f32>(in.col.rgb * (rib_ru.p0.x * fade), a);
}

// ------------------------------------------------------------------ core ring and its sleeve
struct RingV {
    @builtin(position) position: vec4<f32>,
    @location(0) rel: vec3<f32>,
    @location(1) col: vec4<f32>,
    @location(2) @interpolate(linear, center) d: f32,
    @location(3) @interpolate(linear, center) w: f32,
    @location(4) @interpolate(linear, center) a: f32,
    @location(5) @interpolate(linear, center) l: f32,
    @location(6) @interpolate(linear, center) rc: f32,
};

@vertex
fn ring_vs(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> RingV {
    let k = vid >> 1u;
    let sgn = select(-1.0, 1.0, (vid & 1u) != 0u);
    let p = rib_pts[iid * 11u + k];
    let c = vec3<f32>(p.px, p.py, p.pz);
    let sd = vec3<f32>(p.sx, p.sy, p.sz);
    let hwm = length(sd);
    let relc = c - rib_ru.camPos.xyz;
    let zv = dot(relc, rib_ru.fwd.xyz);
    let pxPerM = rib_ru.fwd.w / max(abs(zv), 0.02);
    let wpx = hwm * pxPerM;
    let dir = select(vec3<f32>(0.0), sd / hwm, hwm > 0.0);
    let hs = vec2<f32>(rib_ru.p2.y, rib_ru.p2.z) * 0.5;
    let s0 = screen_px(c, rib_ru.camPos, rib_ru.right, rib_ru.up, rib_ru.fwd, hs);
    let s1 = screen_px(c + dir * (4.0 / pxPerM), rib_ru.camPos, rib_ru.right, rib_ru.up, rib_ru.fwd, hs);
    var nrm = s1 - s0;
    let nl = length(nrm);
    nrm = select(vec2<f32>(0.0), nrm / nl, nl > 1e-5);
    let mv = screen_px(c, rib_ru.bPos, rib_ru.bRight, rib_ru.bUp, rib_ru.bFwd, hs)
           - screen_px(c, rib_ru.aPos, rib_ru.aRight, rib_ru.aUp, rib_ru.aFwd, hs);
    let lperp = abs(dot(mv, nrm));
    let ka = min(sqrt(5.0 * (rib_ru.lens.z * rib_ru.lens.z)), rib_ru.lens.w);
    let rc = select(0.0, 0.5 * ground_coc(s0, rib_ru), rib_ru.dof.x > 0.0);
    let we = wpx + 0.5 * lperp + ka + rc;
    let rel = relc + dir * (sgn * we / pxPerM);
    let xv = dot(rel, rib_ru.right.xyz);
    let yv = dot(rel, rib_ru.up.xyz);
    let z2 = dot(rel, rib_ru.fwd.xyz);
    let n = rib_ru.p0.z;
    let f = rib_ru.p0.w;
    let per = u32(max(rib_ru.ringp.w, 1.0));
    let drawn = ((u32(rib_ru.ringp.z) >> (iid / per)) & 1u) != 0u;
    var o: RingV;
    var pos4 = vec4<f32>(xv * rib_ru.right.w, yv * rib_ru.up.w, (z2 - n) * f / (f - n), z2);
    if (hwm <= 0.0 || !drawn) {
        pos4 = vec4<f32>(0.0, 0.0, -1.0, 1.0);
    }
    o.position = pos4;
    o.rel = rel;
    o.col = vec4<f32>(p.cr, p.cg, p.cb, p.opac);
    o.d = sgn * we;
    o.w = wpx;
    o.a = ka;
    o.l = lperp / max(rib_ru.ringp.x, 1.0);
    o.rc = rc;
    return o;
}

@fragment
fn ring_fs(in: RingV) -> @location(0) vec4<f32> {
    let n = i32(clamp(rib_ru.ringp.x, 1.0, 8.0));
    let F = in.w + 0.5 * in.l;
    var acc: f32 = 0.0;
    for (var k: i32 = 0; k < n; k = k + 1) {
        acc = acc + ribbon_cov(in.d - (f32(k) - 0.5 * f32(n - 1)) * in.l, F, in.a);
    }
    let fade = smoothstep(0.10, 0.45, length(in.rel));
    let w2 = in.col.a * fade * acc / f32(n);
    return vec4<f32>(w2, w2 * in.w / F, 0.0, 1.0);
}

fn semi_cdf(t_in: f32) -> f32 {
    let t = clamp(t_in, -1.0, 1.0);
    return 0.5 + (t * sqrt(max(1.0 - t * t, 0.0)) + asin(t)) * 0.31830989;
}

@fragment
fn ring_lens_fs(in: RingV) -> @location(0) vec4<f32> {
    let n = i32(clamp(rib_ru.ringp.x, 1.0, 8.0));
    let F = in.w + 0.5 * in.l;
    let rc = max(in.rc, 1e-3);
    var cov: f32 = 0.0;
    var light: f32 = 0.0;
    for (var k: i32 = 0; k < n; k = k + 1) {
        let u = in.d - (f32(k) - 0.5 * f32(n - 1)) * in.l;
        let f = ribbon_cov(u, F + rc, in.a);
        cov = cov + f;
        light = light + f * (semi_cdf((u + F) / rc) - semi_cdf((u - F) / rc));
    }
    let fade = smoothstep(0.10, 0.45, length(in.rel));
    let k0 = in.col.a * fade / f32(n);
    let T = textureSampleLevel(rt_hdr, rt_samp, in.position.xy / vec2<f32>(rib_ru.p2.y, rib_ru.p2.z), 0.0).a;
    return vec4<f32>(k0 * cov, k0 * light * (in.w / F) * T, 0.0, 1.0);
}

@fragment
fn halo_fs(in: RingV) -> @location(0) vec4<f32> {
    let n = i32(clamp(rib_ru.ringp.x, 1.0, 8.0));
    let Fc = rib_ru.ringp.y * in.w + 0.5 * in.l;
    let Rh = in.w + 0.5 * in.a;
    let g = 0.5 * in.l * 0.7745967;
    var sn: f32 = 0.0;
    var sh: f32 = 0.0;
    for (var k: i32 = 0; k < n; k = k + 1) {
        let u = in.d - (f32(k) - 0.5 * f32(n - 1)) * in.l;
        let A = select(0.0, ribbon_cov(u, Fc, in.a), rib_ru.ring.w > 0.5);
        let oma = 1.0 - A;
        sn = sn + oma;
        if (oma > 0.0 && abs(u) - g < Rh) {
            let x = clamp(vec3<f32>(u - g, u, u + g) / Rh, vec3<f32>(-1.0), vec3<f32>(1.0));
            let P = safe_pow3(max(vec3<f32>(1.0) - x * x, vec3<f32>(0.0)), 1.4);
            let Pk = (5.0 * P.x + 8.0 * P.y + 5.0 * P.z) * (1.0 / 18.0);
            sh = sh + oma * Pk;
        }
    }
    let h = (in.w / Rh) * sh / max(sn, 1e-3);
    let fade = smoothstep(0.10, 0.45, length(in.rel));
    return vec4<f32>(in.col.rgb * (h * fade), 0.0);
}

// ------------------------------------------------------------------ fullscreen vertex & stage
struct FsV {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn fs_vs(@builtin(vertex_index) vid: u32) -> FsV {
    let p = vec2<f32>(f32((vid << 1u) & 2u), f32(vid & 2u));
    var o: FsV;
    o.position = vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
    o.uv = vec2<f32>(p.x, 1.0 - p.y);
    return o;
}

@group(0) @binding(0) var<uniform> su: StageU;
@group(0) @binding(1) var<uniform> glass_pick: vec4<f32>;
@group(0) @binding(2) var<uniform> glass_lay: vec4<f32>;

fn pixel_ray(uv: vec2<f32>) -> vec3<f32> {
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    return normalize(su.fwd.xyz + su.right.xyz * (ndc.x * su.right.w) + su.up.xyz * (ndc.y * su.up.w));
}

fn ground_light(p: vec3<f32>, v: vec3<f32>, lpos: vec3<f32>, lcol: vec3<f32>, cd: f32, softR: f32, specScale: f32, attR: f32) -> vec3<f32> {
    let L = lpos - p;
    let d2 = dot(L, L);
    let d = sqrt(d2);
    let l = L / d;
    let nol = max(l.z, 0.0);
    let att4 = attR * attR * attR * attR;
    let win = clamp(1.0 - (d2 * d2) / att4, 0.0, 1.0);
    let E = cd / d2 * win * win * nol;
    let h = normalize(l + v);
    let noh = max(h.z, 0.0);
    let nov = max(v.z, 1e-4);
    let voh = max(dot(v, h), 0.0);
    var a2: f32 = 0.00332;
    let ss = clamp(softR / d, 0.0, 1.0);
    a2 = clamp(a2 + ss * ss / (voh * 3.6 + 0.4), 0.0, 1.0);
    let dn = noh * noh * (a2 - 1.0) + 1.0;
    let D = a2 / (PI_F * dn * dn);
    let al = sqrt(a2);
    let vis = 0.5 / (nol * (nov * (1.0 - al) + al) + nov * (nol * (1.0 - al) + al) + 1e-5);
    let omv = 1.0 - voh;
    let omv2 = omv * omv;
    let fc = omv2 * omv2 * omv;
    let F = fc + (1.0 - fc) * 0.040;
    let base = vec3<f32>(0.011, 0.013, 0.018) * 0.95;
    return lcol * E * (base * (1.0 / PI_F) + D * vis * F * specScale);
}

@fragment
fn ground_fs(in: FsV) -> @location(0) vec4<f32> {
    let dir = pixel_ray(in.uv);
    let o = su.camPos.xyz;
    let zg = su.params.x;
    if (dir.z >= -1e-5 || o.z <= zg) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let t = (zg - o.z) / dir.z;
    let p = o + dir * t;
    let v = -dir;
    var acc = vec3<f32>(0.0);
    for (var j: u32 = 0u; j < 12u; j = j + 1u) {
        acc = acc + ground_light(p, v, vec3<f32>(su.vessel[j].xy, 0.15), vec3<f32>(0.503, 0.617, 0.752), su.vessel[j].w, 2.4, 0.52, 18.0);
        let ic = su.chanA[j].z;
        if (ic > 0.0) {
            let code = su.chanA[j].w;
            var cc: vec3<f32>;
            if (code < 0.5) {
                cc = vec3<f32>(0.565, 0.659, 0.716);
            } else if (code < 1.5) {
                cc = vec3<f32>(0.122, 0.445, 0.871);
            } else {
                cc = vec3<f32>(0.855, 0.445, 0.093);
            }
            acc = acc + ground_light(p, v, vec3<f32>(su.chanA[j].xy, 0.10), cc, ic, 1.8, 0.65, 14.0);
        }
    }
    return vec4<f32>(acc * su.params.z, 1.0);
}

struct GlassAcc {
    acc: vec3<f32>,
    T: f32,
};

fn glass_layer(N: vec3<f32>, V: vec3<f32>, wp: vec3<f32>, depth: f32, litGain: f32, st: GlassAcc) -> GlassAcc {
    let nov = max(dot(N, V), 0.0);
    let om = 1.0 - nov;
    let om2 = om * om;
    let f4 = 0.01 + 0.99 * om2 * om2;
    let f5 = om2 * om2 * om;
    let nz = clamp(N.z, 0.0, 1.0);
    var em = f5 * vec3<f32>(0.24, 0.31, 0.42)
           + nz * nz * (0.02 + 0.98 * safe_pow(om, 2.8)) * vec3<f32>(0.032, 0.042, 0.056);
    let R = 2.0 * dot(N, V) * N - V;
    let sbd = normalize(vec3<f32>(0.0, 0.0, 13.5) - wp);
    let rdot = dot(R, sbd);
    var sb: f32 = 0.0;
    if (rdot > 0.0 && nz > 0.0 && wp.z > 0.10) {
        let r2 = rdot * rdot;
        let r4 = r2 * r2;
        let r8 = r4 * r4;
        let r16 = r8 * r8;
        let r32 = r16 * r16;
        let r64 = r32 * r32;
        sb = (r64 * r16 * r4) * nz * clamp((wp.z * 100.0 - 10.0) / 30.0, 0.0, 1.0);
    }
    em = em + sb * vec3<f32>(0.76, 0.82, 0.90);
    let fade = smoothstep(0.15, 1.0, depth);
    let op = clamp(mix(0.025, 0.48, f4) + 0.38 * sb, 0.0, 1.0) * fade;
    let lit = litGain * vec3<f32>(0.92, 0.96, 1.0) * vec3<f32>(1.0, 0.855, 0.752) * nz;
    let c = em * fade + lit;
    return GlassAcc(c * op + st.acc * (1.0 - op), st.T * (1.0 - op));
}

struct GlassV {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) j: u32,
    @location(2) @interpolate(flat) kind: u32,
};

@vertex
fn glass_vs(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> GlassV {
    let kind = iid / 12u;
    let i = iid % 12u;
    let ord_vec = su.order[i >> 2u];
    var ord_f: f32 = ord_vec.x;
    let lane = i & 3u;
    if (lane == 1u) { ord_f = ord_vec.y; }
    else if (lane == 2u) { ord_f = ord_vec.z; }
    else if (lane == 3u) { ord_f = ord_vec.w; }
    let j = u32(ord_f);

    var centre = su.vessel[j].xyz;
    var rad: f32 = 1.62;
    if (kind == 0u) {
        centre = centre + vec3<f32>(su.chanB[j].xy, 0.0) * 2.174;
        rad = 0.62;
    }
    let rel = centre - su.camPos.xyz;
    let zv = dot(rel, su.fwd.xyz);
    let xv = dot(rel, su.right.xyz);
    let yv = dot(rel, su.up.xyz);
    var lo = vec2<f32>(-1.0);
    var hi = vec2<f32>(1.0);
    if (zv > rad * 1.05) {
        let cn = vec2<f32>(xv / su.right.w, yv / su.up.w);
        let ext = vec2<f32>(rad / su.right.w, rad / su.up.w) * 1.05;
        let zn = zv - rad;
        let zf = zv + rad;
        let a0 = (cn - ext) / zn;
        let a1 = (cn - ext) / zf;
        let b0 = (cn + ext) / zn;
        let b1 = (cn + ext) / zf;
        lo = max(min(a0, a1), vec2<f32>(-1.0));
        hi = min(max(b0, b1), vec2<f32>(1.0));
        if (lo.x >= hi.x || lo.y >= hi.y) {
            lo = vec2<f32>(2.0);
            hi = vec2<f32>(2.0);
        }
    } else if (zv < -rad) {
        lo = vec2<f32>(2.0);
        hi = vec2<f32>(2.0);
    }
    let bin = select(su.chanB[j].z, su.chanB[j].w, kind == 0u);
    if (bin != glass_pick.x) {
        lo = vec2<f32>(2.0);
        hi = vec2<f32>(2.0);
    }
    let corner = vec2<f32>(select(lo.x, hi.x, (vid & 1u) != 0u), select(lo.y, hi.y, (vid & 2u) != 0u));
    var o: GlassV;
    o.position = vec4<f32>(corner, 0.0, 1.0);
    o.uv = vec2<f32>(corner.x * 0.5 + 0.5, 0.5 - corner.y * 0.5);
    o.j = j;
    o.kind = kind;
    return o;
}

fn glass_eval(uv: vec2<f32>, j: u32, kind: u32) -> vec4<f32> {
    let dir = pixel_ray(uv);
    let o = su.camPos.xyz;
    let V = -dir;
    var st = GlassAcc(vec3<f32>(0.0), 1.0);
    let lit = su.params.y;
    let c = su.vessel[j].xyz;
    let oc = o - c;
    if (kind == 1u) {
        let inv_ro = vec3<f32>(1.0 / 1.60, 1.0 / 1.60, 1.0 / 0.96);
        let os_o = oc * inv_ro;
        let ds_o = dir * inv_ro;
        let Ao = dot(ds_o, ds_o);
        let Bo = dot(os_o, ds_o);
        let Co = dot(os_o, os_o) - 1.0;
        let disc_o = Bo * Bo - Ao * Co;
        // Exact geometric early-exit: inner ellipsoid strictly lies inside outer ellipsoid
        if (Co > 0.0 && disc_o <= 0.0) {
            return vec4<f32>(0.0, 0.0, 0.0, 1.0);
        }
        // Composite inner wall (far side) first, then outer wall (near side) — bit-exact order
        let inv_ri = vec3<f32>(1.0 / 1.576, 1.0 / 1.576, 1.0 / 0.936);
        let os_i = oc * inv_ri;
        let ds_i = dir * inv_ri;
        let Ai = dot(ds_i, ds_i);
        let Bi = dot(os_i, ds_i);
        let Ci = dot(os_i, os_i) - 1.0;
        let disc_i = Bi * Bi - Ai * Ci;
        if (disc_i > 0.0) {
            let t = (-Bi + sqrt(disc_i)) / Ai;
            if (t > 0.0) {
                let p = o + dir * t;
                let N = -normalize((p - c) * (inv_ri * inv_ri));
                st = glass_layer(N, V, p, dot(p - o, su.fwd.xyz), lit, st);
            }
        }
        if (disc_o > 0.0 && Co > 0.0) {
            let t = (-Bo - sqrt(disc_o)) / Ao;
            if (t > 0.0) {
                let p = o + dir * t;
                let N = normalize((p - c) * (inv_ro * inv_ro));
                st = glass_layer(N, V, p, dot(p - o, su.fwd.xyz), lit, st);
            }
        }
    } else {
        let tg = su.chanB[j].xy;
        let ax = vec3<f32>(tg.x, tg.y, 0.0);
        let da = dot(dir, ax);
        let oa = dot(oc, ax);
        let dp = dir - ax * da;
        let op = oc - ax * oa;
        let A = dot(dp, dp);
        let B = dot(op, dp);
        if (A > 1e-9) {
            let op2 = dot(op, op);
            let Co = op2 - 0.138 * 0.138;
            let dd = B * B - A * Co;
            // Exact geometric early-exit: inner tube (r=0.123) lies strictly inside outer tube (r=0.138)
            if (Co > 0.0 && dd <= 0.0) {
                return vec4<f32>(0.0, 0.0, 0.0, 1.0);
            }
            let Ci = op2 - 0.123 * 0.123;
            let di = B * B - A * Ci;
            if (di > 0.0) {
                let t = (-B + sqrt(di)) / A;
                let sa = oa + da * t;
                if (t > 0.0 && sa > 1.588 && sa < 2.760) {
                    let p = o + dir * t;
                    let N = -normalize(op + dp * t);
                    st = glass_layer(N, V, p, dot(p - o, su.fwd.xyz), lit, st);
                }
            }
            if (dd > 0.0 && Co > 0.0) {
                let t = (-B - sqrt(dd)) / A;
                let sa = oa + da * t;
                if (t > 0.0 && sa > 1.588 && sa < 2.760) {
                    let p = o + dir * t;
                    let N = normalize(op + dp * t);
                    st = glass_layer(N, V, p, dot(p - o, su.fwd.xyz), lit, st);
                }
            }
        }
    }
    return vec4<f32>(st.acc, st.T);
}

@fragment
fn glass_fs(in: GlassV) -> @location(0) vec4<f32> {
    let g = glass_eval(in.uv, in.j, in.kind);
    if (g.a >= 1.0) {
        discard;
    }
    return g;
}

@fragment
fn glass_layer_fs(in: GlassV) -> @location(0) vec4<f32> {
    var g = glass_eval(in.uv + vec2<f32>( 0.125,  0.375) * glass_lay.xy, in.j, in.kind)
          + glass_eval(in.uv + vec2<f32>(-0.375,  0.125) * glass_lay.xy, in.j, in.kind)
          + glass_eval(in.uv + vec2<f32>(-0.125, -0.375) * glass_lay.xy, in.j, in.kind)
          + glass_eval(in.uv + vec2<f32>( 0.375, -0.125) * glass_lay.xy, in.j, in.kind);
    g = g * 0.25;
    if (g.a >= 1.0) {
        discard;
    }
    return g;
}

// ------------------------------------------------------------------ blit & bloom & tone
@group(0) @binding(0) var post_samp: sampler;
@group(0) @binding(1) var post_tex0: texture_2d<f32>;
@group(0) @binding(2) var post_tex1: texture_2d<f32>;
@group(0) @binding(3) var<uniform> post_ru: RenderU;
@group(0) @binding(4) var<uniform> post_k: vec4<f32>;

@fragment
fn blit_fs(in: FsV) -> @location(0) vec4<f32> {
    return vec4<f32>(textureSample(post_tex0, post_samp, in.uv).rgb, 1.0);
}

@fragment
fn gather_fs(in: FsV) -> @location(0) vec4<f32> {
    let s = vec2<f32>(in.uv.x - 0.5, 0.5 - in.uv.y) * vec2<f32>(post_ru.p2.y, post_ru.p2.z);
    let c = ground_coc(s, post_ru);
    let R = sqrt(max(c * c - post_ru.dof.w, 0.0)) / (2.0 * post_ru.dof.z);
    let R2 = R * R;
    var Rk: f32;
    if (R2 < 1.2) {
        Rk = 0.5 + R2 / (4.0 * (2.0 - R2));
    } else {
        Rk = sqrt(R2 - 0.412);
    }
    let n = clamp(i32(ceil(Rk - 0.5)), 0, 6);
    let p = vec2<i32>(in.position.xy);
    let hi = vec2<i32>(textureDimensions(post_tex0)) - vec2<i32>(1, 1);
    if (n == 0) {
        return textureLoad(post_tex0, clamp(p, vec2<i32>(0, 0), hi), 0);
    }
    var acc = vec4<f32>(0.0);
    var wsum: f32 = 0.0;
    for (var y: i32 = -n; y <= n; y = y + 1) {
        for (var x: i32 = -n; x <= n; x = x + 1) {
            let w = clamp(Rk + 0.5 - length(vec2<f32>(f32(x), f32(y))), 0.0, 1.0);
            if (w > 0.0) {
                let coord = clamp(p + vec2<i32>(x, y), vec2<i32>(0, 0), hi);
                acc = acc + w * textureLoad(post_tex0, coord, 0);
                wsum = wsum + w;
            }
        }
    }
    return acc / wsum;
}

fn bright_part(c: vec3<f32>, p0_y: f32, p1_y: f32) -> vec3<f32> {
    let lum = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)) * p0_y;
    let amt = select(clamp((lum - p1_y) * 0.5, 0.0, 1.0), 1.0, p1_y < 0.0);
    return c * amt;
}

@fragment
fn bright_fs(in: FsV) -> @location(0) vec4<f32> {
    let h = textureSample(post_tex0, post_samp, in.uv);
    let cv = textureSample(post_tex1, post_samp, in.uv).rg;
    let w2 = clamp(cv.r, 0.0, 1.0);
    if (w2 <= 0.0) {
        if (post_ru.p1.y >= 0.0 && max(h.r, max(h.g, h.b)) * post_ru.p0.y <= post_ru.p1.y) {
            return vec4<f32>(0.0, 0.0, 0.0, 1.0);
        }
        return vec4<f32>(bright_part(h.rgb, post_ru.p0.y, post_ru.p1.y), 1.0);
    }
    let w = min(cv.g, w2);
    let c = (1.0 - w2) * bright_part(h.rgb, post_ru.p0.y, post_ru.p1.y)
          + w2 * bright_part(h.rgb + (h.a * w / w2) * post_ru.ring.rgb, post_ru.p0.y, post_ru.p1.y);
    return vec4<f32>(c, 1.0);
}

@fragment
fn down_fs(in: FsV) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(post_tex0));
    let px = 1.0 / dims;
    var c = textureSample(post_tex0, post_samp, in.uv).rgb * 4.0;
    c = c + textureSample(post_tex0, post_samp, in.uv + px * vec2<f32>(-1.0, -1.0)).rgb;
    c = c + textureSample(post_tex0, post_samp, in.uv + px * vec2<f32>( 1.0, -1.0)).rgb;
    c = c + textureSample(post_tex0, post_samp, in.uv + px * vec2<f32>(-1.0,  1.0)).rgb;
    c = c + textureSample(post_tex0, post_samp, in.uv + px * vec2<f32>( 1.0,  1.0)).rgb;
    return vec4<f32>(c / 8.0, 1.0);
}

@fragment
fn up_fs(in: FsV) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(post_tex0));
    let px = 0.5 / dims;
    var c = textureSample(post_tex0, post_samp, in.uv + px * vec2<f32>(-2.0, 0.0)).rgb;
    c = c + textureSample(post_tex0, post_samp, in.uv + px * vec2<f32>( 2.0, 0.0)).rgb;
    c = c + textureSample(post_tex0, post_samp, in.uv + px * vec2<f32>( 0.0, -2.0)).rgb;
    c = c + textureSample(post_tex0, post_samp, in.uv + px * vec2<f32>( 0.0,  2.0)).rgb;
    c = c + textureSample(post_tex0, post_samp, in.uv + px * vec2<f32>(-1.0,  1.0)).rgb * 2.0;
    c = c + textureSample(post_tex0, post_samp, in.uv + px * vec2<f32>( 1.0,  1.0)).rgb * 2.0;
    c = c + textureSample(post_tex0, post_samp, in.uv + px * vec2<f32>(-1.0, -1.0)).rgb * 2.0;
    c = c + textureSample(post_tex0, post_samp, in.uv + px * vec2<f32>( 1.0, -1.0)).rgb * 2.0;
    return vec4<f32>(c * (post_k.x / 12.0), 1.0);
}

fn film_curve(ap1: vec3<f32>, slope: f32) -> vec3<f32> {
    let AP1_2_AP0 = mat3x3<f32>(
        vec3<f32>(0.6954522414, 0.0447945634, -0.0055258826),
        vec3<f32>(0.1406786965, 0.8596711185, 0.0040252103),
        vec3<f32>(0.1638690622, 0.0955343182, 1.0015006723)
    );
    let AP0_2_AP1 = mat3x3<f32>(
        vec3<f32>(1.4514393161, -0.0765537734, 0.0083161484),
        vec3<f32>(-0.2365107469, 1.1762296998, -0.0060324498),
        vec3<f32>(-0.2149285693, -0.0996759264, 0.9977163014)
    );
    let AP1_Y = vec3<f32>(0.2722287168, 0.6740817658, 0.0536895174);
    var ap0 = AP1_2_AP0 * ap1;
    let mn = min(ap0.r, min(ap0.g, ap0.b));
    let mx = max(ap0.r, max(ap0.g, ap0.b));
    let sat = (max(mx, 1e-10) - max(mn, 1e-10)) / max(mx, 1e-2);
    let r = ap0.r;
    let g = ap0.g;
    let b = ap0.b;
    let chroma = sqrt(max(b * (b - g) + g * (g - r) + r * (r - b), 0.0));
    let yc = (b + g + r + 1.75 * chroma) / 3.0;
    let sx = (sat - 0.4) / 0.2;
    let sg = select(1.0, -1.0, sx < 0.0);
    let tt = max(1.0 - abs(0.5 * sx), 0.0);
    let sig = (1.0 + sg * (1.0 - tt * tt)) * 0.5;
    let glowGain = 0.05 * sig;
    let glowMid: f32 = 0.08;
    var glow: f32;
    if (yc <= (2.0 / 3.0) * glowMid) {
        glow = glowGain;
    } else if (yc >= 2.0 * glowMid) {
        glow = 0.0;
    } else {
        glow = glowGain * (glowMid / yc - 0.5);
    }
    ap0 = ap0 * (1.0 + glow);

    var hue: f32 = 0.0;
    if (!(ap0.r == ap0.g && ap0.g == ap0.b)) {
        hue = (180.0 / PI_F) * atan2(sqrt(3.0) * (ap0.g - ap0.b), 2.0 * ap0.r - ap0.g - ap0.b);
    }
    if (hue < 0.0) { hue = hue + 360.0; }
    var ch = hue;
    if (ch < -180.0) { ch = ch + 360.0; }
    else if (ch > 180.0) { ch = ch - 360.0; }
    var hw = smoothstep(0.0, 1.0, 1.0 - abs(2.0 * ch / 135.0));
    hw = hw * hw;
    ap0.r = ap0.r + hw * sat * (0.03 - ap0.r) * (1.0 - 0.82);

    var wc = max(AP0_2_AP1 * ap0, vec3<f32>(0.0));
    wc = mix(vec3<f32>(dot(wc, AP1_Y)), wc, 0.96);

    let toe: f32 = 0.55;
    let shoulder: f32 = 0.26;
    let blackClip: f32 = 0.0;
    let whiteClip: f32 = 0.04;
    let toeScale = 1.0 + blackClip - toe;
    let shoulderScale = 1.0 + whiteClip - shoulder;
    let inMatch: f32 = 0.18;
    let outMatch: f32 = 0.18;
    let bt = (outMatch + blackClip) / toeScale - 1.0;
    let toeMatch = log10_f32(inMatch) - 0.5 * log((1.0 + bt) / (1.0 - bt)) * (toeScale / slope);
    let straightMatch = (1.0 - toe) / slope - toeMatch;
    let shoulderMatch = shoulder / slope - straightMatch;
    let lc = log10_vec3(max(wc, vec3<f32>(1e-10)));
    let straight = slope * (lc + straightMatch);
    var toeC = (-blackClip) + (2.0 * toeScale) / (1.0 + exp((-2.0 * slope / toeScale) * (lc - toeMatch)));
    var shC = (1.0 + whiteClip) - (2.0 * shoulderScale) / (1.0 + exp((2.0 * slope / shoulderScale) * (lc - shoulderMatch)));
    toeC = select(straight, toeC, lc < vec3<f32>(toeMatch));
    shC = select(straight, shC, lc > vec3<f32>(shoulderMatch));
    var t = clamp((lc - toeMatch) / (shoulderMatch - toeMatch), vec3<f32>(0.0), vec3<f32>(1.0));
    if (shoulderMatch < toeMatch) {
        t = vec3<f32>(1.0) - t;
    }
    t = (vec3<f32>(3.0) - 2.0 * t) * t * t;
    var tone = mix(toeC, shC, t);
    tone = mix(vec3<f32>(dot(tone, AP1_Y)), tone, 0.93);
    return max(tone, vec3<f32>(0.0));
}

fn hash12(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    p3 = p3 + vec3<f32>(dot(p3, p3.yzx + vec3<f32>(33.33)));
    return fract((p3.x + p3.y) * p3.z);
}

fn display_linear(c: vec3<f32>, vig2: f32, ru: RenderU) -> vec3<f32> {
    let sRGB_2_AP1 = mat3x3<f32>(
        vec3<f32>(0.61319, 0.07021, 0.02062),
        vec3<f32>(0.33951, 0.91634, 0.10957),
        vec3<f32>(0.04737, 0.01345, 0.86961)
    );
    let AP1_2_sRGB = mat3x3<f32>(
        vec3<f32>(1.70505, -0.13026, -0.02400),
        vec3<f32>(-0.62179, 1.14080, -0.12897),
        vec3<f32>(-0.08326, -0.01055, 1.15297)
    );
    let AP1_Y = vec3<f32>(0.2722287168, 0.6740817658, 0.0536895174);
    var ap1 = sRGB_2_AP1 * (c * (ru.p0.y * vig2));
    ap1 = max(mix(vec3<f32>(dot(ap1, AP1_Y)), ap1, ru.p1.z), vec3<f32>(0.0));
    return clamp(AP1_2_sRGB * film_curve(ap1, ru.p2.x), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn vignette2(uv: vec2<f32>, ru: RenderU) -> f32 {
    let asp = ru.p2.z / ru.p2.y;
    let q = (uv - vec2<f32>(0.5)) * vec2<f32>(1.0, asp) * (2.0 * 1.41421356 / sqrt(1.0 + asp * asp)) * ru.p1.w;
    let vig = 1.0 / (1.0 + dot(q, q));
    return vig * vig;
}

fn display_encode(lin: vec3<f32>, fragPos: vec2<f32>, ru: RenderU) -> vec4<f32> {
    let lo = lin * 12.92;
    let hi = 1.055 * safe_pow3(lin, 1.0 / 2.4) - vec3<f32>(0.055);
    let srgb = select(hi, lo, lin <= vec3<f32>(0.0031308));
    let gr = (hash12(fragPos + vec2<f32>(ru.p2.w * 97.0)) - 0.5) * ru.p2.w;
    return vec4<f32>(clamp(srgb + vec3<f32>(gr), vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}

@fragment
fn tone_fs(in: FsV) -> @location(0) vec4<f32> {
    let c = textureSample(post_tex0, post_samp, in.uv).rgb + textureSample(post_tex1, post_samp, in.uv).rgb * post_ru.p1.x;
    return display_encode(display_linear(c, vignette2(in.uv, post_ru), post_ru), in.position.xy, post_ru);
}

@group(1) @binding(0) var rt_samp: sampler;
@group(1) @binding(1) var rt_hdr: texture_2d<f32>;
@group(1) @binding(2) var rt_bloom: texture_2d<f32>;
@group(1) @binding(3) var rt_cover: texture_2d<f32>;

@fragment
fn ring_tone_fs(in: RingV) -> @location(0) vec4<f32> {
    let uv = in.position.xy / vec2<f32>(rib_ru.p2.y, rib_ru.p2.z);
    let cv = textureSampleLevel(rt_cover, rt_samp, uv, 0.0).rg;
    let w2 = clamp(cv.r, 0.0, 1.0);
    let w = min(cv.g, w2);
    if (w2 <= 0.0) {
        discard;
    }
    let h = textureSampleLevel(rt_hdr, rt_samp, uv, 0.0);
    let c = h.rgb + textureSampleLevel(rt_bloom, rt_samp, uv, 0.0).rgb * rib_ru.p1.x;
    let vig2 = vignette2(uv, rib_ru);
    var lin: vec3<f32>;
    if (rib_ru.ring.w > 0.5) {
        lin = w2 * display_linear(c + (h.a * w / w2) * rib_ru.ring.rgb, vig2, rib_ru)
            + (1.0 - w2) * display_linear(c, vig2, rib_ru);
    } else {
        lin = display_linear(c + (h.a * w) * rib_ru.ring.rgb, vig2, rib_ru);
    }
    return display_encode(lin, in.position.xy, rib_ru);
}

// ------------------------------------------------------------------ GPU BT.709 NV12 packer (for fast G4/G5 encode pipe)
@group(0) @binding(0) var nv12_src: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> nv12_out: array<u32>;

fn rgb_to_y(rgb: vec3<f32>) -> u32 {
    // BT.709 limited-range Y in [16, 235]
    let y = 16.0 + 219.0 * (0.2126 * rgb.r + 0.7152 * rgb.g + 0.0722 * rgb.b);
    return u32(clamp(round(y), 16.0, 235.0));
}

fn rgb_to_uv(rgb: vec3<f32>) -> vec2<u32> {
    // BT.709 limited-range Cb, Cr in [16, 240]
    let u = 128.0 + 224.0 * (-0.114572106 * rgb.r - 0.385427894 * rgb.g + 0.5 * rgb.b);
    let v = 128.0 + 224.0 * ( 0.5 * rgb.r - 0.454152908 * rgb.g - 0.045847092 * rgb.b);
    return vec2<u32>(u32(clamp(round(u), 16.0, 240.0)), u32(clamp(round(v), 16.0, 240.0)));
}

// Each thread handles a 4x2 pixel tile -> writes 2 u32s to Y plane (4 px each row) and 1 u32 to UV plane (2x2 chroma x 2)
@compute @workgroup_size(16, 8)
fn bgra_to_nv12(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(nv12_src);
    let x0 = gid.x * 4u;
    let y0 = gid.y * 2u;
    if (x0 >= dims.x || y0 >= dims.y) {
        return;
    }
    let c00 = textureLoad(nv12_src, vec2<i32>(i32(x0 + 0u), i32(y0 + 0u)), 0).rgb;
    let c10 = textureLoad(nv12_src, vec2<i32>(i32(x0 + 1u), i32(y0 + 0u)), 0).rgb;
    let c20 = textureLoad(nv12_src, vec2<i32>(i32(x0 + 2u), i32(y0 + 0u)), 0).rgb;
    let c30 = textureLoad(nv12_src, vec2<i32>(i32(x0 + 3u), i32(y0 + 0u)), 0).rgb;
    let c01 = textureLoad(nv12_src, vec2<i32>(i32(x0 + 0u), i32(y0 + 1u)), 0).rgb;
    let c11 = textureLoad(nv12_src, vec2<i32>(i32(x0 + 1u), i32(y0 + 1u)), 0).rgb;
    let c21 = textureLoad(nv12_src, vec2<i32>(i32(x0 + 2u), i32(y0 + 1u)), 0).rgb;
    let c31 = textureLoad(nv12_src, vec2<i32>(i32(x0 + 3u), i32(y0 + 1u)), 0).rgb;

    let y_row0 = rgb_to_y(c00) | (rgb_to_y(c10) << 8u) | (rgb_to_y(c20) << 16u) | (rgb_to_y(c30) << 24u);
    let y_row1 = rgb_to_y(c01) | (rgb_to_y(c11) << 8u) | (rgb_to_y(c21) << 16u) | (rgb_to_y(c31) << 24u);

    let stride_u32 = dims.x >> 2u;
    nv12_out[y0 * stride_u32 + gid.x] = y_row0;
    nv12_out[(y0 + 1u) * stride_u32 + gid.x] = y_row1;

    let uv0 = rgb_to_uv((c00 + c10 + c01 + c11) * 0.25);
    let uv1 = rgb_to_uv((c20 + c30 + c21 + c31) * 0.25);
    let uv_base_u32 = (dims.x * dims.y) >> 2u;
    nv12_out[uv_base_u32 + gid.y * stride_u32 + gid.x] = uv0.x | (uv0.y << 8u) | (uv1.x << 16u) | (uv1.y << 24u);
}

// ==================================================================
// SOFTSPACE + SOFTERSPACE ACCELERATION KERNELS (M1, M2, M5, M6)
// ==================================================================

// ------------------------------------------------------------------ M1+M2+M5: Workgroup-cached active-range materialize
@group(0) @binding(5) var<uniform> mat_cfg: vec4<u32>;     // (base_tid, count, scatter_to_orig, flags)
@group(0) @binding(6) var<storage, read> mat_perm: array<u32>;

var<workgroup> wg_u: array<f32, 812>;
var<workgroup> wg_t: array<u32, 66>;

fn mul3_wg(off: u32, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        wg_u[off + 0u] * v.x + wg_u[off + 1u] * v.y + wg_u[off + 2u] * v.z,
        wg_u[off + 3u] * v.x + wg_u[off + 4u] * v.y + wg_u[off + 5u] * v.z,
        wg_u[off + 6u] * v.x + wg_u[off + 7u] * v.y + wg_u[off + 8u] * v.z
    );
}

fn materialize_fast_core(local_tid: u32) {
    let tid = mat_cfg.x + local_tid;
    let out_idx = select(tid, mat_perm[tid], mat_cfg.z != 0u);
    let p = mat_parts[tid];
    let kind = p.pmeta & 3u;
    let vessel = (p.pmeta >> 2u) & 15u;
    let sidx = (p.pmeta >> 6u) & 7u;
    let chan = (p.pmeta >> 9u) & 7u;

    let rr = wg_u[U_SCAL + S_RRING];
    let cam = vec3<f32>(wg_u[U_SCAL + S_CAMX], wg_u[U_SCAL + S_CAMY], wg_u[U_SCAL + S_CAMZ]);
    let detailW = wg_u[U_SCAL + S_DETAILW];

    if (kind == 3u && detailW <= 0.0) {
        let zero_pt = pack_point(vec3<f32>(rr, 0.0, 0.0), 0.0, vec3<f32>(0.0), vec3<f32>(0.0));
        for (var k: u32 = 0u; k < 11u; k = k + 1u) {
            mat_out[out_idx * 11u + k] = zero_pt;
        }
        return;
    }

    var pos: array<vec3<f32>, 11>;
    var col: array<vec3<f32>, 11>;
    var rad: array<f32, 11>;
    var opac: array<f32, 11>;

    if (kind == 0u || kind == 3u) {
        let a = wg_u[U_SHELLA + sidx];
        let cn = wg_u[U_CN + vessel];
        let sn = wg_u[U_SN + vessel];
        let cdx = wg_u[U_CAMDIRX + vessel];
        let cdy = wg_u[U_CAMDIRY + vessel];
        let se = wg_u[U_SLABEXT + vessel];
        let tintw = wg_u[U_SCAL + S_TINTK] * wg_u[U_STAB + vessel * 7u + chan];
        let htarget = wg_u[U_HUE + chan];
        let shimmer = p.a * (0.85 + 0.15 * sin(wg_u[U_SCAL + S_LOOP2] + p.b));
        let mult = select(1.0, detailW, kind == 3u);
        let inv_rv = 1.0 / RV;
        let inv_slab = 1.0 / 0.24;

        for (var k: u32 = 0u; k < 11u; k = k + 1u) {
            let P = addmod(p.p0, wg_t[T_MSTEP + sidx * 11u + k]);
            let cs = phase_cs(P, sidx);
            let u = 0.5 - a * cs.x;
            let su = sqrt(u);
            let w = a * cs.y / su;
            let L = addmod(p.l0, wg_t[T_LSTEP + k]);
            let lam = lattice_angle(L) + wg_u[U_BSWIRL + vessel * 11u + k];
            let sl = sin(lam);
            let cl = cos(lam);
            let X = su * sl;
            let Y = su * cl;
            let xl = RV * X;
            let yl = RV * Y;
            let zl = HV * w;
            let vzh = 1.0 - 2.0 * u - w * w;
            let vx = (RV * TPS) * (X * w + OSW * Y);
            let vy = (RV * TPS) * (Y * w - OSW * X);
            let vz = (HV * TPS) * vzh;
            let speed = sqrt(vx * vx + vy * vy + vz * vz);
            let relx = xl * cn - yl * sn;
            let rely = xl * sn + yl * cn;
            pos[k] = vec3<f32>(rr * cn + relx, rr * sn + rely, zl);

            let svz = tanh(6.2 * vzh);
            let pw = max(0.0, svz);
            let nw = max(0.0, -svz);
            let neu = 1.0 - abs(svz);
            let base = pw * vec3<f32>(1.00, 0.29, 0.014) * 2.15
                     + neu * vec3<f32>(0.74, 0.80, 0.88) * 0.14
                     + nw * vec3<f32>(0.012, 0.21, 1.00) * 1.12;

            var rgb: vec3<f32>;
            if (tintw <= 1e-6) {
                rgb = max(base, vec3<f32>(0.0));
            } else {
                var lms = mul3_wg(U_OK, base);
                lms = safe_pow3(max(lms, vec3<f32>(0.0)), 1.0 / 3.0);
                let lab = mul3_wg(U_OK + 9u, lms);
                let C0 = length(lab.yz);
                let h0 = atan2(lab.z, lab.y);
                var dh = htarget - h0 + PI_F;
                dh = dh - TWO_PI * floor(dh / TWO_PI) - PI_F;
                let drot = clamp(tintw * dh, -0.6981317007977318, 0.6981317007977318);
                let h1 = h0 + drot;
                let lab1 = vec3<f32>(lab.x, C0 * cos(h1), C0 * sin(h1));
                let lc = mul3_wg(U_OK + 27u, lab1);
                rgb = max(mul3_wg(U_OK + 18u, lc * lc * lc), vec3<f32>(0.0));
            }

            let speedn = clamp(speed * (1.0 / 2.2), 0.22, 2.3);
            let vzc = 0.12 + 0.88 * safe_pow(abs(svz), 1.15);
            let dp = abs(relx * cdx + rely * cdy) * inv_rv * inv_slab;
            let inslab = exp(-(dp * dp));
            let sgain = se * (0.50 + 1.05 * inslab) + (1.0 - se) * 1.05;
            let sopac = se * (0.42 + 0.72 * inslab) + (1.0 - se) * 0.85;
            let inten = safe_pow(speedn, 1.45) * vzc * shimmer * wg_u[U_LUMT + k] * wg_u[U_BBRIGHT + vessel * 11u + k] * sgain;
            col[k] = rgb * (inten * mult);
            opac[k] = clamp((0.48 * pw + 0.14 * nw + 0.16 * neu) * sopac, 0.05, 0.65) * mult;
            rad[k] = p.rad * wg_u[U_RADT + k] * (1.12 * pw + 0.64 * nw + 0.78 * neu);
        }
    } else if (kind == 1u) {
        let a = wg_u[U_SCAL + S_TWINA];
        let sc = wg_u[U_SCAL + S_TWINSC];
        let cn = wg_u[U_CN + vessel];
        let sn = wg_u[U_SN + vessel];
        for (var k: u32 = 0u; k < 11u; k = k + 1u) {
            let P = addmod(p.p0, wg_t[T_MSTEP + 11u + k]);
            let cs = phase_cs(P, 5u);
            let da = sqrt(0.25 - (a * cs.x) * (a * cs.x));
            let u = sc * (1.0 - 2.0 * a * cs.x) / (2.0 * da);
            let w = a * cs.y / sqrt(da * (da + sc));
            let su = sqrt(u);
            let L = addmod(p.l0, wg_t[T_LSTEP + k]);
            let lam = lattice_angle(L) + wg_u[U_BSWIRL + vessel * 11u + k];
            let xl = RV * su * sin(lam);
            let yl = RV * su * cos(lam);
            let zl = HV * w;
            pos[k] = vec3<f32>(rr * cn + xl * cn - yl * sn, rr * sn + xl * sn + yl * cn, zl);
            let vzh = 1.0 - 2.0 * u - w * w;
            let st = tanh(3.2 * vzh);
            let base = max(0.0, st) * vec3<f32>(1.00, 0.78, 0.45)
                     + (1.0 - abs(st)) * vec3<f32>(0.88, 0.94, 1.00)
                     + max(0.0, -st) * vec3<f32>(0.48, 0.76, 1.00);
            let pulse = 0.60 + 2.00 * exp(-(cs.x / 0.16) * (cs.x / 0.16));
            col[k] = base * (1.25 * pulse * wg_u[U_LUMT + k] * wg_u[U_BBRIGHT + vessel * 11u + k]);
            rad[k] = p.rad * wg_u[U_RADT + k];
            opac[k] = 0.42;
        }
    } else {
        let c = vessel;
        let p0 = rr * vec2<f32>(wg_u[U_CN + c], wg_u[U_SN + c]);
        let tg = vec2<f32>(wg_u[U_CHTX + c], wg_u[U_CHTY + c]);
        let ro = vec2<f32>(tg.y, -tg.x);
        let lspan = wg_u[U_SCAL + S_CHLSPAN];
        let sstart = wg_u[U_SCAL + S_CHSSTART];
        let pois = 0.45 + 0.55 * (1.0 - p.c * p.c);
        let glint = wg_u[U_SCAL + S_GLINT];
        var upos: array<f32, 11>;
        for (var k: u32 = 0u; k < 11u; k = k + 1u) {
            let v = p.d + wg_u[U_CHDISP + c * 11u + k] * pois / lspan;
            upos[k] = v - floor(v);
        }
        let uhead = upos[10];
        for (var k: u32 = 0u; k < 11u; k = k + 1u) {
            var du = upos[k] - uhead + 0.5;
            du = du - floor(du) - 0.5;
            let uu = clamp(uhead + du, 0.0, 1.0);
            let salong = sstart + uu * lspan;
            let ang = p.b + 1.4 * uu;
            let rrad = p.c * 0.105;
            let xy = p0 + tg * salong + ro * (rrad * cos(ang));
            pos[k] = vec3<f32>(xy.x, xy.y, rrad * sin(ang));
            let fn_v = wg_u[U_CHFN + c * 11u + k];
            let mag = abs(fn_v);
            let wp = 0.5 * (1.0 + tanh(12.0 * fn_v));
            let base = wp * vec3<f32>(1.00, 0.44, 0.045) * 1.85 + (1.0 - wp) * vec3<f32>(0.07, 0.50, 1.00) * 2.05;
            let edge = safe_pow(max(sin(PI_F * uu), 0.0), 0.72);
            let inten = (0.14 + 7.60 * safe_pow(mag, 1.32)) * edge * wg_u[U_CHLUMT + k] * p.a * glint;
            col[k] = base * inten;
            rad[k] = p.rad * wg_u[U_CHRADT + k] * (0.42 + 1.25 * mag);
            opac[k] = clamp((0.26 + 0.62 * safe_pow(mag, 0.85)) * edge * (1.0 + 0.12 * (glint - 1.0) / 0.25), 0.12, 0.90);
        }
    }

    let gin = wg_u[U_SCAL + S_GIN];
    if (gin > 0.0 && ((kind == 0u && vessel == 10u) || kind == 3u)) {
        let hc = vec3<f32>(wg_u[U_SCAL + S_HEROCX], wg_u[U_SCAL + S_HEROCY], 0.0);
        for (var k: u32 = 0u; k < 11u; k = k + 1u) {
            let q = pos[k] - hc;
            let uu = (q.x * q.x + q.y * q.y) / (RV * RV);
            let ww = q.z / HV;
            let du = 1.0 - 2.0 * uu - ww * ww;
            let dw = -2.0 * uu * ww;
            var n = vec3<f32>(du * 2.0 * q.x / (RV * RV), du * 2.0 * q.y / (RV * RV), dw / HV);
            n = n / (length(n) + 1e-12);
            var v = pos[k] - cam;
            v = v / (length(v) + 1e-12);
            let t = clamp(abs(dot(n, v)) / 0.5, 0.0, 1.0);
            let soft = t * t * (3.0 - 2.0 * t);
            opac[k] = opac[k] * (1.0 - gin * (1.0 - soft));
        }
    }

    var side: array<vec3<f32>, 11>;
    var hw: array<f32, 11>;
    var maxratio: f32 = 1.0;
    let cappx = wg_u[U_SCAL + S_CAPPX];
    for (var k: u32 = 0u; k < 11u; k = k + 1u) {
        var tg: vec3<f32>;
        if (k == 0u) {
            tg = pos[1] - pos[0];
        } else if (k == 10u) {
            tg = pos[10] - pos[9];
        } else {
            tg = pos[k + 1u] - pos[k - 1u];
        }
        tg = tg / (length(tg) + 1e-9);
        let tocam = cam - pos[k];
        let sd = cross(tg, tocam);
        side[k] = sd / (length(sd) + 1e-9);
        hw[k] = rad[k] * 1.85;
        if (cappx > 0.0) {
            let lim = 0.5 * cappx * 1.875e-4 * length(tocam);
            maxratio = max(maxratio, hw[k] / max(lim, 1e-12));
        }
    }
    let inv_maxr = 1.0 / maxratio;
    for (var k: u32 = 0u; k < 11u; k = k + 1u) {
        mat_out[out_idx * 11u + k] = pack_point(pos[k], opac[k], side[k] * (hw[k] * inv_maxr), col[k]);
    }
}

@compute @workgroup_size(64)
fn materialize_wg64(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {
    for (var i: u32 = lidx; i < 812u; i = i + 64u) {
        wg_u[i] = mat_U[i];
    }
    for (var i: u32 = lidx; i < 66u; i = i + 64u) {
        wg_t[i] = mat_T[i];
    }
    workgroupBarrier();
    if (gid.x >= mat_cfg.y) {
        return;
    }
    materialize_fast_core(gid.x);
}

@compute @workgroup_size(128)
fn materialize_wg128(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {
    for (var i: u32 = lidx; i < 812u; i = i + 128u) {
        wg_u[i] = mat_U[i];
    }
    for (var i: u32 = lidx; i < 66u; i = i + 128u) {
        wg_t[i] = mat_T[i];
    }
    workgroupBarrier();
    if (gid.x >= mat_cfg.y) {
        return;
    }
    materialize_fast_core(gid.x);
}

// ------------------------------------------------------------------ GPU Core Ring & Halo Generator (zero CPU trig/upload)
struct StaticRingPt {
    pos: vec4<f32>,
    tan: vec4<f32>,
};

@group(0) @binding(0) var<storage, read> rg_static: array<StaticRingPt>;
@group(0) @binding(1) var<uniform> rg_ru: RenderU;
@group(0) @binding(2) var<storage, read_write> rg_core_out: array<Point>;
@group(0) @binding(3) var<storage, read_write> rg_halo_out: array<Point>;

@compute @workgroup_size(64)
fn fill_rings_cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= arrayLength(&rg_static)) {
        return;
    }
    let st = rg_static[idx];
    let p = st.pos.xyz;
    let t = st.tan.xyz;
    let v = rg_ru.camPos.xyz - p;
    let sd = cross(t, v);
    let sn = sd / (length(sd) + 1e-12);
    let core_col = vec3<f32>(76.0, 76.0 * 0.93, 76.0 * 0.78);
    let halo_col = vec3<f32>(4.4, 4.4 * 0.34, 4.4 * 0.02);
    rg_core_out[idx] = pack_point(p, 1.0, sn * 0.0044, core_col);
    rg_halo_out[idx] = pack_point(p, 1.0, sn * 0.0155, halo_col);
}

// ------------------------------------------------------------------ M5: Workgroup Shared-Memory Tiled Disc Gather (bit-exact + empty-tile skip)
@group(0) @binding(0) var gather_src: texture_2d<f32>;
@group(0) @binding(1) var gather_dst: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> gather_ru: RenderU;

var<workgroup> g_tile16: array<vec2<u32>, 784>; // (16 + 12) x (16 + 12) packed f16x4 = 6,272 B
var<workgroup> g_any16: atomic<u32>;

@compute @workgroup_size(16, 16)
fn gather_cs_16(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
) {
    let dims = vec2<i32>(textureDimensions(gather_src));
    let hi = dims - vec2<i32>(1, 1);
    let lidx = lid.y * 16u + lid.x;
    if (lidx == 0u) {
        atomicStore(&g_any16, 0u);
    }
    workgroupBarrier();

    let base = vec2<i32>(i32(wgid.x * 16u) - 6, i32(wgid.y * 16u) - 6);
    var has_signal = false;
    for (var i: u32 = lidx; i < 784u; i = i + 256u) {
        let tx = i32(i % 28u);
        let ty = i32(i / 28u);
        let c = clamp(base + vec2<i32>(tx, ty), vec2<i32>(0, 0), hi);
        let v = textureLoad(gather_src, c, 0);
        g_tile16[i] = vec2<u32>(pack2x16float(v.rg), pack2x16float(v.ba));
        if (v.r != 0.0 || v.g != 0.0 || v.b != 0.0 || v.a != 1.0) {
            has_signal = true;
        }
    }
    if (has_signal) {
        atomicStore(&g_any16, 1u);
    }
    workgroupBarrier();

    let p = vec2<i32>(i32(gid.x), i32(gid.y));
    if (p.x >= dims.x || p.y >= dims.y) {
        return;
    }
    if (atomicLoad(&g_any16) == 0u) {
        textureStore(gather_dst, p, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    let uv = (vec2<f32>(f32(p.x), f32(p.y)) + vec2<f32>(0.5)) / vec2<f32>(f32(dims.x), f32(dims.y));
    let s = vec2<f32>(uv.x - 0.5, 0.5 - uv.y) * vec2<f32>(gather_ru.p2.y, gather_ru.p2.z);
    let c_coc = ground_coc(s, gather_ru);
    let R = sqrt(max(c_coc * c_coc - gather_ru.dof.w, 0.0)) / (2.0 * gather_ru.dof.z);
    let R2 = R * R;
    var Rk: f32;
    if (R2 < 1.2) {
        Rk = 0.5 + R2 / (4.0 * (2.0 - R2));
    } else {
        Rk = sqrt(R2 - 0.412);
    }
    let n = clamp(i32(ceil(Rk - 0.5)), 0, 6);
    let cx = i32(lid.x) + 6;
    let cy = i32(lid.y) + 6;
    if (n == 0) {
        let pk = g_tile16[u32(cy * 28 + cx)];
        textureStore(gather_dst, p, vec4<f32>(unpack2x16float(pk.x), unpack2x16float(pk.y)));
        return;
    }
    var acc = vec4<f32>(0.0);
    var wsum: f32 = 0.0;
    let rk_half = Rk + 0.5;
    for (var y: i32 = -n; y <= n; y = y + 1) {
        let row_off = (cy + y) * 28 + cx;
        let fy2 = f32(y * y);
        for (var x: i32 = -n; x <= n; x = x + 1) {
            let w = clamp(rk_half - sqrt(f32(x * x) + fy2), 0.0, 1.0);
            if (w > 0.0) {
                let pk = g_tile16[u32(row_off + x)];
                acc = acc + w * vec4<f32>(unpack2x16float(pk.x), unpack2x16float(pk.y));
                wsum = wsum + w;
            }
        }
    }
    textureStore(gather_dst, p, acc / wsum);
}

var<workgroup> g_tile8: array<vec2<u32>, 400>; // (8 + 12) x (8 + 12) packed f16x4 = 3,200 B
var<workgroup> g_any8: atomic<u32>;

@compute @workgroup_size(8, 8)
fn gather_cs_8(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
) {
    let dims = vec2<i32>(textureDimensions(gather_src));
    let hi = dims - vec2<i32>(1, 1);
    let lidx = lid.y * 8u + lid.x;
    if (lidx == 0u) {
        atomicStore(&g_any8, 0u);
    }
    workgroupBarrier();

    let base = vec2<i32>(i32(wgid.x * 8u) - 6, i32(wgid.y * 8u) - 6);
    var has_signal = false;
    for (var i: u32 = lidx; i < 400u; i = i + 64u) {
        let tx = i32(i % 20u);
        let ty = i32(i / 20u);
        let c = clamp(base + vec2<i32>(tx, ty), vec2<i32>(0, 0), hi);
        let v = textureLoad(gather_src, c, 0);
        g_tile8[i] = vec2<u32>(pack2x16float(v.rg), pack2x16float(v.ba));
        if (v.r != 0.0 || v.g != 0.0 || v.b != 0.0 || v.a != 1.0) {
            has_signal = true;
        }
    }
    if (has_signal) {
        atomicStore(&g_any8, 1u);
    }
    workgroupBarrier();

    let p = vec2<i32>(i32(gid.x), i32(gid.y));
    if (p.x >= dims.x || p.y >= dims.y) {
        return;
    }
    if (atomicLoad(&g_any8) == 0u) {
        textureStore(gather_dst, p, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    let uv = (vec2<f32>(f32(p.x), f32(p.y)) + vec2<f32>(0.5)) / vec2<f32>(f32(dims.x), f32(dims.y));
    let s = vec2<f32>(uv.x - 0.5, 0.5 - uv.y) * vec2<f32>(gather_ru.p2.y, gather_ru.p2.z);
    let c_coc = ground_coc(s, gather_ru);
    let R = sqrt(max(c_coc * c_coc - gather_ru.dof.w, 0.0)) / (2.0 * gather_ru.dof.z);
    let R2 = R * R;
    var Rk: f32;
    if (R2 < 1.2) {
        Rk = 0.5 + R2 / (4.0 * (2.0 - R2));
    } else {
        Rk = sqrt(R2 - 0.412);
    }
    let n = clamp(i32(ceil(Rk - 0.5)), 0, 6);
    let cx = i32(lid.x) + 6;
    let cy = i32(lid.y) + 6;
    if (n == 0) {
        let pk = g_tile8[u32(cy * 20 + cx)];
        textureStore(gather_dst, p, vec4<f32>(unpack2x16float(pk.x), unpack2x16float(pk.y)));
        return;
    }
    var acc = vec4<f32>(0.0);
    var wsum: f32 = 0.0;
    let rk_half = Rk + 0.5;
    for (var y: i32 = -n; y <= n; y = y + 1) {
        let row_off = (cy + y) * 20 + cx;
        let fy2 = f32(y * y);
        for (var x: i32 = -n; x <= n; x = x + 1) {
            let w = clamp(rk_half - sqrt(f32(x * x) + fy2), 0.0, 1.0);
            if (w > 0.0) {
                let pk = g_tile8[u32(row_off + x)];
                acc = acc + w * vec4<f32>(unpack2x16float(pk.x), unpack2x16float(pk.y));
                wsum = wsum + w;
            }
        }
    }
    textureStore(gather_dst, p, acc / wsum);
}

// ------------------------------------------------------------------ M5: Fused Single-Pass Tone + Ring-Resolve + NV12 / BGRA
@group(0) @binding(0) var fn_samp: sampler;
@group(0) @binding(1) var fn_hdr: texture_2d<f32>;
@group(0) @binding(2) var fn_bloom: texture_2d<f32>;
@group(0) @binding(3) var fn_cov: texture_2d<f32>;
@group(0) @binding(4) var<uniform> fn_ru: RenderU;
@group(0) @binding(5) var<storage, read_write> fn_out: array<u32>;

fn film_curve_fast(ap1: vec3<f32>, ru: RenderU) -> vec3<f32> {
    let AP1_2_AP0 = mat3x3<f32>(
        vec3<f32>(0.6954522414, 0.0447945634, -0.0055258826),
        vec3<f32>(0.1406786965, 0.8596711185, 0.0040252103),
        vec3<f32>(0.1638690622, 0.0955343182, 1.0015006723)
    );
    let AP0_2_AP1 = mat3x3<f32>(
        vec3<f32>(1.4514393161, -0.0765537734, 0.0083161484),
        vec3<f32>(-0.2365107469, 1.1762296998, -0.0060324498),
        vec3<f32>(-0.2149285693, -0.0996759264, 0.9977163014)
    );
    let AP1_Y = vec3<f32>(0.2722287168, 0.6740817658, 0.0536895174);
    var ap0 = AP1_2_AP0 * ap1;
    let mn = min(ap0.r, min(ap0.g, ap0.b));
    let mx = max(ap0.r, max(ap0.g, ap0.b));
    let sat = (max(mx, 1e-10) - max(mn, 1e-10)) / max(mx, 1e-2);
    let r = ap0.r;
    let g = ap0.g;
    let b = ap0.b;
    let chroma = sqrt(max(b * (b - g) + g * (g - r) + r * (r - b), 0.0));
    let yc = (b + g + r + 1.75 * chroma) * (1.0 / 3.0);
    let sx = (sat - 0.4) * 5.0;
    let sg = select(1.0, -1.0, sx < 0.0);
    let tt = max(1.0 - abs(0.5 * sx), 0.0);
    let sig = (1.0 + sg * (1.0 - tt * tt)) * 0.5;
    let glowGain = 0.05 * sig;
    let glowMid: f32 = 0.08;
    var glow: f32;
    if (yc <= (2.0 / 3.0) * glowMid) {
        glow = glowGain;
    } else if (yc >= 2.0 * glowMid) {
        glow = 0.0;
    } else {
        glow = glowGain * (glowMid / yc - 0.5);
    }
    ap0 = ap0 * (1.0 + glow);

    // Exact hue guard: hw > 0 ONLY when |ch| < 67.5 deg <=> x > 0 and |y| < tan(67.5 deg) * x
    let hx = 2.0 * ap0.r - ap0.g - ap0.b;
    let hy = 1.7320508075688772 * (ap0.g - ap0.b);
    if (sat > 1e-6 && hx > 0.0 && abs(hy) < 2.414213562373095 * hx) {
        let ch = (180.0 / PI_F) * atan2(hy, hx);
        var hw = smoothstep(0.0, 1.0, 1.0 - abs(2.0 * ch / 135.0));
        hw = hw * hw;
        ap0.r = ap0.r + hw * sat * (0.03 - ap0.r) * 0.18;
    }

    var wc = max(AP0_2_AP1 * ap0, vec3<f32>(0.0));
    wc = mix(vec3<f32>(dot(wc, AP1_Y)), wc, 0.96);

    let slope = ru.p2.x;
    let toeScale: f32 = 0.45;
    let shoulderScale: f32 = 0.78;
    let toeMatch = ru.tone_c.x;
    let straightMatch = ru.tone_c.y;
    let shoulderMatch = ru.tone_c.z;
    let invSpan = ru.tone_c.w;

    let lc = log10_vec3(max(wc, vec3<f32>(1e-10)));
    let straight = slope * (lc + straightMatch);
    var toeC = straight;
    if (any(lc < vec3<f32>(toeMatch))) {
        let tc = (2.0 * toeScale) / (1.0 + exp((-2.0 * slope / toeScale) * (lc - toeMatch)));
        toeC = select(straight, tc, lc < vec3<f32>(toeMatch));
    }
    var shC = straight;
    if (any(lc > vec3<f32>(shoulderMatch))) {
        let sc2 = 1.04 - (2.0 * shoulderScale) / (1.0 + exp((2.0 * slope / shoulderScale) * (lc - shoulderMatch)));
        shC = select(straight, sc2, lc > vec3<f32>(shoulderMatch));
    }
    var t = clamp((lc - toeMatch) * invSpan, vec3<f32>(0.0), vec3<f32>(1.0));
    if (shoulderMatch < toeMatch) {
        t = vec3<f32>(1.0) - t;
    }
    t = (vec3<f32>(3.0) - 2.0 * t) * t * t;
    var tone = mix(toeC, shC, t);
    tone = mix(vec3<f32>(dot(tone, AP1_Y)), tone, 0.93);
    return max(tone, vec3<f32>(0.0));
}

fn display_linear_fast(c: vec3<f32>, vig2: f32, ru: RenderU) -> vec3<f32> {
    let sc = ru.p0.y * vig2;
    let c_exp = c * sc;
    if (ru.opt_cfg.x > 0.0 && max(c_exp.r, max(c_exp.g, c_exp.b)) < ru.opt_cfg.x) {
        return vec3<f32>(0.0);
    }
    let sRGB_2_AP1 = mat3x3<f32>(
        vec3<f32>(0.61319, 0.07021, 0.02062),
        vec3<f32>(0.33951, 0.91634, 0.10957),
        vec3<f32>(0.04737, 0.01345, 0.86961)
    );
    let AP1_2_sRGB = mat3x3<f32>(
        vec3<f32>(1.70505, -0.13026, -0.02400),
        vec3<f32>(-0.62179, 1.14080, -0.12897),
        vec3<f32>(-0.08326, -0.01055, 1.15297)
    );
    let AP1_Y = vec3<f32>(0.2722287168, 0.6740817658, 0.0536895174);
    var ap1 = sRGB_2_AP1 * c_exp;
    ap1 = max(mix(vec3<f32>(dot(ap1, AP1_Y)), ap1, ru.p1.z), vec3<f32>(0.0));
    return clamp(AP1_2_sRGB * film_curve_fast(ap1, ru), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn eval_fused_srgb_u8(px: u32, py: u32, inv_dims: vec2<f32>, ru: RenderU) -> vec3<f32> {
    let fpos = vec2<f32>(f32(px) + 0.5, f32(py) + 0.5);
    let uv = fpos * inv_dims;
    let h = textureLoad(fn_hdr, vec2<i32>(i32(px), i32(py)), 0);
    let bl = textureSampleLevel(fn_bloom, fn_samp, uv, 0.0).rgb;
    let c = h.rgb + bl * ru.p1.x;

    var w2: f32 = 0.0;
    var w: f32 = 0.0;
    if (ru.opt_cfg.z > 0.5) {
        let cv = textureLoad(fn_cov, vec2<i32>(i32(px), i32(py)), 0).rg;
        w2 = clamp(cv.r, 0.0, 1.0);
        w = min(cv.g, w2);
    }
    if (w2 <= 0.0 && ru.p2.w == 0.0 && ru.opt_cfg.x > 0.0 && max(c.r, max(c.g, c.b)) * ru.p0.y < ru.opt_cfg.x) {
        return vec3<f32>(0.0);
    }

    let vig2 = vignette2(uv, ru);
    var lin: vec3<f32>;
    if (w2 > 0.0) {
        if (ru.ring.w > 0.5) {
            lin = w2 * display_linear_fast(c + (h.a * w / w2) * ru.ring.rgb, vig2, ru)
                + (1.0 - w2) * display_linear_fast(c, vig2, ru);
        } else {
            lin = display_linear_fast(c + (h.a * w) * ru.ring.rgb, vig2, ru);
        }
    } else {
        lin = display_linear_fast(c, vig2, ru);
    }

    if (ru.p2.w == 0.0 && max(lin.r, max(lin.g, lin.b)) == 0.0) {
        return vec3<f32>(0.0);
    }
    let lo = lin * 12.92;
    var srgb = lo;
    if (any(lin > vec3<f32>(0.0031308))) {
        let hi = 1.055 * safe_pow3(lin, 1.0 / 2.4) - vec3<f32>(0.055);
        srgb = select(hi, lo, lin <= vec3<f32>(0.0031308));
    }
    var out_c = srgb;
    if (ru.p2.w != 0.0) {
        let gr = (hash12(fpos + vec2<f32>(ru.p2.w * 97.0)) - 0.5) * ru.p2.w;
        out_c = clamp(srgb + vec3<f32>(gr), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    return round(clamp(out_c, vec3<f32>(0.0), vec3<f32>(1.0)) * 255.0) * (1.0 / 255.0);
}

fn tone_nv12_fused_body(gid: vec3<u32>) {
    let dims = textureDimensions(fn_hdr);
    let x0 = gid.x * 4u;
    let y0 = gid.y * 2u;
    if (x0 >= dims.x || y0 >= dims.y) {
        return;
    }
    let inv_dims = vec2<f32>(1.0 / f32(dims.x), 1.0 / f32(dims.y));
    let c00 = eval_fused_srgb_u8(x0 + 0u, y0 + 0u, inv_dims, fn_ru);
    let c10 = eval_fused_srgb_u8(x0 + 1u, y0 + 0u, inv_dims, fn_ru);
    let c20 = eval_fused_srgb_u8(x0 + 2u, y0 + 0u, inv_dims, fn_ru);
    let c30 = eval_fused_srgb_u8(x0 + 3u, y0 + 0u, inv_dims, fn_ru);
    let c01 = eval_fused_srgb_u8(x0 + 0u, y0 + 1u, inv_dims, fn_ru);
    let c11 = eval_fused_srgb_u8(x0 + 1u, y0 + 1u, inv_dims, fn_ru);
    let c21 = eval_fused_srgb_u8(x0 + 2u, y0 + 1u, inv_dims, fn_ru);
    let c31 = eval_fused_srgb_u8(x0 + 3u, y0 + 1u, inv_dims, fn_ru);

    let y_row0 = rgb_to_y(c00) | (rgb_to_y(c10) << 8u) | (rgb_to_y(c20) << 16u) | (rgb_to_y(c30) << 24u);
    let y_row1 = rgb_to_y(c01) | (rgb_to_y(c11) << 8u) | (rgb_to_y(c21) << 16u) | (rgb_to_y(c31) << 24u);

    let stride_u32 = dims.x >> 2u;
    fn_out[y0 * stride_u32 + gid.x] = y_row0;
    fn_out[(y0 + 1u) * stride_u32 + gid.x] = y_row1;

    let uv0 = rgb_to_uv((c00 + c10 + c01 + c11) * 0.25);
    let uv1 = rgb_to_uv((c20 + c30 + c21 + c31) * 0.25);
    let uv_base_u32 = (dims.x * dims.y) >> 2u;
    fn_out[uv_base_u32 + gid.y * stride_u32 + gid.x] = uv0.x | (uv0.y << 8u) | (uv1.x << 16u) | (uv1.y << 24u);
}

@compute @workgroup_size(16, 8)
fn tone_nv12_fused_16x8(@builtin(global_invocation_id) gid: vec3<u32>) {
    tone_nv12_fused_body(gid);
}

@compute @workgroup_size(8, 8)
fn tone_nv12_fused_8x8(@builtin(global_invocation_id) gid: vec3<u32>) {
    tone_nv12_fused_body(gid);
}

@compute @workgroup_size(16, 8)
fn tone_bgra_fused_16x8(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(fn_hdr);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let inv_dims = vec2<f32>(1.0 / f32(dims.x), 1.0 / f32(dims.y));
    let c = eval_fused_srgb_u8(gid.x, gid.y, inv_dims, fn_ru);
    let r = u32(clamp(round(c.r * 255.0), 0.0, 255.0));
    let g = u32(clamp(round(c.g * 255.0), 0.0, 255.0));
    let b = u32(clamp(round(c.b * 255.0), 0.0, 255.0));
    fn_out[gid.y * dims.x + gid.x] = b | (g << 8u) | (r << 16u) | (255u << 24u);
}

// ------------------------------------------------------------------ M1+M2+M5: Pre-Projected Ribbons + Per-Trail Exact Frustum Culling + Canonical Workgroup Compaction
// 64-byte cache-line-aligned pre-projected ribbon point (eliminates 2x vertex projection & per-fragment length/smoothstep)
struct FastRibbonPt {
    c_clip: vec4<f32>,    // pre-projected clip center
    d_clip: vec4<f32>,    // pre-projected clip half-width delta
    col_opac: vec4<f32>,  // (col.rgb * gain * fade, opac * fade)
    geom: vec4<f32>,      // (we, wpx, ka, 0)
};

@group(0) @binding(0) var<storage, read> pp_parts: array<Particle>;
@group(0) @binding(1) var<storage, read> pp_tab: array<f32>;
@group(0) @binding(2) var<storage, read> pp_U: array<f32>;
@group(0) @binding(3) var<storage, read> pp_T: array<u32>;
@group(0) @binding(4) var<storage, read_write> pp_out: array<FastRibbonPt>;
@group(0) @binding(5) var<uniform> pp_cfg: vec4<u32>;      // (base_tid, count, scatter_to_orig, flags)
@group(0) @binding(6) var<storage, read> pp_perm: array<u32>;
@group(0) @binding(7) var<uniform> pp_ru: RenderU;
@group(0) @binding(8) var<storage, read_write> pp_vis: array<u32>;

fn phase_cs_pp(P: u32, row: u32) -> vec2<f32> {
    let idx = P / TAB_DIV;
    let rem = P - idx * TAB_DIV;
    let fr = f32(rem) * (1.0 / 90000.0);
    let g0 = pp_tab[row * TAB_N + idx];
    let g1 = pp_tab[row * TAB_N + ((idx + 1u) & (TAB_N - 1u))];
    let g = g0 + (g1 - g0) * fr;
    var turn = (f32(idx) + fr) * (1.0 / 16384.0);
    turn = select(turn, turn - 1.0, turn >= 0.5);
    let th = turn * TWO_PI + g;
    return vec2<f32>(cos(th), sin(th));
}

fn materialize_preproj_core(local_tid: u32) {
    let tid = pp_cfg.x + local_tid;
    let out_idx = select(tid, pp_perm[tid], pp_cfg.z != 0u);
    let p = pp_parts[tid];
    let kind = p.pmeta & 3u;
    let vessel = (p.pmeta >> 2u) & 15u;
    let sidx = (p.pmeta >> 6u) & 7u;
    let chan = (p.pmeta >> 9u) & 7u;

    let rr = wg_u[U_SCAL + S_RRING];
    let cam = vec3<f32>(wg_u[U_SCAL + S_CAMX], wg_u[U_SCAL + S_CAMY], wg_u[U_SCAL + S_CAMZ]);
    let detailW = wg_u[U_SCAL + S_DETAILW];

    if (kind == 3u && detailW <= 0.0) {
        return;
    }

    var pos: array<vec3<f32>, 11>;
    var col: array<vec3<f32>, 11>;
    var rad: array<f32, 11>;
    var opac: array<f32, 11>;

    if (kind == 0u || kind == 3u) {
        let a = wg_u[U_SHELLA + sidx];
        let cn = wg_u[U_CN + vessel];
        let sn = wg_u[U_SN + vessel];
        let cdx = wg_u[U_CAMDIRX + vessel];
        let cdy = wg_u[U_CAMDIRY + vessel];
        let se = wg_u[U_SLABEXT + vessel];
        let tintw = wg_u[U_SCAL + S_TINTK] * wg_u[U_STAB + vessel * 7u + chan];
        let htarget = wg_u[U_HUE + chan];
        let shimmer = p.a * (0.85 + 0.15 * sin(wg_u[U_SCAL + S_LOOP2] + p.b));
        let mult = select(1.0, detailW, kind == 3u);
        let inv_rv_slab = 1.0 / (RV * 0.24);

        for (var k: u32 = 0u; k < 11u; k = k + 1u) {
            let P = addmod(p.p0, wg_t[T_MSTEP + sidx * 11u + k]);
            let cs = phase_cs_pp(P, sidx);
            let u = 0.5 - a * cs.x;
            let su = sqrt(u);
            let w = a * cs.y / su;
            let L = addmod(p.l0, wg_t[T_LSTEP + k]);
            let lam = lattice_angle(L) + wg_u[U_BSWIRL + vessel * 11u + k];
            let sl = sin(lam);
            let cl = cos(lam);
            let X = su * sl;
            let Y = su * cl;
            let xl = RV * X;
            let yl = RV * Y;
            let zl = HV * w;
            let vzh = 1.0 - 2.0 * u - w * w;
            let vx = (RV * TPS) * (X * w + OSW * Y);
            let vy = (RV * TPS) * (Y * w - OSW * X);
            let vz = (HV * TPS) * vzh;
            let speed = sqrt(vx * vx + vy * vy + vz * vz);
            let relx = xl * cn - yl * sn;
            let rely = xl * sn + yl * cn;
            pos[k] = vec3<f32>(rr * cn + relx, rr * sn + rely, zl);

            let svz = tanh(6.2 * vzh);
            let pw = max(0.0, svz);
            let nw = max(0.0, -svz);
            let neu = 1.0 - abs(svz);
            let base = pw * vec3<f32>(1.00, 0.29, 0.014) * 2.15
                     + neu * vec3<f32>(0.74, 0.80, 0.88) * 0.14
                     + nw * vec3<f32>(0.012, 0.21, 1.00) * 1.12;

            var rgb: vec3<f32>;
            if (tintw <= 1e-6) {
                rgb = max(base, vec3<f32>(0.0));
            } else {
                var lms = mul3_wg(U_OK, base);
                lms = safe_pow3(max(lms, vec3<f32>(0.0)), 1.0 / 3.0);
                let lab = mul3_wg(U_OK + 9u, lms);
                let C0 = length(lab.yz);
                let h0 = atan2(lab.z, lab.y);
                var dh = htarget - h0 + PI_F;
                dh = dh - TWO_PI * floor(dh / TWO_PI) - PI_F;
                let drot = clamp(tintw * dh, -0.6981317007977318, 0.6981317007977318);
                let h1 = h0 + drot;
                let lab1 = vec3<f32>(lab.x, C0 * cos(h1), C0 * sin(h1));
                let lc = mul3_wg(U_OK + 27u, lab1);
                rgb = max(mul3_wg(U_OK + 18u, lc * lc * lc), vec3<f32>(0.0));
            }

            let speedn = clamp(speed * (1.0 / 2.2), 0.22, 2.3);
            let vzc = 0.12 + 0.88 * safe_pow(abs(svz), 1.15);
            let dp = abs(relx * cdx + rely * cdy) * inv_rv_slab;
            let inslab = exp(-(dp * dp));
            let sgain = se * (0.50 + 1.05 * inslab) + (1.0 - se) * 1.05;
            let sopac = se * (0.42 + 0.72 * inslab) + (1.0 - se) * 0.85;
            let inten = safe_pow(speedn, 1.45) * vzc * shimmer * wg_u[U_LUMT + k] * wg_u[U_BBRIGHT + vessel * 11u + k] * sgain;
            col[k] = rgb * (inten * mult);
            opac[k] = clamp((0.48 * pw + 0.14 * nw + 0.16 * neu) * sopac, 0.05, 0.65) * mult;
            rad[k] = p.rad * wg_u[U_RADT + k] * (1.12 * pw + 0.64 * nw + 0.78 * neu);
        }
    } else if (kind == 1u) {
        let a = wg_u[U_SCAL + S_TWINA];
        let sc = wg_u[U_SCAL + S_TWINSC];
        let cn = wg_u[U_CN + vessel];
        let sn = wg_u[U_SN + vessel];
        for (var k: u32 = 0u; k < 11u; k = k + 1u) {
            let P = addmod(p.p0, wg_t[T_MSTEP + 11u + k]);
            let cs = phase_cs_pp(P, 5u);
            let da = sqrt(0.25 - (a * cs.x) * (a * cs.x));
            let u = sc * (1.0 - 2.0 * a * cs.x) / (2.0 * da);
            let w = a * cs.y / sqrt(da * (da + sc));
            let su = sqrt(u);
            let L = addmod(p.l0, wg_t[T_LSTEP + k]);
            let lam = lattice_angle(L) + wg_u[U_BSWIRL + vessel * 11u + k];
            let xl = RV * su * sin(lam);
            let yl = RV * su * cos(lam);
            let zl = HV * w;
            pos[k] = vec3<f32>(rr * cn + xl * cn - yl * sn, rr * sn + xl * sn + yl * cn, zl);
            let vzh = 1.0 - 2.0 * u - w * w;
            let st = tanh(3.2 * vzh);
            let base = max(0.0, st) * vec3<f32>(1.00, 0.78, 0.45)
                     + (1.0 - abs(st)) * vec3<f32>(0.88, 0.94, 1.00)
                     + max(0.0, -st) * vec3<f32>(0.48, 0.76, 1.00);
            let pulse = 0.60 + 2.00 * exp(-(cs.x / 0.16) * (cs.x / 0.16));
            col[k] = base * (1.25 * pulse * wg_u[U_LUMT + k] * wg_u[U_BBRIGHT + vessel * 11u + k]);
            rad[k] = p.rad * wg_u[U_RADT + k];
            opac[k] = 0.42;
        }
    } else {
        let c = vessel;
        let p0 = rr * vec2<f32>(wg_u[U_CN + c], wg_u[U_SN + c]);
        let tg = vec2<f32>(wg_u[U_CHTX + c], wg_u[U_CHTY + c]);
        let ro = vec2<f32>(tg.y, -tg.x);
        let lspan = wg_u[U_SCAL + S_CHLSPAN];
        let sstart = wg_u[U_SCAL + S_CHSSTART];
        let pois = 0.45 + 0.55 * (1.0 - p.c * p.c);
        let glint = wg_u[U_SCAL + S_GLINT];
        var upos: array<f32, 11>;
        for (var k: u32 = 0u; k < 11u; k = k + 1u) {
            let v = p.d + wg_u[U_CHDISP + c * 11u + k] * pois / lspan;
            upos[k] = v - floor(v);
        }
        let uhead = upos[10];
        for (var k: u32 = 0u; k < 11u; k = k + 1u) {
            var du = upos[k] - uhead + 0.5;
            du = du - floor(du) - 0.5;
            let uu = clamp(uhead + du, 0.0, 1.0);
            let salong = sstart + uu * lspan;
            let ang = p.b + 1.4 * uu;
            let rrad = p.c * 0.105;
            let xy = p0 + tg * salong + ro * (rrad * cos(ang));
            pos[k] = vec3<f32>(xy.x, xy.y, rrad * sin(ang));
            let fn_v = wg_u[U_CHFN + c * 11u + k];
            let mag = abs(fn_v);
            let wp = 0.5 * (1.0 + tanh(12.0 * fn_v));
            let base = wp * vec3<f32>(1.00, 0.44, 0.045) * 1.85 + (1.0 - wp) * vec3<f32>(0.07, 0.50, 1.00) * 2.05;
            let edge = safe_pow(max(sin(PI_F * uu), 0.0), 0.72);
            let inten = (0.14 + 7.60 * safe_pow(mag, 1.32)) * edge * wg_u[U_CHLUMT + k] * p.a * glint;
            col[k] = base * inten;
            rad[k] = p.rad * wg_u[U_CHRADT + k] * (0.42 + 1.25 * mag);
            opac[k] = clamp((0.26 + 0.62 * safe_pow(mag, 0.85)) * edge * (1.0 + 0.12 * (glint - 1.0) / 0.25), 0.12, 0.90);
        }
    }

    let gin = wg_u[U_SCAL + S_GIN];
    if (gin > 0.0 && ((kind == 0u && vessel == 10u) || kind == 3u)) {
        let hc = vec3<f32>(wg_u[U_SCAL + S_HEROCX], wg_u[U_SCAL + S_HEROCY], 0.0);
        for (var k: u32 = 0u; k < 11u; k = k + 1u) {
            let q = pos[k] - hc;
            let uu = (q.x * q.x + q.y * q.y) / (RV * RV);
            let ww = q.z / HV;
            let du = 1.0 - 2.0 * uu - ww * ww;
            let dw = -2.0 * uu * ww;
            var n = vec3<f32>(du * 2.0 * q.x / (RV * RV), du * 2.0 * q.y / (RV * RV), dw / HV);
            n = n / (length(n) + 1e-12);
            var v = pos[k] - cam;
            v = v / (length(v) + 1e-12);
            let t = clamp(abs(dot(n, v)) / 0.5, 0.0, 1.0);
            let soft = t * t * (3.0 - 2.0 * t);
            opac[k] = opac[k] * (1.0 - gin * (1.0 - soft));
        }
    }

    var side: array<vec3<f32>, 11>;
    var hw: array<f32, 11>;
    var maxratio: f32 = 1.0;
    let cappx = wg_u[U_SCAL + S_CAPPX];
    for (var k: u32 = 0u; k < 11u; k = k + 1u) {
        var tg: vec3<f32>;
        if (k == 0u) {
            tg = pos[1] - pos[0];
        } else if (k == 10u) {
            tg = pos[10] - pos[9];
        } else {
            tg = pos[k + 1u] - pos[k - 1u];
        }
        tg = tg / (length(tg) + 1e-9);
        let tocam = cam - pos[k];
        let sd = cross(tg, tocam);
        side[k] = sd / (length(sd) + 1e-9);
        hw[k] = rad[k] * 1.85;
        if (cappx > 0.0) {
            let lim = 0.5 * cappx * 1.875e-4 * length(tocam);
            maxratio = max(maxratio, hw[k] / max(lim, 1e-12));
        }
    }

    // Pre-project all 11 trail points ONCE into clip space & apply exact per-trail frustum culling!
    let inv_maxr = 1.0 / maxratio;
    let hs = vec2<f32>(pp_ru.p2.y, pp_ru.p2.z) * 0.5;
    let near_p = pp_ru.p0.z;
    let far_p = pp_ru.p0.w;
    let z_scale = far_p / (far_p - near_p);
    let gain = pp_ru.p0.x;
    let lens_z2 = pp_ru.lens.z * pp_ru.lens.z;

    var out_pts: array<FastRibbonPt, 11>;
    var all_near = true;
    var all_left = true;
    var all_right = true;
    var all_bottom = true;
    var all_top = true;
    var all_zero = true;

    for (var k: u32 = 0u; k < 11u; k = k + 1u) {
        let c = pos[k];
        let dir = side[k];
        let hwm = length(dir) * hw[k] * inv_maxr;
        let relc = c - pp_ru.camPos.xyz;
        let zv = dot(relc, pp_ru.fwd.xyz);
        let pxPerM = pp_ru.fwd.w / max(abs(zv), 0.02);
        let wpx = hwm * pxPerM;
        let s0 = screen_px(c, pp_ru.camPos, pp_ru.right, pp_ru.up, pp_ru.fwd, hs);
        let s1 = screen_px(c + dir * (4.0 / pxPerM), pp_ru.camPos, pp_ru.right, pp_ru.up, pp_ru.fwd, hs);
        var nrm = s1 - s0;
        let nl = length(nrm);
        nrm = select(vec2<f32>(0.0), nrm / nl, nl > 1e-5);
        let mv = screen_px(c, pp_ru.bPos, pp_ru.bRight, pp_ru.bUp, pp_ru.bFwd, hs)
               - screen_px(c, pp_ru.aPos, pp_ru.aRight, pp_ru.aUp, pp_ru.aFwd, hs);
        let lperp = dot(mv, nrm);
        let sig2 = lens_z2 + lperp * lperp * (1.0 / 12.0);
        let ka = min(sqrt(5.0 * sig2), pp_ru.lens.w);
        let we = wpx + ka;
        let step_v = dir * (we / pxPerM);

        let xc = dot(relc, pp_ru.right.xyz) * pp_ru.right.w;
        let yc = dot(relc, pp_ru.up.xyz) * pp_ru.up.w;
        let zc = (zv - near_p) * z_scale;
        let xd = dot(step_v, pp_ru.right.xyz) * pp_ru.right.w;
        let yd = dot(step_v, pp_ru.up.xyz) * pp_ru.up.w;
        let dz_v = dot(step_v, pp_ru.fwd.xyz);
        let zd = dz_v * z_scale;

        var c_clip = vec4<f32>(xc, yc, zc, zv);
        var d_clip = vec4<f32>(xd, yd, zd, dz_v);
        if (hwm <= 0.0) {
            c_clip = vec4<f32>(0.0, 0.0, -1.0, 1.0);
            d_clip = vec4<f32>(0.0);
        } else if (opac[k] > 0.0) {
            all_zero = false;
            let wmax = zv + abs(dz_v);
            let wmin = zv - abs(dz_v);
            if (wmax > near_p) { all_near = false; }
            if (wmin <= near_p) {
                all_left = false;
                all_right = false;
                all_bottom = false;
                all_top = false;
            } else {
                if (xc + abs(xd) >= -wmax) { all_left = false; }
                if (xc - abs(xd) <=  wmax) { all_right = false; }
                if (yc + abs(yd) >= -wmax) { all_bottom = false; }
                if (yc - abs(yd) <=  wmax) { all_top = false; }
            }
        }

        let r_neg = length(relc - step_v);
        let r_pos = length(relc + step_v);
        let fade_neg = select(smoothstep(0.10, 0.45, r_neg), 1.0, r_neg >= 0.45);
        let fade_pos = select(smoothstep(0.10, 0.45, r_pos), 1.0, r_pos >= 0.45);
        let fade_packed = bitcast<f32>(pack2x16unorm(vec2<f32>(fade_neg, fade_pos)));
        out_pts[k] = FastRibbonPt(
            c_clip,
            d_clip,
            vec4<f32>(col[k] * gain, opac[k]),
            vec4<f32>(we, wpx, ka, fade_packed)
        );
    }

    // Exact N3a per-trail frustum cull: skip writing 704 B to VRAM and exclude from draw_indirect!
    if (pp_cfg.w != 0u && (all_zero || all_near || all_left || all_right || all_bottom || all_top)) {
        return;
    }

    let base_out = out_idx * 11u;
    for (var k: u32 = 0u; k < 11u; k = k + 1u) {
        pp_out[base_out + k] = out_pts[k];
    }
    pp_vis[out_idx] = 1u;
}

@compute @workgroup_size(64)
fn materialize_preproj_wg64(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {
    for (var i: u32 = lidx; i < 812u; i = i + 64u) {
        wg_u[i] = pp_U[i];
    }
    for (var i: u32 = lidx; i < 66u; i = i + 64u) {
        wg_t[i] = pp_T[i];
    }
    workgroupBarrier();
    if (gid.x >= pp_cfg.y) {
        return;
    }
    materialize_preproj_core(gid.x);
}

@compute @workgroup_size(128)
fn materialize_preproj_wg128(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {
    for (var i: u32 = lidx; i < 812u; i = i + 128u) {
        wg_u[i] = pp_U[i];
    }
    for (var i: u32 = lidx; i < 66u; i = i + 128u) {
        wg_t[i] = pp_T[i];
    }
    workgroupBarrier();
    if (gid.x >= pp_cfg.y) {
        return;
    }
    materialize_preproj_core(gid.x);
}

// ------------------------------------------------------------------ M5: 3-Pass Canonical Workgroup Prefix-Sum Trail Compaction
@group(0) @binding(0) var<storage, read> cmp_vis: array<u32>;
@group(0) @binding(1) var<storage, read_write> cmp_local: array<u32>;
@group(0) @binding(2) var<storage, read_write> cmp_wg_counts: array<u32>;
@group(0) @binding(3) var<storage, read_write> cmp_wg_offsets: array<u32>;
@group(0) @binding(4) var<storage, read_write> cmp_active: array<u32>;
@group(0) @binding(5) var<storage, read_write> cmp_indirect: array<u32>;

var<workgroup> scan_s: array<u32, 256>;

@compute @workgroup_size(256)
fn compact_scan_wg(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
) {
    let n = arrayLength(&cmp_vis);
    let idx = gid.x;
    let l = lid.x;
    var v: u32 = 0u;
    if (idx < n) {
        v = cmp_vis[idx];
    }
    scan_s[l] = v;
    workgroupBarrier();

    // Hillis-Steele inclusive scan in workgroup shared memory
    for (var step: u32 = 1u; step < 256u; step = step << 1u) {
        var prev: u32 = 0u;
        if (l >= step) {
            prev = scan_s[l - step];
        }
        workgroupBarrier();
        scan_s[l] = scan_s[l] + prev;
        workgroupBarrier();
    }
    if (idx < n) {
        cmp_local[idx] = scan_s[l] - v; // exclusive local offset
    }
    if (l == 255u) {
        cmp_wg_counts[wgid.x] = scan_s[255u];
    }
}

@compute @workgroup_size(256)
fn compact_scan_blocks(@builtin(local_invocation_id) lid: vec3<u32>) {
    let n_wg = (arrayLength(&cmp_vis) + 255u) / 256u;
    let l = lid.x;
    var local_sum: u32 = 0u;
    let base = l * 8u;
    for (var j: u32 = 0u; j < 8u; j = j + 1u) {
        let bi = base + j;
        if (bi < n_wg) {
            local_sum = local_sum + cmp_wg_counts[bi];
        }
    }
    scan_s[l] = local_sum;
    workgroupBarrier();

    for (var step: u32 = 1u; step < 256u; step = step << 1u) {
        var prev: u32 = 0u;
        if (l >= step) {
            prev = scan_s[l - step];
        }
        workgroupBarrier();
        scan_s[l] = scan_s[l] + prev;
        workgroupBarrier();
    }

    var running = scan_s[l] - local_sum;
    for (var j: u32 = 0u; j < 8u; j = j + 1u) {
        let bi = base + j;
        if (bi < n_wg) {
            cmp_wg_offsets[bi] = running;
            running = running + cmp_wg_counts[bi];
        }
    }
    if (l == 255u) {
        cmp_indirect[0u] = 22u;          // vertex_count
        cmp_indirect[1u] = scan_s[255u]; // instance_count (strictly visible trails)
        cmp_indirect[2u] = 0u;           // first_vertex
        cmp_indirect[3u] = 0u;           // first_instance
    }
}

@compute @workgroup_size(256)
fn compact_scatter_wg(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
) {
    let n = arrayLength(&cmp_vis);
    let idx = gid.x;
    if (idx >= n) {
        return;
    }
    if (cmp_vis[idx] != 0u) {
        let dst = cmp_wg_offsets[wgid.x] + cmp_local[idx];
        cmp_active[dst] = idx;
    }
}

// ------------------------------------------------------------------ 5-Instruction Pre-Projected Ribbon Draw Pass
@group(0) @binding(0) var<storage, read> fast_rib_pts: array<FastRibbonPt>;
@group(0) @binding(1) var<storage, read> fast_rib_active: array<u32>;

struct FastRibbonV {
    @builtin(position) position: vec4<f32>,
    @location(0) col: vec4<f32>,
    @location(1) @interpolate(linear, center) d: f32,
    @location(2) @interpolate(linear, center) w: f32,
    @location(3) @interpolate(linear, center) a: f32,
};

@vertex
fn ribbon_fast_vs(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> FastRibbonV {
    let k = vid >> 1u;
    let sgn = select(-1.0, 1.0, (vid & 1u) != 0u);
    let trail_id = fast_rib_active[iid];
    let pt = fast_rib_pts[trail_id * 11u + k];
    let f_pair = unpack2x16unorm(bitcast<u32>(pt.geom.w));
    let fade = select(f_pair.x, f_pair.y, (vid & 1u) != 0u);
    var o: FastRibbonV;
    o.position = pt.c_clip + sgn * pt.d_clip;
    o.col = pt.col_opac * fade;
    o.d = sgn * pt.geom.x;
    o.w = pt.geom.y;
    o.a = pt.geom.z;
    return o;
}

@fragment
fn ribbon_fast_fs(in: FastRibbonV) -> @location(0) vec4<f32> {
    let cov = ribbon_cov(in.d, in.w, in.a);
    return vec4<f32>(in.col.rgb, in.col.a * cov);
}
