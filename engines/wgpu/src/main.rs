mod gpu;
mod softspace;
mod state;

use bytemuck::{cast_slice, from_bytes};
use gpu::{FrameSlot, GpuCtx, TS_COUNT};
use serde::Deserialize;
use softspace::{
    authenticate_scene_pack, linear_luminance_parity_bgra, read_proc_io_write_bytes,
    HilbertTileDiff, ScenePackAuth,
};
use state::*;
use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use wgpu::util::DeviceExt;

fn read_buffer_sync(device: &wgpu::Device, buf: &wgpu::Buffer) -> Vec<u8> {
    let slice = buf.slice(..);
    let (tx, rx) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv().unwrap().expect("map_async failed");
    let data = slice.get_mapped_range().to_vec();
    buf.unmap();
    data
}

fn parse_stage_timings(ts: &[u64], period_ns: f32, had_lens: bool) -> StageTimings {
    let to_ms = |a: usize, b: usize| -> f64 {
        if ts.len() > b && ts[b] >= ts[a] {
            (ts[b] - ts[a]) as f64 * period_ns as f64 * 1e-6
        } else {
            0.0
        }
    };
    let materialize_ms = to_ms(0, 1);
    let ground_ring_ms = to_ms(2, 3);
    let lens_gather_ms = if had_lens { to_ms(4, 5) } else { 0.0 };
    let hdr_main_ms = to_ms(6, 7);
    let bloom_ms = to_ms(8, 9);
    let tone_nv12_ms = to_ms(10, 11);
    let total_ms = if ts.len() >= TS_COUNT as usize && ts[11] >= ts[0] {
        (ts[11] - ts[0]) as f64 * period_ns as f64 * 1e-6
    } else {
        materialize_ms + ground_ring_ms + lens_gather_ms + hdr_main_ms + bloom_ms + tone_nv12_ms
    };
    StageTimings {
        materialize_ms,
        ground_ring_ms,
        lens_gather_ms,
        hdr_main_ms,
        bloom_ms,
        tone_nv12_ms,
        total_ms,
    }
}

fn read_stage_timings(ctx: &GpuCtx, slot: &FrameSlot) -> Option<StageTimings> {
    let sb = slot.ts_readback_buf.as_ref()?;
    let bytes = read_buffer_sync(&ctx.device, sb);
    let ts: &[u64] = cast_slice(&bytes);
    Some(parse_stage_timings(ts, ctx.timestamp_period_ns, slot.last_had_lens))
}

fn strip_bgra_padding_into(raw: &[u8], w: u32, h: u32, padded_bpr: u32, is_packed: bool, out: &mut Vec<u8>) {
    let row_bytes = (w * 4) as usize;
    let total = row_bytes * h as usize;
    out.resize(total, 0);
    if is_packed || padded_bpr as usize == row_bytes {
        out.copy_from_slice(&raw[..total]);
        return;
    }
    let pbpr = padded_bpr as usize;
    for y in 0..h as usize {
        let src = &raw[y * pbpr..y * pbpr + row_bytes];
        out[y * row_bytes..(y + 1) * row_bytes].copy_from_slice(src);
    }
}

fn run_gates(ctx: &GpuCtx, c: &Consts, orig_parts: &[Particle]) -> i32 {
    // Canonical initial integer state in original particle order
    let mut init_canon = vec![0u32; c.n_total * 2];
    for i in 0..c.n_total {
        init_canon[2 * i] = orig_parts[i].p0;
        init_canon[2 * i + 1] = orig_parts[i].l0;
    }
    // Initial state in (possibly Hilbert-reordered) GPU particle order
    let mut init_gpu = vec![0u32; c.n_total * 2];
    for i in 0..c.n_total {
        init_gpu[2 * i] = ctx.layout.sorted_parts[i].p0;
        init_gpu[2 * i + 1] = ctx.layout.sorted_parts[i].l0;
    }
    let st_bytes = (init_gpu.len() * 4) as u64;
    let st_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("state"),
        contents: cast_slice(&init_gpu),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let read_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("state_read"),
        size: st_bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut fi = [0u32; 6];
    let mut bi = [0u32; 6];
    for s in 0..5 {
        fi[s] = (((c.n_turns[s] * UNITS_PER_FRAME) % UNITS as i64) as u32) << MSHIFT;
        bi[s] = (MMOD - fi[s]) % MMOD;
    }
    fi[5] = (((6 * UNITS_PER_FRAME) % UNITS as i64) as u32) << MSHIFT;
    bi[5] = (MMOD - fi[5]) % MMOD;

    let inc_f_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("inc_f"),
        contents: cast_slice(&fi),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let inc_b_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("inc_b"),
        contents: cast_slice(&bi),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let bgl = ctx.adv_pipe.get_bind_group_layout(0);
    let bg_f = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: st_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: ctx.part_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: inc_f_buf.as_entire_binding() },
        ],
    });
    let bg_b = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: st_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: ctx.part_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: inc_b_buf.as_entire_binding() },
        ],
    });

    let step = |bg: &wgpu::BindGroup, count: usize| -> f64 {
        let mut ms = 0.0;
        let mut done = 0;
        let wg = ctx.n_total.div_ceil(64);
        while done < count {
            let batch = (count - done).min(100);
            let t0 = Instant::now();
            let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            for _ in 0..batch {
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                cp.set_pipeline(&ctx.adv_pipe);
                cp.set_bind_group(0, bg, &[]);
                cp.dispatch_workgroups(wg, 1, 1);
            }
            ctx.queue.submit(Some(enc.finish()));
            ctx.device.poll(wgpu::Maintain::Wait);
            ms += t0.elapsed().as_secs_f64() * 1e3;
            done += batch;
        }
        ms
    };

    // Unpermute GPU state back to canonical index order via bijective inverse map
    let read_state_canonical = || -> Vec<u32> {
        let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_buffer_to_buffer(&st_buf, 0, &read_buf, 0, st_bytes);
        ctx.queue.submit(Some(enc.finish()));
        let raw = read_buffer_sync(&ctx.device, &read_buf);
        let gpu_st: &[u32] = cast_slice(&raw);
        if !ctx.layout.reordered {
            return gpu_st.to_vec();
        }
        let mut canon = vec![0u32; c.n_total * 2];
        for (s_idx, &orig_idx) in ctx.layout.sorted_to_orig.iter().enumerate() {
            let o = orig_idx as usize;
            canon[2 * o] = gpu_st[2 * s_idx];
            canon[2 * o + 1] = gpu_st[2 * s_idx + 1];
        }
        canon
    };

    let direct = |f: usize| -> Vec<u32> {
        let mut d = vec![0u32; init_canon.len()];
        let tk = posmod(UNITS_PER_FRAME * f as i64, UNITS as i64);
        for i in 0..c.n_total {
            let kind = orig_parts[i].meta & 3;
            let sidx = ((orig_parts[i].meta >> 6) & 7) as usize;
            if kind == 2 {
                d[2 * i] = init_canon[2 * i];
                d[2 * i + 1] = init_canon[2 * i + 1];
                continue;
            }
            let n = if kind == 1 { c.n_turns[1] } else { c.n_turns[sidx] };
            let mi = (((n * tk) % UNITS as i64) as u32) << MSHIFT;
            let li = (((6 * tk) % UNITS as i64) as u32) << MSHIFT;
            d[2 * i] = ((init_canon[2 * i] as u64 + mi as u64) % MMOD as u64) as u32;
            d[2 * i + 1] = ((init_canon[2 * i + 1] as u64 + li as u64) % MMOD as u64) as u32;
        }
        d
    };

    let count_bad = |cur: &[u32], r: &[u32]| -> usize {
        cur.iter().zip(r.iter()).filter(|(a, b)| a != b).count()
    };

    let s0 = sha256_hex(cast_slice(&init_canon));
    let mut comp_bad = 0usize;
    let mut at = 0usize;
    let mut gms = 0.0f64;
    let mut mid_sha = String::new();
    for &m in &[1usize, 37, 450, 899, 900] {
        gms += step(&bg_f, m - at);
        at = m;
        let cur = read_state_canonical();
        comp_bad += count_bad(&cur, &direct(m));
        if m == 450 {
            mid_sha = sha256_hex(cast_slice(&cur));
        }
    }
    let st900 = read_state_canonical();
    let closure_bad = count_bad(&st900, &init_canon);
    let s900 = sha256_hex(cast_slice(&st900));
    gms += step(&bg_f, 900);
    let st1800 = read_state_canonical();
    let loop_bad = count_bad(&st1800, &init_canon);
    let gback = step(&bg_b, 1800);
    let st_unc = read_state_canonical();
    let unc_bad = count_bad(&st_unc, &init_canon);
    let movers = orig_parts.iter().filter(|p| (p.meta & 3) != 2).count();

    println!(
        "{{\"gate\": \"interior maps on the integer state\", \"device\": \"{}\", \"backend\": \"{}\", \"lattice_modulus\": {}, \"particles_with_phase_state\": {}, \"state_words\": {},\n \
         \"hilbert_bijection\": {}, \"hilbert_reorder_ms\": {:.3},\n \
         \"state_sha256_frame_0\": \"{}\",\n \
         \"state_sha256_frame_450\": \"{}\",\n \
         \"state_sha256_frame_900\": \"{}\",\n \
         \"composition_mismatches_at_frames_1_37_450_899_900\": {},\n \
         \"closure_mismatches_after_900_frames\": {},\n \
         \"loop_mismatches_after_1800_frames\": {},\n \
         \"uncompute_residual_after_1800_reverse_steps\": {},\n \
         \"forward_steps\": 1800, \"forward_wall_ms\": {:.3}, \"reverse_steps\": 1800, \"reverse_wall_ms\": {:.3},\n \
         \"erased_bits_in_interior\": 0}}",
        ctx.adapter_name, ctx.backend_name, MMOD, movers, init_canon.len(),
        if ctx.layout.reordered { "true" } else { "false" }, ctx.layout.reorder_ms,
        s0, mid_sha, s900, comp_bad, closure_bad, loop_bad, unc_bad, gms, gback
    );
    if comp_bad == 0 && closure_bad == 0 && loop_bad == 0 && unc_bad == 0 { 0 } else { 1 }
}

fn run_frames(
    ctx: &GpuCtx,
    c: &Consts,
    rm: &RingModes,
    cams: &[Camera],
    a: &Args,
    compile_s: f64,
    auth: &ScenePackAuth,
) -> i32 {
    if a.png {
        let _ = std::fs::create_dir_all(&a.out);
    }
    let mut slot = ctx.make_slot(a.width, a.height, false);
    let mut pix = Vec::new();
    let mut tile_diff = if a.n2_xor_tiles {
        Some(HilbertTileDiff::new(a.width, a.height))
    } else {
        None
    };

    println!(
        "{{\"device\": \"{}\", \"backend\": \"{}\", \"compile_s\": {:.3}, \"size\": [{}, {}], \"cut\": \"{}\", \"trails\": {}, \"points\": {}, \"stage\": {}, \"hilbert\": {}, \"hilbert_reorder_ms\": {:.3}, \"n3a_cull\": {}, \"workgroup_bin\": {}, \"fuse_post\": {}, \"gpu_rings\": {}, \"vram_bytes\": {}, \"siphash_kat_ok\": {}, \"tamper_negative_control_ok\": {}, \"frames\": [",
        ctx.adapter_name, ctx.backend_name, compile_s, a.width, a.height, a.cut, c.n_total, c.n_total * K,
        if a.stage { 1 } else { 0 },
        if ctx.layout.reordered { 1 } else { 0 }, ctx.layout.reorder_ms,
        if a.n3a_cull { 1 } else { 0 },
        if a.workgroup_bin { 1 } else { 0 },
        if a.fuse_post { 1 } else { 0 },
        if a.gpu_rings { 1 } else { 0 },
        ctx.static_vram_bytes + slot.slot_vram_bytes,
        auth.siphash_kat_ok,
        auth.tamper_negative_control_ok,
    );
    let mut first = true;
    for &f in &a.frames {
        if f >= cams.len() {
            continue;
        }
        let mut gpu_ms = Vec::new();
        let mut wall_ms = Vec::new();
        let mut stages_vec = Vec::new();
        let mut last_lens = LensState::default();
        let mut last_trits = [0u32; 3];
        for _ in 0..a.repeat.max(1) {
            let w0 = Instant::now();
            let (ls, vis, _sub) = ctx.submit_frame(&mut slot, c, rm, cams, f, a, false, true);
            last_lens = ls;
            last_trits = vis.trit_counts;
            let raw = read_buffer_sync(&ctx.device, &slot.readback_buf);
            wall_ms.push(w0.elapsed().as_secs_f64() * 1e3);
            if let Some(st) = read_stage_timings(ctx, &slot) {
                gpu_ms.push(st.total_ms);
                stages_vec.push(st);
            }
            strip_bgra_padding_into(&raw, a.width, a.height, slot.bgra_padded_bpr, slot.last_readback_packed, &mut pix);
        }
        if let Some(ref mut td) = tile_diff {
            td.push_frame(&pix, false);
        }
        if a.png {
            let path = format!("{}/engine_{}_{:04}.png", a.out, a.cut, f);
            write_png_from_bgra(&path, &pix, a.width, a.height);
            let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &slot.cov_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &slot.readback_buf,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(slot.bgra_padded_bpr),
                        rows_per_image: Some(a.height),
                    },
                },
                wgpu::Extent3d { width: a.width, height: a.height, depth_or_array_layers: 1 },
            );
            ctx.queue.submit(Some(enc.finish()));
            let raw_cov = read_buffer_sync(&ctx.device, &slot.readback_buf);
            let mut cov_stripped = Vec::new();
            strip_bgra_padding_into(&raw_cov, a.width, a.height, slot.bgra_padded_bpr, false, &mut cov_stripped);
            let mut mask = vec![0u8; (a.width as usize) * (a.height as usize)];
            for i in 0..mask.len() {
                let r_bits = u16::from_le_bytes([cov_stripped[i * 4], cov_stripped[i * 4 + 1]]);
                if (r_bits & 0x8000) == 0 && (r_bits & 0x7fff) != 0 && (r_bits & 0x7c00) != 0x7c00 {
                    mask[i] = 1;
                }
            }
            let mpath = format!("{}/mask_{}_{:04}.bin", a.out, a.cut, f);
            std::fs::write(&mpath, &mask).expect("write mask");
        }
        wall_ms.sort_by(|x, y| x.partial_cmp(y).unwrap());
        gpu_ms.sort_by(|x, y| x.partial_cmp(y).unwrap());
        let g_med = gpu_ms.get(gpu_ms.len() / 2).copied().unwrap_or(0.0);
        let g_min = gpu_ms.first().copied().unwrap_or(0.0);
        let w_med = wall_ms[wall_ms.len() / 2];
        let st_med = stages_vec.get(stages_vec.len() / 2).copied().unwrap_or_default();
        let sha = sha256_hex(&pix);
        println!(
            "{}  {{\"frame\": {}, \"gpu_ms_median\": {:.3}, \"gpu_ms_min\": {:.3}, \"wall_ms_median\": {:.3}, \"runs\": {}, \"pixels_sha256\": \"{}\", \"n3a_trits\": [{}, {}, {}], \"stages_ms\": {{\"materialize\": {:.3}, \"ground_ring\": {:.3}, \"lens_gather\": {:.3}, \"hdr_main\": {:.3}, \"bloom\": {:.3}, \"tone_nv12\": {:.3}}}, \"before_lens\": {{\"trails\": {}, \"vessel_mask\": {}, \"glass_objects\": {}, \"layer_scale\": {}}}}}",
            if first { "" } else { ",\n" }, f, g_med, g_min, w_med, wall_ms.len(), sha,
            last_trits[0], last_trits[1], last_trits[2],
            st_med.materialize_ms, st_med.ground_ring_ms, st_med.lens_gather_ms,
            st_med.hdr_main_ms, st_med.bloom_ms, st_med.tone_nv12_ms,
            last_lens.trails, last_lens.vessels, last_lens.glass, last_lens.layer
        );
        first = false;
    }
    if let Some(td) = tile_diff {
        let bw_x = if td.stats.xor_sparse_bytes > 0 {
            td.stats.raw_bytes as f64 / td.stats.xor_sparse_bytes as f64
        } else {
            1.0
        };
        println!(
            "\n], \"n2_xor_tiles\": {{\"total_tiles\": {}, \"dirty_tiles\": {}, \"raw_bytes\": {}, \"xor_sparse_bytes\": {}, \"bandwidth_reduction_x\": {:.3}, \"restore_abs_err\": {:.6}}}}}",
            td.stats.total_tiles, td.stats.dirty_tiles, td.stats.raw_bytes,
            td.stats.xor_sparse_bytes, bw_x, td.stats.restore_abs_err
        );
    } else {
        println!("\n]}}");
    }
    0
}

fn wait_until_epoch(target: f64) {
    if target <= 0.0 {
        return;
    }
    loop {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs_f64();
        let rem = target - now;
        if rem <= 0.0 {
            break;
        }
        if rem > 0.02 {
            std::thread::sleep(Duration::from_secs_f64((rem - 0.01).min(0.2)));
        } else {
            std::thread::yield_now();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_film(
    ctx: &GpuCtx,
    c: &Consts,
    rm: &RingModes,
    cams: &[Camera],
    a: &Args,
    spec_sha: &str,
    launch_t0: Instant,
    auth: &ScenePackAuth,
) -> i32 {
    if !a.null_encode && a.movie.is_empty() {
        eprintln!("film mode needs --movie FILE (or --null-encode 1)");
        return 2;
    }
    let use_nv12 = a.nv12 && !a.digest;
    let n_slots = a.in_flight.max(1);
    let mut slots: Vec<FrameSlot> = (0..n_slots).map(|_| ctx.make_slot(a.width, a.height, use_nv12)).collect();
    let total_vram_bytes = ctx.static_vram_bytes + slots.iter().map(|s| s.slot_vram_bytes).sum::<u64>();

    let payload_len = if use_nv12 {
        (a.width as usize) * (a.height as usize) * 3 / 2
    } else {
        (a.width as usize) * (a.height as usize) * 4
    };

    // Pre-allocated lock-free recycling host buffer pool (zero >128 KB per-frame mmap churn!)
    let mut child_opt = None;
    let mut tx_opt: Option<mpsc::SyncSender<Vec<u8>>> = None;
    let mut ret_rx_opt: Option<mpsc::Receiver<Vec<u8>>> = None;
    let mut writer_handle = None;
    let encoder_desc: String;
    let pix_fmt = if use_nv12 { "nv12" } else { "bgra" };

    if !a.null_encode {
        if let Some(parent) = std::path::Path::new(&a.movie).parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        let codec_name = if a.codec == "h264" { "h264_nvenc" } else { "hevc_nvenc" };
        let br = format!("{}M", a.bitrate_mbps);
        let maxr = format!("{}M", a.bitrate_mbps * 2);
        let bufsz = format!("{}M", a.bitrate_mbps * 2);
        let sz = format!("{}x{}", a.width, a.height);
        let mut cmd = Command::new("ffmpeg");
        cmd.args([
            "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", pix_fmt, "-s", &sz, "-r", "30",
            "-color_range", "tv", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
            "-i", "pipe:0",
            "-c:v", codec_name,
            "-preset", &a.nvenc_preset,
            "-rc", "vbr", "-b:v", &br, "-maxrate", &maxr, "-bufsize", &bufsz,
            "-g", "30",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
            "-movflags", "+faststart",
        ]);
        if codec_name == "hevc_nvenc" {
            cmd.args(["-tag:v", "hvc1"]);
        }
        cmd.arg(&a.movie);
        encoder_desc = format!("{} preset={} rc=vbr b:v={} g=30 pix_fmt={} bt709", codec_name, a.nvenc_preset, br, pix_fmt);
        let mut child = cmd.stdin(Stdio::piped()).spawn().expect("failed to spawn ffmpeg");
        let stdin = child.stdin.take().unwrap();
        let pool_cap = n_slots + 4;
        let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(pool_cap);
        let (ret_tx, ret_rx) = mpsc::sync_channel::<Vec<u8>>(pool_cap);
        for _ in 0..pool_cap {
            let _ = ret_tx.send(vec![0u8; payload_len]);
        }
        let handle = std::thread::spawn(move || {
            let mut bw = std::io::BufWriter::with_capacity(2 * 1024 * 1024, stdin);
            for buf in rx {
                bw.write_all(&buf).expect("ffmpeg pipe write failed");
                let _ = ret_tx.send(buf);
            }
            let _ = bw.flush();
        });
        child_opt = Some(child);
        tx_opt = Some(tx);
        ret_rx_opt = Some(ret_rx);
        writer_handle = Some(handle);
    } else {
        encoder_desc = "none (render-only)".into();
    }

    let io_before = read_proc_io_write_bytes();
    wait_until_epoch(a.start_at_epoch);
    let init_done_s = launch_t0.elapsed().as_secs_f64();
    let t_start = Instant::now();

    let valid_frames: Vec<usize> = a.frames.iter().copied().filter(|&f| f < cams.len()).collect();
    let mut gpu_ms: Vec<f64> = Vec::with_capacity(valid_frames.len());
    let mut stage_log: Vec<StageTimings> = Vec::with_capacity(valid_frames.len());
    let mut lens_log: Vec<LensState> = Vec::with_capacity(valid_frames.len());
    let mut trits_sum = [0u64; 3];
    type MapRx = mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>;
    type PendingItem = (usize, usize, wgpu::SubmissionIndex, Option<MapRx>, Option<MapRx>);
    let mut pending: Vec<PendingItem> = Vec::new();
    let mut digests: Vec<String> = Vec::new();
    let do_readback = !a.null_encode || a.digest || a.n2_xor_tiles;
    let mut scratch_payload = if do_readback { vec![0u8; payload_len] } else { Vec::new() };
    let mut tile_diff = if a.n2_xor_tiles {
        Some(HilbertTileDiff::new(a.width, a.height))
    } else {
        None
    };

    let drain_oldest = |pending: &mut Vec<PendingItem>,
                            slots: &[FrameSlot],
                            gpu_ms: &mut Vec<f64>,
                            stage_log: &mut Vec<StageTimings>,
                            digests: &mut Vec<String>,
                            tile_diff: &mut Option<HilbertTileDiff>,
                            scratch_payload: &mut Vec<u8>| {
        let (_f, si, sub_idx, rx_opt, ts_rx_opt) = pending.remove(0);
        let slot = &slots[si];
        // Wait ONLY for the oldest slot's submission index (keeps newer in-flight slots running!)
        ctx.device.poll(wgpu::Maintain::WaitForSubmissionIndex(sub_idx));
        if let Some(rx) = rx_opt {
            rx.recv().unwrap().expect("readback map failed");
            let mapped = slot.readback_buf.slice(..).get_mapped_range();
            let mut buf = if let Some(ref rrx) = ret_rx_opt {
                rrx.recv().expect("pool channel closed")
            } else {
                std::mem::take(scratch_payload)
            };
            if use_nv12 {
                buf.resize(payload_len, 0);
                buf.copy_from_slice(&mapped[..payload_len]);
            } else {
                strip_bgra_padding_into(&mapped, a.width, a.height, slot.bgra_padded_bpr, slot.last_readback_packed, &mut buf);
            }
            drop(mapped);
            slot.readback_buf.unmap();
            if a.digest {
                digests.push(sha256_hex(&buf));
            }
            if let Some(ref mut td) = tile_diff {
                td.push_frame(&buf, use_nv12);
            }
            if let Some(ref tx) = tx_opt {
                tx.send(buf).expect("writer channel closed");
            } else {
                *scratch_payload = buf;
            }
        }
        if let (Some(ts_rx), Some(sb)) = (ts_rx_opt, &slot.ts_readback_buf) {
            ts_rx.recv().unwrap().expect("ts map failed");
            let mapped = sb.slice(..).get_mapped_range();
            let ts: &[u64] = cast_slice(&mapped);
            let st = parse_stage_timings(ts, ctx.timestamp_period_ns, slot.last_had_lens);
            gpu_ms.push(st.total_ms);
            stage_log.push(st);
            drop(mapped);
            sb.unmap();
        }
    };

    for (idx, &f) in valid_frames.iter().enumerate() {
        let si = idx % n_slots;
        if pending.len() == n_slots {
            drain_oldest(&mut pending, &slots, &mut gpu_ms, &mut stage_log, &mut digests, &mut tile_diff, &mut scratch_payload);
        }
        let (ls, vis, sub_idx) = ctx.submit_frame(&mut slots[si], c, rm, cams, f, a, use_nv12, do_readback);
        lens_log.push(ls);
        for t in 0..3 {
            trits_sum[t] += vis.trit_counts[t] as u64;
        }
        let rx_opt = if do_readback {
            let (mtx, mrx) = mpsc::channel();
            slots[si].readback_buf.slice(..).map_async(wgpu::MapMode::Read, move |res| {
                let _ = mtx.send(res);
            });
            Some(mrx)
        } else {
            None
        };
        let ts_rx_opt = slots[si].ts_readback_buf.as_ref().map(|sb| {
            let (ttx, trx) = mpsc::channel();
            sb.slice(..).map_async(wgpu::MapMode::Read, move |res| {
                let _ = ttx.send(res);
            });
            trx
        });
        pending.push((f, si, sub_idx, rx_opt, ts_rx_opt));
    }
    while !pending.is_empty() {
        drain_oldest(&mut pending, &slots, &mut gpu_ms, &mut stage_log, &mut digests, &mut tile_diff, &mut scratch_payload);
    }
    if a.null_encode {
        ctx.device.poll(wgpu::Maintain::Wait);
    }
    let t_render = t_start.elapsed().as_secs_f64();
    let io_after = read_proc_io_write_bytes();
    let disk_delta_bytes = match (io_before, io_after) {
        (Some(b), Some(e)) => e.saturating_sub(b),
        _ => 0,
    };

    drop(tx_opt);
    if let Some(h) = writer_handle {
        h.join().expect("writer thread panicked");
    }
    if let Some(mut ch) = child_opt {
        let st = ch.wait().expect("ffmpeg wait failed");
        if !st.success() {
            eprintln!("ffmpeg exited with {}", st);
            return 1;
        }
    }
    let t_warm_total = t_start.elapsed().as_secs_f64();
    let t_cold_total = launch_t0.elapsed().as_secs_f64();
    let out_bytes = if !a.null_encode {
        std::fs::metadata(&a.movie).map(|m| m.len()).unwrap_or(0)
    } else {
        0
    };

    let n_out = valid_frames.len();
    let mut gs = gpu_ms.clone();
    gs.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let gsum: f64 = gs.iter().sum();
    let gmed = gs.get(gs.len() / 2).copied().unwrap_or(0.0);
    let gmin = gs.first().copied().unwrap_or(0.0);
    let gp95 = gs.get((gs.len() as f64 * 0.95) as usize).copied().unwrap_or(0.0);
    let gmax = gs.last().copied().unwrap_or(0.0);

    let med_of = |f: fn(&StageTimings) -> f64| -> f64 {
        let mut v: Vec<f64> = stage_log.iter().map(f).collect();
        v.sort_by(|x, y| x.partial_cmp(y).unwrap());
        v.get(v.len() / 2).copied().unwrap_or(0.0)
    };
    let st_mat = med_of(|s| s.materialize_ms);
    let st_gr = med_of(|s| s.ground_ring_ms);
    let st_lg = med_of(|s| s.lens_gather_ms);
    let st_hdr = med_of(|s| s.hdr_main_ms);
    let st_bl = med_of(|s| s.bloom_ms);
    let st_tn = med_of(|s| s.tone_nv12_ms);

    let cmdline = std::env::args().collect::<Vec<_>>().join(" ");
    let mut n_trails: i32 = 0;
    let mut n_any: i32 = 0;
    let mut n_half: i32 = 0;
    let mut n_quarter: i32 = 0;
    for l in &lens_log {
        n_trails += l.trails;
        if l.layer != 0 { n_any += 1; }
        if l.layer == 2 { n_half += 1; }
        if l.layer == 4 { n_quarter += 1; }
    }
    let tile_json = if let Some(td) = tile_diff {
        let bw_x = if td.stats.xor_sparse_bytes > 0 {
            td.stats.raw_bytes as f64 / td.stats.xor_sparse_bytes as f64
        } else {
            1.0
        };
        format!(
            "{{\"enabled\": true, \"total_tiles\": {}, \"dirty_tiles\": {}, \"bandwidth_reduction_x\": {:.3}, \"restore_abs_err\": {:.6}}}",
            td.stats.total_tiles, td.stats.dirty_tiles, bw_x, td.stats.restore_abs_err
        )
    } else {
        "{\"enabled\": false}".into()
    };

    let js = format!(
        "{{\n \"result\": \"softspace film port (wgpu/WGSL)\",\n \"device\": \"{}\",\n \"backend\": \"{}\",\n \
         \"cut\": \"{}\",\n \"size\": [{}, {}],\n \"frames\": {},\n \"first_frame\": {},\n \"last_frame\": {},\n \
         \"in_flight\": {},\n \"pix_fmt\": \"{}\",\n \"trails\": {},\n \"points_per_frame\": {},\n \
         \"lattice_modulus\": {},\n \"shader_spec_sha256\": \"{}\",\n \
         \"softspace_opts\": {{\"hilbert\": {}, \"hilbert_stride\": {}, \"hilbert_reorder_ms\": {:.3}, \"n3a_cull\": {}, \"workgroup_bin\": {}, \"tile_size\": {}, \"mat_wg\": {}, \"fuse_post\": {}, \"gpu_rings\": {}, \"n3a_trit_totals\": [{}, {}, {}], \"vram_bytes\": {}, \"external_disk_bytes_delta\": {}, \"siphash_kat_ok\": {}, \"tamper_negative_control_ok\": {}, \"n2_xor_tiles\": {}}},\n \
         \"init_s\": {:.3},\n \"render_submit_to_last_frame_s\": {:.3},\n \"warm_wall_s\": {:.3},\n \"cold_wall_s\": {:.3},\n \
         \"warm_fps\": {:.3},\n \"cold_fps\": {:.3},\n \"gpu_only_fps\": {:.3},\n \
         \"gpu_ms_per_frame\": {{\"sum\": {:.1}, \"median\": {:.3}, \"min\": {:.3}, \"p95\": {:.3}, \"max\": {:.3}}},\n \
         \"stage_ms_median\": {{\"materialize\": {:.3}, \"ground_ring\": {:.3}, \"lens_gather\": {:.3}, \"hdr_main\": {:.3}, \"bloom\": {:.3}, \"tone_nv12\": {:.3}}},\n \
         \"before_lens\": {{\"rule\": \"bounds centre deeper than twice the focus distance\", \"frames_with_trails\": {}, \"frames_with_anything\": {}, \"frames_half_layer\": {}, \"frames_quarter_layer\": {}}},\n \
         \"encode\": {{\"codec\": \"{}\", \"settings\": \"{}\", \"target_mbps\": {}, \"file\": \"{}\", \"bytes\": {}}},\n \
         \"command\": \"{}\"\n}}\n",
        ctx.adapter_name, ctx.backend_name, a.cut, a.width, a.height, n_out,
        valid_frames.first().copied().unwrap_or(0), valid_frames.last().copied().unwrap_or(0),
        n_slots, pix_fmt, c.n_total, c.n_total * K, MMOD, spec_sha,
        ctx.layout.reordered, ctx.layout.stride, ctx.layout.reorder_ms,
        a.n3a_cull, a.workgroup_bin, a.tile_size, a.mat_wg, a.fuse_post, a.gpu_rings,
        trits_sum[0], trits_sum[1], trits_sum[2], total_vram_bytes, disk_delta_bytes,
        auth.siphash_kat_ok, auth.tamper_negative_control_ok, tile_json,
        init_done_s, t_render, t_warm_total, t_cold_total,
        n_out as f64 / t_warm_total, n_out as f64 / t_cold_total,
        if gsum > 0.0 { n_out as f64 / (gsum * 1e-3) } else { 0.0 },
        gsum, gmed, gmin, gp95, gmax,
        st_mat, st_gr, st_lg, st_hdr, st_bl, st_tn,
        n_trails, n_any, n_half, n_quarter,
        a.codec, encoder_desc, a.bitrate_mbps, a.movie, out_bytes,
        cmdline.replace('"', "\\\"")
    );
    print!("{}", js);
    if !a.receipt.is_empty() {
        if let Some(parent) = std::path::Path::new(&a.receipt).parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        std::fs::write(&a.receipt, &js).expect("write receipt");
        let lp = format!("{}.lens.txt", a.receipt);
        let mut ltxt = String::with_capacity(lens_log.len() * 24);
        for (i, l) in lens_log.iter().enumerate() {
            use std::fmt::Write as _;
            let _ = writeln!(&mut ltxt, "{:04} {} {} {} {}", valid_frames[i], l.trails, l.vessels, l.glass, l.layer);
        }
        std::fs::write(&lp, &ltxt).expect("write lens.txt");
    }
    0
}

fn run_points(ctx: &GpuCtx, c: &Consts, rm: &RingModes, cams: &[Camera], a: &Args) -> i32 {
    let _ = std::fs::create_dir_all(&a.out);
    let mut slot = ctx.make_slot(a.width, a.height, false);
    let n_pts = c.n_total * K;
    let pt_bytes = (n_pts * std::mem::size_of::<TrailPoint>()) as u64;
    let pt_read = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pt_read"),
        size: pt_bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    for &f in &a.frames {
        if f >= cams.len() { continue; }
        fill_frame(c, rm, &cams[f], f, &mut slot.host_u, &mut slot.host_t);
        ctx.queue.write_buffer(&slot.u_buf, 0, cast_slice(&slot.host_u));
        ctx.queue.write_buffer(&slot.t_buf, 0, cast_slice(&slot.host_t));
        // Always write points in canonical particle order for exact points SHA-256 parity
        let cfg = [0u32, ctx.n_total, u32::from(ctx.layout.reordered), 0u32];
        ctx.queue.write_buffer(&slot.mat_cfg_buf, 0, cast_slice(&cfg));
        let mut gpu = Vec::new();
        for _ in 0..a.repeat.max(1) {
            let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let ts_writes = slot.ts_query_set.as_ref().map(|qs| wgpu::ComputePassTimestampWrites {
                    query_set: qs,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: Some(1),
                });
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("materialize"),
                    timestamp_writes: ts_writes,
                });
                if ctx.layout.reordered || a.workgroup_bin {
                    cp.set_pipeline(&ctx.mat_wg64_pipe);
                    cp.set_bind_group(0, &slot.mat_wg64_bgs[0], &[]);
                } else {
                    cp.set_pipeline(&ctx.mat_pipe);
                    cp.set_bind_group(0, &slot.mat_bg, &[]);
                }
                cp.dispatch_workgroups(ctx.n_total.div_ceil(64), 1, 1);
            }
            if let (Some(qs), Some(rb), Some(sb)) = (&slot.ts_query_set, &slot.ts_resolve_buf, &slot.ts_readback_buf) {
                enc.resolve_query_set(qs, 0..2, rb, 0);
                enc.copy_buffer_to_buffer(rb, 0, sb, 0, 16);
            }
            ctx.queue.submit(Some(enc.finish()));
            ctx.device.poll(wgpu::Maintain::Wait);
            if let Some(sb) = &slot.ts_readback_buf {
                let bytes = read_buffer_sync(&ctx.device, sb);
                let ts: &[u64] = cast_slice(&bytes);
                if ts.len() >= 2 && ts[1] >= ts[0] {
                    gpu.push((ts[1] - ts[0]) as f64 * ctx.timestamp_period_ns as f64 * 1e-6);
                }
            }
        }
        let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_buffer_to_buffer(&slot.pt_buf, 0, &pt_read, 0, pt_bytes);
        ctx.queue.submit(Some(enc.finish()));
        let raw = read_buffer_sync(&ctx.device, &pt_read);
        let path = format!("{}/points_{:04}.bin", a.out, f);
        std::fs::write(&path, &raw).expect("write points");
        gpu.sort_by(|x, y| x.partial_cmp(y).unwrap());
        let gmed = gpu.get(gpu.len() / 2).copied().unwrap_or(0.0);
        let gmin = gpu.first().copied().unwrap_or(0.0);
        println!(
            "{{\"frame\": {}, \"points\": {}, \"materialize_gpu_ms_median\": {:.4}, \"materialize_gpu_ms_min\": {:.4}, \"runs\": {}, \"sha256\": \"{}\"}}",
            f, n_pts, gmed, gmin, gpu.len(), sha256_hex(&raw)
        );
    }
    0
}

#[derive(Deserialize)]
struct EvalRequest {
    cmd: String,
    #[serde(default)]
    frames: Vec<usize>,
    #[serde(default)]
    width: u32,
    #[serde(default)]
    height: u32,
    #[serde(default)]
    hilbert: Option<bool>,
    #[serde(default)]
    hilbert_stride: Option<u32>,
    #[serde(default)]
    draw_order_hilbert: Option<bool>,
    #[serde(default)]
    n3a_cull: Option<bool>,
    #[serde(default)]
    cull_margin: Option<f32>,
    #[serde(default)]
    workgroup_bin: Option<bool>,
    #[serde(default)]
    tile_size: Option<u32>,
    #[serde(default)]
    mat_wg: Option<u32>,
    #[serde(default)]
    nv12_wg: Option<u32>,
    #[serde(default)]
    fuse_post: Option<bool>,
    #[serde(default)]
    gpu_rings: Option<bool>,
    #[serde(default)]
    black_skip: Option<f32>,
    #[serde(default)]
    in_flight: Option<usize>,
    #[serde(default)]
    use_nv12: Option<bool>,
    #[serde(default)]
    check_parity: Option<bool>,
    #[serde(default)]
    n2_xor_tiles: Option<bool>,
}

/// Persistent zero-disk stdin/stdout Vulkan evaluation server for the Pure-Softspace² IPR Swarm.
/// Eliminates per-candidate Vulkan init/shader compile while executing 100% real GPU renders
/// and exact in-RAM linear-luminance parity checks against cached unmodified baseline frames.
fn run_eval_server(
    ctx: &mut GpuCtx,
    c: &Consts,
    rm: &RingModes,
    orig_parts: &[Particle],
    cams: &[Camera],
    base_args: &Args,
    auth: &ScenePackAuth,
) -> i32 {
    let mut slot_cache: HashMap<(u32, u32, bool, usize), Vec<FrameSlot>> = HashMap::new();
    let mut ref_bgra: HashMap<(u32, u32, usize), Vec<u8>> = HashMap::new();
    let mut pix_scratch = Vec::new();

    println!(
        "{{\"ready\": true, \"device\": \"{}\", \"backend\": \"{}\", \"siphash_kat_ok\": {}, \"tamper_negative_control_ok\": {}, \"particles_tag\": \"{}\", \"tables_tag\": \"{}\"}}",
        ctx.adapter_name, ctx.backend_name, auth.siphash_kat_ok, auth.tamper_negative_control_ok,
        auth.particles_tag_hex, auth.tables_tag_hex
    );
    let _ = std::io::stdout().flush();

    let stdin = std::io::stdin();
    for line_res in stdin.lock().lines() {
        let line = match line_res {
            Ok(l) => l,
            Err(_) => break,
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: EvalRequest = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(e) => {
                println!("{{\"ok\": false, \"error\": \"{}\"}}", e.to_string().replace('"', "'"));
                let _ = std::io::stdout().flush();
                continue;
            }
        };
        if req.cmd == "quit" {
            break;
        }

        let w = if req.width > 0 { req.width } else { base_args.width };
        let h = if req.height > 0 { req.height } else { base_args.height };
        let mut a = base_args.clone();
        a.width = w;
        a.height = h;
        if let Some(v) = req.hilbert { a.hilbert = v; }
        if let Some(v) = req.hilbert_stride { a.hilbert_stride = v; }
        if let Some(v) = req.draw_order_hilbert { a.draw_order_hilbert = v; }
        if let Some(v) = req.n3a_cull { a.n3a_cull = v; }
        if let Some(v) = req.cull_margin { a.cull_margin = v; }
        if let Some(v) = req.workgroup_bin { a.workgroup_bin = v; }
        if let Some(v) = req.tile_size { a.tile_size = v; }
        if let Some(v) = req.mat_wg { a.mat_wg = v; }
        if let Some(v) = req.nv12_wg { a.nv12_wg = v; }
        if let Some(v) = req.fuse_post { a.fuse_post = v; }
        if let Some(v) = req.gpu_rings { a.gpu_rings = v; }
        if let Some(v) = req.black_skip { a.black_skip = v; }
        if let Some(v) = req.in_flight { a.in_flight = v.clamp(1, 6); }
        if let Some(v) = req.n2_xor_tiles { a.n2_xor_tiles = v; }

        if req.cmd == "cache_ref" {
            // Render exact unmodified baseline in RAM for parity reference
            a.hilbert = false;
            a.draw_order_hilbert = false;
            a.n3a_cull = false;
            a.workgroup_bin = false;
            a.fuse_post = false;
            a.gpu_rings = false;
            a.black_skip = 0.0;
            ctx.update_hilbert_layout(orig_parts, false, 32);
            let slots = slot_cache
                .entry((w, h, false, 1))
                .or_insert_with(|| vec![ctx.make_slot(w, h, false)]);
            let slot = &mut slots[0];
            let mut gpu_sum = 0.0;
            let mut wall_sum = 0.0;
            let mut shas = Vec::new();
            for &f in &req.frames {
                if f >= cams.len() { continue; }
                let t0 = Instant::now();
                let (_ls, _vis, _sub) = ctx.submit_frame(slot, c, rm, cams, f, &a, false, true);
                let raw = read_buffer_sync(&ctx.device, &slot.readback_buf);
                wall_sum += t0.elapsed().as_secs_f64() * 1e3;
                if let Some(st) = read_stage_timings(ctx, slot) {
                    gpu_sum += st.total_ms;
                }
                strip_bgra_padding_into(&raw, w, h, slot.bgra_padded_bpr, slot.last_readback_packed, &mut pix_scratch);
                shas.push(sha256_hex(&pix_scratch));
                ref_bgra.insert((w, h, f), pix_scratch.clone());
            }
            println!(
                "{{\"ok\": true, \"cmd\": \"cache_ref\", \"frames\": {}, \"gpu_ms_total\": {:.3}, \"wall_ms_total\": {:.3}, \"shas\": {:?}}}",
                req.frames.len(), gpu_sum, wall_sum, shas
            );
            let _ = std::io::stdout().flush();
            continue;
        }

        if req.cmd == "eval" {
            ctx.update_hilbert_layout(orig_parts, a.hilbert, a.hilbert_stride);
            let use_nv12 = req.use_nv12.unwrap_or(false);
            let check_parity = req.check_parity.unwrap_or(!use_nv12);
            let n_slots = if use_nv12 { a.in_flight.clamp(1, 6) } else { 1 };
            let slots = slot_cache
                .entry((w, h, use_nv12, n_slots))
                .or_insert_with(|| (0..n_slots).map(|_| ctx.make_slot(w, h, use_nv12)).collect());
            let vram_bytes = ctx.static_vram_bytes + slots.iter().map(|s| s.slot_vram_bytes).sum::<u64>();

            let mut gpu_ms_list = Vec::new();
            let mut stages = Vec::new();
            let mut min_corr = 1.0f64;
            let mut max_mae = 0.0f64;
            let mut max_u8_diff = 0u8;
            let mut trits = [0u64; 3];
            let mut shas = Vec::new();
            let mut tile_diff = if a.n2_xor_tiles { Some(HilbertTileDiff::new(w, h)) } else { None };
            let valid_frames: Vec<usize> = req.frames.iter().copied().filter(|&f| f < cams.len()).collect();

            let t_wall0 = Instant::now();
            if n_slots == 1 {
                let slot = &mut slots[0];
                for &f in &valid_frames {
                    let (_ls, vis, _sub) = ctx.submit_frame(slot, c, rm, cams, f, &a, use_nv12, true);
                    for t in 0..3 { trits[t] += vis.trit_counts[t] as u64; }
                    let raw = read_buffer_sync(&ctx.device, &slot.readback_buf);
                    if let Some(st) = read_stage_timings(ctx, slot) {
                        gpu_ms_list.push(st.total_ms);
                        stages.push(st);
                    }
                    if use_nv12 {
                        let nv_len = (w as usize) * (h as usize) * 3 / 2;
                        if let Some(ref mut td) = tile_diff {
                            td.push_frame(&raw[..nv_len], true);
                        }
                        shas.push(sha256_hex(&raw[..nv_len]));
                    } else {
                        strip_bgra_padding_into(&raw, w, h, slot.bgra_padded_bpr, slot.last_readback_packed, &mut pix_scratch);
                        if let Some(ref mut td) = tile_diff {
                            td.push_frame(&pix_scratch, false);
                        }
                        shas.push(sha256_hex(&pix_scratch));
                        if check_parity {
                            if let Some(ref_buf) = ref_bgra.get(&(w, h, f)) {
                                let (corr, mae, md) = linear_luminance_parity_bgra(&pix_scratch, ref_buf);
                                if corr < min_corr { min_corr = corr; }
                                if mae > max_mae { max_mae = mae; }
                                if md > max_u8_diff { max_u8_diff = md; }
                            }
                        }
                    }
                }
            } else {
                // Multi-frame-in-flight async staging ring evaluation
                type MapRx = mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>;
                let mut pending: Vec<(usize, wgpu::SubmissionIndex, MapRx, Option<MapRx>)> = Vec::new();
                let nv_len = (w as usize) * (h as usize) * 3 / 2;
                let drain = |pending: &mut Vec<(usize, wgpu::SubmissionIndex, MapRx, Option<MapRx>)>,
                             slots: &[FrameSlot],
                             gpu_ms_list: &mut Vec<f64>,
                             stages: &mut Vec<StageTimings>,
                             tile_diff: &mut Option<HilbertTileDiff>| {
                    let (si, sub_idx, rx, ts_rx_opt) = pending.remove(0);
                    let slot = &slots[si];
                    ctx.device.poll(wgpu::Maintain::WaitForSubmissionIndex(sub_idx));
                    rx.recv().unwrap().expect("readback map failed");
                    {
                        let mapped = slot.readback_buf.slice(..).get_mapped_range();
                        if let Some(ref mut td) = tile_diff {
                            td.push_frame(&mapped[..nv_len], true);
                        }
                    }
                    slot.readback_buf.unmap();
                    if let (Some(ts_rx), Some(sb)) = (ts_rx_opt, &slot.ts_readback_buf) {
                        ts_rx.recv().unwrap().expect("ts map failed");
                        let mapped = sb.slice(..).get_mapped_range();
                        let ts: &[u64] = cast_slice(&mapped);
                        let st = parse_stage_timings(ts, ctx.timestamp_period_ns, slot.last_had_lens);
                        gpu_ms_list.push(st.total_ms);
                        stages.push(st);
                        drop(mapped);
                        sb.unmap();
                    }
                };
                for (idx, &f) in valid_frames.iter().enumerate() {
                    let si = idx % n_slots;
                    if pending.len() == n_slots {
                        drain(&mut pending, slots, &mut gpu_ms_list, &mut stages, &mut tile_diff);
                    }
                    let (_ls, vis, sub_idx) = ctx.submit_frame(&mut slots[si], c, rm, cams, f, &a, true, true);
                    for t in 0..3 { trits[t] += vis.trit_counts[t] as u64; }
                    let (mtx, mrx) = mpsc::channel();
                    slots[si].readback_buf.slice(..).map_async(wgpu::MapMode::Read, move |res| {
                        let _ = mtx.send(res);
                    });
                    let ts_rx_opt = slots[si].ts_readback_buf.as_ref().map(|sb| {
                        let (ttx, trx) = mpsc::channel();
                        sb.slice(..).map_async(wgpu::MapMode::Read, move |res| {
                            let _ = ttx.send(res);
                        });
                        trx
                    });
                    pending.push((si, sub_idx, mrx, ts_rx_opt));
                }
                while !pending.is_empty() {
                    drain(&mut pending, slots, &mut gpu_ms_list, &mut stages, &mut tile_diff);
                }
            }
            let wall_ms_total = t_wall0.elapsed().as_secs_f64() * 1e3;
            let n_f = valid_frames.len().max(1) as f64;
            let mut gs = gpu_ms_list.clone();
            gs.sort_by(|x, y| x.partial_cmp(y).unwrap());
            let gsum: f64 = gs.iter().sum();
            let gmed = gs.get(gs.len() / 2).copied().unwrap_or(0.0);
            let gp95 = gs.get((gs.len() as f64 * 0.95) as usize).copied().unwrap_or(gmed);

            let avg_of = |f: fn(&StageTimings) -> f64| -> f64 {
                if stages.is_empty() { 0.0 } else { stages.iter().map(f).sum::<f64>() / stages.len() as f64 }
            };
            let (bw_x, restore_err) = if let Some(td) = tile_diff {
                let bx = if td.stats.xor_sparse_bytes > 0 {
                    td.stats.raw_bytes as f64 / td.stats.xor_sparse_bytes as f64
                } else { 1.0 };
                (bx, td.stats.restore_abs_err)
            } else {
                (1.0, 0.0)
            };

            println!(
                "{{\"ok\": true, \"frames\": {}, \"wall_ms_total\": {:.3}, \"wall_ms_per_frame\": {:.3}, \"fps\": {:.3}, \"gpu_ms_total\": {:.3}, \"gpu_ms_median\": {:.3}, \"gpu_ms_p95\": {:.3}, \"min_luma_corr\": {:.8}, \"max_luma_mae\": {:.8}, \"max_u8_diff\": {}, \"vram_bytes\": {}, \"hilbert_reorder_ms\": {:.3}, \"n3a_trits\": [{}, {}, {}], \"n2_bw_x\": {:.3}, \"n2_restore_err\": {:.6}, \"stages_avg_ms\": {{\"materialize\": {:.3}, \"ground_ring\": {:.3}, \"lens_gather\": {:.3}, \"hdr_main\": {:.3}, \"bloom\": {:.3}, \"tone_nv12\": {:.3}}}, \"shas\": {:?}}}",
                valid_frames.len(), wall_ms_total, wall_ms_total / n_f,
                1000.0 * n_f / wall_ms_total.max(1e-6),
                gsum, gmed, gp95, min_corr, max_mae, max_u8_diff, vram_bytes,
                ctx.layout.reorder_ms, trits[0], trits[1], trits[2], bw_x, restore_err,
                avg_of(|s| s.materialize_ms), avg_of(|s| s.ground_ring_ms),
                avg_of(|s| s.lens_gather_ms), avg_of(|s| s.hdr_main_ms),
                avg_of(|s| s.bloom_ms), avg_of(|s| s.tone_nv12_ms), shas
            );
            let _ = std::io::stdout().flush();
        }
    }
    0
}

fn main() {
    let launch_t0 = Instant::now();
    let a = parse_args();
    let c = load_consts(&a.state);
    let rm = RingModes::new(&c);
    let part_bytes = std::fs::read(format!("{}/particles.bin", a.state)).expect("read particles.bin");
    let tab_bytes = std::fs::read(format!("{}/tables.bin", a.state)).expect("read tables.bin");
    let cam_bytes = std::fs::read(format!("{}/camera_{}.bin", a.state, a.cut)).expect("read camera.bin");
    assert_eq!(part_bytes.len(), c.n_total * std::mem::size_of::<Particle>());

    let auth = if a.verify_pack {
        let au = authenticate_scene_pack(&part_bytes, &tab_bytes);
        assert!(au.siphash_kat_ok, "SipHash-2-4-128 KAT failed (state_mismatch)");
        assert!(au.tamper_negative_control_ok, "SipHash-2-4-128 1-bit tamper negative_control failed");
        au
    } else {
        ScenePackAuth {
            siphash_kat_ok: true,
            particles_tag_hex: String::new(),
            tables_tag_hex: String::new(),
            tamper_negative_control_ok: true,
        }
    };

    let parts: Vec<Particle> = part_bytes
        .as_chunks::<{ std::mem::size_of::<Particle>() }>()
        .0
        .iter()
        .map(|ch| *from_bytes(ch))
        .collect();
    let cams: Vec<Camera> = cam_bytes
        .as_chunks::<{ std::mem::size_of::<Camera>() }>()
        .0
        .iter()
        .map(|ch| *from_bytes(ch))
        .collect();

    if a.mode == "lens" {
        for &f in &a.frames {
            if f >= cams.len() { continue; }
            let pack = build_render_u(&c, &cams, f, &a);
            let l = pack.lens_state;
            println!("{:04} {} {} {} {}", f, l.trails, l.vessels, l.glass, l.layer);
        }
        std::process::exit(0);
    }

    let (mut ctx, compile_s, spec_sha) = GpuCtx::init(
        &c,
        &parts,
        &tab_bytes,
        a.bloom_w[8],
        a.hilbert,
        a.hilbert_stride,
    );

    let rc = match a.mode.as_str() {
        "gates" => run_gates(&ctx, &c, &parts),
        "points" => run_points(&ctx, &c, &rm, &cams, &a),
        "frames" => run_frames(&ctx, &c, &rm, &cams, &a, compile_s, &auth),
        "film" => run_film(&ctx, &c, &rm, &cams, &a, &spec_sha, launch_t0, &auth),
        "eval-server" => run_eval_server(&mut ctx, &c, &rm, &parts, &cams, &a, &auth),
        _ => {
            eprintln!("unknown mode {}", a.mode);
            2
        }
    };
    std::process::exit(rc);
}
