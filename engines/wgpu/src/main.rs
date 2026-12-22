mod gpu;
mod pga301;
mod state;

use bytemuck::{cast_slice, from_bytes};
use gpu::{FrameSlot, GpuCtx};
use state::*;
use std::io::Write;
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

fn read_gpu_ms(ctx: &GpuCtx, slot: &FrameSlot) -> Option<f64> {
    let sb = slot.ts_readback_buf.as_ref()?;
    let bytes = read_buffer_sync(&ctx.device, sb);
    let ts: &[u64] = cast_slice(&bytes);
    if ts.len() >= 2 && ts[1] >= ts[0] {
        Some((ts[1] - ts[0]) as f64 * ctx.timestamp_period_ns as f64 * 1e-6)
    } else {
        None
    }
}

fn strip_bgra_padding(raw: &[u8], w: u32, h: u32, padded_bpr: u32) -> Vec<u8> {
    let row_bytes = (w * 4) as usize;
    let pbpr = padded_bpr as usize;
    if pbpr == row_bytes {
        return raw.to_vec();
    }
    let mut out = vec![0u8; row_bytes * h as usize];
    for y in 0..h as usize {
        let src = &raw[y * pbpr..y * pbpr + row_bytes];
        out[y * row_bytes..(y + 1) * row_bytes].copy_from_slice(src);
    }
    out
}

fn run_gates(ctx: &GpuCtx, c: &Consts, parts: &[Particle]) -> i32 {
    let mut init = vec![0u32; c.n_total * 2];
    for i in 0..c.n_total {
        init[2 * i] = parts[i].p0;
        init[2 * i + 1] = parts[i].l0;
    }
    let st_bytes = (init.len() * 4) as u64;
    let st_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("state"),
        contents: cast_slice(&init),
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
        let wg = (ctx.n_total + 63) / 64;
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

    let read_state = || -> Vec<u32> {
        let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_buffer_to_buffer(&st_buf, 0, &read_buf, 0, st_bytes);
        ctx.queue.submit(Some(enc.finish()));
        let raw = read_buffer_sync(&ctx.device, &read_buf);
        cast_slice(&raw).to_vec()
    };

    let direct = |f: usize| -> Vec<u32> {
        let mut d = vec![0u32; init.len()];
        let tk = posmod(UNITS_PER_FRAME * f as i64, UNITS as i64);
        for i in 0..c.n_total {
            let kind = parts[i].meta & 3;
            let sidx = ((parts[i].meta >> 6) & 7) as usize;
            if kind == 2 {
                d[2 * i] = init[2 * i];
                d[2 * i + 1] = init[2 * i + 1];
                continue;
            }
            let n = if kind == 1 { c.n_turns[1] } else { c.n_turns[sidx] };
            let mi = (((n * tk) % UNITS as i64) as u32) << MSHIFT;
            let li = (((6 * tk) % UNITS as i64) as u32) << MSHIFT;
            d[2 * i] = ((init[2 * i] as u64 + mi as u64) % MMOD as u64) as u32;
            d[2 * i + 1] = ((init[2 * i + 1] as u64 + li as u64) % MMOD as u64) as u32;
        }
        d
    };

    let count_bad = |cur: &[u32], r: &[u32]| -> usize {
        cur.iter().zip(r.iter()).filter(|(a, b)| a != b).count()
    };

    let s0 = sha256_hex(cast_slice(&init));
    let mut comp_bad = 0usize;
    let mut at = 0usize;
    let mut gms = 0.0f64;
    let mut mid_sha = String::new();
    for &m in &[1usize, 37, 450, 899, 900] {
        gms += step(&bg_f, m - at);
        at = m;
        let cur = read_state();
        comp_bad += count_bad(&cur, &direct(m));
        if m == 450 {
            mid_sha = sha256_hex(cast_slice(&cur));
        }
    }
    let st900 = read_state();
    let closure_bad = count_bad(&st900, &init);
    let s900 = sha256_hex(cast_slice(&st900));
    gms += step(&bg_f, 900);
    let st1800 = read_state();
    let loop_bad = count_bad(&st1800, &init);
    let gback = step(&bg_b, 1800);
    let st_unc = read_state();
    let unc_bad = count_bad(&st_unc, &init);
    let movers = parts.iter().filter(|p| (p.meta & 3) != 2).count();

    println!(
        "{{\"gate\": \"interior maps on the integer state\", \"device\": \"{}\", \"backend\": \"{}\", \"lattice_modulus\": {}, \"particles_with_phase_state\": {}, \"state_words\": {},\n \
         \"state_sha256_frame_0\": \"{}\",\n \
         \"state_sha256_frame_450\": \"{}\",\n \
         \"state_sha256_frame_900\": \"{}\",\n \
         \"composition_mismatches_at_frames_1_37_450_899_900\": {},\n \
         \"closure_mismatches_after_900_frames\": {},\n \
         \"loop_mismatches_after_1800_frames\": {},\n \
         \"uncompute_residual_after_1800_reverse_steps\": {},\n \
         \"forward_steps\": 1800, \"forward_wall_ms\": {:.3}, \"reverse_steps\": 1800, \"reverse_wall_ms\": {:.3},\n \
         \"erased_bits_in_interior\": 0}}",
        ctx.adapter_name, ctx.backend_name, MMOD, movers, init.len(),
        s0, mid_sha, s900, comp_bad, closure_bad, loop_bad, unc_bad, gms, gback
    );
    if comp_bad == 0 && closure_bad == 0 && loop_bad == 0 && unc_bad == 0 { 0 } else { 1 }
}

fn run_frames(ctx: &GpuCtx, c: &Consts, rm: &RingModes, cams: &[Camera], a: &Args, compile_s: f64) -> i32 {
    let _ = std::fs::create_dir_all(&a.out);
    let mut slot = ctx.make_slot(a.width, a.height, false);
    println!(
        "{{\"device\": \"{}\", \"backend\": \"{}\", \"compile_s\": {:.3}, \"size\": [{}, {}], \"cut\": \"{}\", \"trails\": {}, \"points\": {}, \"stage\": {}, \"frames\": [",
        ctx.adapter_name, ctx.backend_name, compile_s, a.width, a.height, a.cut, c.n_total, c.n_total * K, if a.stage { 1 } else { 0 }
    );
    let mut first = true;
    for &f in &a.frames {
        if f >= cams.len() {
            continue;
        }
        let mut gpu_ms = Vec::new();
        let mut wall_ms = Vec::new();
        let mut pix = Vec::new();
        let mut last_lens = LensState::default();
        for _ in 0..a.repeat.max(1) {
            let w0 = Instant::now();
            last_lens = ctx.submit_frame(&mut slot, c, rm, cams, f, a, false, true);
            let raw = read_buffer_sync(&ctx.device, &slot.readback_buf);
            wall_ms.push(w0.elapsed().as_secs_f64() * 1e3);
            if let Some(g) = read_gpu_ms(ctx, &slot) {
                gpu_ms.push(g);
            }
            pix = strip_bgra_padding(&raw, a.width, a.height, slot.bgra_padded_bpr);
        }
        if a.png {
            let path = format!("{}/engine_{}_{:04}.png", a.out, a.cut, f);
            write_png_from_bgra(&path, &pix, a.width, a.height);
            // Export ring cover mask (red > 0 in RG16Float cover target) for G2 ring-pixel MAD check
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
            let cov_stripped = strip_bgra_padding(&raw_cov, a.width, a.height, slot.bgra_padded_bpr);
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
        let sha = sha256_hex(&pix);
        println!(
            "{}  {{\"frame\": {}, \"gpu_ms_median\": {:.3}, \"gpu_ms_min\": {:.3}, \"wall_ms_median\": {:.3}, \"runs\": {}, \"pixels_sha256\": \"{}\", \"before_lens\": {{\"trails\": {}, \"vessel_mask\": {}, \"glass_objects\": {}, \"layer_scale\": {}}}}}",
            if first { "" } else { ",\n" }, f, g_med, g_min, w_med, wall_ms.len(), sha,
            last_lens.trails, last_lens.vessels, last_lens.glass, last_lens.layer
        );
        first = false;
    }
    println!("\n]}}");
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

fn run_film(
    ctx: &GpuCtx,
    c: &Consts,
    rm: &RingModes,
    cams: &[Camera],
    a: &Args,
    spec_sha: &str,
    launch_t0: Instant,
) -> i32 {
    if !a.null_encode && a.movie.is_empty() {
        eprintln!("film mode needs --movie FILE (or --null-encode 1)");
        return 2;
    }
    let use_nv12 = a.nv12 && !a.digest;
    let n_slots = a.in_flight.max(1);
    let mut slots: Vec<FrameSlot> = (0..n_slots).map(|_| ctx.make_slot(a.width, a.height, use_nv12)).collect();

    // Warm up pipeline & NVENC/ffmpeg before the timed barrier so warm wall time starts cleanly at first frame
    let mut child_opt = None;
    let mut tx_opt: Option<mpsc::SyncSender<Vec<u8>>> = None;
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
        let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(6);
        let handle = std::thread::spawn(move || {
            let mut bw = std::io::BufWriter::with_capacity(2 * 1024 * 1024, stdin);
            for buf in rx {
                bw.write_all(&buf).expect("ffmpeg pipe write failed");
            }
            let _ = bw.flush();
        });
        child_opt = Some(child);
        tx_opt = Some(tx);
        writer_handle = Some(handle);
    } else {
        encoder_desc = "none (render-only)".into();
    }

    // Wait for synchronized start epoch if requested (G5 warm-start barrier)
    wait_until_epoch(a.start_at_epoch);
    let init_done_s = launch_t0.elapsed().as_secs_f64();
    let t_start = Instant::now();

    let valid_frames: Vec<usize> = a.frames.iter().copied().filter(|&f| f < cams.len()).collect();
    let mut gpu_ms: Vec<f64> = Vec::with_capacity(valid_frames.len());
    let mut lens_log: Vec<LensState> = Vec::with_capacity(valid_frames.len());
    type MapRx = mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>;
    let mut pending: Vec<(usize, usize, Option<MapRx>, Option<MapRx>)> = Vec::new();
    let mut digests: Vec<String> = Vec::new();
    let do_readback = !a.null_encode || a.digest;

    let drain_oldest = |pending: &mut Vec<(usize, usize, Option<MapRx>, Option<MapRx>)>,
                        slots: &[FrameSlot],
                        gpu_ms: &mut Vec<f64>,
                        digests: &mut Vec<String>| {
        let (_f, si, rx_opt, ts_rx_opt) = pending.remove(0);
        let slot = &slots[si];
        ctx.device.poll(wgpu::Maintain::Wait);
        if let Some(rx) = rx_opt {
            rx.recv().unwrap().expect("readback map failed");
            let mapped = slot.readback_buf.slice(..).get_mapped_range();
            let payload = if use_nv12 {
                mapped.to_vec()
            } else {
                strip_bgra_padding(&mapped, a.width, a.height, slot.bgra_padded_bpr)
            };
            drop(mapped);
            slot.readback_buf.unmap();
            if a.digest {
                digests.push(sha256_hex(&payload));
            }
            if let Some(ref tx) = tx_opt {
                tx.send(payload).expect("writer channel closed");
            }
        }
        if let (Some(ts_rx), Some(sb)) = (ts_rx_opt, &slot.ts_readback_buf) {
            ts_rx.recv().unwrap().expect("ts map failed");
            let mapped = sb.slice(..).get_mapped_range();
            let ts: &[u64] = cast_slice(&mapped);
            if ts.len() >= 2 && ts[1] >= ts[0] {
                gpu_ms.push((ts[1] - ts[0]) as f64 * ctx.timestamp_period_ns as f64 * 1e-6);
            }
            drop(mapped);
            sb.unmap();
        }
    };

    for (idx, &f) in valid_frames.iter().enumerate() {
        let si = idx % n_slots;
        if pending.len() == n_slots {
            drain_oldest(&mut pending, &slots, &mut gpu_ms, &mut digests);
        }
        let ls = ctx.submit_frame(&mut slots[si], c, rm, cams, f, a, use_nv12, do_readback);
        lens_log.push(ls);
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
        pending.push((f, si, rx_opt, ts_rx_opt));
    }
    while !pending.is_empty() {
        drain_oldest(&mut pending, &slots, &mut gpu_ms, &mut digests);
    }
    if a.null_encode {
        ctx.device.poll(wgpu::Maintain::Wait);
    }
    let t_render = t_start.elapsed().as_secs_f64();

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

    let js = format!(
        "{{\n \"result\": \"softspace film port (wgpu/WGSL)\",\n \"device\": \"{}\",\n \"backend\": \"{}\",\n \
         \"cut\": \"{}\",\n \"size\": [{}, {}],\n \"frames\": {},\n \"first_frame\": {},\n \"last_frame\": {},\n \
         \"in_flight\": {},\n \"pix_fmt\": \"{}\",\n \"trails\": {},\n \"points_per_frame\": {},\n \
         \"lattice_modulus\": {},\n \"shader_spec_sha256\": \"{}\",\n \
         \"init_s\": {:.3},\n \"render_submit_to_last_frame_s\": {:.3},\n \"warm_wall_s\": {:.3},\n \"cold_wall_s\": {:.3},\n \
         \"warm_fps\": {:.3},\n \"cold_fps\": {:.3},\n \"gpu_only_fps\": {:.3},\n \
         \"gpu_ms_per_frame\": {{\"sum\": {:.1}, \"median\": {:.3}, \"min\": {:.3}, \"p95\": {:.3}, \"max\": {:.3}}},\n \
         \"before_lens\": {{\"rule\": \"bounds centre deeper than twice the focus distance\", \"frames_with_trails\": {}, \"frames_with_anything\": {}, \"frames_half_layer\": {}, \"frames_quarter_layer\": {}}},\n \
         \"encode\": {{\"codec\": \"{}\", \"settings\": \"{}\", \"target_mbps\": {}, \"file\": \"{}\", \"bytes\": {}}},\n \
         \"command\": \"{}\"\n}}\n",
        ctx.adapter_name, ctx.backend_name, a.cut, a.width, a.height, n_out,
        valid_frames.first().copied().unwrap_or(0), valid_frames.last().copied().unwrap_or(0),
        n_slots, pix_fmt, c.n_total, c.n_total * K, MMOD, spec_sha,
        init_done_s, t_render, t_warm_total, t_cold_total,
        n_out as f64 / t_warm_total, n_out as f64 / t_cold_total,
        if gsum > 0.0 { n_out as f64 / (gsum * 1e-3) } else { 0.0 },
        gsum, gmed, gmin, gp95, gmax,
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
                cp.set_pipeline(&ctx.mat_pipe);
                cp.set_bind_group(0, &slot.mat_bg, &[]);
                cp.dispatch_workgroups((ctx.n_total + 63) / 64, 1, 1);
            }
            if let (Some(qs), Some(rb), Some(sb)) = (&slot.ts_query_set, &slot.ts_resolve_buf, &slot.ts_readback_buf) {
                enc.resolve_query_set(qs, 0..2, rb, 0);
                enc.copy_buffer_to_buffer(rb, 0, sb, 0, 16);
            }
            ctx.queue.submit(Some(enc.finish()));
            ctx.device.poll(wgpu::Maintain::Wait);
            if let Some(g) = read_gpu_ms(ctx, &slot) {
                gpu.push(g);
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

fn main() {
    let launch_t0 = Instant::now();
    let a = parse_args();
    let c = load_consts(&a.state);
    let rm = RingModes::new(&c);
    let part_bytes = std::fs::read(format!("{}/particles.bin", a.state)).expect("read particles.bin");
    let tab_bytes = std::fs::read(format!("{}/tables.bin", a.state)).expect("read tables.bin");
    let cam_bytes = std::fs::read(format!("{}/camera_{}.bin", a.state, a.cut)).expect("read camera.bin");
    assert_eq!(part_bytes.len(), c.n_total * std::mem::size_of::<Particle>());
    let parts: Vec<Particle> = part_bytes.chunks_exact(std::mem::size_of::<Particle>()).map(|ch| *from_bytes(ch)).collect();
    let cams: Vec<Camera> = cam_bytes.chunks_exact(std::mem::size_of::<Camera>()).map(|ch| *from_bytes(ch)).collect();

    if a.mode == "lens" {
        for &f in &a.frames {
            if f >= cams.len() { continue; }
            let pack = build_render_u(&c, &cams, f, &a);
            let l = pack.lens_state;
            println!("{:04} {} {} {} {}", f, l.trails, l.vessels, l.glass, l.layer);
        }
        std::process::exit(0);
    }

    let (ctx, compile_s, spec_sha) = GpuCtx::init(&part_bytes, &tab_bytes, c.n_total as u32, a.bloom_w[8]);

    let rc = match a.mode.as_str() {
        "gates" => run_gates(&ctx, &c, &parts),
        "points" => run_points(&ctx, &c, &rm, &cams, &a),
        "frames" => run_frames(&ctx, &c, &rm, &cams, &a, compile_s),
        "film" => run_film(&ctx, &c, &rm, &cams, &a, &spec_sha, launch_t0),
        _ => {
            eprintln!("unknown mode {}", a.mode);
            2
        }
    };
    std::process::exit(rc);
}
