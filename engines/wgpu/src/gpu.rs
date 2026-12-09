use crate::softspace::{build_static_ring_geom, compute_n3a_visibility, HilbertLayout, N3aVisibility};
use crate::state::*;
use bytemuck::cast_slice;
use wgpu::util::DeviceExt;

pub const NB: usize = 9;
pub const MAX_MAT_RANGES: usize = 32;
pub const TS_COUNT: u32 = 12; // 6 stages: [0..2]=mat, [2..4]=ground+ring, [4..6]=lens+gather, [6..8]=hdr, [8..10]=bloom, [10..12]=tone+nv12
const MAX_COMPACT_WGS: usize = 2048;

pub struct GpuCtx {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_name: String,
    pub backend_name: String,
    pub has_timestamps: bool,
    pub timestamp_period_ns: f32,
    pub uniform_align: u64,
    pub part_buf: wgpu::Buffer,
    pub perm_buf: wgpu::Buffer,
    pub tab_buf: wgpu::Buffer,
    pub ring_geom_buf: wgpu::Buffer,
    pub layout: HilbertLayout,
    // Compute pipelines
    pub mat_pipe: wgpu::ComputePipeline,
    pub mat_wg64_pipe: wgpu::ComputePipeline,
    pub mat_wg128_pipe: wgpu::ComputePipeline,
    pub mat_preproj_wg64_pipe: wgpu::ComputePipeline,
    pub mat_preproj_wg128_pipe: wgpu::ComputePipeline,
    pub compact_scan_wg_pipe: wgpu::ComputePipeline,
    pub compact_scan_blocks_pipe: wgpu::ComputePipeline,
    pub compact_scatter_wg_pipe: wgpu::ComputePipeline,
    pub fill_rings_pipe: wgpu::ComputePipeline,
    pub gather_cs16_pipe: wgpu::ComputePipeline,
    pub gather_cs8_pipe: wgpu::ComputePipeline,
    pub tone_nv12_16x8_pipe: wgpu::ComputePipeline,
    pub tone_nv12_8x8_pipe: wgpu::ComputePipeline,
    pub tone_bgra_16x8_pipe: wgpu::ComputePipeline,
    pub adv_pipe: wgpu::ComputePipeline,
    pub nv12_pipe: wgpu::ComputePipeline,
    // Render pipelines
    pub ground_pipe: wgpu::RenderPipeline,
    pub blit_pipe: wgpu::RenderPipeline,
    pub ribbon_pipe: wgpu::RenderPipeline,
    pub ribbon_fast_pipe: wgpu::RenderPipeline,
    pub ring_pipe: wgpu::RenderPipeline,
    pub halo_pipe: wgpu::RenderPipeline,
    pub glass_pipe: wgpu::RenderPipeline,
    pub bright_pipe: wgpu::RenderPipeline,
    pub down_pipe: wgpu::RenderPipeline,
    pub up_pipe: wgpu::RenderPipeline,
    pub up_replace_pipe: wgpu::RenderPipeline,
    pub tone_pipe: wgpu::RenderPipeline,
    pub ring_tone_pipe: wgpu::RenderPipeline,
    pub ring_lens_pipe: wgpu::RenderPipeline,
    pub glass_layer_pipe: wgpu::RenderPipeline,
    pub gather_pipe: wgpu::RenderPipeline,
    pub linear_samp: wgpu::Sampler,
    pub k_one_buf: wgpu::Buffer,
    pub k_last_buf: wgpu::Buffer,
    pub pick_after_buf: wgpu::Buffer,
    pub pick_before_buf: wgpu::Buffer,
    pub n_total: u32,
    pub n_ring_trails: u32,
    pub static_vram_bytes: u64,
}

pub struct FrameSlot {
    pub width: u32,
    pub height: u32,
    pub u_buf: wgpu::Buffer,
    pub t_buf: wgpu::Buffer,
    pub mat_cfg_buf: wgpu::Buffer,
    pub pt_buf: wgpu::Buffer,
    #[allow(dead_code)]
    pub fast_pt_buf: wgpu::Buffer,
    pub vis_flags_buf: wgpu::Buffer,
    #[allow(dead_code)]
    pub local_off_buf: wgpu::Buffer,
    #[allow(dead_code)]
    pub wg_counts_buf: wgpu::Buffer,
    #[allow(dead_code)]
    pub wg_offsets_buf: wgpu::Buffer,
    #[allow(dead_code)]
    pub active_trails_buf: wgpu::Buffer,
    pub indirect_buf: wgpu::Buffer,
    pub ru_buf: wgpu::Buffer,
    pub ru_ring_buf: wgpu::Buffer,
    pub ru_lens_buf: wgpu::Buffer,
    pub ru_layer_buf: wgpu::Buffer,
    pub ru_core_buf: wgpu::Buffer,
    pub su_buf: wgpu::Buffer,
    pub ring_buf: wgpu::Buffer,
    pub halo_buf: wgpu::Buffer,
    pub hdr_view: wgpu::TextureView,
    pub cov_tex: wgpu::Texture,
    pub cov_view: wgpu::TextureView,
    pub ground_view: wgpu::TextureView,
    pub lens_dims: [(u32, u32); 2],
    pub lens_tex_views: [wgpu::TextureView; 2],
    pub lens_out_views: [wgpu::TextureView; 2],
    pub bl_views: Vec<wgpu::TextureView>,
    pub ldr_tex: wgpu::Texture,
    pub ldr_view: wgpu::TextureView,
    pub nv12_buf: wgpu::Buffer,
    pub bgra_out_buf: wgpu::Buffer,
    pub readback_buf: wgpu::Buffer,
    pub readback_bytes: usize,
    pub bgra_padded_bpr: u32,
    pub mat_bg: wgpu::BindGroup,
    pub mat_wg64_bgs: Vec<wgpu::BindGroup>,
    pub mat_wg128_bgs: Vec<wgpu::BindGroup>,
    pub mat_preproj_wg64_main_bgs: Vec<wgpu::BindGroup>,
    pub mat_preproj_wg64_layer_bgs: Vec<wgpu::BindGroup>,
    pub mat_preproj_wg128_main_bgs: Vec<wgpu::BindGroup>,
    pub mat_preproj_wg128_layer_bgs: Vec<wgpu::BindGroup>,
    pub compact_scan_wg_bg: wgpu::BindGroup,
    pub compact_scan_blocks_bg: wgpu::BindGroup,
    pub compact_scatter_wg_bg: wgpu::BindGroup,
    pub rib_fast_bg: wgpu::BindGroup,
    pub fill_rings_bg: wgpu::BindGroup,
    pub gather_cs16_bgs: [wgpu::BindGroup; 2],
    pub gather_cs8_bgs: [wgpu::BindGroup; 2],
    pub tone_nv12_16x8_bg: wgpu::BindGroup,
    pub tone_nv12_8x8_bg: wgpu::BindGroup,
    pub tone_bgra_16x8_bg: wgpu::BindGroup,
    pub rib_pts_bg: wgpu::BindGroup,
    pub rib_layer_bg: wgpu::BindGroup,
    pub ring_bg: wgpu::BindGroup,
    pub ring_lens_pts_bg: wgpu::BindGroup,
    pub ring_lens_tex_bgs: [wgpu::BindGroup; 2],
    pub rib_halo_bg: wgpu::BindGroup,
    pub rib_halo_lens_bg: wgpu::BindGroup,
    pub stage_bg: wgpu::BindGroup,
    pub stage_glass_bg: wgpu::BindGroup,
    pub stage_glass_layer_bgs: [wgpu::BindGroup; 2],
    pub blit_bg: wgpu::BindGroup,
    pub blit_lens_out_bgs: [wgpu::BindGroup; 2],
    pub gather_bgs: [wgpu::BindGroup; 2],
    pub bright_bg: wgpu::BindGroup,
    pub down_bgs: Vec<wgpu::BindGroup>,
    pub up_bgs: Vec<wgpu::BindGroup>,
    pub up_replace_bgs: Vec<wgpu::BindGroup>,
    pub tone_bg: wgpu::BindGroup,
    pub ring_tone_pts_bg: wgpu::BindGroup,
    pub ring_tone_core_pts_bg: wgpu::BindGroup,
    pub ring_tone_tex_bg: wgpu::BindGroup,
    pub nv12_bg: wgpu::BindGroup,
    pub ts_query_set: Option<wgpu::QuerySet>,
    pub ts_resolve_buf: Option<wgpu::Buffer>,
    pub ts_readback_buf: Option<wgpu::Buffer>,
    pub host_u: Vec<f32>,
    pub host_t: Vec<u32>,
    pub host_mat_cfg: Vec<u8>,
    pub host_ring: Vec<TrailPoint>,
    pub host_halo: Vec<TrailPoint>,
    pub slot_vram_bytes: u64,
    pub last_readback_packed: bool,
    pub last_had_lens: bool,
    pub last_had_stage: bool,
}

fn make_tex(
    device: &wgpu::Device,
    w: u32,
    h: u32,
    fmt: wgpu::TextureFormat,
    copy_src: bool,
    storage_write: bool,
) -> (wgpu::Texture, wgpu::TextureView) {
    let mut usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
    if copy_src {
        usage |= wgpu::TextureUsages::COPY_SRC;
    }
    if storage_write {
        usage |= wgpu::TextureUsages::STORAGE_BINDING;
    }
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: fmt,
        usage,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn blend_state(mode: u32) -> Option<wgpu::BlendState> {
    use wgpu::{BlendComponent, BlendFactor, BlendOperation, BlendState};
    let alpha_keep = BlendComponent {
        src_factor: BlendFactor::Zero,
        dst_factor: BlendFactor::One,
        operation: BlendOperation::Add,
    };
    match mode {
        1 => Some(BlendState {
            color: BlendComponent {
                src_factor: BlendFactor::SrcAlpha,
                dst_factor: BlendFactor::OneMinusSrcAlpha,
                operation: BlendOperation::Add,
            },
            alpha: BlendComponent {
                src_factor: BlendFactor::Zero,
                dst_factor: BlendFactor::OneMinusSrcAlpha,
                operation: BlendOperation::Add,
            },
        }),
        2 => Some(BlendState {
            color: BlendComponent {
                src_factor: BlendFactor::One,
                dst_factor: BlendFactor::One,
                operation: BlendOperation::Add,
            },
            alpha: alpha_keep,
        }),
        3 => Some(BlendState {
            color: BlendComponent {
                src_factor: BlendFactor::One,
                dst_factor: BlendFactor::SrcAlpha,
                operation: BlendOperation::Add,
            },
            alpha: BlendComponent {
                src_factor: BlendFactor::Zero,
                dst_factor: BlendFactor::SrcAlpha,
                operation: BlendOperation::Add,
            },
        }),
        4 => Some(BlendState {
            color: BlendComponent {
                src_factor: BlendFactor::One,
                dst_factor: BlendFactor::Constant,
                operation: BlendOperation::Add,
            },
            alpha: alpha_keep,
        }),
        5 => Some(BlendState {
            color: BlendComponent {
                src_factor: BlendFactor::One,
                dst_factor: BlendFactor::OneMinusSrc,
                operation: BlendOperation::Add,
            },
            alpha: BlendComponent {
                src_factor: BlendFactor::One,
                dst_factor: BlendFactor::OneMinusSrcAlpha,
                operation: BlendOperation::Add,
            },
        }),
        _ => None,
    }
}

fn make_render_pipe(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    vs: &str,
    fs: &str,
    fmt: wgpu::TextureFormat,
    blend_mode: u32,
    topo: wgpu::PrimitiveTopology,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(fs),
        layout: None,
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some(vs),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(fs),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: fmt,
                blend: blend_state(blend_mode),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: topo,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}

impl GpuCtx {
    pub fn init(
        c: &Consts,
        parts: &[Particle],
        tab_bytes: &[u8],
        bloom_last: f32,
        enable_hilbert: bool,
        hilbert_stride: u32,
    ) -> (Self, f64, String) {
        let t0 = std::time::Instant::now();
        let layout = HilbertLayout::build(parts, enable_hilbert, hilbert_stride);
        let part_bytes = cast_slice(&layout.sorted_parts);
        let perm_bytes = cast_slice(&layout.sorted_to_orig);
        let ring_geom = build_static_ring_geom(c, RING_TRAILS, K, RING_SEG, R_CORE);
        let ring_geom_bytes = cast_slice(&ring_geom);

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL,
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .expect("no Vulkan/Metal GPU adapter found");

        let info = adapter.get_info();
        let has_ts = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let mut req_feat = wgpu::Features::empty();
        if has_ts {
            req_feat |= wgpu::Features::TIMESTAMP_QUERY;
        }
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("softspace_film_port"),
                required_features: req_feat,
                required_limits: adapter.limits(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .expect("request_device failed");

        let uniform_align = (device.limits().min_uniform_buffer_offset_alignment as u64).max(256);

        let wgsl_src = include_str!("shaders.wgsl");
        let spec_sha = sha256_hex(wgsl_src.as_bytes());
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("softspace_shaders"),
            source: wgpu::ShaderSource::Wgsl(wgsl_src.into()),
        });

        let make_cp = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let mat_pipe = make_cp("materialize");
        let mat_wg64_pipe = make_cp("materialize_wg64");
        let mat_wg128_pipe = make_cp("materialize_wg128");
        let mat_preproj_wg64_pipe = make_cp("materialize_preproj_wg64");
        let mat_preproj_wg128_pipe = make_cp("materialize_preproj_wg128");
        let compact_scan_wg_pipe = make_cp("compact_scan_wg");
        let compact_scan_blocks_pipe = make_cp("compact_scan_blocks");
        let compact_scatter_wg_pipe = make_cp("compact_scatter_wg");
        let fill_rings_pipe = make_cp("fill_rings_cs");
        let gather_cs16_pipe = make_cp("gather_cs_16");
        let gather_cs8_pipe = make_cp("gather_cs_8");
        let tone_nv12_16x8_pipe = make_cp("tone_nv12_fused_16x8");
        let tone_nv12_8x8_pipe = make_cp("tone_nv12_fused_8x8");
        let tone_bgra_16x8_pipe = make_cp("tone_bgra_fused_16x8");
        let adv_pipe = make_cp("advance");
        let nv12_pipe = make_cp("bgra_to_nv12");

        let hdr_fmt = wgpu::TextureFormat::Rgba16Float;
        let cov_fmt = wgpu::TextureFormat::Rg16Float;
        let ldr_fmt = wgpu::TextureFormat::Bgra8Unorm;
        let tri = wgpu::PrimitiveTopology::TriangleList;
        let strip = wgpu::PrimitiveTopology::TriangleStrip;

        let ground_pipe = make_render_pipe(&device, &shader, "fs_vs", "ground_fs", hdr_fmt, 0, tri);
        let blit_pipe = make_render_pipe(&device, &shader, "fs_vs", "blit_fs", hdr_fmt, 0, tri);
        let ribbon_pipe = make_render_pipe(&device, &shader, "ribbon_vs", "ribbon_fs", hdr_fmt, 1, strip);
        let ribbon_fast_pipe = make_render_pipe(&device, &shader, "ribbon_fast_vs", "ribbon_fast_fs", hdr_fmt, 1, strip);
        let ring_pipe = make_render_pipe(&device, &shader, "ring_vs", "ring_fs", cov_fmt, 5, strip);
        let halo_pipe = make_render_pipe(&device, &shader, "ring_vs", "halo_fs", hdr_fmt, 2, strip);
        let glass_pipe = make_render_pipe(&device, &shader, "glass_vs", "glass_fs", hdr_fmt, 3, strip);
        let bright_pipe = make_render_pipe(&device, &shader, "fs_vs", "bright_fs", hdr_fmt, 0, tri);
        let down_pipe = make_render_pipe(&device, &shader, "fs_vs", "down_fs", hdr_fmt, 0, tri);
        let up_pipe = make_render_pipe(&device, &shader, "fs_vs", "up_fs", hdr_fmt, 4, tri);
        let up_replace_pipe = make_render_pipe(&device, &shader, "fs_vs", "up_fs", hdr_fmt, 0, tri);
        let tone_pipe = make_render_pipe(&device, &shader, "fs_vs", "tone_fs", ldr_fmt, 0, tri);
        let ring_tone_pipe = make_render_pipe(&device, &shader, "ring_vs", "ring_tone_fs", ldr_fmt, 0, strip);
        let ring_lens_pipe = make_render_pipe(&device, &shader, "ring_vs", "ring_lens_fs", cov_fmt, 5, strip);
        let glass_layer_pipe = make_render_pipe(&device, &shader, "glass_vs", "glass_layer_fs", hdr_fmt, 3, strip);
        let gather_pipe = make_render_pipe(&device, &shader, "fs_vs", "gather_fs", hdr_fmt, 0, tri);

        let linear_samp = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        let part_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("parts"),
            contents: part_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let perm_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("perm"),
            contents: perm_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let tab_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tables"),
            contents: tab_bytes,
            usage: wgpu::BufferUsages::STORAGE,
        });
        let ring_geom_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ring_geom"),
            contents: ring_geom_bytes,
            usage: wgpu::BufferUsages::STORAGE,
        });
        let k_one_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("k_one"),
            contents: cast_slice(&[1.0f32, 0.0, 0.0, 0.0]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let k_last_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("k_last"),
            contents: cast_slice(&[bloom_last, 0.0, 0.0, 0.0]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let pick_after_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pick_after"),
            contents: cast_slice(&[0.0f32, 0.0, 0.0, 0.0]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let pick_before_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pick_before"),
            contents: cast_slice(&[1.0f32, 0.0, 0.0, 0.0]),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let static_vram_bytes = (part_bytes.len() + perm_bytes.len() + tab_bytes.len() + ring_geom_bytes.len()) as u64;
        let ts_period = queue.get_timestamp_period();
        let compile_s = t0.elapsed().as_secs_f64();
        let ctx = Self {
            device,
            queue,
            adapter_name: info.name,
            backend_name: format!("{:?}", info.backend),
            has_timestamps: has_ts,
            timestamp_period_ns: ts_period,
            uniform_align,
            part_buf,
            perm_buf,
            tab_buf,
            ring_geom_buf,
            layout,
            mat_pipe,
            mat_wg64_pipe,
            mat_wg128_pipe,
            mat_preproj_wg64_pipe,
            mat_preproj_wg128_pipe,
            compact_scan_wg_pipe,
            compact_scan_blocks_pipe,
            compact_scatter_wg_pipe,
            fill_rings_pipe,
            gather_cs16_pipe,
            gather_cs8_pipe,
            tone_nv12_16x8_pipe,
            tone_nv12_8x8_pipe,
            tone_bgra_16x8_pipe,
            adv_pipe,
            nv12_pipe,
            ground_pipe,
            blit_pipe,
            ribbon_pipe,
            ribbon_fast_pipe,
            ring_pipe,
            halo_pipe,
            glass_pipe,
            bright_pipe,
            down_pipe,
            up_pipe,
            up_replace_pipe,
            tone_pipe,
            ring_tone_pipe,
            ring_lens_pipe,
            glass_layer_pipe,
            gather_pipe,
            linear_samp,
            k_one_buf,
            k_last_buf,
            pick_after_buf,
            pick_before_buf,
            n_total: c.n_total as u32,
            n_ring_trails: (NV * RING_TRAILS) as u32,
            static_vram_bytes,
        };
        (ctx, compile_s, spec_sha)
    }

    pub fn update_hilbert_layout(&mut self, parts: &[Particle], enable_hilbert: bool, hilbert_stride: u32) {
        let stride = hilbert_stride.clamp(1, 64);
        if self.layout.reordered == enable_hilbert && (!enable_hilbert || self.layout.stride == stride) {
            return;
        }
        self.layout = HilbertLayout::build(parts, enable_hilbert, stride);
        self.queue.write_buffer(&self.part_buf, 0, cast_slice(&self.layout.sorted_parts));
        self.queue.write_buffer(&self.perm_buf, 0, cast_slice(&self.layout.sorted_to_orig));
    }

    pub fn make_slot(&self, w: u32, h: u32, use_nv12: bool) -> FrameSlot {
        let mut buf_vram: u64 = 0;
        let mut tex_vram: u64 = 0;
        let mut mk_buf = |size: u64, usage: wgpu::BufferUsages| {
            buf_vram += size;
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let u_buf = mk_buf((U_COUNT * 4) as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
        let t_buf = mk_buf((T_COUNT * 4) as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
        let mat_cfg_bytes = MAX_MAT_RANGES as u64 * self.uniform_align;
        let mat_cfg_buf = mk_buf(mat_cfg_bytes, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let n_pts = self.n_total as usize * K;
        let pt_buf = mk_buf((n_pts * std::mem::size_of::<TrailPoint>()) as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        // 64-byte pre-projected FastRibbonPt buffer (4 x vec4<f32>) + canonical workgroup compaction buffers
        let fast_pt_buf = mk_buf((n_pts * 64) as u64, wgpu::BufferUsages::STORAGE);
        let n_u32_bytes = (self.n_total as u64).max(1) * 4;
        let vis_flags_buf = mk_buf(n_u32_bytes, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
        let local_off_buf = mk_buf(n_u32_bytes, wgpu::BufferUsages::STORAGE);
        let wg_counts_buf = mk_buf((MAX_COMPACT_WGS * 4) as u64, wgpu::BufferUsages::STORAGE);
        let wg_offsets_buf = mk_buf((MAX_COMPACT_WGS * 4) as u64, wgpu::BufferUsages::STORAGE);
        let active_trails_buf = mk_buf(n_u32_bytes, wgpu::BufferUsages::STORAGE);
        let indirect_buf = mk_buf(16, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST);

        let ru_sz = std::mem::size_of::<RenderU>() as u64;
        let ru_buf = mk_buf(ru_sz, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let ru_ring_buf = mk_buf(ru_sz, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let ru_lens_buf = mk_buf(ru_sz, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let ru_layer_buf = mk_buf(ru_sz, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let ru_core_buf = mk_buf(ru_sz, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let su_buf = mk_buf(std::mem::size_of::<StageU>() as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let ring_bytes = (self.n_ring_trails as usize * K * std::mem::size_of::<TrailPoint>()) as u64;
        let ring_buf = mk_buf(ring_bytes, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
        let halo_buf = mk_buf(ring_bytes, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);

        let hdr_fmt = wgpu::TextureFormat::Rgba16Float;
        let (_, hdr_view) = make_tex(&self.device, w, h, hdr_fmt, false, false);
        tex_vram += w as u64 * h as u64 * 8;
        let (cov_tex, cov_view) = make_tex(&self.device, w, h, wgpu::TextureFormat::Rg16Float, true, false);
        tex_vram += w as u64 * h as u64 * 4;
        let gw = (w / 4).max(1);
        let gh = (h / 4).max(1);
        let (_, ground_view) = make_tex(&self.device, gw, gh, hdr_fmt, false, false);
        tex_vram += gw as u64 * gh as u64 * 8;
        let lw0 = (w / 2).max(1);
        let lh0 = (h / 2).max(1);
        let lw1 = (w / 4).max(1);
        let lh1 = (h / 4).max(1);
        let lens_dims = [(lw0, lh0), (lw1, lh1)];
        let (_, lens_tex_v0) = make_tex(&self.device, lw0, lh0, hdr_fmt, false, false);
        let (_, lens_tex_v1) = make_tex(&self.device, lw1, lh1, hdr_fmt, false, false);
        let (_, lens_out_v0) = make_tex(&self.device, lw0, lh0, hdr_fmt, false, true);
        let (_, lens_out_v1) = make_tex(&self.device, lw1, lh1, hdr_fmt, false, true);
        tex_vram += (lw0 as u64 * lh0 as u64 + lw1 as u64 * lh1 as u64) * 16;
        let lens_tex_views = [lens_tex_v0, lens_tex_v1];
        let lens_out_views = [lens_out_v0, lens_out_v1];
        let lay_buf0 = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lay0"),
            contents: cast_slice(&[1.0f32 / lw0 as f32, 1.0f32 / lh0 as f32, 0.0, 0.0]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let lay_buf1 = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lay1"),
            contents: cast_slice(&[1.0f32 / lw1 as f32, 1.0f32 / lh1 as f32, 0.0, 0.0]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let mut bl_views = Vec::with_capacity(NB);
        for i in 0..NB {
            let bw = (w >> (i + 1)).max(1);
            let bh = (h >> (i + 1)).max(1);
            let (_, v) = make_tex(&self.device, bw, bh, hdr_fmt, false, false);
            tex_vram += bw as u64 * bh as u64 * 8;
            bl_views.push(v);
        }
        let (ldr_tex, ldr_view) = make_tex(&self.device, w, h, wgpu::TextureFormat::Bgra8Unorm, true, false);
        tex_vram += w as u64 * h as u64 * 4;

        let nv12_bytes = (w as usize) * (h as usize) * 3 / 2;
        let nv12_buf = mk_buf(nv12_bytes as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let bgra_packed_bytes = (w as usize) * (h as usize) * 4;
        let bgra_out_buf = mk_buf(bgra_packed_bytes as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let bgra_padded_bpr = (w * 4).div_ceil(256) * 256;
        let bgra_bytes = (bgra_padded_bpr as usize) * (h as usize);
        let readback_bytes = if use_nv12 { nv12_bytes } else { bgra_bytes };
        let readback_buf = mk_buf(readback_bytes as u64, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);

        let mat_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.mat_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.part_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.tab_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: t_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: pt_buf.as_entire_binding() },
            ],
        });

        let mk_mat_fast_bgs = |pipe: &wgpu::ComputePipeline| {
            let bgl = pipe.get_bind_group_layout(0);
            (0..MAX_MAT_RANGES)
                .map(|r| {
                    self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &bgl,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: self.part_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: self.tab_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: u_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: t_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 4, resource: pt_buf.as_entire_binding() },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &mat_cfg_buf,
                                    offset: r as u64 * self.uniform_align,
                                    size: std::num::NonZeroU64::new(16),
                                }),
                            },
                            wgpu::BindGroupEntry { binding: 6, resource: self.perm_buf.as_entire_binding() },
                        ],
                    })
                })
                .collect::<Vec<_>>()
        };
        let mat_wg64_bgs = mk_mat_fast_bgs(&self.mat_wg64_pipe);
        let mat_wg128_bgs = mk_mat_fast_bgs(&self.mat_wg128_pipe);

        let mk_mat_preproj_bgs = |pipe: &wgpu::ComputePipeline, rbuf: &wgpu::Buffer| {
            let bgl = pipe.get_bind_group_layout(0);
            (0..MAX_MAT_RANGES)
                .map(|r| {
                    self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &bgl,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: self.part_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: self.tab_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: u_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: t_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 4, resource: fast_pt_buf.as_entire_binding() },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &mat_cfg_buf,
                                    offset: r as u64 * self.uniform_align,
                                    size: std::num::NonZeroU64::new(16),
                                }),
                            },
                            wgpu::BindGroupEntry { binding: 6, resource: self.perm_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 7, resource: rbuf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 8, resource: vis_flags_buf.as_entire_binding() },
                        ],
                    })
                })
                .collect::<Vec<_>>()
        };
        let mat_preproj_wg64_main_bgs = mk_mat_preproj_bgs(&self.mat_preproj_wg64_pipe, &ru_buf);
        let mat_preproj_wg64_layer_bgs = mk_mat_preproj_bgs(&self.mat_preproj_wg64_pipe, &ru_layer_buf);
        let mat_preproj_wg128_main_bgs = mk_mat_preproj_bgs(&self.mat_preproj_wg128_pipe, &ru_buf);
        let mat_preproj_wg128_layer_bgs = mk_mat_preproj_bgs(&self.mat_preproj_wg128_pipe, &ru_layer_buf);

        let compact_scan_wg_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.compact_scan_wg_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: vis_flags_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: local_off_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wg_counts_buf.as_entire_binding() },
            ],
        });
        let compact_scan_blocks_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.compact_scan_blocks_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: vis_flags_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wg_counts_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: wg_offsets_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: indirect_buf.as_entire_binding() },
            ],
        });
        let compact_scatter_wg_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.compact_scatter_wg_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: vis_flags_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: local_off_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: wg_offsets_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: active_trails_buf.as_entire_binding() },
            ],
        });
        let rib_fast_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.ribbon_fast_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: fast_pt_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: active_trails_buf.as_entire_binding() },
            ],
        });

        let fill_rings_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.fill_rings_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.ring_geom_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: ru_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: ring_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: halo_buf.as_entire_binding() },
            ],
        });

        let mk_gather_cs_bgs = |pipe: &wgpu::ComputePipeline| {
            let bgl = pipe.get_bind_group_layout(0);
            [
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &bgl,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&lens_tex_views[0]) },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&lens_out_views[0]) },
                        wgpu::BindGroupEntry { binding: 2, resource: ru_layer_buf.as_entire_binding() },
                    ],
                }),
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &bgl,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&lens_tex_views[1]) },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&lens_out_views[1]) },
                        wgpu::BindGroupEntry { binding: 2, resource: ru_layer_buf.as_entire_binding() },
                    ],
                }),
            ]
        };
        let gather_cs16_bgs = mk_gather_cs_bgs(&self.gather_cs16_pipe);
        let gather_cs8_bgs = mk_gather_cs_bgs(&self.gather_cs8_pipe);

        let mk_fused_tone_bg = |pipe: &wgpu::ComputePipeline, out_buf: &wgpu::Buffer| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Sampler(&self.linear_samp) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&hdr_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&bl_views[0]) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&cov_view) },
                    wgpu::BindGroupEntry { binding: 4, resource: ru_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: out_buf.as_entire_binding() },
                ],
            })
        };
        let tone_nv12_16x8_bg = mk_fused_tone_bg(&self.tone_nv12_16x8_pipe, &nv12_buf);
        let tone_nv12_8x8_bg = mk_fused_tone_bg(&self.tone_nv12_8x8_pipe, &nv12_buf);
        let tone_bgra_16x8_bg = mk_fused_tone_bg(&self.tone_bgra_16x8_pipe, &bgra_out_buf);

        let mk_rib_bg = |pipe: &wgpu::RenderPipeline, pbuf: &wgpu::Buffer, rbuf: &wgpu::Buffer| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: pbuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: rbuf.as_entire_binding() },
                ],
            })
        };
        let rib_pts_bg = mk_rib_bg(&self.ribbon_pipe, &pt_buf, &ru_buf);
        let rib_layer_bg = mk_rib_bg(&self.ribbon_pipe, &pt_buf, &ru_layer_buf);
        let ring_bg = mk_rib_bg(&self.ring_pipe, &ring_buf, &ru_ring_buf);
        let ring_lens_pts_bg = mk_rib_bg(&self.ring_lens_pipe, &ring_buf, &ru_core_buf);
        let ring_lens_tex_bgs = [
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.ring_lens_pipe.get_bind_group_layout(1),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Sampler(&self.linear_samp) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&lens_out_views[0]) },
                ],
            }),
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.ring_lens_pipe.get_bind_group_layout(1),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Sampler(&self.linear_samp) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&lens_out_views[1]) },
                ],
            }),
        ];
        let rib_halo_bg = mk_rib_bg(&self.halo_pipe, &halo_buf, &ru_ring_buf);
        let rib_halo_lens_bg = mk_rib_bg(&self.halo_pipe, &halo_buf, &ru_lens_buf);
        let ring_tone_pts_bg = mk_rib_bg(&self.ring_tone_pipe, &ring_buf, &ru_ring_buf);
        let ring_tone_core_pts_bg = mk_rib_bg(&self.ring_tone_pipe, &ring_buf, &ru_core_buf);

        let stage_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.ground_pipe.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: su_buf.as_entire_binding() }],
        });
        let stage_glass_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.glass_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: su_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.pick_after_buf.as_entire_binding() },
            ],
        });
        let stage_glass_layer_bgs = [
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.glass_layer_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: su_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: self.pick_before_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: lay_buf0.as_entire_binding() },
                ],
            }),
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.glass_layer_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: su_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: self.pick_before_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: lay_buf1.as_entire_binding() },
                ],
            }),
        ];

        let blit_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.blit_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Sampler(&self.linear_samp) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&ground_view) },
            ],
        });
        let blit_lens_out_bgs = [
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.blit_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Sampler(&self.linear_samp) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&lens_out_views[0]) },
                ],
            }),
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.blit_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Sampler(&self.linear_samp) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&lens_out_views[1]) },
                ],
            }),
        ];
        let gather_bgs = [
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.gather_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&lens_tex_views[0]) },
                    wgpu::BindGroupEntry { binding: 3, resource: ru_layer_buf.as_entire_binding() },
                ],
            }),
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.gather_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&lens_tex_views[1]) },
                    wgpu::BindGroupEntry { binding: 3, resource: ru_layer_buf.as_entire_binding() },
                ],
            }),
        ];
        let bright_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.bright_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Sampler(&self.linear_samp) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&hdr_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&cov_view) },
                wgpu::BindGroupEntry { binding: 3, resource: ru_buf.as_entire_binding() },
            ],
        });
        let mut down_bgs = Vec::with_capacity(NB - 1);
        for i in 1..NB {
            down_bgs.push(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.down_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Sampler(&self.linear_samp) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&bl_views[i - 1]) },
                ],
            }));
        }
        let mut up_bgs = Vec::with_capacity(NB - 1);
        let mut up_replace_bgs = Vec::with_capacity(NB - 1);
        for (idx, bl_v) in bl_views.iter().enumerate().skip(1) {
            let kbuf = if idx == NB - 1 { &self.k_last_buf } else { &self.k_one_buf };
            let entries = [
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Sampler(&self.linear_samp) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(bl_v) },
                wgpu::BindGroupEntry { binding: 4, resource: kbuf.as_entire_binding() },
            ];
            up_bgs.push(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.up_pipe.get_bind_group_layout(0),
                entries: &entries,
            }));
            up_replace_bgs.push(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.up_replace_pipe.get_bind_group_layout(0),
                entries: &entries,
            }));
        }
        let tone_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.tone_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Sampler(&self.linear_samp) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&hdr_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&bl_views[0]) },
                wgpu::BindGroupEntry { binding: 3, resource: ru_buf.as_entire_binding() },
            ],
        });
        let ring_tone_tex_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.ring_tone_pipe.get_bind_group_layout(1),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Sampler(&self.linear_samp) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&hdr_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&bl_views[0]) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&cov_view) },
            ],
        });
        let nv12_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.nv12_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&ldr_view) },
                wgpu::BindGroupEntry { binding: 1, resource: nv12_buf.as_entire_binding() },
            ],
        });

        let (ts_query_set, ts_resolve_buf, ts_readback_buf) = if self.has_timestamps {
            let qs = self.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: None,
                ty: wgpu::QueryType::Timestamp,
                count: TS_COUNT,
            });
            let ts_bytes = (TS_COUNT as u64) * 8;
            let rbuf = mk_buf(ts_bytes, wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC);
            let sbuf = mk_buf(ts_bytes, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
            (Some(qs), Some(rbuf), Some(sbuf))
        } else {
            (None, None, None)
        };

        FrameSlot {
            width: w,
            height: h,
            u_buf,
            t_buf,
            mat_cfg_buf,
            pt_buf,
            fast_pt_buf,
            vis_flags_buf,
            local_off_buf,
            wg_counts_buf,
            wg_offsets_buf,
            active_trails_buf,
            indirect_buf,
            ru_buf,
            ru_ring_buf,
            ru_lens_buf,
            ru_layer_buf,
            ru_core_buf,
            su_buf,
            ring_buf,
            halo_buf,
            hdr_view,
            cov_tex,
            cov_view,
            ground_view,
            lens_dims,
            lens_tex_views,
            lens_out_views,
            bl_views,
            ldr_tex,
            ldr_view,
            nv12_buf,
            bgra_out_buf,
            readback_buf,
            readback_bytes,
            bgra_padded_bpr,
            mat_bg,
            mat_wg64_bgs,
            mat_wg128_bgs,
            mat_preproj_wg64_main_bgs,
            mat_preproj_wg64_layer_bgs,
            mat_preproj_wg128_main_bgs,
            mat_preproj_wg128_layer_bgs,
            compact_scan_wg_bg,
            compact_scan_blocks_bg,
            compact_scatter_wg_bg,
            rib_fast_bg,
            fill_rings_bg,
            gather_cs16_bgs,
            gather_cs8_bgs,
            tone_nv12_16x8_bg,
            tone_nv12_8x8_bg,
            tone_bgra_16x8_bg,
            rib_pts_bg,
            rib_layer_bg,
            ring_bg,
            ring_lens_pts_bg,
            ring_lens_tex_bgs,
            rib_halo_bg,
            rib_halo_lens_bg,
            stage_bg,
            stage_glass_bg,
            stage_glass_layer_bgs,
            blit_bg,
            blit_lens_out_bgs,
            gather_bgs,
            bright_bg,
            down_bgs,
            up_bgs,
            up_replace_bgs,
            tone_bg,
            ring_tone_pts_bg,
            ring_tone_core_pts_bg,
            ring_tone_tex_bg,
            nv12_bg,
            ts_query_set,
            ts_resolve_buf,
            ts_readback_buf,
            host_u: vec![0.0f32; U_COUNT],
            host_t: vec![0u32; T_COUNT],
            host_mat_cfg: vec![0u8; mat_cfg_bytes as usize],
            host_ring: vec![bytemuck::Zeroable::zeroed(); self.n_ring_trails as usize * K],
            host_halo: vec![bytemuck::Zeroable::zeroed(); self.n_ring_trails as usize * K],
            slot_vram_bytes: buf_vram + tex_vram,
            last_readback_packed: false,
            last_had_lens: false,
            last_had_stage: false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn submit_frame(
        &self,
        slot: &mut FrameSlot,
        c: &Consts,
        rm: &RingModes,
        cams: &[Camera],
        frame: usize,
        a: &Args,
        use_nv12: bool,
        do_readback: bool,
    ) -> (LensState, N3aVisibility, wgpu::SubmissionIndex) {
        let cam = &cams[frame];
        fill_frame(c, rm, cam, frame, &mut slot.host_u, &mut slot.host_t);
        self.queue.write_buffer(&slot.u_buf, 0, cast_slice(&slot.host_u));
        self.queue.write_buffer(&slot.t_buf, 0, cast_slice(&slot.host_t));
        let mut pack = build_render_u(c, cams, frame, a);

        // Pre-projected + workgroup-compacted ribbon path works with BOTH Hilbert=true AND
        // canonical exact draw order (scatter_to_orig=1 -> canonical prefix-sum compaction)!
        let use_preproj = a.workgroup_bin && (self.n_total as usize) <= MAX_COMPACT_WGS * 256;
        let scatter_canonical = self.layout.reordered && !a.draw_order_hilbert;
        let effective_cull = a.n3a_cull && (use_preproj || !scatter_canonical);
        let vis = compute_n3a_visibility(
            c,
            cams,
            frame,
            &self.layout,
            effective_cull,
            a.cull_margin,
            pack.trails_b,
        );

        if effective_cull {
            let vmask = vis.vis_vessel_mask as i32;
            pack.ru_ring.ringp[2] = ((4095 & !pack.mask_b) & vmask) as f32;
            pack.ru_lens.ringp[2] = (pack.mask_b & vmask) as f32;
            pack.ru_core.ringp[2] = (pack.mask_b & vmask) as f32;
        }

        self.queue.write_buffer(&slot.ru_buf, 0, bytemuck::bytes_of(&pack.ru));
        self.queue.write_buffer(&slot.ru_ring_buf, 0, bytemuck::bytes_of(&pack.ru_ring));
        self.queue.write_buffer(&slot.ru_lens_buf, 0, bytemuck::bytes_of(&pack.ru_lens));
        self.queue.write_buffer(&slot.ru_layer_buf, 0, bytemuck::bytes_of(&pack.ru_layer));
        self.queue.write_buffer(&slot.ru_core_buf, 0, bytemuck::bytes_of(&pack.ru_core));

        if a.stage {
            if !a.gpu_rings {
                let core_col = [76.0, 76.0 * 0.93, 76.0 * 0.78];
                let halo_col = [2.0 * 2.2, 2.0 * 2.2 * 0.34, 2.0 * 2.2 * 0.02];
                fill_rings(c, cam, &mut slot.host_ring, CORE_TUBE, core_col);
                fill_rings(c, cam, &mut slot.host_halo, SLEEVE_TUBE, halo_col);
                self.queue.write_buffer(&slot.ring_buf, 0, cast_slice(&slot.host_ring));
                self.queue.write_buffer(&slot.halo_buf, 0, cast_slice(&slot.host_halo));
            }
            let su = fill_stage(c, rm, cam, frame, a, &pack.shell_b, &pack.chan_bf);
            self.queue.write_buffer(&slot.su_buf, 0, bytemuck::bytes_of(&su));
        }

        let mut draw_ranges = vis.active_ranges.clone();
        if draw_ranges.len() > MAX_MAT_RANGES {
            let tail_start = draw_ranges[MAX_MAT_RANGES - 1].0;
            let last = draw_ranges.last().unwrap();
            let tail_end = last.0 + last.1;
            draw_ranges.truncate(MAX_MAT_RANGES - 1);
            draw_ranges.push((tail_start, tail_end - tail_start));
        }

        let use_fast_mat = use_preproj || effective_cull || scatter_canonical;
        if use_fast_mat && !draw_ranges.is_empty() {
            let scatter_flag = u32::from(scatter_canonical);
            let per_trail_cull_flag = u32::from(a.n3a_cull);
            for (r_idx, &(base, count)) in draw_ranges.iter().enumerate() {
                let cfg = [base, count, scatter_flag, per_trail_cull_flag];
                let off = r_idx * self.uniform_align as usize;
                slot.host_mat_cfg[off..off + 16].copy_from_slice(cast_slice(&cfg));
            }
            let upload_len = draw_ranges.len() * self.uniform_align as usize;
            self.queue.write_buffer(&slot.mat_cfg_buf, 0, &slot.host_mat_cfg[..upload_len]);
        }

        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });

        if use_preproj {
            enc.clear_buffer(&slot.vis_flags_buf, 0, None);
        }

        // Stage 0 [ts 0..1]: Materialize (+ pre-projection + canonical workgroup compaction + GPU rings)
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
            if use_preproj {
                let (pipe, bgs, wg_sz) = if a.mat_wg >= 128 {
                    (
                        &self.mat_preproj_wg128_pipe,
                        if pack.trails_b { &slot.mat_preproj_wg128_layer_bgs } else { &slot.mat_preproj_wg128_main_bgs },
                        128u32,
                    )
                } else {
                    (
                        &self.mat_preproj_wg64_pipe,
                        if pack.trails_b { &slot.mat_preproj_wg64_layer_bgs } else { &slot.mat_preproj_wg64_main_bgs },
                        64u32,
                    )
                };
                cp.set_pipeline(pipe);
                for (r_idx, &(_base, count)) in draw_ranges.iter().enumerate() {
                    if count == 0 {
                        continue;
                    }
                    cp.set_bind_group(0, &bgs[r_idx], &[]);
                    cp.dispatch_workgroups(count.div_ceil(wg_sz), 1, 1);
                }
                // 3-pass workgroup shared-memory prefix-sum compaction in strict canonical order
                let n_wg = self.n_total.div_ceil(256);
                cp.set_pipeline(&self.compact_scan_wg_pipe);
                cp.set_bind_group(0, &slot.compact_scan_wg_bg, &[]);
                cp.dispatch_workgroups(n_wg, 1, 1);

                cp.set_pipeline(&self.compact_scan_blocks_pipe);
                cp.set_bind_group(0, &slot.compact_scan_blocks_bg, &[]);
                cp.dispatch_workgroups(1, 1, 1);

                cp.set_pipeline(&self.compact_scatter_wg_pipe);
                cp.set_bind_group(0, &slot.compact_scatter_wg_bg, &[]);
                cp.dispatch_workgroups(n_wg, 1, 1);
            } else if use_fast_mat {
                let (pipe, bgs, wg_sz) = if a.mat_wg >= 128 {
                    (&self.mat_wg128_pipe, &slot.mat_wg128_bgs, 128u32)
                } else {
                    (&self.mat_wg64_pipe, &slot.mat_wg64_bgs, 64u32)
                };
                cp.set_pipeline(pipe);
                for (r_idx, &(_base, count)) in draw_ranges.iter().enumerate() {
                    if count == 0 {
                        continue;
                    }
                    cp.set_bind_group(0, &bgs[r_idx], &[]);
                    cp.dispatch_workgroups(count.div_ceil(wg_sz), 1, 1);
                }
            } else {
                cp.set_pipeline(&self.mat_pipe);
                cp.set_bind_group(0, &slot.mat_bg, &[]);
                cp.dispatch_workgroups(self.n_total.div_ceil(64), 1, 1);
            }
            if a.stage && a.gpu_rings {
                cp.set_pipeline(&self.fill_rings_pipe);
                cp.set_bind_group(0, &slot.fill_rings_bg, &[]);
                let n_ring_pts = self.n_ring_trails * K as u32;
                cp.dispatch_workgroups(n_ring_pts.div_ceil(64), 1, 1);
            }
        }

        let clear_op = wgpu::Operations {
            load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 }),
            store: wgpu::StoreOp::Store,
        };
        let clear_zero_op = wgpu::Operations {
            load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 0.0 }),
            store: wgpu::StoreOp::Store,
        };
        let load_op = wgpu::Operations {
            load: wgpu::LoadOp::Load,
            store: wgpu::StoreOp::Store,
        };

        // Stage 1 [ts 2..3]: Quarter-res ground + core ring cover target
        if a.stage {
            let ts_writes = slot.ts_query_set.as_ref().map(|qs| wgpu::RenderPassTimestampWrites {
                query_set: qs,
                beginning_of_pass_write_index: Some(2),
                end_of_pass_write_index: None,
            });
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ground"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &slot.ground_view,
                    resolve_target: None,
                    ops: clear_op,
                })],
                timestamp_writes: ts_writes,
                ..Default::default()
            });
            rp.set_pipeline(&self.ground_pipe);
            rp.set_bind_group(0, &slot.stage_bg, &[]);
            rp.draw(0..3, 0..1);
        }
        {
            let ts_writes = slot.ts_query_set.as_ref().map(|qs| wgpu::RenderPassTimestampWrites {
                query_set: qs,
                beginning_of_pass_write_index: if a.stage { None } else { Some(2) },
                end_of_pass_write_index: Some(3),
            });
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ring_cover"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &slot.cov_view,
                    resolve_target: None,
                    ops: clear_zero_op,
                })],
                timestamp_writes: ts_writes,
                ..Default::default()
            });
            if a.stage && pack.ru_ring.ringp[2] > 0.5 {
                rp.set_pipeline(&self.ring_pipe);
                rp.set_bind_group(0, &slot.ring_bg, &[]);
                rp.draw(0..22, 0..self.n_ring_trails);
            }
        }

        // Stage 2 [ts 4..5]: Layer before the lens + workgroup-tiled disc gather + cores before lens
        slot.last_had_lens = pack.any_b;
        slot.last_had_stage = a.stage;
        if pack.any_b {
            {
                let ts_writes = slot.ts_query_set.as_ref().map(|qs| wgpu::RenderPassTimestampWrites {
                    query_set: qs,
                    beginning_of_pass_write_index: Some(4),
                    end_of_pass_write_index: None,
                });
                let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("lens_layer"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &slot.lens_tex_views[pack.li],
                        resolve_target: None,
                        ops: clear_op,
                    })],
                    timestamp_writes: ts_writes,
                    ..Default::default()
                });
                if a.stage {
                    rp.set_pipeline(&self.blit_pipe);
                    rp.set_bind_group(0, &slot.blit_bg, &[]);
                    rp.draw(0..3, 0..1);
                }
                if pack.trails_b {
                    if use_preproj {
                        rp.set_pipeline(&self.ribbon_fast_pipe);
                        rp.set_bind_group(0, &slot.rib_fast_bg, &[]);
                        rp.draw_indirect(&slot.indirect_buf, 0);
                    } else {
                        rp.set_pipeline(&self.ribbon_pipe);
                        rp.set_bind_group(0, &slot.rib_layer_bg, &[]);
                        if effective_cull {
                            for &(start, count) in &draw_ranges {
                                if count > 0 {
                                    rp.draw(0..22, start..(start + count));
                                }
                            }
                        } else {
                            rp.draw(0..22, 0..self.n_total);
                        }
                    }
                }
                if a.stage && pack.ru_lens.ringp[2] > 0.5 {
                    rp.set_pipeline(&self.halo_pipe);
                    rp.set_bind_group(0, &slot.rib_halo_lens_bg, &[]);
                    rp.draw(0..22, 0..self.n_ring_trails);
                }
                if a.stage && pack.n_glass_b != 0 {
                    rp.set_pipeline(&self.glass_layer_pipe);
                    rp.set_bind_group(0, &slot.stage_glass_layer_bgs[pack.li], &[]);
                    rp.draw(0..4, 0..24);
                }
            }
            let has_ring_lens = a.stage && pack.ru_core.ringp[2] > 0.5;
            if a.workgroup_bin && a.tile_size <= 16 {
                let (lw, lh) = slot.lens_dims[pack.li];
                let ts_writes = if !has_ring_lens {
                    slot.ts_query_set.as_ref().map(|qs| wgpu::ComputePassTimestampWrites {
                        query_set: qs,
                        beginning_of_pass_write_index: None,
                        end_of_pass_write_index: Some(5),
                    })
                } else {
                    None
                };
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("lens_gather_cs"),
                    timestamp_writes: ts_writes,
                });
                if a.tile_size <= 8 {
                    cp.set_pipeline(&self.gather_cs8_pipe);
                    cp.set_bind_group(0, &slot.gather_cs8_bgs[pack.li], &[]);
                    cp.dispatch_workgroups(lw.div_ceil(8), lh.div_ceil(8), 1);
                } else {
                    cp.set_pipeline(&self.gather_cs16_pipe);
                    cp.set_bind_group(0, &slot.gather_cs16_bgs[pack.li], &[]);
                    cp.dispatch_workgroups(lw.div_ceil(16), lh.div_ceil(16), 1);
                }
            } else {
                let ts_writes = if !has_ring_lens {
                    slot.ts_query_set.as_ref().map(|qs| wgpu::RenderPassTimestampWrites {
                        query_set: qs,
                        beginning_of_pass_write_index: None,
                        end_of_pass_write_index: Some(5),
                    })
                } else {
                    None
                };
                let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("lens_gather"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &slot.lens_out_views[pack.li],
                        resolve_target: None,
                        ops: clear_op,
                    })],
                    timestamp_writes: ts_writes,
                    ..Default::default()
                });
                rp.set_pipeline(&self.gather_pipe);
                rp.set_bind_group(0, &slot.gather_bgs[pack.li], &[]);
                rp.draw(0..3, 0..1);
            }
            if has_ring_lens {
                let ts_writes = slot.ts_query_set.as_ref().map(|qs| wgpu::RenderPassTimestampWrites {
                    query_set: qs,
                    beginning_of_pass_write_index: None,
                    end_of_pass_write_index: Some(5),
                });
                let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("ring_lens_cover"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &slot.cov_view,
                        resolve_target: None,
                        ops: load_op,
                    })],
                    timestamp_writes: ts_writes,
                    ..Default::default()
                });
                rp.set_pipeline(&self.ring_lens_pipe);
                rp.set_bind_group(0, &slot.ring_lens_pts_bg, &[]);
                rp.set_bind_group(1, &slot.ring_lens_tex_bgs[pack.li], &[]);
                rp.draw(0..22, 0..self.n_ring_trails);
            }
        }

        // Stage 3 [ts 6..7]: Main HDR pass
        {
            let ts_writes = slot.ts_query_set.as_ref().map(|qs| wgpu::RenderPassTimestampWrites {
                query_set: qs,
                beginning_of_pass_write_index: Some(6),
                end_of_pass_write_index: Some(7),
            });
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("hdr_main"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &slot.hdr_view,
                    resolve_target: None,
                    ops: clear_op,
                })],
                timestamp_writes: ts_writes,
                ..Default::default()
            });
            if pack.any_b || a.stage {
                rp.set_pipeline(&self.blit_pipe);
                rp.set_bind_group(0, if pack.any_b { &slot.blit_lens_out_bgs[pack.li] } else { &slot.blit_bg }, &[]);
                rp.draw(0..3, 0..1);
            }
            if !pack.trails_b {
                if use_preproj {
                    rp.set_pipeline(&self.ribbon_fast_pipe);
                    rp.set_bind_group(0, &slot.rib_fast_bg, &[]);
                    rp.draw_indirect(&slot.indirect_buf, 0);
                } else {
                    rp.set_pipeline(&self.ribbon_pipe);
                    rp.set_bind_group(0, &slot.rib_pts_bg, &[]);
                    if effective_cull {
                        for &(start, count) in &draw_ranges {
                            if count > 0 {
                                rp.draw(0..22, start..(start + count));
                            }
                        }
                    } else {
                        rp.draw(0..22, 0..self.n_total);
                    }
                }
            }
            if a.stage {
                if pack.ru_ring.ringp[2] > 0.5 {
                    rp.set_pipeline(&self.halo_pipe);
                    rp.set_bind_group(0, &slot.rib_halo_bg, &[]);
                    rp.draw(0..22, 0..self.n_ring_trails);
                }
                rp.set_pipeline(&self.glass_pipe);
                rp.set_bind_group(0, &slot.stage_glass_bg, &[]);
                rp.draw(0..4, 0..24);
            }
        }

        // Stage 4 [ts 8..9]: Bloom pyramid (skip dead dst load when bloom_w[i-1] == 0.0!)
        {
            let ts_writes = slot.ts_query_set.as_ref().map(|qs| wgpu::RenderPassTimestampWrites {
                query_set: qs,
                beginning_of_pass_write_index: Some(8),
                end_of_pass_write_index: None,
            });
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("bright"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &slot.bl_views[0],
                    resolve_target: None,
                    ops: clear_op,
                })],
                timestamp_writes: ts_writes,
                ..Default::default()
            });
            rp.set_pipeline(&self.bright_pipe);
            rp.set_bind_group(0, &slot.bright_bg, &[]);
            rp.draw(0..3, 0..1);
        }
        for i in 1..NB {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("down"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &slot.bl_views[i],
                    resolve_target: None,
                    ops: clear_op,
                })],
                ..Default::default()
            });
            rp.set_pipeline(&self.down_pipe);
            rp.set_bind_group(0, &slot.down_bgs[i - 1], &[]);
            rp.draw(0..3, 0..1);
        }
        for i in (1..NB).rev() {
            let dst_w = a.bloom_w[i - 1] as f64;
            let zero_dst = a.fuse_post && dst_w == 0.0;
            let ts_writes = if i == 1 {
                slot.ts_query_set.as_ref().map(|qs| wgpu::RenderPassTimestampWrites {
                    query_set: qs,
                    beginning_of_pass_write_index: None,
                    end_of_pass_write_index: Some(9),
                })
            } else {
                None
            };
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("up"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &slot.bl_views[i - 1],
                    resolve_target: None,
                    ops: if zero_dst { clear_op } else { load_op },
                })],
                timestamp_writes: ts_writes,
                ..Default::default()
            });
            if zero_dst {
                rp.set_pipeline(&self.up_replace_pipe);
                rp.set_bind_group(0, &slot.up_replace_bgs[i - 1], &[]);
            } else {
                rp.set_pipeline(&self.up_pipe);
                rp.set_bind_group(0, &slot.up_bgs[i - 1], &[]);
                rp.set_blend_constant(wgpu::Color { r: dst_w, g: dst_w, b: dst_w, a: 1.0 });
            }
            rp.draw(0..3, 0..1);
        }

        // Stage 5 [ts 10..11]: Fused Single-Pass Tone + Ring-Resolve + NV12/BGRA (or legacy fallback)
        if a.fuse_post {
            if use_nv12 {
                {
                    let ts_writes = slot.ts_query_set.as_ref().map(|qs| wgpu::ComputePassTimestampWrites {
                        query_set: qs,
                        beginning_of_pass_write_index: Some(10),
                        end_of_pass_write_index: Some(11),
                    });
                    let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("tone_nv12_fused"),
                        timestamp_writes: ts_writes,
                    });
                    if a.nv12_wg <= 8 {
                        cp.set_pipeline(&self.tone_nv12_8x8_pipe);
                        cp.set_bind_group(0, &slot.tone_nv12_8x8_bg, &[]);
                        cp.dispatch_workgroups((slot.width / 4).div_ceil(8), (slot.height / 2).div_ceil(8), 1);
                    } else {
                        cp.set_pipeline(&self.tone_nv12_16x8_pipe);
                        cp.set_bind_group(0, &slot.tone_nv12_16x8_bg, &[]);
                        cp.dispatch_workgroups((slot.width / 4).div_ceil(16), (slot.height / 2).div_ceil(8), 1);
                    }
                }
                slot.last_readback_packed = true;
                if do_readback {
                    enc.copy_buffer_to_buffer(&slot.nv12_buf, 0, &slot.readback_buf, 0, slot.readback_bytes as u64);
                }
            } else {
                {
                    let ts_writes = slot.ts_query_set.as_ref().map(|qs| wgpu::ComputePassTimestampWrites {
                        query_set: qs,
                        beginning_of_pass_write_index: Some(10),
                        end_of_pass_write_index: Some(11),
                    });
                    let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("tone_bgra_fused"),
                        timestamp_writes: ts_writes,
                    });
                    cp.set_pipeline(&self.tone_bgra_16x8_pipe);
                    cp.set_bind_group(0, &slot.tone_bgra_16x8_bg, &[]);
                    cp.dispatch_workgroups(slot.width.div_ceil(16), slot.height.div_ceil(8), 1);
                }
                slot.last_readback_packed = true;
                if do_readback {
                    let packed_bytes = (slot.width as u64) * (slot.height as u64) * 4;
                    enc.copy_buffer_to_buffer(&slot.bgra_out_buf, 0, &slot.readback_buf, 0, packed_bytes);
                }
            }
        } else {
            {
                let ts_writes = slot.ts_query_set.as_ref().map(|qs| wgpu::RenderPassTimestampWrites {
                    query_set: qs,
                    beginning_of_pass_write_index: Some(10),
                    end_of_pass_write_index: if !use_nv12 { Some(11) } else { None },
                });
                let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("tone"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &slot.ldr_view,
                        resolve_target: None,
                        ops: clear_op,
                    })],
                    timestamp_writes: ts_writes,
                    ..Default::default()
                });
                rp.set_pipeline(&self.tone_pipe);
                rp.set_bind_group(0, &slot.tone_bg, &[]);
                rp.draw(0..3, 0..1);
                if a.stage {
                    rp.set_pipeline(&self.ring_tone_pipe);
                    rp.set_bind_group(0, &slot.ring_tone_pts_bg, &[]);
                    rp.set_bind_group(1, &slot.ring_tone_tex_bg, &[]);
                    rp.draw(0..22, 0..self.n_ring_trails);
                    if pack.mask_b != 0 {
                        rp.set_bind_group(0, &slot.ring_tone_core_pts_bg, &[]);
                        rp.draw(0..22, 0..self.n_ring_trails);
                    }
                }
            }
            if use_nv12 {
                {
                    let ts_writes = slot.ts_query_set.as_ref().map(|qs| wgpu::ComputePassTimestampWrites {
                        query_set: qs,
                        beginning_of_pass_write_index: None,
                        end_of_pass_write_index: Some(11),
                    });
                    let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("bgra_to_nv12"),
                        timestamp_writes: ts_writes,
                    });
                    cp.set_pipeline(&self.nv12_pipe);
                    cp.set_bind_group(0, &slot.nv12_bg, &[]);
                    cp.dispatch_workgroups((slot.width / 4).div_ceil(16), (slot.height / 2).div_ceil(8), 1);
                }
                slot.last_readback_packed = true;
                if do_readback {
                    enc.copy_buffer_to_buffer(&slot.nv12_buf, 0, &slot.readback_buf, 0, slot.readback_bytes as u64);
                }
            } else {
                slot.last_readback_packed = false;
                if do_readback {
                    enc.copy_texture_to_buffer(
                        wgpu::TexelCopyTextureInfo {
                            texture: &slot.ldr_tex,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        wgpu::TexelCopyBufferInfo {
                            buffer: &slot.readback_buf,
                            layout: wgpu::TexelCopyBufferLayout {
                                offset: 0,
                                bytes_per_row: Some(slot.bgra_padded_bpr),
                                rows_per_image: Some(slot.height),
                            },
                        },
                        wgpu::Extent3d { width: slot.width, height: slot.height, depth_or_array_layers: 1 },
                    );
                }
            }
        }

        if let (Some(qs), Some(rb), Some(sb)) = (&slot.ts_query_set, &slot.ts_resolve_buf, &slot.ts_readback_buf) {
            enc.resolve_query_set(qs, 0..TS_COUNT, rb, 0);
            enc.copy_buffer_to_buffer(rb, 0, sb, 0, (TS_COUNT as u64) * 8);
        }

        let sub_idx = self.queue.submit(Some(enc.finish()));
        (pack.lens_state, vis, sub_idx)
    }
}
