//! In-process DXGI SwapChain Present hook DLL for rendering boxes & translation popup
//! directly over Exclusive Fullscreen and Borderless Direct3D 11 games (Discord/Steam style).

#![allow(non_snake_case, non_camel_case_types)]

use std::cell::Cell;
use std::ffi::c_void;
use std::mem::transmute;
use std::ptr::{copy_nonoverlapping, null_mut};
use std::sync::{Mutex, OnceLock};

use overlay_ipc::{
    now_epoch_ms, OverlaySnapshot, ShmClient, BOX_FLAG_HOVERED, BOX_FLAG_SELECTED,
    OVERLAY_FLAG_ALT_HELD, OVERLAY_FLAG_SHOW_BOXES, POPUP_MAX_H, POPUP_MAX_W,
};
use retour::GenericDetour;
use windows::core::{s, w, Interface, HRESULT, PCSTR};
use windows::Win32::Foundation::{BOOL, HINSTANCE, HMODULE, HWND, LPARAM, LRESULT, TRUE, WPARAM};
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{
    ID3DBlob, D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST, D3D11_SRV_DIMENSION_TEXTURE2D,
    D3D_DRIVER_TYPE_HARDWARE, D3D_DRIVER_TYPE_WARP, D3D_FEATURE_LEVEL_11_0,
};
use windows::Win32::Graphics::Direct3D11::{
    D3D11CreateDeviceAndSwapChain, ID3D11BlendState, ID3D11Buffer, ID3D11DepthStencilState,
    ID3D11Device, ID3D11DeviceContext, ID3D11InputLayout, ID3D11PixelShader,
    ID3D11RasterizerState, ID3D11RenderTargetView, ID3D11SamplerState, ID3D11ShaderResourceView,
    ID3D11Texture2D, ID3D11VertexShader, D3D11_BIND_SHADER_RESOURCE, D3D11_BIND_VERTEX_BUFFER,
    D3D11_BLEND_DESC, D3D11_BLEND_INV_SRC_ALPHA, D3D11_BLEND_ONE, D3D11_BLEND_OP_ADD,
    D3D11_BLEND_SRC_ALPHA, D3D11_BUFFER_DESC, D3D11_COLOR_WRITE_ENABLE_ALL,
    D3D11_COMPARISON_ALWAYS, D3D11_CPU_ACCESS_WRITE, D3D11_CREATE_DEVICE_FLAG, D3D11_CULL_NONE,
    D3D11_DEPTH_STENCIL_DESC, D3D11_DEPTH_WRITE_MASK_ZERO, D3D11_FILL_SOLID,
    D3D11_FILTER_MIN_MAG_MIP_LINEAR, D3D11_INPUT_ELEMENT_DESC, D3D11_INPUT_PER_VERTEX_DATA,
    D3D11_MAP_WRITE_DISCARD, D3D11_MAPPED_SUBRESOURCE, D3D11_RASTERIZER_DESC,
    D3D11_RENDER_TARGET_BLEND_DESC, D3D11_SAMPLER_DESC, D3D11_SDK_VERSION,
    D3D11_SHADER_RESOURCE_VIEW_DESC, D3D11_TEXTURE2D_DESC,
    D3D11_TEXTURE_ADDRESS_CLAMP, D3D11_USAGE_DYNAMIC, D3D11_VIEWPORT,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_R32G32_FLOAT,
    DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_MODE_DESC, DXGI_RATIONAL,
    DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Dxgi::{
    IDXGISwapChain, IDXGISwapChain1, DXGI_PRESENT_PARAMETERS, DXGI_SWAP_CHAIN_DESC,
    DXGI_SWAP_EFFECT_DISCARD, DXGI_USAGE_RENDER_TARGET_OUTPUT,
};
use windows::Win32::System::LibraryLoader::{DisableThreadLibraryCalls, GetModuleHandleW};
use windows::Win32::System::SystemServices::{DLL_PROCESS_ATTACH, DLL_PROCESS_DETACH};
use windows::Win32::System::Threading::{CreateThread, GetCurrentProcessId, THREAD_CREATION_FLAGS};
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, RegisterClassExW, UnregisterClassW,
    CS_HREDRAW, CS_VREDRAW, WNDCLASSEXW, WS_OVERLAPPEDWINDOW,
};

type PresentFn = unsafe extern "system" fn(*mut c_void, u32, u32) -> HRESULT;
type Present1Fn =
    unsafe extern "system" fn(*mut c_void, u32, u32, *const DXGI_PRESENT_PARAMETERS) -> HRESULT;
type ResizeBuffersFn =
    unsafe extern "system" fn(*mut c_void, u32, u32, u32, DXGI_FORMAT, u32) -> HRESULT;

static PRESENT_HOOK: OnceLock<GenericDetour<PresentFn>> = OnceLock::new();
static PRESENT1_HOOK: OnceLock<GenericDetour<Present1Fn>> = OnceLock::new();
static RESIZE_HOOK: OnceLock<GenericDetour<ResizeBuffersFn>> = OnceLock::new();

static RENDERER: Mutex<Option<D3D11OverlayRenderer>> = Mutex::new(None);
static SHM_CLIENT: Mutex<Option<ShmClient>> = Mutex::new(None);

thread_local! {
    static IN_PRESENT: Cell<bool> = const { Cell::new(false) };
}

const MAX_VERTS: usize = 32768;

#[repr(C)]
#[derive(Clone, Copy)]
struct OverlayVertex {
    pos: [f32; 2],
    uv: [f32; 2],
    col: [f32; 4],
    mode: f32, // 0.0 = flat color, 1.0 = popup texture
}

const SHADER_SRC: &str = r#"
Texture2D tex0 : register(t0);
SamplerState samp0 : register(s0);

struct VS_IN {
    float2 pos  : POSITION;
    float2 uv   : TEXCOORD0;
    float4 col  : COLOR0;
    float  mode : TEXCOORD1;
};

struct PS_IN {
    float4 pos  : SV_POSITION;
    float2 uv   : TEXCOORD0;
    float4 col  : COLOR0;
    float  mode : TEXCOORD1;
};

PS_IN VSMain(VS_IN input) {
    PS_IN o;
    o.pos = float4(input.pos, 0.0f, 1.0f);
    o.uv = input.uv;
    o.col = input.col;
    o.mode = input.mode;
    return o;
}

float4 PSMain(PS_IN input) : SV_Target {
    if (input.mode > 0.5f) {
        return tex0.Sample(samp0, input.uv) * input.col;
    }
    return input.col;
}
"#;

struct D3D11OverlayRenderer {
    swap_chain_ptr: usize,
    device: ID3D11Device,
    context: ID3D11DeviceContext,
    rtv: Option<ID3D11RenderTargetView>,
    bb_width: u32,
    bb_height: u32,
    vs: ID3D11VertexShader,
    ps: ID3D11PixelShader,
    input_layout: ID3D11InputLayout,
    vb: ID3D11Buffer,
    blend: ID3D11BlendState,
    raster: ID3D11RasterizerState,
    depth: ID3D11DepthStencilState,
    sampler: ID3D11SamplerState,
    popup_tex: ID3D11Texture2D,
    popup_srv: ID3D11ShaderResourceView,
    last_popup_seq: u64,
    snapshot: OverlaySnapshot,
    verts: Vec<OverlayVertex>,
    last_hb_ms: u64,
}

unsafe impl Send for D3D11OverlayRenderer {}

fn compile_shader(entry: PCSTR, target: PCSTR) -> Result<ID3DBlob, String> {
    let mut blob: Option<ID3DBlob> = None;
    let mut err: Option<ID3DBlob> = None;
    let hr = unsafe {
        D3DCompile(
            SHADER_SRC.as_ptr() as *const c_void,
            SHADER_SRC.len(),
            None,
            None,
            None,
            entry,
            target,
            0,
            0,
            &mut blob,
            Some(&mut err),
        )
    };
    if hr.is_err() {
        let msg = err
            .map(|e| unsafe {
                let s = std::slice::from_raw_parts(e.GetBufferPointer() as *const u8, e.GetBufferSize());
                String::from_utf8_lossy(s).to_string()
            })
            .unwrap_or_else(|| format!("D3DCompile hr={hr:?}"));
        return Err(msg);
    }
    blob.ok_or_else(|| "empty shader blob".to_string())
}

impl D3D11OverlayRenderer {
    unsafe fn new(swap_chain: &IDXGISwapChain) -> Result<Self, String> {
        let device: ID3D11Device = swap_chain
            .GetDevice()
            .map_err(|e| format!("GetDevice(D3D11): {e}"))?;
        let context = device
            .GetImmediateContext()
            .map_err(|e| format!("GetImmediateContext: {e}"))?;

        let vs_blob = compile_shader(s!("VSMain"), s!("vs_4_0"))?;
        let ps_blob = compile_shader(s!("PSMain"), s!("ps_4_0"))?;

        let vs_bytes = std::slice::from_raw_parts(
            vs_blob.GetBufferPointer() as *const u8,
            vs_blob.GetBufferSize(),
        );
        let ps_bytes = std::slice::from_raw_parts(
            ps_blob.GetBufferPointer() as *const u8,
            ps_blob.GetBufferSize(),
        );

        let mut vs: Option<ID3D11VertexShader> = None;
        device
            .CreateVertexShader(vs_bytes, None, Some(&mut vs))
            .map_err(|e| format!("CreateVertexShader: {e}"))?;
        let vs = vs.ok_or("null vs")?;

        let mut ps: Option<ID3D11PixelShader> = None;
        device
            .CreatePixelShader(ps_bytes, None, Some(&mut ps))
            .map_err(|e| format!("CreatePixelShader: {e}"))?;
        let ps = ps.ok_or("null ps")?;

        let layout_desc = [
            D3D11_INPUT_ELEMENT_DESC {
                SemanticName: s!("POSITION"),
                SemanticIndex: 0,
                Format: DXGI_FORMAT_R32G32_FLOAT,
                InputSlot: 0,
                AlignedByteOffset: 0,
                InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            },
            D3D11_INPUT_ELEMENT_DESC {
                SemanticName: s!("TEXCOORD"),
                SemanticIndex: 0,
                Format: DXGI_FORMAT_R32G32_FLOAT,
                InputSlot: 0,
                AlignedByteOffset: 8,
                InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            },
            D3D11_INPUT_ELEMENT_DESC {
                SemanticName: s!("COLOR"),
                SemanticIndex: 0,
                Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                InputSlot: 0,
                AlignedByteOffset: 16,
                InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            },
            D3D11_INPUT_ELEMENT_DESC {
                SemanticName: s!("TEXCOORD"),
                SemanticIndex: 1,
                Format: DXGI_FORMAT_R32_FLOAT,
                InputSlot: 0,
                AlignedByteOffset: 32,
                InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            },
        ];

        let mut input_layout: Option<ID3D11InputLayout> = None;
        device
            .CreateInputLayout(&layout_desc, vs_bytes, Some(&mut input_layout))
            .map_err(|e| format!("CreateInputLayout: {e}"))?;
        let input_layout = input_layout.ok_or("null input_layout")?;

        let vb_desc = D3D11_BUFFER_DESC {
            ByteWidth: (MAX_VERTS * std::mem::size_of::<OverlayVertex>()) as u32,
            Usage: D3D11_USAGE_DYNAMIC,
            BindFlags: D3D11_BIND_VERTEX_BUFFER.0 as u32,
            CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
            MiscFlags: 0,
            StructureByteStride: 0,
        };
        let mut vb: Option<ID3D11Buffer> = None;
        device
            .CreateBuffer(&vb_desc, None, Some(&mut vb))
            .map_err(|e| format!("CreateBuffer: {e}"))?;
        let vb = vb.ok_or("null vb")?;

        let mut blend_desc = D3D11_BLEND_DESC::default();
        blend_desc.RenderTarget[0] = D3D11_RENDER_TARGET_BLEND_DESC {
            BlendEnable: TRUE,
            SrcBlend: D3D11_BLEND_SRC_ALPHA,
            DestBlend: D3D11_BLEND_INV_SRC_ALPHA,
            BlendOp: D3D11_BLEND_OP_ADD,
            SrcBlendAlpha: D3D11_BLEND_ONE,
            DestBlendAlpha: D3D11_BLEND_INV_SRC_ALPHA,
            BlendOpAlpha: D3D11_BLEND_OP_ADD,
            RenderTargetWriteMask: D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8,
        };
        let mut blend: Option<ID3D11BlendState> = None;
        device
            .CreateBlendState(&blend_desc, Some(&mut blend))
            .map_err(|e| format!("CreateBlendState: {e}"))?;
        let blend = blend.ok_or("null blend")?;

        let raster_desc = D3D11_RASTERIZER_DESC {
            FillMode: D3D11_FILL_SOLID,
            CullMode: D3D11_CULL_NONE,
            FrontCounterClockwise: BOOL(0),
            DepthBias: 0,
            DepthBiasClamp: 0.0,
            SlopeScaledDepthBias: 0.0,
            DepthClipEnable: BOOL(0),
            ScissorEnable: BOOL(0),
            MultisampleEnable: BOOL(0),
            AntialiasedLineEnable: BOOL(0),
        };
        let mut raster: Option<ID3D11RasterizerState> = None;
        device
            .CreateRasterizerState(&raster_desc, Some(&mut raster))
            .map_err(|e| format!("CreateRasterizerState: {e}"))?;
        let raster = raster.ok_or("null raster")?;

        let depth_desc = D3D11_DEPTH_STENCIL_DESC {
            DepthEnable: BOOL(0),
            DepthWriteMask: D3D11_DEPTH_WRITE_MASK_ZERO,
            DepthFunc: D3D11_COMPARISON_ALWAYS,
            StencilEnable: BOOL(0),
            ..Default::default()
        };
        let mut depth: Option<ID3D11DepthStencilState> = None;
        device
            .CreateDepthStencilState(&depth_desc, Some(&mut depth))
            .map_err(|e| format!("CreateDepthStencilState: {e}"))?;
        let depth = depth.ok_or("null depth")?;

        let samp_desc = D3D11_SAMPLER_DESC {
            Filter: D3D11_FILTER_MIN_MAG_MIP_LINEAR,
            AddressU: D3D11_TEXTURE_ADDRESS_CLAMP,
            AddressV: D3D11_TEXTURE_ADDRESS_CLAMP,
            AddressW: D3D11_TEXTURE_ADDRESS_CLAMP,
            ComparisonFunc: D3D11_COMPARISON_ALWAYS,
            MaxLOD: f32::MAX,
            ..Default::default()
        };
        let mut sampler: Option<ID3D11SamplerState> = None;
        device
            .CreateSamplerState(&samp_desc, Some(&mut sampler))
            .map_err(|e| format!("CreateSamplerState: {e}"))?;
        let sampler = sampler.ok_or("null sampler")?;

        let tex_desc = D3D11_TEXTURE2D_DESC {
            Width: POPUP_MAX_W as u32,
            Height: POPUP_MAX_H as u32,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DYNAMIC,
            BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
            CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
            MiscFlags: 0,
        };
        let mut popup_tex: Option<ID3D11Texture2D> = None;
        device
            .CreateTexture2D(&tex_desc, None, Some(&mut popup_tex))
            .map_err(|e| format!("CreateTexture2D: {e}"))?;
        let popup_tex = popup_tex.ok_or("null popup_tex")?;

        let srv_desc = D3D11_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D11_SRV_DIMENSION_TEXTURE2D,
            Anonymous: windows::Win32::Graphics::Direct3D11::D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: windows::Win32::Graphics::Direct3D11::D3D11_TEX2D_SRV {
                    MostDetailedMip: 0,
                    MipLevels: 1,
                },
            },
        };
        let mut popup_srv: Option<ID3D11ShaderResourceView> = None;
        device
            .CreateShaderResourceView(&popup_tex, Some(&srv_desc), Some(&mut popup_srv))
            .map_err(|e| format!("CreateShaderResourceView: {e}"))?;
        let popup_srv = popup_srv.ok_or("null popup_srv")?;

        let mut this = Self {
            swap_chain_ptr: swap_chain.as_raw() as usize,
            device,
            context,
            rtv: None,
            bb_width: 0,
            bb_height: 0,
            vs,
            ps,
            input_layout,
            vb,
            blend,
            raster,
            depth,
            sampler,
            popup_tex,
            popup_srv,
            last_popup_seq: 0,
            snapshot: OverlaySnapshot::default(),
            verts: Vec::with_capacity(1024),
            last_hb_ms: 0,
        };
        this.ensure_rtv(swap_chain)?;
        Ok(this)
    }

    unsafe fn ensure_rtv(&mut self, swap_chain: &IDXGISwapChain) -> Result<(), String> {
        if self.rtv.is_some() {
            return Ok(());
        }
        let bb: ID3D11Texture2D = swap_chain
            .GetBuffer(0)
            .map_err(|e| format!("GetBuffer(0): {e}"))?;
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        bb.GetDesc(&mut desc);
        self.bb_width = desc.Width.max(1);
        self.bb_height = desc.Height.max(1);
        let mut rtv: Option<ID3D11RenderTargetView> = None;
        self.device
            .CreateRenderTargetView(&bb, None, Some(&mut rtv))
            .map_err(|e| format!("CreateRenderTargetView: {e}"))?;
        self.rtv = rtv;
        Ok(())
    }

    fn push_quad(&mut self, p: [[f32; 2]; 4], fill: [f32; 4], border: [f32; 4], px_thickness: f32) {
        if self.verts.len() + 30 > MAX_VERTS {
            return;
        }
        let to_ndc = |xy: [f32; 2]| -> [f32; 2] { [xy[0] * 2.0 - 1.0, 1.0 - xy[1] * 2.0] };
        let q = [to_ndc(p[0]), to_ndc(p[1]), to_ndc(p[2]), to_ndc(p[3])];

        // Translucent fill (2 triangles)
        for idx in [0, 1, 2, 0, 2, 3] {
            self.verts.push(OverlayVertex {
                pos: q[idx],
                uv: [0.0, 0.0],
                col: fill,
                mode: 0.0,
            });
        }

        // Edge strips (4 edges * 2 triangles)
        let nx_scale = 2.0 * px_thickness / (self.bb_width.max(1) as f32);
        let ny_scale = 2.0 * px_thickness / (self.bb_height.max(1) as f32);
        for e in 0..4 {
            let a = p[e];
            let b = p[(e + 1) & 3];
            let dx = (b[0] - a[0]) * (self.bb_width as f32);
            let dy = (b[1] - a[1]) * (self.bb_height as f32);
            let len = (dx * dx + dy * dy).sqrt().max(1.0);
            let off_x = (-dy / len) * 0.5 * nx_scale;
            let off_y = (dx / len) * 0.5 * ny_scale;

            let qa = to_ndc(a);
            let qb = to_ndc(b);
            let c0 = [qa[0] - off_x, qa[1] + off_y];
            let c1 = [qb[0] - off_x, qb[1] + off_y];
            let c2 = [qb[0] + off_x, qb[1] - off_y];
            let c3 = [qa[0] + off_x, qa[1] - off_y];
            for pos in [c0, c1, c2, c0, c2, c3] {
                self.verts.push(OverlayVertex {
                    pos,
                    uv: [0.0, 0.0],
                    col: border,
                    mode: 0.0,
                });
            }
        }
    }

    unsafe fn render(&mut self, swap_chain: &IDXGISwapChain, client: &ShmClient) {
        let now = now_epoch_ms();
        if now.saturating_sub(self.last_hb_ms) >= 150 {
            self.last_hb_ms = now;
            client.report_hook_heartbeat(GetCurrentProcessId(), now);
        }

        let prev_seq = self.last_popup_seq;
        if !client.read_consistent(prev_seq, &mut self.snapshot) {
            return;
        }
        // Ignore stale host state older than 10 seconds
        if now.saturating_sub(self.snapshot.host_heartbeat_ms) > 10_000 {
            return;
        }

        if self.ensure_rtv(swap_chain).is_err() {
            return;
        }
        let Some(rtv) = self.rtv.clone() else {
            return;
        };

        // Upload popup RGBA texture only when popup_seq changed.
        if self.snapshot.popup_visible
            && self.snapshot.popup_seq != self.last_popup_seq
            && self.snapshot.popup_w > 0
            && self.snapshot.popup_h > 0
        {
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            if self
                .context
                .Map(&self.popup_tex, 0, D3D11_MAP_WRITE_DISCARD, 0, Some(&mut mapped))
                .is_ok()
            {
                let pw = (self.snapshot.popup_w as usize).min(POPUP_MAX_W);
                let ph = (self.snapshot.popup_h as usize).min(POPUP_MAX_H);
                let src_stride = pw * 4;
                let dst_stride = mapped.RowPitch as usize;
                let dst = mapped.pData as *mut u8;
                for y in 0..ph {
                    let s_off = y * src_stride;
                    if s_off + src_stride <= self.snapshot.popup_rgba.len() {
                        copy_nonoverlapping(
                            self.snapshot.popup_rgba.as_ptr().add(s_off),
                            dst.add(y * dst_stride),
                            src_stride,
                        );
                    }
                }
                self.context.Unmap(&self.popup_tex, 0);
                self.last_popup_seq = self.snapshot.popup_seq;
            }
        }

        self.verts.clear();
        let show_boxes = (self.snapshot.overlay_flags & OVERLAY_FLAG_SHOW_BOXES) != 0;
        let alt_held = (self.snapshot.overlay_flags & OVERLAY_FLAG_ALT_HELD) != 0;
        if show_boxes {
            let boxes = std::mem::take(&mut self.snapshot.boxes);
            for q in &boxes {
                let is_hov = (q.flags & BOX_FLAG_HOVERED) != 0;
                let is_sel = (q.flags & BOX_FLAG_SELECTED) != 0;
                let (fill, border, thick) = if is_sel {
                    ([0.50, 0.50, 0.50, 0.50], [0.80, 0.80, 0.80, 0.78], 2.0)
                } else if is_hov {
                    ([0.55, 0.55, 0.55, 0.50], [0.85, 0.85, 0.85, 0.75], 2.0)
                } else if alt_held {
                    ([0.50, 0.50, 0.50, 0.50], [0.72, 0.72, 0.72, 0.55], 1.5)
                } else {
                    ([0.50, 0.50, 0.50, 0.50], [0.68, 0.68, 0.68, 0.50], 1.2)
                };
                self.push_quad(q.pts, fill, border, thick);
            }
            self.snapshot.boxes = boxes;
        }

        if self.snapshot.popup_visible
            && self.snapshot.popup_w > 0
            && self.snapshot.popup_h > 0
            && self.verts.len() + 6 <= MAX_VERTS
        {
            let nw = self.snapshot.popup_w as f32 / self.bb_width as f32;
            let nh = self.snapshot.popup_h as f32 / self.bb_height as f32;
            let nx0 = self.snapshot.popup_norm_x.clamp(0.01, (0.99 - nw).max(0.01));
            let ny0 = self.snapshot.popup_norm_y.clamp(0.01, (0.99 - nh).max(0.01));
            let nx1 = (nx0 + nw).min(0.995);
            let ny1 = (ny0 + nh).min(0.995);
            let u_max = (self.snapshot.popup_w as f32) / (POPUP_MAX_W as f32);
            let v_max = (self.snapshot.popup_h as f32) / (POPUP_MAX_H as f32);
            let to_ndc = |x: f32, y: f32| -> [f32; 2] { [x * 2.0 - 1.0, 1.0 - y * 2.0] };
            let p0 = to_ndc(nx0, ny0);
            let p1 = to_ndc(nx1, ny0);
            let p2 = to_ndc(nx1, ny1);
            let p3 = to_ndc(nx0, ny1);
            let c = [1.0, 1.0, 1.0, 1.0];
            let tris = [
                (p0, [0.0, 0.0]),
                (p1, [u_max, 0.0]),
                (p2, [u_max, v_max]),
                (p0, [0.0, 0.0]),
                (p2, [u_max, v_max]),
                (p3, [0.0, v_max]),
            ];
            for (pos, uv) in tris {
                self.verts.push(OverlayVertex {
                    pos,
                    uv,
                    col: c,
                    mode: 1.0,
                });
            }
        }

        if self.verts.is_empty() {
            return;
        }

        let mut vb_mapped = D3D11_MAPPED_SUBRESOURCE::default();
        if self
            .context
            .Map(&self.vb, 0, D3D11_MAP_WRITE_DISCARD, 0, Some(&mut vb_mapped))
            .is_err()
        {
            return;
        }
        let byte_len = self.verts.len() * std::mem::size_of::<OverlayVertex>();
        copy_nonoverlapping(self.verts.as_ptr() as *const u8, vb_mapped.pData as *mut u8, byte_len);
        self.context.Unmap(&self.vb, 0);

        // Save essential D3D11 state before drawing
        let mut old_rtvs: [Option<ID3D11RenderTargetView>; 1] = [None];
        let mut old_dsv = None;
        self.context.OMGetRenderTargets(Some(&mut old_rtvs), Some(&mut old_dsv));

        let mut old_num_vp = 1u32;
        let mut old_vp = [D3D11_VIEWPORT::default()];
        self.context.RSGetViewports(&mut old_num_vp, Some(old_vp.as_mut_ptr()));

        let mut old_blend = None;
        let mut old_blend_factor = [0.0f32; 4];
        let mut old_sample_mask = 0u32;
        self.context.OMGetBlendState(
            Some(&mut old_blend),
            Some(&mut old_blend_factor),
            Some(&mut old_sample_mask),
        );

        let mut old_depth = None;
        let mut old_stencil_ref = 0u32;
        self.context.OMGetDepthStencilState(Some(&mut old_depth), Some(&mut old_stencil_ref));

        let old_rs = self.context.RSGetState().ok();
        let old_topo = self.context.IAGetPrimitiveTopology();
        let old_layout = self.context.IAGetInputLayout().ok();

        // Bind overlay pipeline
        let vp = [D3D11_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: self.bb_width as f32,
            Height: self.bb_height as f32,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        }];
        self.context.OMSetRenderTargets(Some(&[Some(rtv)]), None);
        self.context.RSSetViewports(Some(&vp));
        self.context.OMSetBlendState(&self.blend, Some(&[0.0; 4]), 0xFFFF_FFFF);
        self.context.OMSetDepthStencilState(&self.depth, 0);
        self.context.RSSetState(&self.raster);
        self.context.IASetInputLayout(&self.input_layout);
        self.context.IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

        let stride = std::mem::size_of::<OverlayVertex>() as u32;
        let offset = 0u32;
        self.context.IASetVertexBuffers(0, 1, Some(&Some(self.vb.clone())), Some(&stride), Some(&offset));
        self.context.VSSetShader(&self.vs, None);
        self.context.PSSetShader(&self.ps, None);
        self.context.PSSetShaderResources(0, Some(&[Some(self.popup_srv.clone())]));
        self.context.PSSetSamplers(0, Some(&[Some(self.sampler.clone())]));

        self.context.Draw(self.verts.len() as u32, 0);

        // Restore game pipeline state
        self.context.OMSetRenderTargets(Some(&old_rtvs), old_dsv.as_ref());
        if old_num_vp > 0 {
            self.context.RSSetViewports(Some(&old_vp[..old_num_vp as usize]));
        }
        self.context.OMSetBlendState(
            old_blend.as_ref(),
            Some(&old_blend_factor),
            old_sample_mask,
        );
        self.context.OMSetDepthStencilState(old_depth.as_ref(), old_stencil_ref);
        if let Some(rs) = old_rs.as_ref() {
            self.context.RSSetState(rs);
        }
        if let Some(layout) = old_layout.as_ref() {
            self.context.IASetInputLayout(layout);
        }
        self.context.IASetPrimitiveTopology(old_topo);
    }
}

unsafe fn draw_frame_for_swapchain(raw_swap_chain: *mut c_void) {
    let sc = IDXGISwapChain::from_raw_borrowed(&raw_swap_chain);
    let Some(swap_chain) = sc else {
        return;
    };

    let mut client_guard = match SHM_CLIENT.try_lock() {
        Ok(g) => g,
        Err(_) => return,
    };
    if client_guard.is_none() {
        *client_guard = ShmClient::try_open();
    }
    let Some(client) = client_guard.as_ref() else {
        return;
    };

    let mut rend_guard = match RENDERER.try_lock() {
        Ok(g) => g,
        Err(_) => return,
    };
    let need_recreate = match rend_guard.as_ref() {
        Some(r) => r.swap_chain_ptr != raw_swap_chain as usize,
        None => true,
    };
    if need_recreate {
        *rend_guard = D3D11OverlayRenderer::new(swap_chain).ok();
    }
    if let Some(r) = rend_guard.as_mut() {
        r.render(swap_chain, client);
    }
}

unsafe extern "system" fn hooked_present(
    this: *mut c_void,
    sync_interval: u32,
    flags: u32,
) -> HRESULT {
    let entered = IN_PRESENT.with(|f| {
        if f.get() {
            false
        } else {
            f.set(true);
            true
        }
    });
    if entered {
        draw_frame_for_swapchain(this);
        IN_PRESENT.with(|f| f.set(false));
    }
    match PRESENT_HOOK.get() {
        Some(detour) => detour.call(this, sync_interval, flags),
        None => HRESULT(0),
    }
}

unsafe extern "system" fn hooked_present1(
    this: *mut c_void,
    sync_interval: u32,
    flags: u32,
    params: *const DXGI_PRESENT_PARAMETERS,
) -> HRESULT {
    let entered = IN_PRESENT.with(|f| {
        if f.get() {
            false
        } else {
            f.set(true);
            true
        }
    });
    if entered {
        draw_frame_for_swapchain(this);
        IN_PRESENT.with(|f| f.set(false));
    }
    match PRESENT1_HOOK.get() {
        Some(detour) => detour.call(this, sync_interval, flags, params),
        None => HRESULT(0),
    }
}

unsafe extern "system" fn hooked_resize_buffers(
    this: *mut c_void,
    buffer_count: u32,
    width: u32,
    height: u32,
    new_format: DXGI_FORMAT,
    swap_chain_flags: u32,
) -> HRESULT {
    if let Ok(mut guard) = RENDERER.try_lock() {
        if let Some(r) = guard.as_mut() {
            if r.swap_chain_ptr == this as usize {
                r.rtv = None;
            }
        }
    }
    match RESIZE_HOOK.get() {
        Some(detour) => detour.call(this, buffer_count, width, height, new_format, swap_chain_flags),
        None => HRESULT(0),
    }
}

unsafe extern "system" fn dummy_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    DefWindowProcW(hwnd, msg, wparam, lparam)
}

unsafe extern "system" fn install_hooks_thread(_param: *mut c_void) -> u32 {
    let class_name = w!("OmniOrientDummyDxgiWnd");
    let hinst = GetModuleHandleW(None).unwrap_or_default();
    let wc = WNDCLASSEXW {
        cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
        style: CS_HREDRAW | CS_VREDRAW,
        lpfnWndProc: Some(dummy_wnd_proc),
        hInstance: HINSTANCE(hinst.0),
        lpszClassName: class_name,
        ..Default::default()
    };
    let atom = RegisterClassExW(&wc);
    let hwnd = match CreateWindowExW(
        Default::default(),
        class_name,
        w!("Dummy"),
        WS_OVERLAPPEDWINDOW,
        0,
        0,
        100,
        100,
        None,
        None,
        HINSTANCE(hinst.0),
        None,
    ) {
        Ok(h) => h,
        Err(_) => {
            if atom != 0 {
                let _ = UnregisterClassW(class_name, HINSTANCE(hinst.0));
            }
            return 1;
        }
    };

    let sc_desc = DXGI_SWAP_CHAIN_DESC {
        BufferDesc: DXGI_MODE_DESC {
            Width: 100,
            Height: 100,
            RefreshRate: DXGI_RATIONAL {
                Numerator: 60,
                Denominator: 1,
            },
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ..Default::default()
        },
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
        BufferCount: 1,
        OutputWindow: hwnd,
        Windowed: TRUE,
        SwapEffect: DXGI_SWAP_EFFECT_DISCARD,
        Flags: 0,
    };

    let levels = [D3D_FEATURE_LEVEL_11_0];
    let mut swap_chain: Option<IDXGISwapChain> = None;
    let mut device: Option<ID3D11Device> = None;
    let mut context: Option<ID3D11DeviceContext> = None;

    for drv in [D3D_DRIVER_TYPE_HARDWARE, D3D_DRIVER_TYPE_WARP] {
        let res = D3D11CreateDeviceAndSwapChain(
            None,
            drv,
            HMODULE(null_mut()),
            D3D11_CREATE_DEVICE_FLAG(0),
            Some(&levels),
            D3D11_SDK_VERSION,
            Some(&sc_desc),
            Some(&mut swap_chain),
            Some(&mut device),
            None,
            Some(&mut context),
        );
        if res.is_ok() && swap_chain.is_some() {
            break;
        }
    }

    if let Some(sc) = swap_chain.take() {
        let vtbl = *(sc.as_raw() as *const *const usize);
        let present_ptr: PresentFn = transmute(*vtbl.add(8));
        let resize_ptr: ResizeBuffersFn = transmute(*vtbl.add(13));
        let present1_ptr: Option<Present1Fn> = sc.cast::<IDXGISwapChain1>().ok().map(|sc1| {
            let vtbl1 = *(sc1.as_raw() as *const *const usize);
            transmute(*vtbl1.add(22))
        });

        drop(context);
        drop(device);
        drop(sc);

        if let Ok(det) = GenericDetour::<PresentFn>::new(present_ptr, hooked_present) {
            if det.enable().is_ok() {
                let _ = PRESENT_HOOK.set(det);
            }
        }
        if let Ok(det) = GenericDetour::<ResizeBuffersFn>::new(resize_ptr, hooked_resize_buffers) {
            if det.enable().is_ok() {
                let _ = RESIZE_HOOK.set(det);
            }
        }
        if let Some(p1) = present1_ptr {
            if let Ok(det) = GenericDetour::<Present1Fn>::new(p1, hooked_present1) {
                if det.enable().is_ok() {
                    let _ = PRESENT1_HOOK.set(det);
                }
            }
        }
    }

    let _ = DestroyWindow(hwnd);
    if atom != 0 {
        let _ = UnregisterClassW(class_name, HINSTANCE(hinst.0));
    }
    0
}

#[no_mangle]
pub extern "system" fn DllMain(
    hinst_dll: HMODULE,
    fdw_reason: u32,
    _lpv_reserved: *mut c_void,
) -> BOOL {
    unsafe {
        if fdw_reason == DLL_PROCESS_ATTACH {
            let _ = DisableThreadLibraryCalls(hinst_dll);
            if let Ok(thread) = CreateThread(
                None,
                0,
                Some(install_hooks_thread),
                None,
                THREAD_CREATION_FLAGS(0),
                None,
            ) {
                let _ = windows::Win32::Foundation::CloseHandle(thread);
            }
        } else if fdw_reason == DLL_PROCESS_DETACH {
            if let Some(h) = PRESENT1_HOOK.get() {
                let _ = h.disable();
            }
            if let Some(h) = PRESENT_HOOK.get() {
                let _ = h.disable();
            }
            if let Some(h) = RESIZE_HOOK.get() {
                let _ = h.disable();
            }
            if let Ok(mut g) = RENDERER.try_lock() {
                *g = None;
            }
        }
    }
    TRUE
}
