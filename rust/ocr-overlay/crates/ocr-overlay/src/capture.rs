//! DXGI Desktop Duplication monitor capture with GDI BitBlt fallback and fast dirty-frame diff.

use std::ptr::copy_nonoverlapping;

use windows::core::Interface;
use windows::Win32::Foundation::{HMODULE, RECT};
use windows::Win32::Graphics::Direct3D::{
    D3D_DRIVER_TYPE_UNKNOWN, D3D_FEATURE_LEVEL_11_0,
};
use windows::Win32::Graphics::Direct3D11::{
    D3D11CreateDevice, ID3D11Device, ID3D11DeviceContext, ID3D11Texture2D,
    D3D11_CPU_ACCESS_READ, D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_MAPPED_SUBRESOURCE,
    D3D11_MAP_READ, D3D11_SDK_VERSION, D3D11_TEXTURE2D_DESC, D3D11_USAGE_STAGING,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, IDXGIFactory1, IDXGIOutput1, IDXGIOutputDuplication,
    IDXGIResource, DXGI_ERROR_ACCESS_LOST, DXGI_ERROR_WAIT_TIMEOUT, DXGI_OUTDUPL_FRAME_INFO,
};
use windows::Win32::Graphics::Gdi::{
    BitBlt, CreateCompatibleBitmap, CreateCompatibleDC, DeleteDC, DeleteObject, GetDC, GetDIBits,
    ReleaseDC, SelectObject, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, DIB_RGB_COLORS, SRCCOPY,
};
use windows::Win32::UI::WindowsAndMessaging::{
    GetSystemMetrics, SM_CXSCREEN, SM_CYSCREEN,
};

pub struct CapturedFrame {
    pub width: usize,
    pub height: usize,
    /// Tightly packed BGRA pixels (`width * height * 4`).
    pub bgra: Vec<u8>,
}

struct DxgiDup {
    device: ID3D11Device,
    context: ID3D11DeviceContext,
    dup: IDXGIOutputDuplication,
    staging: Option<ID3D11Texture2D>,
    width: usize,
    height: usize,
    origin_x: i32,
    origin_y: i32,
}

impl DxgiDup {
    fn new(output_index: u32) -> Result<Self, String> {
        unsafe {
            let factory: IDXGIFactory1 =
                CreateDXGIFactory1().map_err(|e| format!("CreateDXGIFactory1: {e}"))?;
            let mut cur_out = 0u32;
            let mut adapter_idx = 0u32;
            while let Ok(adapter) = factory.EnumAdapters1(adapter_idx) {
                adapter_idx += 1;
                let mut out_idx = 0u32;
                while let Ok(output) = adapter.EnumOutputs(out_idx) {
                    out_idx += 1;
                    if cur_out != output_index {
                        cur_out += 1;
                        continue;
                    }
                    let desc = output.GetDesc().map_err(|e| format!("Output GetDesc: {e}"))?;
                    let r: RECT = desc.DesktopCoordinates;
                    let width = (r.right - r.left).max(1) as usize;
                    let height = (r.bottom - r.top).max(1) as usize;

                    let mut device: Option<ID3D11Device> = None;
                    let mut context: Option<ID3D11DeviceContext> = None;
                    let levels = [D3D_FEATURE_LEVEL_11_0];
                    D3D11CreateDevice(
                        &adapter,
                        D3D_DRIVER_TYPE_UNKNOWN,
                        HMODULE(std::ptr::null_mut()),
                        D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                        Some(&levels),
                        D3D11_SDK_VERSION,
                        Some(&mut device),
                        None,
                        Some(&mut context),
                    )
                    .map_err(|e| format!("D3D11CreateDevice: {e}"))?;

                    let device = device.ok_or("null D3D11 device")?;
                    let context = context.ok_or("null D3D11 context")?;
                    let output1: IDXGIOutput1 =
                        output.cast().map_err(|e| format!("IDXGIOutput1 cast: {e}"))?;
                    let dup = output1
                        .DuplicateOutput(&device)
                        .map_err(|e| format!("DuplicateOutput: {e}"))?;

                    return Ok(Self {
                        device,
                        context,
                        dup,
                        staging: None,
                        width,
                        height,
                        origin_x: r.left,
                        origin_y: r.top,
                    });
                }
            }
            Err(format!("No DXGI output at index {output_index}"))
        }
    }

    fn try_grab(&mut self, timeout_ms: u32, out: &mut CapturedFrame) -> Result<bool, String> {
        unsafe {
            let mut info = DXGI_OUTDUPL_FRAME_INFO::default();
            let mut res: Option<IDXGIResource> = None;
            match self.dup.AcquireNextFrame(timeout_ms, &mut info, &mut res) {
                Ok(()) => {}
                Err(e) if e.code() == DXGI_ERROR_WAIT_TIMEOUT => return Ok(false),
                Err(e) if e.code() == DXGI_ERROR_ACCESS_LOST => {
                    return Err("DXGI_ERROR_ACCESS_LOST".to_string())
                }
                Err(e) => return Err(format!("AcquireNextFrame: {e}")),
            }
            if info.LastPresentTime == 0 && info.AccumulatedFrames == 0 {
                let _ = self.dup.ReleaseFrame();
                return Ok(false);
            }

            let res_guard = res;
            let grab_res = (|| -> Result<bool, String> {
                let Some(resource) = res_guard else {
                    return Ok(false);
                };
                let tex: ID3D11Texture2D = resource
                    .cast()
                    .map_err(|e| format!("frame ID3D11Texture2D cast: {e}"))?;
                let mut desc = D3D11_TEXTURE2D_DESC::default();
                tex.GetDesc(&mut desc);

                let recreate_staging = match self.staging.as_ref() {
                    Some(_) => desc.Width as usize != self.width || desc.Height as usize != self.height,
                    None => true,
                };
                if recreate_staging {
                    let mut sdesc = desc;
                    sdesc.Usage = D3D11_USAGE_STAGING;
                    sdesc.BindFlags = 0;
                    sdesc.CPUAccessFlags = D3D11_CPU_ACCESS_READ.0 as u32;
                    sdesc.MiscFlags = 0;
                    sdesc.MipLevels = 1;
                    sdesc.ArraySize = 1;
                    let mut stg: Option<ID3D11Texture2D> = None;
                    self.device
                        .CreateTexture2D(&sdesc, None, Some(&mut stg))
                        .map_err(|e| format!("CreateTexture2D staging: {e}"))?;
                    self.staging = stg;
                    self.width = desc.Width as usize;
                    self.height = desc.Height as usize;
                }

                let Some(staging) = self.staging.as_ref() else {
                    return Err("missing staging texture".to_string());
                };
                self.context.CopyResource(staging, &tex);

                let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
                self.context
                    .Map(staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))
                    .map_err(|e| format!("Map staging: {e}"))?;

                let row_bytes = self.width * 4;
                out.width = self.width;
                out.height = self.height;
                out.bgra.resize(row_bytes * self.height, 0);
                let src_base = mapped.pData as *const u8;
                let pitch = mapped.RowPitch as usize;
                for y in 0..self.height {
                    copy_nonoverlapping(
                        src_base.add(y * pitch),
                        out.bgra.as_mut_ptr().add(y * row_bytes),
                        row_bytes,
                    );
                }
                self.context.Unmap(staging, 0);
                Ok(true)
            })();

            let _ = self.dup.ReleaseFrame();
            grab_res
        }
    }
}

pub struct ScreenCapturer {
    output_index: u32,
    dup: Option<DxgiDup>,
    last_w: usize,
    last_h: usize,
    pub origin_x: i32,
    pub origin_y: i32,
}

impl ScreenCapturer {
    pub fn new(output_index: u32) -> Self {
        let dup = DxgiDup::new(output_index).ok();
        let (last_w, last_h, origin_x, origin_y) = if let Some(d) = dup.as_ref() {
            (d.width, d.height, d.origin_x, d.origin_y)
        } else {
            unsafe {
                (
                    GetSystemMetrics(SM_CXSCREEN).max(1) as usize,
                    GetSystemMetrics(SM_CYSCREEN).max(1) as usize,
                    0,
                    0,
                )
            }
        };
        Self {
            output_index,
            dup,
            last_w,
            last_h,
            origin_x,
            origin_y,
        }
    }

    pub fn dims(&self) -> (usize, usize) {
        (self.last_w.max(1), self.last_h.max(1))
    }

    /// Captures latest frame into `out`. Returns `Ok(true)` if a new frame was acquired,
    /// `Ok(false)` if DDU reported no screen change (`WAIT_TIMEOUT`).
    /// When `out.bgra` is empty (initial startup), guarantees a valid full-screen GDI fallback frame.
    pub fn capture(&mut self, out: &mut CapturedFrame) -> Result<bool, String> {
        if self.dup.is_none() {
            self.dup = DxgiDup::new(self.output_index).ok();
        }
        let wait_ms = if out.bgra.is_empty() { 80 } else { 0 };
        if let Some(d) = self.dup.as_mut() {
            match d.try_grab(wait_ms, out) {
                Ok(true) => {
                    self.last_w = d.width;
                    self.last_h = d.height;
                    self.origin_x = d.origin_x;
                    self.origin_y = d.origin_y;
                    return Ok(true);
                }
                Ok(false) => {
                    if !out.bgra.is_empty() {
                        return Ok(false);
                    }
                    // Initial startup and desktop is static: fall through once to GDI BitBlt.
                }
                Err(_) => {
                    self.dup = None;
                }
            }
        }
        // Fallback: GDI BitBlt (works across desktop / windowed; returns true).
        capture_gdi_primary(out)?;
        self.last_w = out.width;
        self.last_h = out.height;
        Ok(true)
    }
}

fn capture_gdi_primary(out: &mut CapturedFrame) -> Result<(), String> {
    unsafe {
        let w = GetSystemMetrics(SM_CXSCREEN).max(1);
        let h = GetSystemMetrics(SM_CYSCREEN).max(1);
        let hdc_screen = GetDC(None);
        if hdc_screen.is_invalid() {
            return Err("GetDC failed".to_string());
        }
        let hdc_mem = CreateCompatibleDC(hdc_screen);
        let hbmp = CreateCompatibleBitmap(hdc_screen, w, h);
        let old = SelectObject(hdc_mem, hbmp);
        let _ = BitBlt(hdc_mem, 0, 0, w, h, hdc_screen, 0, 0, SRCCOPY);

        let mut bmi = BITMAPINFO::default();
        bmi.bmiHeader.biSize = std::mem::size_of::<BITMAPINFOHEADER>() as u32;
        bmi.bmiHeader.biWidth = w;
        bmi.bmiHeader.biHeight = -h; // top-down
        bmi.bmiHeader.biPlanes = 1;
        bmi.bmiHeader.biBitCount = 32;
        bmi.bmiHeader.biCompression = BI_RGB.0;

        out.width = w as usize;
        out.height = h as usize;
        out.bgra.resize(out.width * out.height * 4, 0);
        GetDIBits(
            hdc_mem,
            hbmp,
            0,
            h as u32,
            Some(out.bgra.as_mut_ptr() as *mut _),
            &mut bmi,
            DIB_RGB_COLORS,
        );

        SelectObject(hdc_mem, old);
        let _ = DeleteObject(hbmp);
        let _ = DeleteDC(hdc_mem);
        ReleaseDC(None, hdc_screen);
        Ok(())
    }
}

/// Computes fast 64x36 grid luma thumbnail for dirty-frame change detection (< 0.2 ms).
pub fn compute_luma_thumb(bgra: &[u8], w: usize, h: usize) -> Vec<u8> {
    const TW: usize = 64;
    const TH: usize = 36;
    let mut thumb = Vec::with_capacity(TW * TH);
    if w == 0 || h == 0 || bgra.len() < w * h * 4 {
        return thumb;
    }
    for ty in 0..TH {
        let sy = (ty * h) / TH;
        let row = sy * w * 4;
        for tx in 0..TW {
            let sx = (tx * w) / TW;
            let idx = row + sx * 4;
            let luma = ((bgra[idx] as u16 * 1 + bgra[idx + 1] as u16 * 6 + bgra[idx + 2] as u16 * 3)
                / 10) as u8;
            thumb.push(luma);
        }
    }
    thumb
}

/// Fraction of grid samples changed by more than `delta_thresh` luma levels.
pub fn thumb_diff_ratio(a: &[u8], b: &[u8], delta_thresh: u8) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 1.0;
    }
    let mut changed = 0usize;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if x.abs_diff(y) > delta_thresh {
            changed += 1;
        }
    }
    changed as f32 / a.len() as f32
}
