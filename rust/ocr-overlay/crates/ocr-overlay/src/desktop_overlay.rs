//! Transparent click-through topmost Desktop/Borderless overlay window (`UpdateLayeredWindow`).

use std::ptr::null_mut;

use overlay_ipc::{
    OverlaySnapshot, BOX_FLAG_HOVERED, BOX_FLAG_SELECTED, OVERLAY_FLAG_ALT_HELD,
    OVERLAY_FLAG_SHOW_BOXES,
};
use windows::core::w;
use windows::Win32::Foundation::{COLORREF, HINSTANCE, HWND, LPARAM, LRESULT, POINT, SIZE, WPARAM};
use windows::Win32::Graphics::Gdi::{
    CreateCompatibleDC, CreateDIBSection, DeleteDC, DeleteObject, SelectObject, AC_SRC_ALPHA,
    AC_SRC_OVER, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, BLENDFUNCTION, DIB_RGB_COLORS, HBITMAP,
    HDC, HGDIOBJ,
};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, RegisterClassW, SetWindowPos, ShowWindow,
    UpdateLayeredWindow, HWND_TOPMOST, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SW_HIDE,
    SW_SHOWNA, ULW_ALPHA, WNDCLASSW, WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW,
    WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_POPUP,
};

unsafe extern "system" fn overlay_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    DefWindowProcW(hwnd, msg, wparam, lparam)
}

pub struct DesktopOverlay {
    hwnd: HWND,
    hdc_mem: HDC,
    hbmp: HBITMAP,
    old_obj: HGDIOBJ,
    bits: *mut u8,
    width: usize,
    height: usize,
    origin_x: i32,
    origin_y: i32,
    visible: bool,
}

impl DesktopOverlay {
    pub fn create(origin_x: i32, origin_y: i32, width: usize, height: usize) -> Result<Self, String> {
        unsafe {
            let hinst = GetModuleHandleW(None).unwrap_or_default();
            let class_name = w!("OmniOrientDesktopOverlay");
            let wc = WNDCLASSW {
                lpfnWndProc: Some(overlay_wnd_proc),
                hInstance: HINSTANCE(hinst.0),
                lpszClassName: class_name,
                ..Default::default()
            };
            let _ = RegisterClassW(&wc);

            let ex_style = WS_EX_LAYERED
                | WS_EX_TRANSPARENT
                | WS_EX_TOPMOST
                | WS_EX_TOOLWINDOW
                | WS_EX_NOACTIVATE;
            let hwnd = CreateWindowExW(
                ex_style,
                class_name,
                w!("OmniOrient OCR Overlay"),
                WS_POPUP,
                origin_x,
                origin_y,
                width as i32,
                height as i32,
                None,
                None,
                HINSTANCE(hinst.0),
                None,
            )
            .map_err(|e| format!("CreateWindowExW overlay: {e}"))?;

            let hdc_mem = CreateCompatibleDC(None);
            let mut bmi = BITMAPINFO::default();
            bmi.bmiHeader.biSize = std::mem::size_of::<BITMAPINFOHEADER>() as u32;
            bmi.bmiHeader.biWidth = width as i32;
            bmi.bmiHeader.biHeight = -(height as i32);
            bmi.bmiHeader.biPlanes = 1;
            bmi.bmiHeader.biBitCount = 32;
            bmi.bmiHeader.biCompression = BI_RGB.0;

            let mut bits_ptr: *mut std::ffi::c_void = null_mut();
            let hbmp = CreateDIBSection(hdc_mem, &bmi, DIB_RGB_COLORS, &mut bits_ptr, None, 0)
                .map_err(|e| format!("CreateDIBSection overlay: {e}"))?;
            let old_obj = SelectObject(hdc_mem, hbmp);

            let _ = ShowWindow(hwnd, SW_SHOWNA);
            Ok(Self {
                hwnd,
                hdc_mem,
                hbmp,
                old_obj,
                bits: bits_ptr as *mut u8,
                width,
                height,
                origin_x,
                origin_y,
                visible: true,
            })
        }
    }

    pub fn set_visible(&mut self, vis: bool) {
        if self.visible == vis {
            return;
        }
        self.visible = vis;
        unsafe {
            let _ = ShowWindow(self.hwnd, if vis { SW_SHOWNA } else { SW_HIDE });
        }
    }

    pub fn redraw(&self, snap: &OverlaySnapshot) {
        if !self.visible || self.bits.is_null() {
            return;
        }
        let w = self.width;
        let h = self.height;
        let canvas = unsafe { std::slice::from_raw_parts_mut(self.bits, w * h * 4) };
        canvas.fill(0);

        let show_boxes = (snap.overlay_flags & OVERLAY_FLAG_SHOW_BOXES) != 0;
        let alt_held = (snap.overlay_flags & OVERLAY_FLAG_ALT_HELD) != 0;

        if show_boxes {
            for q in &snap.boxes {
                let is_hov = (q.flags & BOX_FLAG_HOVERED) != 0;
                let is_sel = (q.flags & BOX_FLAG_SELECTED) != 0;
                // Neutral gray boxes with ~50% translucency (premultiplied BGRA: color <= alpha)
                let (fill_bgra, border_bgra) = if is_sel {
                    ([64u8, 64, 64, 128], [160u8, 160, 160, 200])
                } else if is_hov {
                    ([72u8, 72, 72, 128], [180u8, 180, 180, 190])
                } else if alt_held {
                    ([64u8, 64, 64, 128], [104u8, 104, 104, 140])
                } else {
                    ([64u8, 64, 64, 128], [92u8, 92, 92, 128])
                };

                let px: [[f32; 2]; 4] = [
                    [q.pts[0][0] * w as f32, q.pts[0][1] * h as f32],
                    [q.pts[1][0] * w as f32, q.pts[1][1] * h as f32],
                    [q.pts[2][0] * w as f32, q.pts[2][1] * h as f32],
                    [q.pts[3][0] * w as f32, q.pts[3][1] * h as f32],
                ];
                fill_convex_quad(canvas, w, h, &px, fill_bgra);
                for e in 0..4 {
                    let a = px[e];
                    let b = px[(e + 1) & 3];
                    draw_thick_line(canvas, w, h, a[0], a[1], b[0], b[1], border_bgra);
                }
            }
        }

        if snap.popup_visible && snap.popup_w > 0 && snap.popup_h > 0 {
            let pw = snap.popup_w as usize;
            let ph = snap.popup_h as usize;
            let x0 = ((snap.popup_norm_x * w as f32).round() as isize)
                .clamp(8, (w as isize - pw as isize - 8).max(8)) as usize;
            let y0 = ((snap.popup_norm_y * h as f32).round() as isize)
                .clamp(8, (h as isize - ph as isize - 8).max(8)) as usize;
            for py in 0..ph {
                let dy = y0 + py;
                if dy >= h {
                    break;
                }
                for px in 0..pw {
                    let dx = x0 + px;
                    if dx >= w {
                        break;
                    }
                    let si = (py * pw + px) * 4;
                    if si + 3 >= snap.popup_rgba.len() {
                        break;
                    }
                    let r = snap.popup_rgba[si] as u16;
                    let g = snap.popup_rgba[si + 1] as u16;
                    let b = snap.popup_rgba[si + 2] as u16;
                    let a = snap.popup_rgba[si + 3] as u16;
                    let di = (dy * w + dx) * 4;
                    // UpdateLayeredWindow requires premultiplied BGRA
                    canvas[di] = ((b * a) / 255) as u8;
                    canvas[di + 1] = ((g * a) / 255) as u8;
                    canvas[di + 2] = ((r * a) / 255) as u8;
                    canvas[di + 3] = a as u8;
                }
            }
        }

        unsafe {
            let pt_dst = POINT {
                x: self.origin_x,
                y: self.origin_y,
            };
            let pt_src = POINT { x: 0, y: 0 };
            let sz = SIZE {
                cx: w as i32,
                cy: h as i32,
            };
            let blend = BLENDFUNCTION {
                BlendOp: AC_SRC_OVER as u8,
                BlendFlags: 0,
                SourceConstantAlpha: 255,
                AlphaFormat: AC_SRC_ALPHA as u8,
            };
            let _ = SetWindowPos(
                self.hwnd,
                HWND_TOPMOST,
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
            );
            let _ = UpdateLayeredWindow(
                self.hwnd,
                None,
                Some(&pt_dst),
                Some(&sz),
                self.hdc_mem,
                Some(&pt_src),
                COLORREF(0),
                Some(&blend),
                ULW_ALPHA,
            );
        }
    }
}

impl Drop for DesktopOverlay {
    fn drop(&mut self) {
        unsafe {
            SelectObject(self.hdc_mem, self.old_obj);
            let _ = DeleteObject(self.hbmp);
            let _ = DeleteDC(self.hdc_mem);
            let _ = DestroyWindow(self.hwnd);
        }
    }
}

fn fill_convex_quad(canvas: &mut [u8], w: usize, h: usize, pts: &[[f32; 2]; 4], bgra: [u8; 4]) {
    let mut xmin = f32::INFINITY;
    let mut xmax = f32::NEG_INFINITY;
    let mut ymin = f32::INFINITY;
    let mut ymax = f32::NEG_INFINITY;
    for p in pts {
        xmin = xmin.min(p[0]);
        xmax = xmax.max(p[0]);
        ymin = ymin.min(p[1]);
        ymax = ymax.max(p[1]);
    }
    let ix0 = (xmin.floor() as isize).clamp(0, w as isize - 1) as usize;
    let ix1 = (xmax.ceil() as isize).clamp(0, w as isize - 1) as usize;
    let iy0 = (ymin.floor() as isize).clamp(0, h as isize - 1) as usize;
    let iy1 = (ymax.ceil() as isize).clamp(0, h as isize - 1) as usize;

    for y in iy0..=iy1 {
        let fy = y as f32 + 0.5;
        let row = y * w * 4;
        for x in ix0..=ix1 {
            let fx = x as f32 + 0.5;
            if point_in_quad(fx, fy, pts) {
                let i = row + x * 4;
                canvas[i..i + 4].copy_from_slice(&bgra);
            }
        }
    }
}

fn point_in_quad(x: f32, y: f32, pts: &[[f32; 2]; 4]) -> bool {
    let mut sign = 0i32;
    for i in 0..4 {
        let a = pts[i];
        let b = pts[(i + 1) & 3];
        let cross = (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]);
        if cross.abs() <= 1e-3 {
            continue;
        }
        let s = if cross > 0.0 { 1 } else { -1 };
        if sign == 0 {
            sign = s;
        } else if sign != s {
            return false;
        }
    }
    sign != 0
}

fn draw_thick_line(
    canvas: &mut [u8],
    w: usize,
    h: usize,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    bgra: [u8; 4],
) {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let steps = dx.abs().max(dy.abs()).ceil().max(1.0) as usize;
    for s in 0..=steps {
        let t = s as f32 / steps as f32;
        let cx = (x0 + dx * t).round() as isize;
        let cy = (y0 + dy * t).round() as isize;
        for oy in 0..=1 {
            for ox in 0..=1 {
                let px = cx + ox;
                let py = cy + oy;
                if px >= 0 && px < w as isize && py >= 0 && py < h as isize {
                    let i = (py as usize * w + px as usize) * 4;
                    canvas[i..i + 4].copy_from_slice(&bgra);
                }
            }
        }
    }
}
