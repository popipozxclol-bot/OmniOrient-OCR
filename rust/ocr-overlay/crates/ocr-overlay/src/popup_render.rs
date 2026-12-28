//! Renders crisp UTF-8 Cyrillic/English translation popup cards using a Windows GDI DIB.

use std::ptr::null_mut;

use overlay_ipc::{POPUP_MAX_H, POPUP_MAX_W};
use windows::core::w;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Gdi::{
    CreateCompatibleDC, CreateDIBSection, CreateFontW, DeleteDC, DeleteObject, DrawTextW,
    SelectObject, SetBkMode, SetTextColor, BITMAPINFO, BITMAPINFOHEADER, BI_RGB,
    CLEARTYPE_QUALITY, DEFAULT_CHARSET, DIB_RGB_COLORS, DT_CALCRECT, DT_LEFT, DT_NOPREFIX,
    DT_WORDBREAK, FW_NORMAL, FW_SEMIBOLD, TRANSPARENT,
};

pub struct PopupBitmap {
    pub width: u32,
    pub height: u32,
    /// Straight RGBA8 pixels (`width * height * 4`) for D3D11 DXGI hook texture upload.
    pub rgba: Vec<u8>,
}

/// Renders a dark sleek translation popup card (`src_text` + `dst_text` + meta line).
pub fn render_popup_card(src_text: &str, translated_text: &str, meta_line: &str) -> PopupBitmap {
    let max_w = POPUP_MAX_W as i32;
    let max_h = POPUP_MAX_H as i32;
    let pad = 12i32;

    let display_w = 440i32.min(max_w);
    let inner_w = display_w - pad * 2;

    unsafe {
        let hdc = CreateCompatibleDC(None);
        let font_src = CreateFontW(
            16,
            0,
            0,
            0,
            FW_NORMAL.0 as i32,
            0,
            0,
            0,
            DEFAULT_CHARSET.0 as u32,
            0,
            0,
            CLEARTYPE_QUALITY.0 as u32,
            0,
            w!("Segoe UI"),
        );
        let font_dst = CreateFontW(
            20,
            0,
            0,
            0,
            FW_SEMIBOLD.0 as i32,
            0,
            0,
            0,
            DEFAULT_CHARSET.0 as u32,
            0,
            0,
            CLEARTYPE_QUALITY.0 as u32,
            0,
            w!("Segoe UI"),
        );
        let font_meta = CreateFontW(
            13,
            0,
            0,
            0,
            FW_NORMAL.0 as i32,
            0,
            0,
            0,
            DEFAULT_CHARSET.0 as u32,
            0,
            0,
            CLEARTYPE_QUALITY.0 as u32,
            0,
            w!("Segoe UI"),
        );

        let mut src_w16: Vec<u16> = src_text.encode_utf16().collect();
        let mut dst_w16: Vec<u16> = translated_text.encode_utf16().collect();
        let mut meta_w16: Vec<u16> = meta_line.encode_utf16().collect();

        // Measure needed height
        let mut r_src = RECT {
            left: 0,
            top: 0,
            right: inner_w,
            bottom: 0,
        };
        let old_font = SelectObject(hdc, font_src);
        if !src_w16.is_empty() {
            DrawTextW(hdc, &mut src_w16, &mut r_src, DT_CALCRECT | DT_WORDBREAK | DT_NOPREFIX);
        }

        let mut r_dst = RECT {
            left: 0,
            top: 0,
            right: inner_w,
            bottom: 0,
        };
        SelectObject(hdc, font_dst);
        if !dst_w16.is_empty() {
            DrawTextW(hdc, &mut dst_w16, &mut r_dst, DT_CALCRECT | DT_WORDBREAK | DT_NOPREFIX);
        }

        let src_h = (r_src.bottom - r_src.top).min(76);
        let dst_h = (r_dst.bottom - r_dst.top).min(110);
        let meta_h = 18;
        let card_w = display_w as usize;
        let card_h = (pad + src_h + 6 + dst_h + 8 + meta_h + pad).clamp(72, max_h) as usize;

        // Allocate top-down 32-bit DIB initialized to zero
        let mut bmi = BITMAPINFO::default();
        bmi.bmiHeader.biSize = std::mem::size_of::<BITMAPINFOHEADER>() as u32;
        bmi.bmiHeader.biWidth = card_w as i32;
        bmi.bmiHeader.biHeight = -(card_h as i32);
        bmi.bmiHeader.biPlanes = 1;
        bmi.bmiHeader.biBitCount = 32;
        bmi.bmiHeader.biCompression = BI_RGB.0;

        let mut bits_ptr: *mut std::ffi::c_void = null_mut();
        let hbmp = CreateDIBSection(hdc, &bmi, DIB_RGB_COLORS, &mut bits_ptr, None, 0)
            .unwrap_or_default();
        let old_bmp = SelectObject(hdc, hbmp);

        if !bits_ptr.is_null() {
            let buf = std::slice::from_raw_parts_mut(bits_ptr as *mut u8, card_w * card_h * 4);
            // Draw sleek dark card background (#161A22) + subtle emerald/cyan border directly in BGRA
            for y in 0..card_h {
                for x in 0..card_w {
                    let is_border = x < 2 || y < 2 || x + 2 >= card_w || y + 2 >= card_h;
                    let idx = (y * card_w + x) * 4;
                    if is_border {
                        // Border BGRA (#36C984)
                        buf[idx] = 0x84;
                        buf[idx + 1] = 0xC9;
                        buf[idx + 2] = 0x36;
                        buf[idx + 3] = 240;
                    } else {
                        // Background BGRA (#161A22)
                        buf[idx] = 0x22;
                        buf[idx + 1] = 0x1A;
                        buf[idx + 2] = 0x16;
                        buf[idx + 3] = 232;
                    }
                }
            }

            // Snapshot background to detect which pixels GDI DrawText modified (since GDI zeros alpha!)
            let bg_copy = buf.to_vec();

            SetBkMode(hdc, TRANSPARENT);
            SetTextColor(hdc, windows::Win32::Foundation::COLORREF(0x00B8B0A4)); // muted gray #A4B0B8 (BGR)
            SelectObject(hdc, font_src);
            let mut rect_s = RECT {
                left: pad,
                top: pad,
                right: card_w as i32 - pad,
                bottom: pad + src_h + 2,
            };
            DrawTextW(hdc, &mut src_w16, &mut rect_s, DT_LEFT | DT_WORDBREAK | DT_NOPREFIX);

            SetTextColor(hdc, windows::Win32::Foundation::COLORREF(0x00F5F7FA)); // bright white #FAF7F5
            SelectObject(hdc, font_dst);
            let mut rect_d = RECT {
                left: pad,
                top: pad + src_h + 6,
                right: card_w as i32 - pad,
                bottom: pad + src_h + 6 + dst_h + 4,
            };
            DrawTextW(hdc, &mut dst_w16, &mut rect_d, DT_LEFT | DT_WORDBREAK | DT_NOPREFIX);

            SetTextColor(hdc, windows::Win32::Foundation::COLORREF(0x0088D458)); // accent green #58D488
            SelectObject(hdc, font_meta);
            let mut rect_m = RECT {
                left: pad,
                top: card_h as i32 - pad - meta_h,
                right: card_w as i32 - pad,
                bottom: card_h as i32 - pad + 2,
            };
            DrawTextW(hdc, &mut meta_w16, &mut rect_m, DT_LEFT | DT_NOPREFIX);

            // Convert GDI-touched BGRA pixels -> straight RGBA8 with preserved opaque text alpha.
            let mut rgba = vec![0u8; card_w * card_h * 4];
            for px in 0..(card_w * card_h) {
                let i = px * 4;
                let changed = buf[i] != bg_copy[i]
                    || buf[i + 1] != bg_copy[i + 1]
                    || buf[i + 2] != bg_copy[i + 2];
                let a = if changed { 255 } else { bg_copy[i + 3] };
                rgba[i] = buf[i + 2]; // R
                rgba[i + 1] = buf[i + 1]; // G
                rgba[i + 2] = buf[i]; // B
                rgba[i + 3] = a; // A
            }

            SelectObject(hdc, old_bmp);
            SelectObject(hdc, old_font);
            let _ = DeleteObject(hbmp);
            let _ = DeleteObject(font_src);
            let _ = DeleteObject(font_dst);
            let _ = DeleteObject(font_meta);
            let _ = DeleteDC(hdc);

            return PopupBitmap {
                width: card_w as u32,
                height: card_h as u32,
                rgba,
            };
        }

        SelectObject(hdc, old_bmp);
        SelectObject(hdc, old_font);
        let _ = DeleteObject(hbmp);
        let _ = DeleteObject(font_src);
        let _ = DeleteObject(font_dst);
        let _ = DeleteObject(font_meta);
        let _ = DeleteDC(hdc);
    }

    PopupBitmap {
        width: 1,
        height: 1,
        rgba: vec![0, 0, 0, 0],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_cyrillic_and_latin_popup_bitmap() {
        let bmp = render_popup_card(
            "Training Custom OCR Model",
            "Обучение пользовательской OCR-модели",
            "conf 99% | rec 95 ms",
        );
        assert_eq!(bmp.width, 440);
        assert!(bmp.height >= 72 && bmp.height <= POPUP_MAX_H as u32);
        assert_eq!(bmp.rgba.len(), (bmp.width * bmp.height * 4) as usize);
        assert!(bmp.rgba.iter().any(|&v| v > 240));
    }
}
