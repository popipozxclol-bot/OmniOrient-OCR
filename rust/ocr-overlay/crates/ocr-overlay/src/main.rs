//! OmniOrient OCR Screen Overlay & Alt+Click Translator (with DXGI hook for Exclusive Fullscreen).

mod capture;
mod desktop_overlay;
mod injector;
mod popup_render;
mod translate;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::ptr::null_mut;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use ocr_engine::postprocess::DetectedQuad;
use ocr_engine::{DetConfig, OcrEngine};
use overlay_ipc::{
    now_epoch_ms, NormalizedQuad, OverlaySnapshot, ShmHost, BOX_FLAG_HOVERED, BOX_FLAG_SELECTED,
    MAX_BOXES, OVERLAY_FLAG_ALT_HELD, OVERLAY_FLAG_SHOW_BOXES,
};
use windows::Win32::Foundation::{GlobalFree, HGLOBAL, HWND, LPARAM, LRESULT, WPARAM};
use windows::Win32::System::DataExchange::{
    CloseClipboard, EmptyClipboard, OpenClipboard, SetClipboardData,
};
use windows::Win32::System::Memory::{GlobalAlloc, GlobalLock, GlobalUnlock, GMEM_MOVEABLE};
use windows::Win32::System::Threading::GetCurrentThreadId;
use windows::Win32::UI::HiDpi::{
    SetProcessDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, VK_CONTROL, VK_ESCAPE, VK_LMENU, VK_MENU, VK_RMENU,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CallNextHookEx, DispatchMessageW, GetCursorPos, GetMessageW, PostThreadMessageW,
    SetWindowsHookExW, TranslateMessage, UnhookWindowsHookEx, HHOOK, KBDLLHOOKSTRUCT, MSG,
    MSLLHOOKSTRUCT, WH_KEYBOARD_LL, WH_MOUSE_LL, WM_KEYDOWN, WM_KEYUP, WM_LBUTTONDOWN,
    WM_LBUTTONUP, WM_QUIT, WM_SYSKEYDOWN, WM_SYSKEYUP,
};

use capture::{compute_luma_thumb, thumb_diff_ratio, CapturedFrame, ScreenCapturer};
use desktop_overlay::DesktopOverlay;
use injector::{find_pid_by_exe_name, foreground_pid, get_process_exe_name, inject_dxgi_hook};
use popup_render::render_popup_card;
use translate::translate_google;

struct CliConfig {
    det_onnx: PathBuf,
    rec_onnx: PathBuf,
    dict_path: PathBuf,
    ort_dll: PathBuf,
    hook_dll: PathBuf,
    det_side: usize,
    interval_ms: u64,
    cpu_threads: usize,
    sl: String,
    tl: String,
    alt_only: bool,
    attach_target: Option<String>,
    bench_image: Option<PathBuf>,
    test_translate: Option<String>,
}

fn find_repo_root() -> PathBuf {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let mut cur = cwd.as_path();
    loop {
        if cur.join("models").is_dir() && cur.join("assets").is_dir() {
            return cur.to_path_buf();
        }
        match cur.parent() {
            Some(p) => cur = p,
            None => break,
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut p = exe.as_path();
        while let Some(par) = p.parent() {
            if par.join("models").is_dir() && par.join("assets").is_dir() {
                return par.to_path_buf();
            }
            p = par;
        }
    }
    cwd
}

fn resolve_first_existing(candidates: &[PathBuf]) -> PathBuf {
    for c in candidates {
        if c.is_file() {
            return c.clone();
        }
    }
    candidates[0].clone()
}

fn parse_cli() -> CliConfig {
    let root = find_repo_root();
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        .unwrap_or_else(|| root.clone());

    let mut cfg = CliConfig {
        det_onnx: resolve_first_existing(&[
            exe_dir.join("det.onnx"),
            root.join("models/v4_mobile_det/output/det_infer/det.onnx"),
        ]),
        rec_onnx: resolve_first_existing(&[
            exe_dir.join("rec.onnx"),
            root.join("models/v0_eslav_rec/rec_infer/rec.onnx"),
        ]),
        dict_path: resolve_first_existing(&[
            exe_dir.join("ppocrv5_eslav_dict.txt"),
            root.join("assets/ppocrv5_eslav_dict.txt"),
        ]),
        ort_dll: resolve_first_existing(&[
            exe_dir.join("onnxruntime.dll"),
            root.join(".venv_ocr/Lib/site-packages/onnxruntime/capi/onnxruntime.dll"),
        ]),
        hook_dll: resolve_first_existing(&[
            exe_dir.join("ocr_dxgi_hook.dll"),
            root.join("rust/ocr-overlay/target/release/ocr_dxgi_hook.dll"),
            root.join("rust/ocr-overlay/target/debug/ocr_dxgi_hook.dll"),
        ]),
        det_side: 640,
        interval_ms: 900,
        cpu_threads: 2,
        sl: "auto".to_string(),
        tl: "ru".to_string(),
        alt_only: false,
        attach_target: None,
        bench_image: None,
        test_translate: None,
    };

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--det-side" => {
                if let Some(v) = args.next().and_then(|s| s.parse().ok()) {
                    cfg.det_side = v;
                }
            }
            "--interval-ms" => {
                if let Some(v) = args.next().and_then(|s| s.parse().ok()) {
                    cfg.interval_ms = v;
                }
            }
            "--threads" => {
                if let Some(v) = args.next().and_then(|s| s.parse().ok()) {
                    cfg.cpu_threads = v;
                }
            }
            "--sl" => {
                if let Some(v) = args.next() {
                    cfg.sl = v;
                }
            }
            "--tl" => {
                if let Some(v) = args.next() {
                    cfg.tl = v;
                }
            }
            "--det-onnx" => {
                if let Some(v) = args.next() {
                    cfg.det_onnx = PathBuf::from(v);
                }
            }
            "--rec-onnx" => {
                if let Some(v) = args.next() {
                    cfg.rec_onnx = PathBuf::from(v);
                }
            }
            "--ort-dll" => {
                if let Some(v) = args.next() {
                    cfg.ort_dll = PathBuf::from(v);
                }
            }
            "--attach" => {
                cfg.attach_target = args.next();
            }
            "--alt-only" => cfg.alt_only = true,
            "--bench" => {
                cfg.bench_image = args.next().map(PathBuf::from);
            }
            "--test-translate" => {
                cfg.test_translate = args.next();
            }
            "--help" | "-h" => {
                println!(
                    "OmniOrient OCR Overlay\n\
                     Hotkeys:\n\
                       Alt + LeftClick : Intercept click, OCR & translate text under cursor\n\
                       Ctrl + Alt + O  : Inject DXGI overlay hook into foreground DX11 window\n\
                       Esc             : Hide popup\n\
                       Ctrl + Alt + Q  : Quit\n\
                     Options:\n\
                       --det-side <640|960|1280>  (default 640)\n\
                       --interval-ms <ms>         (default 900, idle dirty-diff check 180ms)\n\
                       --threads <n>              (default 2)\n\
                       --sl <lang> --tl <lang>    (default auto -> ru)\n\
                       --attach <pid|exe_name>    (attach DXGI hook on startup)\n\
                       --alt-only                 (only draw boxes while Alt is held)\n\
                       --bench <image_path>       (run headless Rust ONNX benchmark & exit)\n\
                       --test-translate <text>    (test Google Translate WinHTTP & exit)"
                );
                std::process::exit(0);
            }
            _ => {}
        }
    }
    cfg
}

fn copy_text_to_clipboard(text: &str) {
    let wide: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
    unsafe {
        if OpenClipboard(HWND(null_mut())).is_err() {
            return;
        }
        let _ = EmptyClipboard();
        if let Ok(hmem) = GlobalAlloc(GMEM_MOVEABLE, wide.len() * 2) {
            let ptr = GlobalLock(hmem);
            if !ptr.is_null() {
                std::ptr::copy_nonoverlapping(wide.as_ptr() as *const u8, ptr as *mut u8, wide.len() * 2);
                let _ = GlobalUnlock(hmem);
                if SetClipboardData(13, windows::Win32::Foundation::HANDLE(hmem.0)).is_err() {
                    let _ = GlobalFree(HGLOBAL(hmem.0));
                }
            } else {
                let _ = GlobalFree(HGLOBAL(hmem.0));
            }
        }
        let _ = CloseClipboard();
    }
}

fn run_headless_bench(cfg: &CliConfig, img_path: &Path) -> Result<(), String> {
    let img = image::open(img_path)
        .map_err(|e| format!("Failed to open {}: {e}", img_path.display()))?
        .to_rgba8();
    let w = img.width() as usize;
    let h = img.height() as usize;
    let mut bgra = img.into_raw();
    for px in bgra.chunks_exact_mut(4) {
        px.swap(0, 2); // RGBA -> BGRA
    }

    let t_load = Instant::now();
    let mut engine = OcrEngine::load(
        &cfg.ort_dll,
        &cfg.det_onnx,
        &cfg.rec_onnx,
        &cfg.dict_path,
        cfg.cpu_threads,
        DetConfig {
            limit_side_len: cfg.det_side,
            ..Default::default()
        },
    )?;
    println!("Loaded ONNX models in {:.1} ms", t_load.elapsed().as_secs_f64() * 1000.0);

    let _ = engine.detect_bgra(&bgra, w, h)?;
    let t_det = Instant::now();
    let quads = engine.detect_bgra(&bgra, w, h)?;
    let det_ms = t_det.elapsed().as_secs_f64() * 1000.0;
    println!(
        "Rust DET side={} ({}x{}): {:.1} ms | detected {} quads",
        cfg.det_side,
        w,
        h,
        det_ms,
        quads.len()
    );

    if let Some(first) = quads.first() {
        let _ = engine.recognize_quad_bgra(&bgra, w, h, first.pts)?;
        let t_rec = Instant::now();
        let (txt, conf) = engine.recognize_quad_bgra(&bgra, w, h, first.pts)?;
        let rec_ms = t_rec.elapsed().as_secs_f64() * 1000.0;
        println!(
            "Single REC crop #1 (warm, {:.1} ms): conf={:.4} | {:?}",
            rec_ms, conf, txt
        );
    }

    for (i, q) in quads.iter().take(8).enumerate() {
        let (txt, conf) = engine.recognize_quad_bgra(&bgra, w, h, q.pts)?;
        println!("  [{:02}] conf={:.3} | {}", i + 1, conf, txt);
    }
    Ok(())
}

/// Finds exact hit quad or nearest quad within ~20px margin.
fn find_best_box_for_norm(boxes: &[NormalizedQuad], nx: f32, ny: f32, mon_w: usize, mon_h: usize) -> Option<usize> {
    if let Some(exact) = boxes.iter().position(|b| b.contains_norm(nx, ny)) {
        return Some(exact);
    }
    let px = nx * mon_w as f32;
    let py = ny * mon_h as f32;
    let max_dist_sq = 22.0f32 * 22.0f32;
    let mut best: Option<(usize, f32)> = None;
    for (i, b) in boxes.iter().enumerate() {
        let mut xmin = f32::INFINITY;
        let mut xmax = f32::NEG_INFINITY;
        let mut ymin = f32::INFINITY;
        let mut ymax = f32::NEG_INFINITY;
        for p in &b.pts {
            let x = p[0] * mon_w as f32;
            let y = p[1] * mon_h as f32;
            xmin = xmin.min(x);
            xmax = xmax.max(x);
            ymin = ymin.min(y);
            ymax = ymax.max(y);
        }
        let cx = px.clamp(xmin, xmax);
        let cy = py.clamp(ymin, ymax);
        let d2 = (px - cx) * (px - cx) + (py - cy) * (py - cy);
        if d2 <= max_dist_sq {
            if best.map_or(true, |(_, bd)| d2 < bd) {
                best = Some((i, d2));
            }
        }
    }
    best.map(|(i, _)| i)
}

struct SharedRuntime {
    frame: Option<Arc<CapturedFrame>>,
    raw_quads: Vec<DetectedQuad>,
    snap: OverlaySnapshot,
    dirty_overlay: bool,
    popup_seq_counter: u64,
}

static GLOBAL_HOOK_TX: Mutex<Option<mpsc::Sender<HookEvent>>> = Mutex::new(None);
static GLOBAL_QUIT: AtomicBool = AtomicBool::new(false);
static GLOBAL_ALT_HELD: AtomicBool = AtomicBool::new(false);
static SWALLOW_NEXT_LBUTTONUP: AtomicBool = AtomicBool::new(false);
static HOOK_THREAD_ID: AtomicU32 = AtomicU32::new(0);

#[derive(Clone, Copy)]
enum HookEvent {
    AltClick(i32, i32),
    InjectForeground,
    HidePopup,
}

#[inline]
fn is_alt_down_fast() -> bool {
    unsafe {
        GLOBAL_ALT_HELD.load(Ordering::Relaxed)
            || (GetAsyncKeyState(VK_MENU.0 as i32) as u16 & 0x8000) != 0
            || (GetAsyncKeyState(VK_LMENU.0 as i32) as u16 & 0x8000) != 0
            || (GetAsyncKeyState(VK_RMENU.0 as i32) as u16 & 0x8000) != 0
    }
}

unsafe extern "system" fn ll_mouse_proc(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    if code >= 0 {
        let msg = wparam.0 as u32;
        if msg == WM_LBUTTONDOWN {
            if is_alt_down_fast() {
                let ms = &*(lparam.0 as *const MSLLHOOKSTRUCT);
                SWALLOW_NEXT_LBUTTONUP.store(true, Ordering::Relaxed);
                if let Ok(g) = GLOBAL_HOOK_TX.try_lock() {
                    if let Some(tx) = g.as_ref() {
                        let _ = tx.send(HookEvent::AltClick(ms.pt.x, ms.pt.y));
                    }
                }
                // Always intercept Alt + LMB so no unwanted clicks hit apps/games underneath.
                return LRESULT(1);
            }
        } else if msg == WM_LBUTTONUP && SWALLOW_NEXT_LBUTTONUP.swap(false, Ordering::Relaxed) {
            return LRESULT(1);
        }
    }
    CallNextHookEx(HHOOK(null_mut()), code, wparam, lparam)
}

unsafe extern "system" fn ll_kbd_proc(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    if code >= 0 {
        let kb = &*(lparam.0 as *const KBDLLHOOKSTRUCT);
        let msg = wparam.0 as u32;
        let is_down = msg == WM_KEYDOWN || msg == WM_SYSKEYDOWN;
        let is_up = msg == WM_KEYUP || msg == WM_SYSKEYUP;

        if kb.vkCode == VK_LMENU.0 as u32
            || kb.vkCode == VK_RMENU.0 as u32
            || kb.vkCode == VK_MENU.0 as u32
        {
            GLOBAL_ALT_HELD.store(is_down && !is_up, Ordering::Relaxed);
        } else if is_down {
            let ctrl = (GetAsyncKeyState(VK_CONTROL.0 as i32) as u16 & 0x8000) != 0;
            let alt = is_alt_down_fast();
            if kb.vkCode == VK_ESCAPE.0 as u32 {
                if let Ok(g) = GLOBAL_HOOK_TX.try_lock() {
                    if let Some(tx) = g.as_ref() {
                        let _ = tx.send(HookEvent::HidePopup);
                    }
                }
            } else if ctrl && alt && kb.vkCode == b'O' as u32 {
                if let Ok(g) = GLOBAL_HOOK_TX.try_lock() {
                    if let Some(tx) = g.as_ref() {
                        let _ = tx.send(HookEvent::InjectForeground);
                    }
                }
            } else if ctrl && alt && kb.vkCode == b'Q' as u32 {
                GLOBAL_QUIT.store(true, Ordering::Relaxed);
                let tid = HOOK_THREAD_ID.load(Ordering::Relaxed);
                if tid != 0 {
                    let _ = PostThreadMessageW(tid, WM_QUIT, WPARAM(0), LPARAM(0));
                }
            }
        }
    }
    CallNextHookEx(HHOOK(null_mut()), code, wparam, lparam)
}

fn attach_by_spec(spec: &str, hook_dll: &Path) {
    let pid = if let Ok(p) = spec.parse::<u32>() {
        Some(p)
    } else {
        find_pid_by_exe_name(spec)
    };
    match pid {
        Some(p) => match inject_dxgi_hook(p, hook_dll) {
            Ok(()) => println!("[hook] Attached {} into PID {p}", hook_dll.display()),
            Err(e) => eprintln!("[hook] Inject failed for PID {p}: {e}"),
        },
        None => eprintln!("[hook] Could not find process `{spec}`"),
    }
}

fn main() -> Result<(), String> {
    unsafe {
        let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }
    let cfg = parse_cli();

    if let Some(txt) = cfg.test_translate.as_deref() {
        let res = translate_google(txt, &cfg.sl, &cfg.tl)?;
        println!("{txt} -> {res}");
        return Ok(());
    }

    if let Some(img_path) = cfg.bench_image.as_ref() {
        return run_headless_bench(&cfg, img_path);
    }

    println!(
        "Starting OmniOrient OCR Overlay (side={}, interval={}ms, threads={}, {}->{})",
        cfg.det_side, cfg.interval_ms, cfg.cpu_threads, cfg.sl, cfg.tl
    );
    println!("Hotkeys: Alt+Click = Intercept, OCR & Translate | Ctrl+Alt+O = Attach DXGI Hook (Fullscreen) | Esc = Hide | Ctrl+Alt+Q = Quit");

    let engine = Arc::new(Mutex::new(OcrEngine::load(
        &cfg.ort_dll,
        &cfg.det_onnx,
        &cfg.rec_onnx,
        &cfg.dict_path,
        cfg.cpu_threads,
        DetConfig {
            limit_side_len: cfg.det_side,
            ..Default::default()
        },
    )?));

    if let Some(target) = cfg.attach_target.as_deref() {
        attach_by_spec(target, &cfg.hook_dll);
    }

    let shm = Arc::new(ShmHost::create_or_open()?);
    let mut capturer = ScreenCapturer::new(0);
    let origin_x = capturer.origin_x;
    let origin_y = capturer.origin_y;

    let mut frame_buf = CapturedFrame {
        width: 0,
        height: 0,
        bgra: Vec::new(),
    };
    let _ = capturer.capture(&mut frame_buf);
    let (mon_w, mon_h) = capturer.dims();
    println!("Monitor capture geometry: {}x{} at ({}, {})", mon_w, mon_h, origin_x, origin_y);

    let initial_frame = if !frame_buf.bgra.is_empty() {
        Some(Arc::new(CapturedFrame {
            width: frame_buf.width,
            height: frame_buf.height,
            bgra: frame_buf.bgra.clone(),
        }))
    } else {
        None
    };

    let mut overlay = DesktopOverlay::create(origin_x, origin_y, mon_w, mon_h)?;

    let runtime = Arc::new(Mutex::new(SharedRuntime {
        frame: initial_frame,
        raw_quads: Vec::new(),
        snap: OverlaySnapshot::default(),
        dirty_overlay: false,
        popup_seq_counter: 1,
    }));

    let (tx_ev, rx_ev) = mpsc::channel::<HookEvent>();
    {
        let mut g = GLOBAL_HOOK_TX.lock().unwrap();
        *g = Some(tx_ev);
    }

    // Run WH_MOUSE_LL + WH_KEYBOARD_LL on a dedicated non-blocking GetMessageW thread
    // so heavy inference/rendering never delays hook callbacks past Windows LowLevelHooksTimeout.
    std::thread::Builder::new()
        .name("ll_hooks".to_string())
        .spawn(|| unsafe {
            HOOK_THREAD_ID.store(GetCurrentThreadId(), Ordering::Relaxed);
            let Ok(mh) = SetWindowsHookExW(WH_MOUSE_LL, Some(ll_mouse_proc), None, 0) else {
                eprintln!("[hook] SetWindowsHookExW mouse failed");
                return;
            };
            let Ok(kh) = SetWindowsHookExW(WH_KEYBOARD_LL, Some(ll_kbd_proc), None, 0) else {
                let _ = UnhookWindowsHookEx(mh);
                eprintln!("[hook] SetWindowsHookExW kbd failed");
                return;
            };
            let mut msg = MSG::default();
            while !GLOBAL_QUIT.load(Ordering::Relaxed)
                && GetMessageW(&mut msg, HWND(null_mut()), 0, 0).as_bool()
            {
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            let _ = UnhookWindowsHookEx(mh);
            let _ = UnhookWindowsHookEx(kh);
        })
        .map_err(|e| format!("Failed to spawn hook thread: {e}"))?;

    let (tx_click, rx_click) = mpsc::channel::<(i32, i32)>();

    // Worker 1: Periodic dirty-checked screen capture + mobile_det
    {
        let rt = Arc::clone(&runtime);
        let eng = Arc::clone(&engine);
        let det_interval = Duration::from_millis(cfg.interval_ms.max(250));
        std::thread::spawn(move || {
            let mut last_thumb: Vec<u8> = Vec::new();
            let mut last_det = Instant::now() - det_interval;
            let mut pending_change = !frame_buf.bgra.is_empty();

            while !GLOBAL_QUIT.load(Ordering::Relaxed) {
                let grabbed = capturer.capture(&mut frame_buf).unwrap_or(false);
                if grabbed && frame_buf.width > 0 && frame_buf.height > 0 {
                    let thumb = compute_luma_thumb(&frame_buf.bgra, frame_buf.width, frame_buf.height);
                    let diff = thumb_diff_ratio(&thumb, &last_thumb, 10);
                    if diff > 0.008 || last_thumb.is_empty() {
                        pending_change = true;
                        last_thumb = thumb;
                    }
                }

                if pending_change && !frame_buf.bgra.is_empty() && last_det.elapsed() >= det_interval {
                    pending_change = false;
                    last_det = Instant::now();

                    let t0 = Instant::now();
                    let det_res = {
                        let mut g = eng.lock().unwrap();
                        g.detect_bgra(&frame_buf.bgra, frame_buf.width, frame_buf.height)
                    };
                    if let Ok(quads) = det_res {
                        let ms = t0.elapsed().as_secs_f64() * 1000.0;
                        let norm_boxes: Vec<NormalizedQuad> = quads
                            .iter()
                            .take(MAX_BOXES)
                            .map(|q| {
                                let inv_w = 1.0 / frame_buf.width as f32;
                                let inv_h = 1.0 / frame_buf.height as f32;
                                NormalizedQuad {
                                    pts: [
                                        [q.pts[0][0] * inv_w, q.pts[0][1] * inv_h],
                                        [q.pts[1][0] * inv_w, q.pts[1][1] * inv_h],
                                        [q.pts[2][0] * inv_w, q.pts[2][1] * inv_h],
                                        [q.pts[3][0] * inv_w, q.pts[3][1] * inv_h],
                                    ],
                                    score: q.score,
                                    flags: 0,
                                }
                            })
                            .collect();

                        let frame_arc = Arc::new(CapturedFrame {
                            width: frame_buf.width,
                            height: frame_buf.height,
                            bgra: frame_buf.bgra.clone(),
                        });
                        if let Ok(mut g) = rt.lock() {
                            g.frame = Some(frame_arc);
                            g.raw_quads = quads;
                            g.snap.src_w = frame_buf.width as u32;
                            g.snap.src_h = frame_buf.height as u32;
                            g.snap.boxes = norm_boxes;
                            g.snap.hovered_idx = -1;
                            g.snap.selected_idx = -1;
                            g.dirty_overlay = true;
                        }
                        if cfg!(debug_assertions) {
                            println!("[det] {:.0} ms", ms);
                        }
                    }
                }
                std::thread::sleep(Duration::from_millis(180));
            }
        });
    }

    // Worker 2: On-demand Alt+Click single-crop REC + Google Translate
    {
        let rt = Arc::clone(&runtime);
        let eng = Arc::clone(&engine);
        let sl = cfg.sl.clone();
        let tl = cfg.tl.clone();
        std::thread::spawn(move || {
            let mut cache: HashMap<String, String> = HashMap::new();
            while let Ok((cx, cy)) = rx_click.recv() {
                if GLOBAL_QUIT.load(Ordering::Relaxed) {
                    break;
                }
                let px = (cx - origin_x) as f32;
                let py = (cy - origin_y) as f32;
                let nx = px / (mon_w as f32);
                let ny = py / (mon_h as f32);

                let hit = {
                    let mut g = rt.lock().unwrap();
                    let found = find_best_box_for_norm(&g.snap.boxes, nx, ny, mon_w, mon_h);
                    match (found, g.frame.clone()) {
                        (Some(idx), Some(frame)) => {
                            let pts = g.raw_quads[idx].pts;
                            g.snap.selected_idx = idx as i32;
                            for (i, b) in g.snap.boxes.iter_mut().enumerate() {
                                if i == idx {
                                    b.flags |= BOX_FLAG_SELECTED;
                                } else {
                                    b.flags &= !BOX_FLAG_SELECTED;
                                }
                            }
                            g.dirty_overlay = true;
                            Some((pts, frame))
                        }
                        (None, Some(frame)) => {
                            // Fallback local crop band centered at cursor if user clicked missed/small text
                            let hw = 150.0f32;
                            let hh = 22.0f32;
                            let x0 = (px - hw).clamp(0.0, (frame.width.saturating_sub(2)) as f32);
                            let x1 = (px + hw).clamp(x0 + 4.0, (frame.width.saturating_sub(1)) as f32);
                            let y0 = (py - hh).clamp(0.0, (frame.height.saturating_sub(2)) as f32);
                            let y1 = (py + hh).clamp(y0 + 4.0, (frame.height.saturating_sub(1)) as f32);
                            let pts = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
                            Some((pts, frame))
                        }
                        _ => None,
                    }
                };

                let Some((pts, frame)) = hit else {
                    continue;
                };

                let t0 = Instant::now();
                let rec_res = {
                    let mut g = eng.lock().unwrap();
                    g.recognize_quad_bgra(&frame.bgra, frame.width, frame.height, pts)
                };
                let rec_ms = t0.elapsed().as_secs_f64() * 1000.0;

                match rec_res {
                    Ok((orig_text, conf)) => {
                        let clean = orig_text.trim().to_string();
                        if clean.is_empty() {
                            let card = render_popup_card(
                                "[текст не распознан]",
                                "Попробуй кликнуть точнее по выделенной рамке",
                                &format!("rec {:.0} ms | Esc: hide", rec_ms),
                            );
                            let mut g = rt.lock().unwrap();
                            g.popup_seq_counter += 1;
                            g.snap.popup_visible = true;
                            g.snap.popup_norm_x = (nx + 0.01).min(0.70);
                            g.snap.popup_norm_y = if ny > 0.72 { ny - 0.20 } else { ny + 0.02 };
                            g.snap.popup_w = card.width;
                            g.snap.popup_h = card.height;
                            g.snap.popup_seq = g.popup_seq_counter;
                            g.snap.popup_rgba = card.rgba;
                            g.dirty_overlay = true;
                            continue;
                        }
                        copy_text_to_clipboard(&clean);

                        // Immediate card update before HTTP finishes so user gets instant visual feedback
                        {
                            let pre_card = render_popup_card(
                                &clean,
                                "Перевод...",
                                &format!("conf {:.0}% | rec {:.0} ms | Esc: hide", conf * 100.0, rec_ms),
                            );
                            let mut g = rt.lock().unwrap();
                            g.popup_seq_counter += 1;
                            g.snap.popup_visible = true;
                            g.snap.popup_norm_x = (nx + 0.01).min(0.70);
                            g.snap.popup_norm_y = if ny > 0.72 { ny - 0.24 } else { ny + 0.02 };
                            g.snap.popup_w = pre_card.width;
                            g.snap.popup_h = pre_card.height;
                            g.snap.popup_seq = g.popup_seq_counter;
                            g.snap.popup_rgba = pre_card.rgba;
                            g.dirty_overlay = true;
                        }

                        let translated = if let Some(cached) = cache.get(&clean) {
                            cached.clone()
                        } else {
                            match translate_google(&clean, &sl, &tl) {
                                Ok(tr) => {
                                    cache.insert(clean.clone(), tr.clone());
                                    tr
                                }
                                Err(e) => format!("[ошибка перевода: {e}]"),
                            }
                        };

                        let meta = format!(
                            "conf {:.0}% | rec {:.0} ms | Esc: hide | Alt+Click: translate",
                            conf * 100.0,
                            rec_ms
                        );
                        let card = render_popup_card(&clean, &translated, &meta);
                        let mut g = rt.lock().unwrap();
                        g.popup_seq_counter += 1;
                        g.snap.popup_visible = true;
                        g.snap.popup_norm_x = (nx + 0.01).min(0.70);
                        g.snap.popup_norm_y = if ny > 0.72 { ny - 0.24 } else { ny + 0.02 };
                        g.snap.popup_w = card.width;
                        g.snap.popup_h = card.height;
                        g.snap.popup_seq = g.popup_seq_counter;
                        g.snap.popup_rgba = card.rgba;
                        g.dirty_overlay = true;
                    }
                    Err(e) => {
                        eprintln!("[rec] error: {e}");
                    }
                }
            }
        });
    }

    let mut last_shm_pub = Instant::now();
    let mut prev_alt = false;

    while !GLOBAL_QUIT.load(Ordering::Relaxed) {
        while let Ok(ev) = rx_ev.try_recv() {
            match ev {
                HookEvent::AltClick(x, y) => {
                    let _ = tx_click.send((x, y));
                }
                HookEvent::HidePopup => {
                    let mut g = runtime.lock().unwrap();
                    if g.snap.popup_visible {
                        g.snap.popup_visible = false;
                        g.snap.selected_idx = -1;
                        for b in &mut g.snap.boxes {
                            b.flags &= !BOX_FLAG_SELECTED;
                        }
                        g.dirty_overlay = true;
                    }
                }
                HookEvent::InjectForeground => {
                    let pid = foreground_pid();
                    let name = get_process_exe_name(pid).unwrap_or_else(|| format!("PID {pid}"));
                    match inject_dxgi_hook(pid, &cfg.hook_dll) {
                        Ok(()) => println!("[hook] Attached DXGI overlay into `{name}` (PID {pid})"),
                        Err(e) => eprintln!("[hook] Could not attach into `{name}` (PID {pid}): {e}"),
                    }
                }
            }
        }

        let alt_now = is_alt_down_fast();

        let mut pt = windows::Win32::Foundation::POINT::default();
        let _ = unsafe { GetCursorPos(&mut pt) };
        let nx = ((pt.x - origin_x) as f32) / (mon_w as f32);
        let ny = ((pt.y - origin_y) as f32) / (mon_h as f32);

        let (hooked_pid, hook_hb) = shm.hook_status();
        let fg_pid = foreground_pid();
        let hook_active = hooked_pid != 0
            && hooked_pid == fg_pid
            && now_epoch_ms().saturating_sub(hook_hb) < 1500;
        overlay.set_visible(!hook_active);

        let mut need_draw = false;
        let mut need_pub = false;
        {
            let mut g = runtime.lock().unwrap();
            let show_flag = if !cfg.alt_only || alt_now {
                OVERLAY_FLAG_SHOW_BOXES
            } else {
                0
            };
            let alt_flag = if alt_now { OVERLAY_FLAG_ALT_HELD } else { 0 };
            let new_flags = show_flag | alt_flag;
            if g.snap.overlay_flags != new_flags || alt_now != prev_alt {
                g.snap.overlay_flags = new_flags;
                g.dirty_overlay = true;
                prev_alt = alt_now;
            }

            let hov = find_best_box_for_norm(&g.snap.boxes, nx, ny, mon_w, mon_h)
                .map(|i| i as i32)
                .unwrap_or(-1);
            if g.snap.hovered_idx != hov {
                g.snap.hovered_idx = hov;
                for (i, b) in g.snap.boxes.iter_mut().enumerate() {
                    if i as i32 == hov {
                        b.flags |= BOX_FLAG_HOVERED;
                    } else {
                        b.flags &= !BOX_FLAG_HOVERED;
                    }
                }
                g.dirty_overlay = true;
            }

            if g.dirty_overlay {
                g.dirty_overlay = false;
                need_draw = !hook_active;
                need_pub = true;
            }
        }

        if need_pub || last_shm_pub.elapsed() >= Duration::from_millis(400) {
            let mut g = runtime.lock().unwrap();
            g.snap.host_heartbeat_ms = now_epoch_ms();
            shm.publish(&g.snap);
            last_shm_pub = Instant::now();
            if need_draw {
                overlay.redraw(&g.snap);
            }
        }

        std::thread::sleep(Duration::from_millis(16));
    }

    Ok(())
}
