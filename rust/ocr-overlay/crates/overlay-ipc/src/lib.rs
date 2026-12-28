//! Zero-dependency Windows Shared Memory IPC between the host OCR overlay and DXGI hook DLL.

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::ptr::{copy_nonoverlapping, null_mut};
use std::sync::atomic::{fence, AtomicU32, AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

pub const SHM_MAGIC: u32 = 0x4F4D_4E49; // "OMNI"
pub const SHM_VERSION: u32 = 1;
pub const MAX_BOXES: usize = 512;
pub const POPUP_MAX_W: usize = 640;
pub const POPUP_MAX_H: usize = 240;
pub const POPUP_BUF_BYTES: usize = POPUP_MAX_W * POPUP_MAX_H * 4;

pub const BOX_FLAG_HOVERED: u32 = 1 << 0;
pub const BOX_FLAG_SELECTED: u32 = 1 << 1;

pub const OVERLAY_FLAG_SHOW_BOXES: u32 = 1 << 0;
pub const OVERLAY_FLAG_ALT_HELD: u32 = 1 << 1;

/// Wide-string shared memory name: `Local\OmniOrientOverlayShm_v1`.
const SHM_NAME_UTF16: &[u16] = &[
    b'L' as u16, b'o' as u16, b'c' as u16, b'a' as u16, b'l' as u16, b'\\' as u16,
    b'O' as u16, b'm' as u16, b'n' as u16, b'i' as u16, b'O' as u16, b'r' as u16,
    b'i' as u16, b'e' as u16, b'n' as u16, b't' as u16, b'O' as u16, b'v' as u16,
    b'e' as u16, b'r' as u16, b'l' as u16, b'a' as u16, b'y' as u16, b'S' as u16,
    b'h' as u16, b'm' as u16, b'_' as u16, b'v' as u16, b'1' as u16, 0,
];

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NormalizedQuad {
    /// Four corner points normalized to [0.0, 1.0] across the captured monitor.
    pub pts: [[f32; 2]; 4],
    pub score: f32,
    pub flags: u32,
}

impl NormalizedQuad {
    /// Winding/cross-product hit test against normalized [0.0, 1.0] cursor coordinates.
    pub fn contains_norm(&self, nx: f32, ny: f32) -> bool {
        let mut sign = 0i32;
        for i in 0..4 {
            let a = self.pts[i];
            let b = self.pts[(i + 1) & 3];
            let cross = (b[0] - a[0]) * (ny - a[1]) - (b[1] - a[1]) * (nx - a[0]);
            if cross.abs() <= 1e-6 {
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
}

#[repr(C)]
pub struct SharedOverlayState {
    pub magic: u32,
    pub version: u32,
    /// Seqlock sequence: odd while host writes, even when readable.
    pub seq: AtomicU64,
    pub host_heartbeat_ms: u64,
    pub hooked_pid: AtomicU32,
    pub hook_heartbeat_ms: AtomicU64,
    pub overlay_flags: u32,
    pub src_w: u32,
    pub src_h: u32,
    pub hovered_idx: i32,
    pub selected_idx: i32,
    pub box_count: u32,
    pub boxes: [NormalizedQuad; MAX_BOXES],
    pub popup_visible: u32,
    pub popup_norm_x: f32,
    pub popup_norm_y: f32,
    pub popup_w: u32,
    pub popup_h: u32,
    pub popup_seq: u64,
    pub popup_rgba: [u8; POPUP_BUF_BYTES],
}

/// Owned snapshot copied out of shared memory under seqlock verification.
#[derive(Clone, Debug)]
pub struct OverlaySnapshot {
    pub host_heartbeat_ms: u64,
    pub overlay_flags: u32,
    pub src_w: u32,
    pub src_h: u32,
    pub hovered_idx: i32,
    pub selected_idx: i32,
    pub boxes: Vec<NormalizedQuad>,
    pub popup_visible: bool,
    pub popup_norm_x: f32,
    pub popup_norm_y: f32,
    pub popup_w: u32,
    pub popup_h: u32,
    pub popup_seq: u64,
    pub popup_rgba: Vec<u8>,
}

impl Default for OverlaySnapshot {
    fn default() -> Self {
        Self {
            host_heartbeat_ms: 0,
            overlay_flags: OVERLAY_FLAG_SHOW_BOXES,
            src_w: 0,
            src_h: 0,
            hovered_idx: -1,
            selected_idx: -1,
            boxes: Vec::new(),
            popup_visible: false,
            popup_norm_x: 0.0,
            popup_norm_y: 0.0,
            popup_w: 0,
            popup_h: 0,
            popup_seq: 0,
            popup_rgba: Vec::new(),
        }
    }
}

pub fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(windows)]
mod win_shm {
    use super::*;

    type HANDLE = *mut c_void;
    const INVALID_HANDLE_VALUE: HANDLE = -1isize as HANDLE;
    const PAGE_READWRITE: u32 = 0x04;
    const FILE_MAP_ALL_ACCESS: u32 = 0x000F_001F;
    const FILE_MAP_READ: u32 = 0x0004;

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateFileMappingW(
            hFile: HANDLE,
            lpFileMappingAttributes: *const c_void,
            flProtect: u32,
            dwMaximumSizeHigh: u32,
            dwMaximumSizeLow: u32,
            lpName: *const u16,
        ) -> HANDLE;
        fn OpenFileMappingW(dwDesiredAccess: u32, bInheritHandle: i32, lpName: *const u16) -> HANDLE;
        fn MapViewOfFile(
            hFileMappingObject: HANDLE,
            dwDesiredAccess: u32,
            dwFileOffsetHigh: u32,
            dwFileOffsetLow: u32,
            dwNumberOfBytesToMap: usize,
        ) -> *mut c_void;
        fn UnmapViewOfFile(lpBaseAddress: *const c_void) -> i32;
        fn CloseHandle(hObject: HANDLE) -> i32;
    }

    pub struct ShmHost {
        handle: HANDLE,
        ptr: *mut SharedOverlayState,
    }

    unsafe impl Send for ShmHost {}
    unsafe impl Sync for ShmHost {}

    impl ShmHost {
        pub fn create_or_open() -> Result<Self, String> {
            let size = std::mem::size_of::<SharedOverlayState>();
            let size_hi = ((size as u64) >> 32) as u32;
            let size_lo = (size & 0xFFFF_FFFF) as u32;
            unsafe {
                let handle = CreateFileMappingW(
                    INVALID_HANDLE_VALUE,
                    null_mut(),
                    PAGE_READWRITE,
                    size_hi,
                    size_lo,
                    SHM_NAME_UTF16.as_ptr(),
                );
                if handle.is_null() {
                    return Err("CreateFileMappingW failed".to_string());
                }
                let view = MapViewOfFile(handle, FILE_MAP_ALL_ACCESS, 0, 0, size);
                if view.is_null() {
                    CloseHandle(handle);
                    return Err("MapViewOfFile failed".to_string());
                }
                let ptr = view as *mut SharedOverlayState;
                if (*ptr).magic != SHM_MAGIC || (*ptr).version != SHM_VERSION {
                    std::ptr::write_bytes(ptr, 0, 1);
                    (*ptr).magic = SHM_MAGIC;
                    (*ptr).version = SHM_VERSION;
                    (*ptr).hovered_idx = -1;
                    (*ptr).selected_idx = -1;
                    (*ptr).overlay_flags = OVERLAY_FLAG_SHOW_BOXES;
                }
                Ok(Self { handle, ptr })
            }
        }

        pub fn publish(&self, snap: &OverlaySnapshot) {
            unsafe {
                let st = &mut *self.ptr;
                let prev = st.seq.load(Ordering::Relaxed);
                let odd = if prev & 1 == 1 { prev } else { prev + 1 };
                st.seq.store(odd, Ordering::Release);
                fence(Ordering::AcqRel);

                st.host_heartbeat_ms = snap.host_heartbeat_ms;
                st.overlay_flags = snap.overlay_flags;
                st.src_w = snap.src_w;
                st.src_h = snap.src_h;
                st.hovered_idx = snap.hovered_idx;
                st.selected_idx = snap.selected_idx;

                let n = snap.boxes.len().min(MAX_BOXES);
                st.box_count = n as u32;
                if n > 0 {
                    copy_nonoverlapping(snap.boxes.as_ptr(), st.boxes.as_mut_ptr(), n);
                }

                st.popup_visible = if snap.popup_visible { 1 } else { 0 };
                st.popup_norm_x = snap.popup_norm_x;
                st.popup_norm_y = snap.popup_norm_y;
                if snap.popup_visible && snap.popup_seq != st.popup_seq {
                    let pw = snap.popup_w.min(POPUP_MAX_W as u32);
                    let ph = snap.popup_h.min(POPUP_MAX_H as u32);
                    let copy_bytes = ((pw * ph * 4) as usize).min(snap.popup_rgba.len()).min(POPUP_BUF_BYTES);
                    st.popup_w = pw;
                    st.popup_h = ph;
                    if copy_bytes > 0 {
                        copy_nonoverlapping(snap.popup_rgba.as_ptr(), st.popup_rgba.as_mut_ptr(), copy_bytes);
                    }
                    st.popup_seq = snap.popup_seq;
                }

                fence(Ordering::Release);
                st.seq.store(odd + 1, Ordering::Release);
            }
        }

        pub fn hook_status(&self) -> (u32, u64) {
            unsafe {
                let st = &*self.ptr;
                (
                    st.hooked_pid.load(Ordering::Relaxed),
                    st.hook_heartbeat_ms.load(Ordering::Relaxed),
                )
            }
        }
    }

    impl Drop for ShmHost {
        fn drop(&mut self) {
            unsafe {
                if !self.ptr.is_null() {
                    UnmapViewOfFile(self.ptr as *const c_void);
                }
                if !self.handle.is_null() {
                    CloseHandle(self.handle);
                }
            }
        }
    }

    pub struct ShmClient {
        handle: HANDLE,
        ptr: *const SharedOverlayState,
    }

    unsafe impl Send for ShmClient {}
    unsafe impl Sync for ShmClient {}

    impl ShmClient {
        pub fn try_open() -> Option<Self> {
            let size = std::mem::size_of::<SharedOverlayState>();
            unsafe {
                // Open RW so hook DLL can report hooked_pid + heartbeat cleanly.
                let handle = OpenFileMappingW(FILE_MAP_ALL_ACCESS, 0, SHM_NAME_UTF16.as_ptr());
                let (view, actual_handle) = if !handle.is_null() {
                    (MapViewOfFile(handle, FILE_MAP_ALL_ACCESS, 0, 0, size), handle)
                } else {
                    let ro = OpenFileMappingW(FILE_MAP_READ, 0, SHM_NAME_UTF16.as_ptr());
                    if ro.is_null() {
                        return None;
                    }
                    (MapViewOfFile(ro, FILE_MAP_READ, 0, 0, size), ro)
                };
                if view.is_null() {
                    CloseHandle(actual_handle);
                    return None;
                }
                let ptr = view as *const SharedOverlayState;
                if (*ptr).magic != SHM_MAGIC || (*ptr).version != SHM_VERSION {
                    UnmapViewOfFile(view);
                    CloseHandle(actual_handle);
                    return None;
                }
                Some(Self {
                    handle: actual_handle,
                    ptr,
                })
            }
        }

        pub fn report_hook_heartbeat(&self, pid: u32, epoch_ms: u64) {
            unsafe {
                let st = &*self.ptr;
                st.hooked_pid.store(pid, Ordering::Relaxed);
                st.hook_heartbeat_ms.store(epoch_ms, Ordering::Relaxed);
            }
        }

        /// Reads a consistent snapshot without allocating `popup_rgba` unless `last_popup_seq` changed.
        pub fn read_consistent(&self, last_popup_seq: u64, out: &mut OverlaySnapshot) -> bool {
            unsafe {
                let st = &*self.ptr;
                if st.magic != SHM_MAGIC || st.version != SHM_VERSION {
                    return false;
                }
                for _ in 0..4 {
                    let s1 = st.seq.load(Ordering::Acquire);
                    if s1 & 1 == 1 {
                        std::hint::spin_loop();
                        continue;
                    }
                    fence(Ordering::Acquire);

                    out.host_heartbeat_ms = st.host_heartbeat_ms;
                    out.overlay_flags = st.overlay_flags;
                    out.src_w = st.src_w;
                    out.src_h = st.src_h;
                    out.hovered_idx = st.hovered_idx;
                    out.selected_idx = st.selected_idx;

                    let n = (st.box_count as usize).min(MAX_BOXES);
                    out.boxes.clear();
                    out.boxes.resize(n, NormalizedQuad::default());
                    if n > 0 {
                        copy_nonoverlapping(st.boxes.as_ptr(), out.boxes.as_mut_ptr(), n);
                    }

                    out.popup_visible = st.popup_visible != 0;
                    out.popup_norm_x = st.popup_norm_x;
                    out.popup_norm_y = st.popup_norm_y;
                    out.popup_w = st.popup_w.min(POPUP_MAX_W as u32);
                    out.popup_h = st.popup_h.min(POPUP_MAX_H as u32);
                    out.popup_seq = st.popup_seq;

                    if out.popup_visible && out.popup_seq != last_popup_seq {
                        let bytes = ((out.popup_w * out.popup_h * 4) as usize).min(POPUP_BUF_BYTES);
                        out.popup_rgba.resize(bytes, 0);
                        if bytes > 0 {
                            copy_nonoverlapping(st.popup_rgba.as_ptr(), out.popup_rgba.as_mut_ptr(), bytes);
                        }
                    }

                    fence(Ordering::Acquire);
                    let s2 = st.seq.load(Ordering::Acquire);
                    if s1 == s2 {
                        return true;
                    }
                }
                false
            }
        }
    }

    impl Drop for ShmClient {
        fn drop(&mut self) {
            unsafe {
                if !self.ptr.is_null() {
                    UnmapViewOfFile(self.ptr as *const c_void);
                }
                if !self.handle.is_null() {
                    CloseHandle(self.handle);
                }
            }
        }
    }
}

#[cfg(windows)]
pub use win_shm::{ShmClient, ShmHost};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quad_hit_test_works_on_rotated_quad() {
        let q = NormalizedQuad {
            pts: [[0.2, 0.1], [0.5, 0.2], [0.45, 0.4], [0.15, 0.3]],
            score: 0.9,
            flags: 0,
        };
        assert!(q.contains_norm(0.32, 0.25));
        assert!(!q.contains_norm(0.1, 0.1));
        assert!(!q.contains_norm(0.6, 0.3));
    }

    #[cfg(windows)]
    #[test]
    fn shm_roundtrip_consistency() {
        let host = ShmHost::create_or_open().expect("create shm");
        let client = ShmClient::try_open().expect("open shm");
        let mut snap = OverlaySnapshot::default();
        snap.host_heartbeat_ms = 123456;
        snap.src_w = 1600;
        snap.src_h = 900;
        snap.boxes.push(NormalizedQuad {
            pts: [[0.1, 0.1], [0.2, 0.1], [0.2, 0.2], [0.1, 0.2]],
            score: 0.95,
            flags: BOX_FLAG_HOVERED,
        });
        snap.popup_visible = true;
        snap.popup_w = 2;
        snap.popup_h = 2;
        snap.popup_seq = 42;
        snap.popup_rgba = vec![255; 16];

        host.publish(&snap);

        let mut read_back = OverlaySnapshot::default();
        assert!(client.read_consistent(0, &mut read_back));
        assert_eq!(read_back.boxes.len(), 1);
        assert_eq!(read_back.popup_seq, 42);
        assert_eq!(read_back.popup_rgba.len(), 16);
    }
}
