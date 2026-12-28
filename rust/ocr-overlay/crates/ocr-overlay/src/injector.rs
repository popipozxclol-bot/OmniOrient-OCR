//! Safe Windows DLL injector (`ocr_dxgi_hook.dll`) with system/anti-cheat blocklist.

use std::ffi::c_void;
use std::path::Path;

use windows::core::s;
use windows::Win32::Foundation::{CloseHandle, MAX_PATH};
use windows::Win32::System::Diagnostics::Debug::WriteProcessMemory;
use windows::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, Process32FirstW, Process32NextW, PROCESSENTRY32W, TH32CS_SNAPPROCESS,
};
use windows::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
use windows::Win32::System::Memory::{
    VirtualAllocEx, VirtualFreeEx, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
};
use windows::Win32::System::Threading::{
    CreateRemoteThread, OpenProcess, QueryFullProcessImageNameW, WaitForSingleObject, INFINITE,
    PROCESS_CREATE_THREAD, PROCESS_NAME_FORMAT, PROCESS_QUERY_INFORMATION,
    PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_VM_OPERATION, PROCESS_VM_READ, PROCESS_VM_WRITE,
};
use windows::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};

const BLOCKED_EXES: &[&str] = &[
    "csrss.exe",
    "dwm.exe",
    "lsass.exe",
    "services.exe",
    "smss.exe",
    "svchost.exe",
    "wininit.exe",
    "winlogon.exe",
    "explorer.exe",
    "easyanticheat",
    "eac",
    "beservice",
    "battleye",
    "vgk",
    "vgc",
    "faceit",
    "xigncode",
    "gameguard",
    "nprotect",
];

pub fn get_process_exe_name(pid: u32) -> Option<String> {
    unsafe {
        let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid).ok()?;
        let mut buf = [0u16; MAX_PATH as usize];
        let mut len = buf.len() as u32;
        let ok = QueryFullProcessImageNameW(
            h,
            PROCESS_NAME_FORMAT(0),
            windows::core::PWSTR(buf.as_mut_ptr()),
            &mut len,
        )
        .is_ok();
        let _ = CloseHandle(h);
        if !ok || len == 0 {
            return None;
        }
        let full = String::from_utf16_lossy(&buf[..len as usize]);
        Path::new(&full)
            .file_name()
            .and_then(|s| s.to_str())
            .map(|s| s.to_string())
    }
}

pub fn foreground_pid() -> u32 {
    unsafe {
        let hwnd = GetForegroundWindow();
        if hwnd.0.is_null() {
            return 0;
        }
        let mut pid = 0u32;
        GetWindowThreadProcessId(hwnd, Some(&mut pid));
        pid
    }
}

pub fn find_pid_by_exe_name(target: &str) -> Option<u32> {
    let needle = target.trim().to_ascii_lowercase();
    unsafe {
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0).ok()?;
        let mut pe = PROCESSENTRY32W {
            dwSize: std::mem::size_of::<PROCESSENTRY32W>() as u32,
            ..Default::default()
        };
        let mut found = None;
        if Process32FirstW(snap, &mut pe).is_ok() {
            loop {
                let end = pe.szExeFile.iter().position(|&c| c == 0).unwrap_or(pe.szExeFile.len());
                let name = String::from_utf16_lossy(&pe.szExeFile[..end]).to_ascii_lowercase();
                if name == needle || name.trim_end_matches(".exe") == needle.trim_end_matches(".exe") {
                    found = Some(pe.th32ProcessID);
                    break;
                }
                if Process32NextW(snap, &mut pe).is_err() {
                    break;
                }
            }
        }
        let _ = CloseHandle(snap);
        found
    }
}

pub fn is_blocked_target(exe_name: &str) -> bool {
    let low = exe_name.to_ascii_lowercase();
    BLOCKED_EXES.iter().any(|b| low.contains(b))
}

/// Injects `dll_path` into `pid` using standard `VirtualAllocEx` + `CreateRemoteThread(LoadLibraryW)`.
pub fn inject_dxgi_hook(pid: u32, dll_path: &Path) -> Result<(), String> {
    if pid == 0 || pid == std::process::id() {
        return Err("Refusing to inject into PID 0 or self".to_string());
    }
    if let Some(exe) = get_process_exe_name(pid) {
        if is_blocked_target(&exe) {
            return Err(format!(
                "Safety block: refusing to inject into protected/system process `{exe}`"
            ));
        }
    }
    let abs_dll = std::fs::canonicalize(dll_path)
        .map_err(|e| format!("Hook DLL not found {}: {e}", dll_path.display()))?;
    // Strip Windows verbatim prefix `\\?\` if present so LoadLibraryW resolves cleanly.
    let path_str = abs_dll.to_string_lossy();
    let clean_path = path_str.strip_prefix(r"\\?\").unwrap_or(&path_str);
    let mut wide: Vec<u16> = clean_path.encode_utf16().collect();
    wide.push(0);
    let byte_len = wide.len() * 2;

    unsafe {
        let access = PROCESS_CREATE_THREAD
            | PROCESS_QUERY_INFORMATION
            | PROCESS_VM_OPERATION
            | PROCESS_VM_WRITE
            | PROCESS_VM_READ;
        let proc_h = OpenProcess(access, false, pid)
            .map_err(|e| format!("OpenProcess(pid={pid}): {e}"))?;

        let remote_mem = VirtualAllocEx(proc_h, None, byte_len, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if remote_mem.is_null() {
            let _ = CloseHandle(proc_h);
            return Err("VirtualAllocEx failed".to_string());
        }

        let write_ok = WriteProcessMemory(
            proc_h,
            remote_mem,
            wide.as_ptr() as *const c_void,
            byte_len,
            None,
        );
        if write_ok.is_err() {
            let _ = VirtualFreeEx(proc_h, remote_mem, 0, MEM_RELEASE);
            let _ = CloseHandle(proc_h);
            return Err("WriteProcessMemory failed".to_string());
        }

        let k32 = GetModuleHandleA(s!("kernel32.dll"))
            .map_err(|e| format!("GetModuleHandleA(kernel32): {e}"))?;
        let load_lib = GetProcAddress(k32, s!("LoadLibraryW"))
            .ok_or_else(|| "GetProcAddress(LoadLibraryW) failed".to_string())?;
        let start_fn: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(load_lib);

        let thread_h = CreateRemoteThread(proc_h, None, 0, Some(start_fn), Some(remote_mem), 0, None);
        match thread_h {
            Ok(th) => {
                let _ = WaitForSingleObject(th, INFINITE);
                let _ = CloseHandle(th);
            }
            Err(e) => {
                let _ = VirtualFreeEx(proc_h, remote_mem, 0, MEM_RELEASE);
                let _ = CloseHandle(proc_h);
                return Err(format!("CreateRemoteThread failed: {e}"));
            }
        }

        let _ = VirtualFreeEx(proc_h, remote_mem, 0, MEM_RELEASE);
        let _ = CloseHandle(proc_h);
        Ok(())
    }
}
