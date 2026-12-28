//! Multi-provider Google Translate + MyMemory fallback over Windows WinHTTP.

use std::ffi::c_void;

use windows::core::{w, PCWSTR};
use windows::Win32::Networking::WinHttp::{
    WinHttpAddRequestHeaders, WinHttpCloseHandle, WinHttpConnect, WinHttpOpen, WinHttpOpenRequest,
    WinHttpQueryDataAvailable, WinHttpQueryHeaders, WinHttpReadData, WinHttpReceiveResponse,
    WinHttpSendRequest, WinHttpSetTimeouts, WINHTTP_ACCESS_TYPE,
    WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_ACCESS_TYPE_NO_PROXY, WINHTTP_ADDREQ_FLAG_ADD,
    WINHTTP_FLAG_SECURE, WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_QUERY_STATUS_CODE,
};

fn url_encode_utf8(input: &str) -> String {
    let mut out = String::with_capacity(input.len() * 2);
    for b in input.as_bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(*b as char)
            }
            b' ' => out.push_str("%20"),
            _ => {
                use std::fmt::Write;
                let _ = write!(&mut out, "%{b:02X}");
            }
        }
    }
    out
}

fn read_json_string_at(bytes: &[u8], idx: &mut usize) -> Option<String> {
    if *idx >= bytes.len() || bytes[*idx] != b'"' {
        return None;
    }
    *idx += 1;
    let mut s = String::new();
    while *idx < bytes.len() {
        let ch = bytes[*idx];
        *idx += 1;
        if ch == b'"' {
            return Some(s);
        }
        if ch == b'\\' && *idx < bytes.len() {
            let esc = bytes[*idx];
            *idx += 1;
            match esc {
                b'"' => s.push('"'),
                b'\\' => s.push('\\'),
                b'/' => s.push('/'),
                b'n' => s.push('\n'),
                b'r' => {}
                b't' => s.push('\t'),
                b'u' if *idx + 4 <= bytes.len() => {
                    if let Ok(hex_str) = std::str::from_utf8(&bytes[*idx..*idx + 4]) {
                        if let Ok(code) = u16::from_str_radix(hex_str, 16) {
                            *idx += 4;
                            if let Some(c) = char::from_u32(code as u32) {
                                s.push(c);
                            }
                        }
                    }
                }
                other => s.push(other as char),
            }
        } else {
            let start = *idx - 1;
            let mut end = *idx;
            while end < bytes.len() && (bytes[end] & 0xC0) == 0x80 {
                end += 1;
            }
            if let Ok(chunk) = std::str::from_utf8(&bytes[start..end]) {
                s.push_str(chunk);
            }
            *idx = end;
        }
    }
    None
}

/// Parses Google Translate `/translate_a/single` JSON `[[["translated","orig",...], ...], ...]`.
pub fn parse_google_gtx_json(raw: &str) -> Option<String> {
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    let skip_ws = |idx: &mut usize| {
        while *idx < bytes.len() && bytes[*idx].is_ascii_whitespace() {
            *idx += 1;
        }
    };

    skip_ws(&mut i);
    if bytes.get(i) != Some(&b'[') {
        return None;
    }
    i += 1;
    skip_ws(&mut i);
    if bytes.get(i) != Some(&b'[') {
        return None;
    }
    i += 1;

    let mut translated = String::new();
    while i < bytes.len() {
        skip_ws(&mut i);
        if bytes.get(i) == Some(&b']') {
            break;
        }
        if bytes.get(i) == Some(&b',') {
            i += 1;
            continue;
        }
        if bytes.get(i) != Some(&b'[') {
            break;
        }
        i += 1;
        skip_ws(&mut i);
        if let Some(seg) = read_json_string_at(bytes, &mut i) {
            translated.push_str(&seg);
        }
        let mut depth = 1i32;
        let mut in_str = false;
        while i < bytes.len() && depth > 0 {
            let b = bytes[i];
            i += 1;
            if in_str {
                if b == b'\\' {
                    i = (i + 1).min(bytes.len());
                } else if b == b'"' {
                    in_str = false;
                }
            } else {
                match b {
                    b'"' => in_str = true,
                    b'[' => depth += 1,
                    b']' => depth -= 1,
                    _ => {}
                }
            }
        }
    }

    if translated.is_empty() {
        None
    } else {
        Some(translated)
    }
}

/// Parses `clients5.google.com/translate_a/t` JSON `[["translated","lang"]]` or `["translated"]`.
pub fn parse_google_clients5_json(raw: &str) -> Option<String> {
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    if bytes.get(i) != Some(&b'[') {
        return None;
    }
    i += 1;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    if bytes.get(i) == Some(&b'[') {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
    }
    read_json_string_at(bytes, &mut i).filter(|s| !s.is_empty())
}

/// Parses `"translatedText":"..."` from MyMemory API JSON.
pub fn parse_mymemory_json(raw: &str) -> Option<String> {
    let key = "\"translatedText\":";
    let pos = raw.find(key)? + key.len();
    let bytes = raw.as_bytes();
    let mut i = pos;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    read_json_string_at(bytes, &mut i).filter(|s| !s.is_empty())
}

fn send_winhttp_get(host: &[u16], wide_path: &[u16], access_type: WINHTTP_ACCESS_TYPE) -> Result<String, String> {
    unsafe {
        let session = WinHttpOpen(
            w!("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"),
            access_type,
            PCWSTR::null(),
            PCWSTR::null(),
            0,
        );
        if session.is_null() {
            return Err("WinHttpOpen failed".to_string());
        }
        let _ = WinHttpSetTimeouts(session, 3000, 4000, 5000, 6000);

        let connect = WinHttpConnect(session, PCWSTR(host.as_ptr()), 443, 0);
        if connect.is_null() {
            let _ = WinHttpCloseHandle(session);
            return Err("WinHttpConnect failed".to_string());
        }
        let req = WinHttpOpenRequest(
            connect,
            w!("GET"),
            PCWSTR(wide_path.as_ptr()),
            PCWSTR::null(),
            PCWSTR::null(),
            std::ptr::null(),
            WINHTTP_FLAG_SECURE,
        );
        if req.is_null() {
            let _ = WinHttpCloseHandle(connect);
            let _ = WinHttpCloseHandle(session);
            return Err("WinHttpOpenRequest failed".to_string());
        }

        let headers = w!("Accept: application/json, text/plain, */*\r\nAccept-Language: ru-RU,ru;q=0.9,en-US;q=0.8\r\n");
        let _ = WinHttpAddRequestHeaders(
            req,
            headers.as_wide(),
            WINHTTP_ADDREQ_FLAG_ADD,
        );

        let res = (|| -> Result<String, String> {
            WinHttpSendRequest(req, None, None, 0, 0, 0)
                .map_err(|e| format!("WinHttpSendRequest: {e}"))?;
            WinHttpReceiveResponse(req, std::ptr::null_mut())
                .map_err(|e| format!("WinHttpReceiveResponse: {e}"))?;

            let mut status_code: u32 = 0;
            let mut status_sz: u32 = std::mem::size_of::<u32>() as u32;
            let _ = WinHttpQueryHeaders(
                req,
                WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                PCWSTR::null(),
                Some(&mut status_code as *mut u32 as *mut c_void),
                &mut status_sz,
                std::ptr::null_mut(),
            );

            let mut body = Vec::with_capacity(1024);
            loop {
                let mut avail = 0u32;
                WinHttpQueryDataAvailable(req, &mut avail)
                    .map_err(|e| format!("WinHttpQueryDataAvailable: {e}"))?;
                if avail == 0 {
                    break;
                }
                let old_len = body.len();
                body.resize(old_len + avail as usize, 0);
                let mut read = 0u32;
                WinHttpReadData(
                    req,
                    body.as_mut_ptr().add(old_len) as *mut c_void,
                    avail,
                    &mut read,
                )
                .map_err(|e| format!("WinHttpReadData: {e}"))?;
                body.truncate(old_len + read as usize);
            }

            let body_str = String::from_utf8_lossy(&body).to_string();
            if status_code != 0 && status_code != 200 {
                return Err(format!("HTTP {status_code}"));
            }
            Ok(body_str)
        })();

        let _ = WinHttpCloseHandle(req);
        let _ = WinHttpCloseHandle(connect);
        let _ = WinHttpCloseHandle(session);
        res
    }
}

fn fetch_with_proxy_fallback(host: &[u16], path: &str) -> Result<String, String> {
    let wide_path: Vec<u16> = path.encode_utf16().chain(std::iter::once(0)).collect();
    match send_winhttp_get(host, &wide_path, WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY) {
        Ok(body) => Ok(body),
        Err(err_auto) => send_winhttp_get(host, &wide_path, WINHTTP_ACCESS_TYPE_NO_PROXY)
            .map_err(|err_direct| format!("{err_auto} | direct: {err_direct}")),
    }
}

fn guess_src_lang_for_mymemory(text: &str, sl: &str, tl: &str) -> String {
    if !sl.eq_ignore_ascii_case("auto") {
        return sl.to_string();
    }
    let has_cyrillic = text.chars().any(|c| ('\u{0400}'..='\u{04FF}').contains(&c));
    if has_cyrillic && !tl.eq_ignore_ascii_case("ru") {
        "ru".to_string()
    } else if has_cyrillic {
        "ru".to_string()
    } else {
        "en".to_string()
    }
}

pub fn translate_google(text: &str, sl: &str, tl: &str) -> Result<String, String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(String::new());
    }

    let q_enc = url_encode_utf8(trimmed);
    let sl_enc = url_encode_utf8(sl);
    let tl_enc = url_encode_utf8(tl);

    // 1) Primary: translate.googleapis.com
    let host_gapi: Vec<u16> = "translate.googleapis.com\0".encode_utf16().collect();
    let path_gapi = format!("/translate_a/single?client=gtx&sl={sl_enc}&tl={tl_enc}&dt=t&q={q_enc}");
    if let Ok(body) = fetch_with_proxy_fallback(&host_gapi, &path_gapi) {
        if let Some(tr) = parse_google_gtx_json(&body) {
            return Ok(tr);
        }
    }

    // 2) Secondary: clients5.google.com
    let host_c5: Vec<u16> = "clients5.google.com\0".encode_utf16().collect();
    let path_c5 = format!("/translate_a/t?client=dict-chrome-ex&sl={sl_enc}&tl={tl_enc}&q={q_enc}");
    if let Ok(body) = fetch_with_proxy_fallback(&host_c5, &path_c5) {
        if let Some(tr) = parse_google_clients5_json(&body) {
            return Ok(tr);
        }
    }

    // 3) Tertiary: MyMemory public API (in case Google IP is 429'd)
    let eff_sl = guess_src_lang_for_mymemory(trimmed, sl, tl);
    let host_mm: Vec<u16> = "api.mymemory.translated.net\0".encode_utf16().collect();
    let path_mm = format!("/get?q={q_enc}&langpair={}|{}", url_encode_utf8(&eff_sl), tl_enc);
    match fetch_with_proxy_fallback(&host_mm, &path_mm) {
        Ok(body) => parse_mymemory_json(&body)
            .ok_or_else(|| format!("Unexpected MyMemory response: {}", &body[..body.len().min(180)])),
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_multi_sentence_google_gtx_json() {
        let sample = r#"[[["Привет, ", "Hello, ", null, null, 10],["мир!", "world!", null, null, 10]], null, "en"]"#;
        assert_eq!(parse_google_gtx_json(sample).as_deref(), Some("Привет, мир!"));
    }

    #[test]
    fn parses_clients5_and_mymemory_json() {
        assert_eq!(
            parse_google_clients5_json(r#"[["Привет, мир","en"]]"#).as_deref(),
            Some("Привет, мир")
        );
        assert_eq!(
            parse_mymemory_json(r#"{"responseData":{"translatedText":"\u041f\u0440\u0438\u0432\u0435\u0442"}}"#).as_deref(),
            Some("Привет")
        );
    }
}
