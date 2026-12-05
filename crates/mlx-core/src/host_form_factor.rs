use std::sync::OnceLock;

use napi_derive::napi;

/// Whether this machine is a laptop or a desktop, for the UI's picture of it; `null` when it cannot tell
/// (every non-macOS host). A Mac is a laptop when it has an internal battery (`AppleSmartBattery`); a UPS is
/// not one. Read once per process.
#[napi(ts_return_type = "'laptop' | 'desktop' | null")]
pub fn host_form_factor() -> Option<&'static str> {
    static FORM_FACTOR: OnceLock<Option<&'static str>> = OnceLock::new();
    *FORM_FACTOR.get_or_init(detect)
}

#[cfg(target_os = "macos")]
fn detect() -> Option<&'static str> {
    use std::ffi::{c_char, c_void};

    #[link(name = "IOKit", kind = "framework")]
    unsafe extern "C" {
        fn IOServiceMatching(name: *const c_char) -> *mut c_void;
        fn IOServiceGetMatchingService(main_port: u32, matching: *const c_void) -> u32;
        fn IOObjectRelease(object: u32) -> i32;
    }

    // `kIOMainPortDefault`.
    const MAIN_PORT_DEFAULT: u32 = 0;

    // SAFETY: a NUL-terminated name; `IOServiceGetMatchingService` consumes the dictionary, so it is not released
    // here, and the service it returns is released once.
    unsafe {
        let matching = IOServiceMatching(c"AppleSmartBattery".as_ptr());
        if matching.is_null() {
            return None;
        }
        let service = IOServiceGetMatchingService(MAIN_PORT_DEFAULT, matching);
        if service == 0 {
            return Some("desktop");
        }
        IOObjectRelease(service);
        Some("laptop")
    }
}

#[cfg(not(target_os = "macos"))]
fn detect() -> Option<&'static str> {
    None
}

#[cfg(test)]
mod tests {
    use super::host_form_factor;

    #[test]
    fn answers_one_allowed_value_and_keeps_it() {
        let first = host_form_factor();
        if cfg!(target_os = "macos") {
            assert!(matches!(first, Some("laptop" | "desktop")), "{first:?}");
        } else {
            assert_eq!(first, None);
        }
        assert_eq!(host_form_factor(), first);
    }
}
