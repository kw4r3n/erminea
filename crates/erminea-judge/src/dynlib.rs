//! `dynlib`: Minimal pure-`std` POSIX `dlopen` / `dlsym` / `dlclose` RAII wrapper.
//! Replaces the `libloading` and `libc` crates for both CPU `.so` and `libvulkan.so.1` loading.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::Path;

const RTLD_NOW: c_int = 0x2;
#[cfg(target_os = "macos")]
const RTLD_LOCAL: c_int = 0x4;
#[cfg(not(target_os = "macos"))]
const RTLD_LOCAL: c_int = 0x0;

#[cfg(unix)]
#[link(name = "dl")]
extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlerror() -> *const c_char;
}

fn last_dlerror() -> String {
    unsafe {
        let p = dlerror();
        if p.is_null() {
            "unknown dlopen/dlsym error".to_string()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}

pub struct DynLib {
    handle: *mut c_void,
}

unsafe impl Send for DynLib {}
unsafe impl Sync for DynLib {}

impl DynLib {
    pub fn open_path(path: &Path) -> Result<Self, String> {
        let s = path.to_string_lossy();
        let cstr = CString::new(s.as_bytes())
            .map_err(|_| format!("library path `{path:?}` contains interior NUL"))?;
        Self::open_cstr(&cstr)
    }

    pub fn open_cstr(name: &CStr) -> Result<Self, String> {
        let handle = unsafe { dlopen(name.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        if handle.is_null() {
            Err(last_dlerror())
        } else {
            Ok(Self { handle })
        }
    }

    pub fn get_raw(&self, sym_name: &str) -> Result<*mut c_void, String> {
        let cstr = CString::new(sym_name)
            .map_err(|_| format!("symbol `{sym_name}` contains interior NUL"))?;
        unsafe {
            let _ = dlerror();
            let ptr = dlsym(self.handle, cstr.as_ptr());
            let err = dlerror();
            if !err.is_null() {
                return Err(CStr::from_ptr(err).to_string_lossy().into_owned());
            }
            if ptr.is_null() {
                return Err(format!("symbol `{sym_name}` resolved to NULL"));
            }
            Ok(ptr)
        }
    }
}

impl Drop for DynLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                let _ = dlclose(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
    }
}
