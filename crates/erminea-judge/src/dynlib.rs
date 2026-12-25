//! `dynlib`: Minimal pure-`std` dynamic library loader (`dlopen` on Unix, `LoadLibraryA` on Windows).
//! Replaces the `libloading` and `libc` crates for both CPU shared library and Vulkan loader access.

use std::ffi::{c_char, c_int, c_void, CString};
#[cfg(unix)]
use std::ffi::CStr;
use std::ffi::CStr as RawCStr;
use std::path::Path;

#[cfg(unix)]
const RTLD_NOW: c_int = 0x2;
#[cfg(all(unix, target_os = "macos"))]
const RTLD_LOCAL: c_int = 0x4;
#[cfg(all(unix, not(target_os = "macos")))]
const RTLD_LOCAL: c_int = 0x0;

#[cfg(unix)]
#[link(name = "dl")]
extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlerror() -> *const c_char;
}

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryA(lp_lib_file_name: *const c_char) -> *mut c_void;
    fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
    fn FreeLibrary(h_lib_module: *mut c_void) -> c_int;
    fn GetLastError() -> u32;
}

#[cfg(unix)]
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

    #[cfg(unix)]
    pub fn open_cstr(name: &RawCStr) -> Result<Self, String> {
        let handle = unsafe { dlopen(name.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        if handle.is_null() {
            Err(last_dlerror())
        } else {
            Ok(Self { handle })
        }
    }

    #[cfg(windows)]
    pub fn open_cstr(name: &RawCStr) -> Result<Self, String> {
        let handle = unsafe { LoadLibraryA(name.as_ptr()) };
        if handle.is_null() {
            Err(format!(
                "LoadLibraryA({name:?}) failed (error {})",
                unsafe { GetLastError() }
            ))
        } else {
            Ok(Self { handle })
        }
    }

    #[cfg(unix)]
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

    #[cfg(windows)]
    pub fn get_raw(&self, sym_name: &str) -> Result<*mut c_void, String> {
        let cstr = CString::new(sym_name)
            .map_err(|_| format!("symbol `{sym_name}` contains interior NUL"))?;
        let ptr = unsafe { GetProcAddress(self.handle, cstr.as_ptr()) };
        if ptr.is_null() {
            Err(format!(
                "GetProcAddress({sym_name}) failed (error {})",
                unsafe { GetLastError() }
            ))
        } else {
            Ok(ptr)
        }
    }
}

impl Drop for DynLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                #[cfg(unix)]
                let _ = dlclose(self.handle);
                #[cfg(windows)]
                let _ = FreeLibrary(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
    }
}
