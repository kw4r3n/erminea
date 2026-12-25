#[cfg(windows)]
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(windows)]
use std::sync::Mutex;
use std::sync::OnceLock;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[allow(dead_code)]
pub struct TempDir {
    path: PathBuf,
}

#[allow(dead_code)]
impl TempDir {
    pub fn new(prefix: &str) -> Self {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("{prefix}_{}_{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[allow(dead_code)]
pub fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

#[allow(dead_code)]
pub fn erminea_bin() -> &'static str {
    env!("CARGO_BIN_EXE_erminea")
}

#[allow(dead_code)]
pub fn exe_path(dir: &Path, stem: &str) -> PathBuf {
    let suffix = std::env::consts::EXE_SUFFIX;
    if !suffix.is_empty() && !stem.ends_with(suffix) {
        dir.join(format!("{stem}{suffix}"))
    } else {
        dir.join(stem)
    }
}

#[allow(dead_code)]
pub fn json_path(p: &Path) -> String {
    p.to_string_lossy().replace('\\', "/")
}

#[allow(dead_code)]
pub fn clang_available() -> bool {
    Command::new("clang")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

#[allow(dead_code)]
pub fn clang_supports_wasm32() -> bool {
    static SUPPORTED: OnceLock<bool> = OnceLock::new();
    *SUPPORTED.get_or_init(|| {
        let tmp = TempDir::new("erminea_wasm32_probe");
        let src = tmp.path().join("probe.c");
        let out = tmp.path().join("probe.wasm");
        if fs::write(&src, "int f(int x) { return x + 1; }\n").is_err() {
            return false;
        }
        Command::new("clang")
            .args([
                "--target=wasm32-unknown-unknown",
                "-O2",
                "-nostdlib",
                "-Wl,--no-entry",
                "-Wl,--export-all",
            ])
            .arg(&src)
            .arg("-o")
            .arg(&out)
            .output()
            .map(|o| o.status.success() && out.is_file())
            .unwrap_or(false)
    })
}

#[cfg(windows)]
fn compiler_supports_sanitizer_flag(compiler: &str, flag: &str) -> bool {
    static CACHE: OnceLock<Mutex<HashMap<(String, String), bool>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (compiler.to_string(), flag.to_string());
    if let Some(&ok) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return ok;
    }
    let tmp = TempDir::new("erminea_san_probe");
    let src = tmp.path().join(if compiler.contains("++") {
        "probe.cpp"
    } else {
        "probe.c"
    });
    let bin = exe_path(tmp.path(), "probe");
    let ok = fs::write(
        &src,
        "int main(int argc, char **argv) { (void)argv; int x = argc + 1; return x > 0 ? 0 : 1; }\n",
    )
    .is_ok()
        && Command::new(compiler)
            .args([
                "-O0",
                "-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH",
                flag,
                "-fno-sanitize-recover=all",
            ])
            .arg(&src)
            .arg("-o")
            .arg(&bin)
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
        && Command::new(&bin)
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
    cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key, ok);
    ok
}

#[allow(dead_code)]
pub fn filter_cc_flags<'a>(compiler: &str, flags: &[&'a str]) -> Vec<&'a str> {
    #[cfg(not(windows))]
    {
        let _ = compiler;
        flags.to_vec()
    }
    #[cfg(windows)]
    {
        let san_ok = flags
            .iter()
            .filter(|f| f.starts_with("-fsanitize="))
            .all(|f| compiler_supports_sanitizer_flag(compiler, f));
        let mut out: Vec<&'a str> = flags
            .iter()
            .copied()
            .filter(|f| {
                if matches!(*f, "-lm" | "-ldl") {
                    return false;
                }
                if !san_ok
                    && (f.starts_with("-fsanitize=") || *f == "-fno-sanitize-recover=all")
                {
                    return false;
                }
                true
            })
            .collect();
        out.push("-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH");
        out
    }
}

#[allow(dead_code)]
pub fn compile_and_run_c(
    c_path: &Path,
    bin_path: &Path,
    include_dirs: &[&Path],
    extra_flags: &[&str],
    extra_args: &[&Path],
    env_vars: &[(&str, &str)],
) -> std::process::Output {
    let suffix = std::env::consts::EXE_SUFFIX;
    let out_bin = if !suffix.is_empty()
        && !bin_path
            .to_string_lossy()
            .to_ascii_lowercase()
            .ends_with(suffix)
    {
        PathBuf::from(format!("{}{}", bin_path.to_string_lossy(), suffix))
    } else {
        bin_path.to_path_buf()
    };
    let mut cc = Command::new("clang");
    cc.args(["-std=c11", "-Wall", "-Wextra", "-Werror"]);
    cc.args(filter_cc_flags("clang", extra_flags));
    for dir in include_dirs {
        cc.arg("-I").arg(dir);
    }
    cc.arg(c_path);
    for a in extra_args {
        cc.arg(a);
    }
    cc.arg("-o").arg(&out_bin);
    let build = cc.output().expect("spawn clang");
    assert!(
        build.status.success(),
        "clang failed for {}:\n{}",
        c_path.display(),
        String::from_utf8_lossy(&build.stderr)
    );
    let mut run_cmd = Command::new(&out_bin);
    for (k, v) in env_vars {
        run_cmd.env(k, v);
    }
    let out = run_cmd.output().expect("run compiled C binary");
    assert!(
        out.status.success(),
        "binary {} failed:\nstdout={}\nstderr={}",
        out_bin.display(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    out
}
