use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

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
pub fn clang_available() -> bool {
    Command::new("clang")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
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
    let mut cc = Command::new("clang");
    cc.args(["-std=c11", "-Wall", "-Wextra", "-Werror"]);
    cc.args(extra_flags);
    for dir in include_dirs {
        cc.arg("-I").arg(dir);
    }
    cc.arg(c_path);
    for a in extra_args {
        cc.arg(a);
    }
    cc.arg("-o").arg(bin_path);
    let build = cc.output().expect("spawn clang");
    assert!(
        build.status.success(),
        "clang failed for {}:\n{}",
        c_path.display(),
        String::from_utf8_lossy(&build.stderr)
    );
    let mut run_cmd = Command::new(bin_path);
    for (k, v) in env_vars {
        run_cmd.env(k, v);
    }
    let out = run_cmd.output().expect("run compiled C binary");
    assert!(
        out.status.success(),
        "binary {} failed:\nstdout={}\nstderr={}",
        bin_path.display(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    out
}
