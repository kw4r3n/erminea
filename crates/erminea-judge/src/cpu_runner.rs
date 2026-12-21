#![allow(clippy::type_complexity)]
//! `cpu_runner`: Pure-`std` native `.so` `dlopen` execution via MLIR's `_mlir_ciface_` C ABI
//! (zero `libloading` or `libc` crate dependencies) paired with Linux `perf_event_open` PMU counters.

use crate::dynlib::DynLib;
use std::ffi::c_void;
use std::mem::transmute;
use std::path::Path;
use std::time::Instant;

/// MLIR `StridedMemRefType<T, 1>` layout matching `mlir/ExecutionEngine/CRunnerUtils.h`.
#[repr(C)]
pub struct StridedMemRef1D<T> {
    pub base_ptr: *mut T,
    pub data: *mut T,
    pub offset: i64,
    pub sizes: [i64; 1],
    pub strides: [i64; 1],
}

impl<T> StridedMemRef1D<T> {
    pub fn from_mut_slice(slice: &mut [T]) -> Self {
        let ptr = slice.as_mut_ptr();
        Self {
            base_ptr: ptr,
            data: ptr,
            offset: 0,
            sizes: [slice.len() as i64],
            strides: [1],
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CpuPerfMetrics {
    pub pmu_available: bool,
    pub iterations: u32,
    pub trials: usize,
    pub total_wall_ns: u64,
    pub per_iter_ns: f64,
    pub iqr_ns: f64,
    pub cpu_cycles: Option<u64>,
    pub instructions: Option<u64>,
    pub ipc: Option<f64>,
    pub cache_references: Option<u64>,
    pub cache_misses: Option<u64>,
    pub cache_miss_pct: Option<f64>,
    pub note: Option<String>,
}

erminea_spec::impl_struct_to_json!(CpuPerfMetrics {
    pmu_available,
    iterations,
    trials,
    total_wall_ns,
    per_iter_ns,
    iqr_ns,
    cpu_cycles,
    instructions,
    ipc,
    cache_references,
    cache_misses,
    cache_miss_pct,
    note,
});

#[inline]
unsafe fn invoke_resolved_ciface<T>(
    raw_fn: *mut c_void,
    args: &mut [StridedMemRef1D<T>],
) -> Result<(), String> {
    type P<T> = *mut StridedMemRef1D<T>;
    match args.len() {
        2 => {
            let f: unsafe extern "C" fn(P<T>, P<T>) = transmute(raw_fn);
            f(&mut args[0], &mut args[1]);
        }
        3 => {
            let f: unsafe extern "C" fn(P<T>, P<T>, P<T>) = transmute(raw_fn);
            f(&mut args[0], &mut args[1], &mut args[2]);
        }
        4 => {
            let f: unsafe extern "C" fn(P<T>, P<T>, P<T>, P<T>) = transmute(raw_fn);
            f(&mut args[0], &mut args[1], &mut args[2], &mut args[3]);
        }
        5 => {
            let f: unsafe extern "C" fn(P<T>, P<T>, P<T>, P<T>, P<T>) = transmute(raw_fn);
            f(
                &mut args[0],
                &mut args[1],
                &mut args[2],
                &mut args[3],
                &mut args[4],
            );
        }
        6 => {
            let f: unsafe extern "C" fn(P<T>, P<T>, P<T>, P<T>, P<T>, P<T>) = transmute(raw_fn);
            f(
                &mut args[0],
                &mut args[1],
                &mut args[2],
                &mut args[3],
                &mut args[4],
                &mut args[5],
            );
        }
        7 => {
            let f: unsafe extern "C" fn(P<T>, P<T>, P<T>, P<T>, P<T>, P<T>, P<T>) =
                transmute(raw_fn);
            f(
                &mut args[0],
                &mut args[1],
                &mut args[2],
                &mut args[3],
                &mut args[4],
                &mut args[5],
                &mut args[6],
            );
        }
        8 => {
            let f: unsafe extern "C" fn(P<T>, P<T>, P<T>, P<T>, P<T>, P<T>, P<T>, P<T>) =
                transmute(raw_fn);
            f(
                &mut args[0],
                &mut args[1],
                &mut args[2],
                &mut args[3],
                &mut args[4],
                &mut args[5],
                &mut args[6],
                &mut args[7],
            );
        }
        9 => {
            let f: unsafe extern "C" fn(P<T>, P<T>, P<T>, P<T>, P<T>, P<T>, P<T>, P<T>, P<T>) =
                transmute(raw_fn);
            f(
                &mut args[0],
                &mut args[1],
                &mut args[2],
                &mut args[3],
                &mut args[4],
                &mut args[5],
                &mut args[6],
                &mut args[7],
                &mut args[8],
            );
        }
        10 => {
            let f: unsafe extern "C" fn(
                P<T>,
                P<T>,
                P<T>,
                P<T>,
                P<T>,
                P<T>,
                P<T>,
                P<T>,
                P<T>,
                P<T>,
            ) = transmute(raw_fn);
            f(
                &mut args[0],
                &mut args[1],
                &mut args[2],
                &mut args[3],
                &mut args[4],
                &mut args[5],
                &mut args[6],
                &mut args[7],
                &mut args[8],
                &mut args[9],
            );
        }
        11 => {
            let f: unsafe extern "C" fn(
                P<T>,
                P<T>,
                P<T>,
                P<T>,
                P<T>,
                P<T>,
                P<T>,
                P<T>,
                P<T>,
                P<T>,
                P<T>,
            ) = transmute(raw_fn);
            f(
                &mut args[0],
                &mut args[1],
                &mut args[2],
                &mut args[3],
                &mut args[4],
                &mut args[5],
                &mut args[6],
                &mut args[7],
                &mut args[8],
                &mut args[9],
                &mut args[10],
            );
        }
        12 => {
            let f: unsafe extern "C" fn(
                P<T>,
                P<T>,
                P<T>,
                P<T>,
                P<T>,
                P<T>,
                P<T>,
                P<T>,
                P<T>,
                P<T>,
                P<T>,
                P<T>,
            ) = transmute(raw_fn);
            f(
                &mut args[0],
                &mut args[1],
                &mut args[2],
                &mut args[3],
                &mut args[4],
                &mut args[5],
                &mut args[6],
                &mut args[7],
                &mut args[8],
                &mut args[9],
                &mut args[10],
                &mut args[11],
            );
        }
        13 => {
            let f: unsafe extern "C" fn(
                P<T>, P<T>, P<T>, P<T>, P<T>, P<T>, P<T>, P<T>, P<T>, P<T>, P<T>, P<T>, P<T>,
            ) = transmute(raw_fn);
            f(
                &mut args[0], &mut args[1], &mut args[2], &mut args[3], &mut args[4], &mut args[5],
                &mut args[6], &mut args[7], &mut args[8], &mut args[9], &mut args[10],
                &mut args[11], &mut args[12],
            );
        }
        14 => {
            let f: unsafe extern "C" fn(
                P<T>, P<T>, P<T>, P<T>, P<T>, P<T>, P<T>, P<T>, P<T>, P<T>, P<T>, P<T>, P<T>, P<T>,
            ) = transmute(raw_fn);
            f(
                &mut args[0], &mut args[1], &mut args[2], &mut args[3], &mut args[4], &mut args[5],
                &mut args[6], &mut args[7], &mut args[8], &mut args[9], &mut args[10],
                &mut args[11], &mut args[12], &mut args[13],
            );
        }
        15 => {
            let f: unsafe extern "C" fn(
                P<T>, P<T>, P<T>, P<T>, P<T>, P<T>, P<T>, P<T>, P<T>, P<T>, P<T>, P<T>, P<T>, P<T>,
                P<T>,
            ) = transmute(raw_fn);
            f(
                &mut args[0], &mut args[1], &mut args[2], &mut args[3], &mut args[4], &mut args[5],
                &mut args[6], &mut args[7], &mut args[8], &mut args[9], &mut args[10],
                &mut args[11], &mut args[12], &mut args[13], &mut args[14],
            );
        }
        16 => {
            let f: unsafe extern "C" fn(
                P<T>, P<T>, P<T>, P<T>, P<T>, P<T>, P<T>, P<T>, P<T>, P<T>, P<T>, P<T>, P<T>, P<T>,
                P<T>, P<T>,
            ) = transmute(raw_fn);
            f(
                &mut args[0], &mut args[1], &mut args[2], &mut args[3], &mut args[4], &mut args[5],
                &mut args[6], &mut args[7], &mut args[8], &mut args[9], &mut args[10],
                &mut args[11], &mut args[12], &mut args[13], &mut args[14], &mut args[15],
            );
        }
        other => {
            return Err(format!(
                "unsupported _mlir_ciface_ memref parameter count {other} (supported: 2..=16)"
            ))
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
mod linux_pmu {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    mod inner {
        use std::ffi::{c_int, c_long, c_ulong, c_void};
        use std::mem::size_of;

        #[cfg(target_arch = "x86_64")]
        const SYS_PERF_EVENT_OPEN: c_long = 298;
        #[cfg(target_arch = "aarch64")]
        const SYS_PERF_EVENT_OPEN: c_long = 241;

        const PERF_TYPE_HARDWARE: u32 = 0;
        const PERF_COUNT_HW_CPU_CYCLES: u64 = 0;
        const PERF_COUNT_HW_INSTRUCTIONS: u64 = 1;
        const PERF_COUNT_HW_CACHE_REFERENCES: u64 = 2;
        const PERF_COUNT_HW_CACHE_MISSES: u64 = 3;

        const PERF_EVENT_IOC_ENABLE: c_ulong = 0x2400;
        const PERF_EVENT_IOC_DISABLE: c_ulong = 0x2401;
        const PERF_EVENT_IOC_RESET: c_ulong = 0x2403;
        const PERF_IOC_FLAG_GROUP: c_ulong = 1;

        const FLAGS_LEADER_USER_ONLY: u64 = (1 << 0) | (1 << 5) | (1 << 6);
        const FLAGS_FOLLOWER_USER_ONLY: u64 = (1 << 5) | (1 << 6);

        extern "C" {
            fn syscall(num: c_long, ...) -> c_long;
            fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
            fn read(fd: c_int, buf: *mut c_void, count: usize) -> isize;
            fn close(fd: c_int) -> c_int;
        }

        #[repr(C)]
        struct PerfEventAttr {
            type_: u32,
            size: u32,
            config: u64,
            sample_period_or_freq: u64,
            sample_type: u64,
            read_format: u64,
            flags: u64,
            wakeup_events_or_watermark: u32,
            bp_type: u32,
            bp_addr_or_config1: u64,
            bp_len_or_config2: u64,
            branch_sample_type: u64,
            sample_regs_user: u64,
            sample_stack_user: u32,
            clockid: i32,
            sample_regs_intr: u64,
            aux_watermark: u32,
            sample_max_stack: u16,
            reserved_2: u16,
            aux_sample_size: u32,
            reserved_3: u32,
            sig_data: u64,
            config3: u64,
        }

        pub struct PmuGroup {
            fds: [c_int; 4],
        }

        impl PmuGroup {
            pub fn try_open() -> Result<Self, String> {
                let configs = [
                    PERF_COUNT_HW_CPU_CYCLES,
                    PERF_COUNT_HW_INSTRUCTIONS,
                    PERF_COUNT_HW_CACHE_REFERENCES,
                    PERF_COUNT_HW_CACHE_MISSES,
                ];
                let mut fds = [-1 as c_int; 4];

                for (idx, &cfg) in configs.iter().enumerate() {
                    let is_leader = idx == 0;
                    let attr = PerfEventAttr {
                        type_: PERF_TYPE_HARDWARE,
                        size: size_of::<PerfEventAttr>() as u32,
                        config: cfg,
                        sample_period_or_freq: 0,
                        sample_type: 0,
                        read_format: 0,
                        flags: if is_leader {
                            FLAGS_LEADER_USER_ONLY
                        } else {
                            FLAGS_FOLLOWER_USER_ONLY
                        },
                        wakeup_events_or_watermark: 0,
                        bp_type: 0,
                        bp_addr_or_config1: 0,
                        bp_len_or_config2: 0,
                        branch_sample_type: 0,
                        sample_regs_user: 0,
                        sample_stack_user: 0,
                        clockid: 0,
                        sample_regs_intr: 0,
                        aux_watermark: 0,
                        sample_max_stack: 0,
                        reserved_2: 0,
                        aux_sample_size: 0,
                        reserved_3: 0,
                        sig_data: 0,
                        config3: 0,
                    };

                    let group_fd = if is_leader { -1 } else { fds[0] };
                    let fd = unsafe {
                        syscall(
                            SYS_PERF_EVENT_OPEN,
                            &attr as *const PerfEventAttr,
                            0 as c_int,
                            -1 as c_int,
                            group_fd,
                            0 as c_ulong,
                        ) as c_int
                    };

                    if fd < 0 {
                        let err = std::io::Error::last_os_error();
                        for &opened in &fds[..idx] {
                            if opened >= 0 {
                                unsafe {
                                    let _ = close(opened);
                                }
                            }
                        }
                        return Err(format!(
                            "perf_event_open unavailable ({err}); run `sudo sysctl -w kernel.perf_event_paranoid=2` for hardware PMU counters"
                        ));
                    }
                    fds[idx] = fd;
                }

                Ok(Self { fds })
            }

            pub fn reset_and_enable(&self) {
                unsafe {
                    let _ = ioctl(self.fds[0], PERF_EVENT_IOC_RESET, PERF_IOC_FLAG_GROUP);
                    let _ = ioctl(self.fds[0], PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP);
                }
            }

            pub fn disable_and_read(&self) -> [u64; 4] {
                unsafe {
                    let _ = ioctl(self.fds[0], PERF_EVENT_IOC_DISABLE, PERF_IOC_FLAG_GROUP);
                }
                let mut vals = [0u64; 4];
                for (i, &fd) in self.fds.iter().enumerate() {
                    let mut v = 0u64;
                    let n = unsafe {
                        read(fd, (&mut v as *mut u64).cast::<c_void>(), size_of::<u64>())
                    };
                    if n == size_of::<u64>() as isize {
                        vals[i] = v;
                    }
                }
                vals
            }
        }

        impl Drop for PmuGroup {
            fn drop(&mut self) {
                for &fd in &self.fds {
                    if fd >= 0 {
                        unsafe {
                            let _ = close(fd);
                        }
                    }
                }
            }
        }
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    pub use inner::PmuGroup;

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    pub struct PmuGroup;

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    impl PmuGroup {
        pub fn try_open() -> Result<Self, String> {
            Err("perf_event_open syscall number is not defined for this Linux architecture".to_string())
        }

        pub fn reset_and_enable(&self) {}

        pub fn disable_and_read(&self) -> [u64; 4] {
            [0; 4]
        }
    }
}

fn run_dynamic_cpu_typed_so<T: Copy + Default>(
    so_path: &Path,
    entry_symbol: &str,
    col_buffers: &mut [&mut [T]],
    out_buffer: &mut [T],
    iterations: u32,
) -> Result<CpuPerfMetrics, String> {
    let ciface_name = format!("_mlir_ciface_{entry_symbol}");
    let lib =
        DynLib::open_path(so_path).map_err(|e| format!("dlopen({so_path:?}) failed: {e}"))?;
    let raw_fn = lib
        .get_raw(&ciface_name)
        .map_err(|e| format!("dlsym({ciface_name}) failed: {e}"))?;

    let mut bench_cols: Vec<Vec<T>> = col_buffers.iter().map(|s| s.to_vec()).collect();
    let mut bench_out: Vec<T> = vec![T::default(); out_buffer.len().max(1)];

    // 1) Single exact verification call on caller's slices.
    {
        let mut mrs: Vec<StridedMemRef1D<T>> = Vec::with_capacity(col_buffers.len() + 1);
        for slice in col_buffers.iter_mut() {
            mrs.push(StridedMemRef1D::from_mut_slice(slice));
        }
        mrs.push(StridedMemRef1D::from_mut_slice(out_buffer));
        unsafe {
            invoke_resolved_ciface(raw_fn, &mut mrs)?;
        }
    }

    // 2) Proportional warmup + hot hardware PMU benchmark loop.
    let iters = iterations.max(1);
    let warmup_iters = iters.clamp(2, 16);
    let mut bench_mrs: Vec<StridedMemRef1D<T>> = Vec::with_capacity(bench_cols.len() + 1);
    for vec_buf in &mut bench_cols {
        bench_mrs.push(StridedMemRef1D::from_mut_slice(vec_buf.as_mut_slice()));
    }
    bench_mrs.push(StridedMemRef1D::from_mut_slice(bench_out.as_mut_slice()));

    for _ in 0..warmup_iters {
        unsafe {
            invoke_resolved_ciface(raw_fn, &mut bench_mrs)?;
        }
    }

    #[cfg(target_os = "linux")]
    let pmu_opt = linux_pmu::PmuGroup::try_open();

    let trials = crate::resolve_bench_trials();
    let mut trial_records: Vec<(f64, u64, Option<[u64; 4]>)> = Vec::with_capacity(trials);
    for _ in 0..trials {
        #[cfg(target_os = "linux")]
        if let Ok(ref pmu) = pmu_opt {
            pmu.reset_and_enable();
        }

        let t0 = Instant::now();
        for _ in 0..iters {
            unsafe {
                invoke_resolved_ciface(raw_fn, &mut bench_mrs)?;
            }
            std::hint::black_box(bench_out[0]);
        }
        let wall_ns = t0.elapsed().as_nanos() as u64;
        #[cfg(target_os = "linux")]
        let pmu_vals = pmu_opt.as_ref().ok().map(|pmu| pmu.disable_and_read());
        #[cfg(not(target_os = "linux"))]
        let pmu_vals: Option<[u64; 4]> = None;

        trial_records.push(((wall_ns as f64) / (iters as f64), wall_ns, pmu_vals));
    }

    trial_records.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut per_iter_samples: Vec<f64> = trial_records.iter().map(|r| r.0).collect();
    let (median_per_iter_ns, iqr_ns) = crate::median_and_iqr_f64(&mut per_iter_samples);
    let mid_rec = &trial_records[trial_records.len() / 2];
    let wall_ns = mid_rec.1;

    #[cfg(target_os = "linux")]
    let metrics = match (pmu_opt, mid_rec.2) {
        (Ok(_), Some([cycles, instrs, cache_refs, cache_misses])) => {
            let ipc = if cycles > 0 {
                Some((instrs as f64) / (cycles as f64))
            } else {
                None
            };
            let cache_miss_pct = if cache_refs > 0 {
                Some(((cache_misses as f64) / (cache_refs as f64)) * 100.0)
            } else {
                Some(0.0)
            };
            CpuPerfMetrics {
                pmu_available: true,
                iterations: iters,
                trials,
                total_wall_ns: wall_ns,
                per_iter_ns: median_per_iter_ns,
                iqr_ns,
                cpu_cycles: Some(cycles),
                instructions: Some(instrs),
                ipc,
                cache_references: Some(cache_refs),
                cache_misses: Some(cache_misses),
                cache_miss_pct,
                note: None,
            }
        }
        (Err(note), _) => CpuPerfMetrics {
            pmu_available: false,
            iterations: iters,
            trials,
            total_wall_ns: wall_ns,
            per_iter_ns: median_per_iter_ns,
            iqr_ns,
            cpu_cycles: None,
            instructions: None,
            ipc: None,
            cache_references: None,
            cache_misses: None,
            cache_miss_pct: None,
            note: Some(note),
        },
        (Ok(_), None) => CpuPerfMetrics {
            pmu_available: false,
            iterations: iters,
            trials,
            total_wall_ns: wall_ns,
            per_iter_ns: median_per_iter_ns,
            iqr_ns,
            cpu_cycles: None,
            instructions: None,
            ipc: None,
            cache_references: None,
            cache_misses: None,
            cache_miss_pct: None,
            note: Some("PMU sample missing for median trial".to_string()),
        },
    };

    #[cfg(not(target_os = "linux"))]
    let metrics = CpuPerfMetrics {
        pmu_available: false,
        iterations: iters,
        trials,
        total_wall_ns: wall_ns,
        per_iter_ns: median_per_iter_ns,
        iqr_ns,
        cpu_cycles: None,
        instructions: None,
        ipc: None,
        cache_references: None,
        cache_misses: None,
        cache_miss_pct: None,
        note: Some("Linux perf_event_open is only supported on target_os = linux".to_string()),
    };

    Ok(metrics)
}

/// Generic mixed-type (`f32` / `i32` / `u32`) 32-bit raw-word CPU `.so` executor.
pub fn run_dynamic_cpu_words_kernel_so(
    so_path: &Path,
    entry_symbol: &str,
    col_word_buffers: &mut [&mut [u32]],
    out_buffer: &mut [f32],
    iterations: u32,
) -> Result<CpuPerfMetrics, String> {
    let mut out_words: Vec<u32> = out_buffer.iter().map(|v| v.to_bits()).collect();
    let metrics = run_dynamic_cpu_typed_so(
        so_path,
        entry_symbol,
        col_word_buffers,
        out_words.as_mut_slice(),
        iterations,
    )?;
    for (dst, &w) in out_buffer.iter_mut().zip(&out_words) {
        *dst = f32::from_bits(w);
    }
    Ok(metrics)
}

/// Generic `f32`-only multi-buffer CPU `.so` executor.
pub fn run_dynamic_cpu_kernel_so(
    so_path: &Path,
    entry_symbol: &str,
    col_buffers: &mut [&mut [f32]],
    out_buffer: &mut [f32],
    iterations: u32,
) -> Result<CpuPerfMetrics, String> {
    run_dynamic_cpu_typed_so(so_path, entry_symbol, col_buffers, out_buffer, iterations)
}

/// Convenience wrapper for the 4-column Phase 1 step benchmark.
#[allow(clippy::too_many_arguments)]
pub fn run_cpu_step_so(
    so_path: &Path,
    kernel_name: &str,
    phase: &mut [f32],
    inc: &[f32],
    env_buf: &mut [f32],
    decay: &[f32],
    iterations: u32,
) -> Result<(f32, CpuPerfMetrics), String> {
    let mut inc_buf = inc.to_vec();
    let mut dec_buf = decay.to_vec();
    let mut out = [0.0f32; 1];
    let mut cols: [&mut [f32]; 4] = [
        phase,
        inc_buf.as_mut_slice(),
        env_buf,
        dec_buf.as_mut_slice(),
    ];
    let metrics = run_dynamic_cpu_kernel_so(so_path, kernel_name, &mut cols, &mut out, iterations)?;
    Ok((out[0], metrics))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strided_memref_1d_matches_mlir_c_abi_fields() {
        let mut buf = [1.0f32, 2.0, 3.0, 4.0];
        let mr = StridedMemRef1D::from_mut_slice(&mut buf);
        assert_eq!(mr.offset, 0);
        assert_eq!(mr.sizes, [4]);
        assert_eq!(mr.strides, [1]);
        assert_eq!(mr.base_ptr, mr.data);
    }
}
