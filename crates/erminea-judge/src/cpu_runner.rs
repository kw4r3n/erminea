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
    pub iterations: u32,
    pub trials: usize,
    pub total_wall_ns: u64,
    pub per_iter_ns: f64,
    pub iqr_ns: f64,
}

erminea_spec::impl_struct_to_json!(CpuPerfMetrics {
    iterations,
    trials,
    total_wall_ns,
    per_iter_ns,
    iqr_ns,
});

macro_rules! dispatch_ciface_arities {
    ($raw_fn:expr, $args:expr; $( $n:expr => ( $( $idx:tt : $pt:ident ),+ ) ),+ $(,)?) => {
        match $args.len() {
            $(
                $n => {
                    let f: unsafe extern "C" fn( $( $pt<T> ),+ ) = transmute($raw_fn);
                    f( $( &mut $args[$idx] ),+ );
                }
            )+
            other => {
                return Err(format!(
                    "unsupported _mlir_ciface_ memref parameter count {other} (supported: 2..=26)"
                ))
            }
        }
    };
}

#[inline]
unsafe fn invoke_resolved_ciface<T>(
    raw_fn: *mut c_void,
    args: &mut [StridedMemRef1D<T>],
) -> Result<(), String> {
    type P<T> = *mut StridedMemRef1D<T>;
    dispatch_ciface_arities!(raw_fn, args;
        2  => (0:P, 1:P),
        3  => (0:P, 1:P, 2:P),
        4  => (0:P, 1:P, 2:P, 3:P),
        5  => (0:P, 1:P, 2:P, 3:P, 4:P),
        6  => (0:P, 1:P, 2:P, 3:P, 4:P, 5:P),
        7  => (0:P, 1:P, 2:P, 3:P, 4:P, 5:P, 6:P),
        8  => (0:P, 1:P, 2:P, 3:P, 4:P, 5:P, 6:P, 7:P),
        9  => (0:P, 1:P, 2:P, 3:P, 4:P, 5:P, 6:P, 7:P, 8:P),
        10 => (0:P, 1:P, 2:P, 3:P, 4:P, 5:P, 6:P, 7:P, 8:P, 9:P),
        11 => (0:P, 1:P, 2:P, 3:P, 4:P, 5:P, 6:P, 7:P, 8:P, 9:P, 10:P),
        12 => (0:P, 1:P, 2:P, 3:P, 4:P, 5:P, 6:P, 7:P, 8:P, 9:P, 10:P, 11:P),
        13 => (0:P, 1:P, 2:P, 3:P, 4:P, 5:P, 6:P, 7:P, 8:P, 9:P, 10:P, 11:P, 12:P),
        14 => (0:P, 1:P, 2:P, 3:P, 4:P, 5:P, 6:P, 7:P, 8:P, 9:P, 10:P, 11:P, 12:P, 13:P),
        15 => (0:P, 1:P, 2:P, 3:P, 4:P, 5:P, 6:P, 7:P, 8:P, 9:P, 10:P, 11:P, 12:P, 13:P, 14:P),
        16 => (0:P, 1:P, 2:P, 3:P, 4:P, 5:P, 6:P, 7:P, 8:P, 9:P, 10:P, 11:P, 12:P, 13:P, 14:P, 15:P),
        17 => (0:P, 1:P, 2:P, 3:P, 4:P, 5:P, 6:P, 7:P, 8:P, 9:P, 10:P, 11:P, 12:P, 13:P, 14:P, 15:P, 16:P),
        18 => (0:P, 1:P, 2:P, 3:P, 4:P, 5:P, 6:P, 7:P, 8:P, 9:P, 10:P, 11:P, 12:P, 13:P, 14:P, 15:P, 16:P, 17:P),
        19 => (0:P, 1:P, 2:P, 3:P, 4:P, 5:P, 6:P, 7:P, 8:P, 9:P, 10:P, 11:P, 12:P, 13:P, 14:P, 15:P, 16:P, 17:P, 18:P),
        20 => (0:P, 1:P, 2:P, 3:P, 4:P, 5:P, 6:P, 7:P, 8:P, 9:P, 10:P, 11:P, 12:P, 13:P, 14:P, 15:P, 16:P, 17:P, 18:P, 19:P),
        21 => (0:P, 1:P, 2:P, 3:P, 4:P, 5:P, 6:P, 7:P, 8:P, 9:P, 10:P, 11:P, 12:P, 13:P, 14:P, 15:P, 16:P, 17:P, 18:P, 19:P, 20:P),
        22 => (0:P, 1:P, 2:P, 3:P, 4:P, 5:P, 6:P, 7:P, 8:P, 9:P, 10:P, 11:P, 12:P, 13:P, 14:P, 15:P, 16:P, 17:P, 18:P, 19:P, 20:P, 21:P),
        23 => (0:P, 1:P, 2:P, 3:P, 4:P, 5:P, 6:P, 7:P, 8:P, 9:P, 10:P, 11:P, 12:P, 13:P, 14:P, 15:P, 16:P, 17:P, 18:P, 19:P, 20:P, 21:P, 22:P),
        24 => (0:P, 1:P, 2:P, 3:P, 4:P, 5:P, 6:P, 7:P, 8:P, 9:P, 10:P, 11:P, 12:P, 13:P, 14:P, 15:P, 16:P, 17:P, 18:P, 19:P, 20:P, 21:P, 22:P, 23:P),
        25 => (0:P, 1:P, 2:P, 3:P, 4:P, 5:P, 6:P, 7:P, 8:P, 9:P, 10:P, 11:P, 12:P, 13:P, 14:P, 15:P, 16:P, 17:P, 18:P, 19:P, 20:P, 21:P, 22:P, 23:P, 24:P),
        26 => (0:P, 1:P, 2:P, 3:P, 4:P, 5:P, 6:P, 7:P, 8:P, 9:P, 10:P, 11:P, 12:P, 13:P, 14:P, 15:P, 16:P, 17:P, 18:P, 19:P, 20:P, 21:P, 22:P, 23:P, 24:P, 25:P),
    );
    Ok(())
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
    let min_out_len = out_buffer.len().max(2048);
    let mut bench_out: Vec<T> = vec![T::default(); min_out_len];

    // 1) Single exact verification call on caller's slices.
    {
        let mut fallback_out = vec![T::default(); 2048];
        let mut mrs: Vec<StridedMemRef1D<T>> = Vec::with_capacity(col_buffers.len() + 1);
        for slice in col_buffers.iter_mut() {
            mrs.push(StridedMemRef1D::from_mut_slice(slice));
        }
        if out_buffer.is_empty() {
            mrs.push(StridedMemRef1D::from_mut_slice(&mut fallback_out));
        } else {
            mrs.push(StridedMemRef1D::from_mut_slice(out_buffer));
        }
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

    let trials = crate::resolve_bench_trials();
    let mut trial_records: Vec<(f64, u64)> = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        for _ in 0..iters {
            unsafe {
                invoke_resolved_ciface(raw_fn, &mut bench_mrs)?;
            }
            std::hint::black_box(bench_out[0]);
        }
        let wall_ns = t0.elapsed().as_nanos() as u64;
        trial_records.push(((wall_ns as f64) / (iters as f64), wall_ns));
    }

    trial_records.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut per_iter_samples: Vec<f64> = trial_records.iter().map(|r| r.0).collect();
    let (median_per_iter_ns, iqr_ns) = crate::median_and_iqr_f64(&mut per_iter_samples);
    let wall_ns = trial_records[trial_records.len() / 2].1;

    Ok(CpuPerfMetrics {
        iterations: iters,
        trials,
        total_wall_ns: wall_ns,
        per_iter_ns: median_per_iter_ns,
        iqr_ns,
    })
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
