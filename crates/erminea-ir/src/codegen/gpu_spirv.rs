use super::*;

pub(super) fn choose_sram_step_batch(tile_steps: usize, wg_size: usize, num_reduces: usize) -> usize {
    let wg_stride = wg_size + 1;
    let k = num_reduces.max(1);
    let max_batch = (3968usize / (k * wg_stride).max(1)).max(1);
    let mut b = tile_steps.min(max_batch);
    while b > 1 && !tile_steps.is_multiple_of(b) {
        b -= 1;
    }
    b.max(1)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_gpu_vgpr_tiled_sram_reduce_plan(
    entry_sym: &str,
    cap: usize,
    wg_size: usize,
    num_wgs: usize,
    tile_steps: usize,
    dynamic_capacity: bool,
    hot_cols: &[HotColPlan],
    params: &[ParamSpec],
    lowered_reduces: &[(ReduceOp, LoweredExpr)],
    lowered_updates: &[(String, LoweredExpr)],
) -> Result<String, String> {
    let meta_len = 1 + params.len();
    let k_red = lowered_reduces.len();
    let out_stride = k_red.max(1);
    let out_elems = tile_steps.saturating_mul(out_stride).saturating_mul(num_wgs);
    let col_dim = if dynamic_capacity { "?".to_string() } else { cap.to_string() };
    let out_dim = if dynamic_capacity { "?".to_string() } else { out_elems.to_string() };
    let wg_stride = wg_size + 1;
    let batch_steps = choose_sram_step_batch(tile_steps, wg_size, k_red);
    let batch_sram_elems = batch_steps * wg_stride;
    let sram_elems = out_stride * batch_sram_elems;
    let ident_f = lowered_reduces
        .first()
        .map(|(op, _)| op.identity_f32())
        .unwrap_or(0.0);

    let mut out = String::new();
    let _ = writeln!(out, "module attributes {{");
    let _ = writeln!(out, "  gpu.container_module,");
    let _ = writeln!(
        out,
        "  spirv.target_env = #spirv.target_env<#spirv.vce<v1.3, [Shader], [SPV_KHR_storage_buffer_storage_class]>, #spirv.resource_limits<>>"
    );
    let _ = writeln!(out, "}} {{");
    let _ = writeln!(out, "  gpu.module @kernels {{");
    let _ = writeln!(out, "    gpu.func @{entry_sym}(");

    for (b_idx, col) in hot_cols.iter().enumerate() {
        let elem = col.ir_ty.mlir_storage_scalar();
        let _ = writeln!(
            out,
            "      %col_{}: memref<{col_dim}x{elem}, #spirv.storage_class<StorageBuffer>> {{spirv.interface_var_abi = #spirv.interface_var_abi<(0, {b_idx})>}},",
            col.name
        );
    }
    let out_binding = hot_cols.len();
    if dynamic_capacity {
        let meta_binding = out_binding + 1;
        let _ = writeln!(
            out,
            "      %out: memref<{out_dim}xf32, #spirv.storage_class<StorageBuffer>> {{spirv.interface_var_abi = #spirv.interface_var_abi<(0, {out_binding})>}},"
        );
        let _ = writeln!(
            out,
            "      %meta: memref<{meta_len}xi32, #spirv.storage_class<StorageBuffer>> {{spirv.interface_var_abi = #spirv.interface_var_abi<(0, {meta_binding})>}}"
        );
    } else {
        let _ = writeln!(
            out,
            "      %out: memref<{out_dim}xf32, #spirv.storage_class<StorageBuffer>> {{spirv.interface_var_abi = #spirv.interface_var_abi<(0, {out_binding})>}}"
        );
    }
    let _ = writeln!(
        out,
        "    ) kernel attributes {{ spirv.entry_point_abi = #spirv.entry_point_abi<workgroup_size = [{wg_size}, 1, 1]> }} {{"
    );

    if k_red > 0 {
        let _ = writeln!(
            out,
            "      %wg_red = memref.alloc() : memref<{sram_elems}xf32, #spirv.storage_class<Workgroup>>"
        );
    }

    let _ = writeln!(out, "      %bx = gpu.block_id x");
    let _ = writeln!(out, "      %bd = gpu.block_dim x");
    let _ = writeln!(out, "      %tx = gpu.thread_id x");
    let _ = writeln!(out, "      %wb = arith.muli %bx, %bd : index");
    let _ = writeln!(out, "      %idx = arith.addi %wb, %tx : index");
    let _ = writeln!(out, "      %c0 = arith.constant 0 : index");
    let _ = writeln!(out, "      %c1 = arith.constant 1 : index");
    let _ = writeln!(out, "      %c_steps = arith.constant {tile_steps} : index");
    let _ = writeln!(out, "      %c_batch = arith.constant {batch_steps} : index");
    let _ = writeln!(out, "      %c_wg = arith.constant {wg_size} : index");
    let _ = writeln!(out, "      %c_wg_stride = arith.constant {wg_stride} : index");
    if dynamic_capacity {
        let _ = writeln!(out, "      %c_num_wgs = gpu.grid_dim x");
        let _ = writeln!(out, "      %cap_i32 = memref.load %meta[%c0] : memref<{meta_len}xi32, #spirv.storage_class<StorageBuffer>>");
        let _ = writeln!(out, "      %c_cap = arith.index_cast %cap_i32 : i32 to index");
    } else {
        let _ = writeln!(out, "      %c_num_wgs = arith.constant {num_wgs} : index");
        let _ = writeln!(out, "      %c_cap = arith.constant {cap} : index");
    }
    let _ = writeln!(
        out,
        "      %zero_f = arith.constant 0.000000000e+00 : f32"
    );
    let _ = writeln!(out, "      %zero_i = arith.constant 0 : i32");
    let _ = writeln!(out, "      %false_i1 = arith.constant false");
    if k_red <= 1 {
        let _ = writeln!(
            out,
            "      %ident_f = arith.constant {} : f32",
            fmt_mlir_f32(ident_f)
        );
    } else {
        let _ = writeln!(out, "      %c_k_red = arith.constant {k_red} : index");
        for (rk, (rop, _)) in lowered_reduces.iter().enumerate() {
            let _ = writeln!(
                out,
                "      %ident_f_{rk} = arith.constant {} : f32",
                fmt_mlir_f32(rop.identity_f32())
            );
            let _ = writeln!(
                out,
                "      %c_rbase_{rk} = arith.constant {} : index",
                rk * batch_sram_elems
            );
            let _ = writeln!(out, "      %c_rk_{rk} = arith.constant {rk} : index");
        }
    }
    let _ = writeln!(out, "      %c_cap_i32 = arith.index_cast %c_cap : index to i32");
    let _ = writeln!(out, "      %in_bounds = arith.cmpi ult, %idx, %c_cap : index");
    let mut scalar_param_env: HashMap<String, String> = HashMap::new();
    emit_gpu_params_prolog(&mut out, "      ", params, dynamic_capacity, meta_len, &mut scalar_param_env);

    let k_cols = hot_cols.len();
    let init_lhs = if k_cols == 1 {
        "%init_v".to_string()
    } else {
        format!("%init_v:{k_cols}")
    };
    let col_ty_list: Vec<&str> = hot_cols.iter().map(|c| c.ir_ty.mlir_scalar()).collect();
    let col_ty_joined = col_ty_list.join(", ");

    let _ = writeln!(
        out,
        "      {init_lhs} = scf.if %in_bounds -> ({col_ty_joined}) {{"
    );
    let mut ld_names = Vec::with_capacity(k_cols);
    for (i, col) in hot_cols.iter().enumerate() {
        let r = format!("%ld_{i}");
        let elem = col.ir_ty.mlir_storage_scalar();
        let _ = writeln!(
            out,
            "        {r} = memref.load %col_{}[%idx] : memref<{col_dim}x{elem}, #spirv.storage_class<StorageBuffer>>",
            col.name
        );
        if col.ir_ty == IrType::Bool {
            let b = format!("%ld_b_{i}");
            let _ = writeln!(out, "        {b} = arith.cmpi ne, {r}, %zero_i : i32");
            ld_names.push(b);
        } else {
            ld_names.push(r);
        }
    }
    let _ = writeln!(
        out,
        "        scf.yield {} : {col_ty_joined}",
        ld_names.join(", ")
    );
    let _ = writeln!(out, "      }} else {{");
    let zero_defaults: Vec<&str> = hot_cols
        .iter()
        .map(|c| match c.ir_ty {
            IrType::F32 => "%zero_f",
            IrType::Bool => "%false_i1",
            IrType::I32 | IrType::U32 => "%zero_i",
        })
        .collect();
    let _ = writeln!(
        out,
        "        scf.yield {} : {col_ty_joined}",
        zero_defaults.join(", ")
    );
    let _ = writeln!(out, "      }}");

    let init_reg_for = |col_idx: usize| -> String {
        if k_cols == 1 {
            "%init_v".to_string()
        } else {
            format!("%init_v#{col_idx}")
        }
    };

    let mut_indices: Vec<(usize, &HotColPlan)> = hot_cols
        .iter()
        .enumerate()
        .filter(|(_, c)| c.mutated)
        .collect();
    let m_cols = mut_indices.len();
    let mut_ty_joined: String = mut_indices
        .iter()
        .map(|(_, c)| c.ir_ty.mlir_scalar())
        .collect::<Vec<_>>()
        .join(", ");

    if m_cols == 0 {
        let _ = writeln!(
            out,
            "      scf.for %chunk_base = %c0 to %c_steps step %c_batch {{"
        );
        let _ = writeln!(
            out,
            "        scf.for %sub_s = %c0 to %c_batch step %c1 {{"
        );
    } else {
        let outer_lhs = if m_cols == 1 {
            "%final_v".to_string()
        } else {
            format!("%final_v:{m_cols}")
        };
        let outer_binds: Vec<String> = mut_indices
            .iter()
            .map(|(orig_i, c)| format!("%chk_{} = {}", c.name, init_reg_for(*orig_i)))
            .collect();
        let _ = writeln!(
            out,
            "      {outer_lhs} = scf.for %chunk_base = %c0 to %c_steps step %c_batch iter_args({}) -> ({mut_ty_joined}) {{",
            outer_binds.join(", ")
        );

        let inner_lhs = if m_cols == 1 {
            "%chunk_next".to_string()
        } else {
            format!("%chunk_next:{m_cols}")
        };
        let inner_binds: Vec<String> = mut_indices
            .iter()
            .map(|(_, c)| format!("%cur_{} = %chk_{}", c.name, c.name))
            .collect();
        let _ = writeln!(
            out,
            "        {inner_lhs} = scf.for %sub_s = %c0 to %c_batch step %c1 iter_args({}) -> ({mut_ty_joined}) {{",
            inner_binds.join(", ")
        );
    }

    let mut env: HashMap<String, String> = scalar_param_env;
    for (orig_i, col) in hot_cols.iter().enumerate() {
        if col.mutated {
            env.insert(col.name.clone(), format!("%cur_{}", col.name));
        } else {
            env.insert(col.name.clone(), init_reg_for(orig_i));
        }
    }

    let mut emitter = SsaEmitter::new_scalar("          ");
    emitter.set_memref_ctx(&col_dim, true);
    if k_red == 1 {
        let (_, red_expr) = &lowered_reduces[0];
        let sample_raw = emitter.emit_expr(red_expr, &env)?;
        let sample_masked = emitter.fresh("smask_");
        let s_row = emitter.fresh("srow_");
        let s_slot = emitter.fresh("sslot_");
        let _ = writeln!(
            emitter.buf,
            "          {sample_masked} = arith.select %in_bounds, {sample_raw}, %ident_f : f32"
        );
        let _ = writeln!(
            emitter.buf,
            "          {s_row} = arith.muli %sub_s, %c_wg_stride : index"
        );
        let _ = writeln!(
            emitter.buf,
            "          {s_slot} = arith.addi {s_row}, %tx : index"
        );
        let _ = writeln!(
            emitter.buf,
            "          memref.store {sample_masked}, %wg_red[{s_slot}] : memref<{sram_elems}xf32, #spirv.storage_class<Workgroup>>"
        );
    } else if k_red > 1 {
        let s_row = emitter.fresh("srow_");
        let s_tx = emitter.fresh("stx_");
        let mut raw_samples = Vec::with_capacity(k_red);
        for (_, red_expr) in lowered_reduces {
            raw_samples.push(emitter.emit_expr(red_expr, &env)?);
        }
        let _ = writeln!(
            emitter.buf,
            "          {s_row} = arith.muli %sub_s, %c_wg_stride : index"
        );
        let _ = writeln!(
            emitter.buf,
            "          {s_tx} = arith.addi {s_row}, %tx : index"
        );
        for (rk, sample_raw) in raw_samples.into_iter().enumerate() {
            let sample_masked = emitter.fresh(&format!("smask_{rk}_"));
            let s_slot = emitter.fresh(&format!("sslot_{rk}_"));
            let _ = writeln!(
                emitter.buf,
                "          {sample_masked} = arith.select %in_bounds, {sample_raw}, %ident_f_{rk} : f32"
            );
            let _ = writeln!(
                emitter.buf,
                "          {s_slot} = arith.addi %c_rbase_{rk}, {s_tx} : index"
            );
            let _ = writeln!(
                emitter.buf,
                "          memref.store {sample_masked}, %wg_red[{s_slot}] : memref<{sram_elems}xf32, #spirv.storage_class<Workgroup>>"
            );
        }
    }

    let mut next_regs: HashMap<String, String> = HashMap::new();
    for (u_col, u_expr) in lowered_updates {
        let r = emitter.emit_expr(u_expr, &env)?;
        next_regs.insert(u_col.clone(), r);
    }

    out.push_str(&emitter.buf);

    if m_cols > 0 {
        let inner_yields: Vec<String> = mut_indices
            .iter()
            .map(|(_, c)| next_regs[&c.name].clone())
            .collect();
        let _ = writeln!(
            out,
            "          scf.yield {} : {mut_ty_joined}",
            inner_yields.join(", ")
        );
    }
    let _ = writeln!(out, "        }}");

    if k_red == 1 {
        let (red_op, _) = &lowered_reduces[0];
        let _ = writeln!(out, "        gpu.barrier");
        let _ = writeln!(
            out,
            "        scf.for %rs = %tx to %c_batch step %c_wg {{"
        );
        let _ = writeln!(
            out,
            "          %r_base = arith.muli %rs, %c_wg_stride : index"
        );
        let _ = writeln!(
            out,
            "          %step_sum = scf.for %k = %c0 to %c_wg step %c1 iter_args(%acc = %ident_f) -> (f32) {{"
        );
        let _ = writeln!(
            out,
            "            %r_idx = arith.addi %r_base, %k : index"
        );
        let _ = writeln!(
            out,
            "            %r_val = memref.load %wg_red[%r_idx] : memref<{sram_elems}xf32, #spirv.storage_class<Workgroup>>"
        );
        emit_scalar_reduce_combine(
            &mut out,
            "            ",
            *red_op,
            "%acc",
            "%r_val",
            "%acc_n",
            "%acc_cmp",
        );
        let _ = writeln!(out, "            scf.yield %acc_n : f32");
        let _ = writeln!(out, "          }}");
        let _ = writeln!(
            out,
            "          %abs_s = arith.addi %chunk_base, %rs : index"
        );
        let _ = writeln!(
            out,
            "          %o_base = arith.muli %abs_s, %c_num_wgs : index"
        );
        let _ = writeln!(
            out,
            "          %o_idx = arith.addi %o_base, %bx : index"
        );
        let _ = writeln!(
            out,
            "          memref.store %step_sum, %out[%o_idx] : memref<{out_dim}xf32, #spirv.storage_class<StorageBuffer>>"
        );
        let _ = writeln!(out, "        }}");
        if batch_steps < tile_steps {
            let _ = writeln!(out, "        gpu.barrier");
        }
    } else if k_red > 1 {
        let _ = writeln!(out, "        gpu.barrier");
        let _ = writeln!(
            out,
            "        scf.for %rs = %tx to %c_batch step %c_wg {{"
        );
        let _ = writeln!(
            out,
            "          %r_base_sub = arith.muli %rs, %c_wg_stride : index"
        );
        let _ = writeln!(
            out,
            "          %abs_s = arith.addi %chunk_base, %rs : index"
        );
        let _ = writeln!(
            out,
            "          %abs_s_k = arith.muli %abs_s, %c_k_red : index"
        );
        for (rk, (red_op, _)) in lowered_reduces.iter().enumerate() {
            let _ = writeln!(
                out,
                "          %r_base_{rk} = arith.addi %c_rbase_{rk}, %r_base_sub : index"
            );
            let _ = writeln!(
                out,
                "          %step_sum_{rk} = scf.for %k = %c0 to %c_wg step %c1 iter_args(%acc_{rk} = %ident_f_{rk}) -> (f32) {{"
            );
            let _ = writeln!(
                out,
                "            %r_idx_{rk} = arith.addi %r_base_{rk}, %k : index"
            );
            let _ = writeln!(
                out,
                "            %r_val_{rk} = memref.load %wg_red[%r_idx_{rk}] : memref<{sram_elems}xf32, #spirv.storage_class<Workgroup>>"
            );
            emit_scalar_reduce_combine(
                &mut out,
                "            ",
                *red_op,
                &format!("%acc_{rk}"),
                &format!("%r_val_{rk}"),
                &format!("%acc_n_{rk}"),
                &format!("%acc_cmp_{rk}"),
            );
            let _ = writeln!(out, "            scf.yield %acc_n_{rk} : f32");
            let _ = writeln!(out, "          }}");
            let _ = writeln!(
                out,
                "          %o_slot_{rk} = arith.addi %abs_s_k, %c_rk_{rk} : index"
            );
            let _ = writeln!(
                out,
                "          %o_base_{rk} = arith.muli %o_slot_{rk}, %c_num_wgs : index"
            );
            let _ = writeln!(
                out,
                "          %o_idx_{rk} = arith.addi %o_base_{rk}, %bx : index"
            );
            let _ = writeln!(
                out,
                "          memref.store %step_sum_{rk}, %out[%o_idx_{rk}] : memref<{out_dim}xf32, #spirv.storage_class<StorageBuffer>>"
            );
        }
        let _ = writeln!(out, "        }}");
        if batch_steps < tile_steps {
            let _ = writeln!(out, "        gpu.barrier");
        }
    }

    if m_cols > 0 {
        let outer_yields: Vec<String> = (0..m_cols)
            .map(|j| {
                if m_cols == 1 {
                    "%chunk_next".to_string()
                } else {
                    format!("%chunk_next#{j}")
                }
            })
            .collect();
        let _ = writeln!(
            out,
            "        scf.yield {} : {mut_ty_joined}",
            outer_yields.join(", ")
        );
    }
    let _ = writeln!(out, "      }}");

    if m_cols > 0 {
        let _ = writeln!(out, "      scf.if %in_bounds {{");
        for (j, (_, col)) in mut_indices.iter().enumerate() {
            let final_reg = if m_cols == 1 {
                "%final_v".to_string()
            } else {
                format!("%final_v#{j}")
            };
            let elem = col.ir_ty.mlir_storage_scalar();
            let sreg = if col.ir_ty == IrType::Bool {
                let ext = format!("%final_ext_{}", col.name);
                let _ = writeln!(out, "        {ext} = arith.extui {final_reg} : i1 to i32");
                ext
            } else {
                final_reg
            };
            let _ = writeln!(
                out,
                "        memref.store {sreg}, %col_{}[%idx] : memref<{col_dim}x{elem}, #spirv.storage_class<StorageBuffer>>",
                col.name
            );
        }
        let _ = writeln!(out, "      }}");
    }

    if k_red > 0 {
        let _ = writeln!(
            out,
            "      memref.dealloc %wg_red : memref<{sram_elems}xf32, #spirv.storage_class<Workgroup>>"
        );
    }

    let _ = writeln!(out, "      gpu.return");
    let _ = writeln!(out, "    }}");
    let _ = writeln!(out, "  }}");
    let _ = writeln!(out, "}}");
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_gpu_hillis_steele_stages(
    out: &mut String,
    indent: &str,
    tag: &str,
    wg_size: usize,
    sram_elems: usize,
    wg_buf: &str,
    elem: &str,
    op: ReduceOp,
    ir_ty: IrType,
) -> bool {
    let mut src_second = false;
    let mut stride = 1usize;
    while stride < wg_size {
        let dst_second = !src_second;
        let src_idx = if src_second {
            let r = format!("%{tag}_sidx_{stride}");
            let _ = writeln!(out, "{indent}{r} = arith.addi %tx, %c_wg_stride : index");
            r
        } else {
            "%tx".to_string()
        };
        let dst_idx = if dst_second {
            let r = format!("%{tag}_didx_{stride}");
            let _ = writeln!(out, "{indent}{r} = arith.addi %tx, %c_wg_stride : index");
            r
        } else {
            "%tx".to_string()
        };
        let cur_r = format!("%{tag}_cur_{stride}");
        let has_l = format!("%{tag}_hl_{stride}");
        let merged = format!("%{tag}_mrg_{stride}");
        let _ = writeln!(
            out,
            "{indent}{cur_r} = memref.load {wg_buf}[{src_idx}] : memref<{sram_elems}x{elem}, #spirv.storage_class<Workgroup>>"
        );
        let _ = writeln!(
            out,
            "{indent}{has_l} = arith.cmpi uge, %tx, %c_st_{stride} : index"
        );
        let _ = writeln!(out, "{indent}{merged} = scf.if {has_l} -> ({elem}) {{");
        let l_idx = format!("%{tag}_lidx_{stride}");
        let l_val = format!("%{tag}_lval_{stride}");
        let comb = format!("%{tag}_cmb_{stride}");
        let cmp = format!("%{tag}_cmp_{stride}");
        let _ = writeln!(
            out,
            "{indent}  {l_idx} = arith.subi {src_idx}, %c_st_{stride} : index"
        );
        let _ = writeln!(
            out,
            "{indent}  {l_val} = memref.load {wg_buf}[{l_idx}] : memref<{sram_elems}x{elem}, #spirv.storage_class<Workgroup>>"
        );
        emit_typed_monoid_combine(
            out,
            &format!("{indent}  "),
            op,
            ir_ty,
            &l_val,
            &cur_r,
            &comb,
            &cmp,
        );
        let _ = writeln!(out, "{indent}  scf.yield {comb} : {elem}");
        let _ = writeln!(out, "{indent}}} else {{");
        let _ = writeln!(out, "{indent}  scf.yield {cur_r} : {elem}");
        let _ = writeln!(out, "{indent}}}");
        let _ = writeln!(
            out,
            "{indent}memref.store {merged}, {wg_buf}[{dst_idx}] : memref<{sram_elems}x{elem}, #spirv.storage_class<Workgroup>>"
        );
        let _ = writeln!(out, "{indent}gpu.barrier");
        src_second = dst_second;
        stride <<= 1;
    }
    src_second
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_gpu_cooperative_scan_compact_plan(
    entry_sym: &str,
    cap: usize,
    wg_size: usize,
    tile_steps: usize,
    dynamic_capacity: bool,
    hot_cols: &[HotColPlan],
    params: &[ParamSpec],
    lowered_reduces: &[(ReduceOp, LoweredExpr)],
    lowered_updates: &[(String, LoweredExpr)],
    lowered_scans: &[LoweredScan],
    lowered_compacts: &[LoweredCompact],
) -> Result<String, String> {
    let meta_len = 1 + params.len();
    let k_red = lowered_reduces.len();
    let out_stride = k_red.max(1);
    let col_dim = if dynamic_capacity {
        "?".to_string()
    } else {
        cap.to_string()
    };
    let out_dim = if dynamic_capacity {
        "?".to_string()
    } else {
        (tile_steps.saturating_mul(out_stride)).to_string()
    };
    let wg_stride = wg_size + 1;
    let sram_elems = 2 * wg_stride;
    let need_f32_sram =
        k_red > 0 || lowered_scans.iter().any(|s| s.dst_ty == IrType::F32);
    let need_i32_sram =
        !lowered_compacts.is_empty() || lowered_scans.iter().any(|s| s.dst_ty != IrType::F32);
    let ident_f = lowered_reduces
        .first()
        .map(|(op, _)| op.identity_f32())
        .unwrap_or(0.0);

    let mut out = String::new();
    let _ = writeln!(out, "module attributes {{");
    let _ = writeln!(out, "  gpu.container_module,");
    let _ = writeln!(
        out,
        "  spirv.target_env = #spirv.target_env<#spirv.vce<v1.3, [Shader], [SPV_KHR_storage_buffer_storage_class]>, #spirv.resource_limits<>>"
    );
    let _ = writeln!(out, "}} {{");
    let _ = writeln!(out, "  gpu.module @kernels {{");
    let _ = writeln!(out, "    gpu.func @{entry_sym}(");

    for (b_idx, col) in hot_cols.iter().enumerate() {
        let elem = col.ir_ty.mlir_storage_scalar();
        let _ = writeln!(
            out,
            "      %col_{}: memref<{col_dim}x{elem}, #spirv.storage_class<StorageBuffer>> {{spirv.interface_var_abi = #spirv.interface_var_abi<(0, {b_idx})>}},",
            col.name
        );
    }
    let out_binding = hot_cols.len();
    if dynamic_capacity {
        let meta_binding = out_binding + 1;
        let _ = writeln!(
            out,
            "      %out: memref<{out_dim}xf32, #spirv.storage_class<StorageBuffer>> {{spirv.interface_var_abi = #spirv.interface_var_abi<(0, {out_binding})>}},"
        );
        let _ = writeln!(
            out,
            "      %meta: memref<{meta_len}xi32, #spirv.storage_class<StorageBuffer>> {{spirv.interface_var_abi = #spirv.interface_var_abi<(0, {meta_binding})>}}"
        );
    } else {
        let _ = writeln!(
            out,
            "      %out: memref<{out_dim}xf32, #spirv.storage_class<StorageBuffer>> {{spirv.interface_var_abi = #spirv.interface_var_abi<(0, {out_binding})>}}"
        );
    }
    let _ = writeln!(
        out,
        "    ) kernel attributes {{ spirv.entry_point_abi = #spirv.entry_point_abi<workgroup_size = [{wg_size}, 1, 1]> }} {{"
    );

    if need_f32_sram {
        let _ = writeln!(
            out,
            "      %wg_f32 = memref.alloc() : memref<{sram_elems}xf32, #spirv.storage_class<Workgroup>>"
        );
    }
    if need_i32_sram {
        let _ = writeln!(
            out,
            "      %wg_i32 = memref.alloc() : memref<{sram_elems}xi32, #spirv.storage_class<Workgroup>>"
        );
    }

    let _ = writeln!(out, "      %tx = gpu.thread_id x");
    let _ = writeln!(out, "      %c0 = arith.constant 0 : index");
    let _ = writeln!(out, "      %c1 = arith.constant 1 : index");
    let _ = writeln!(out, "      %c_steps = arith.constant {tile_steps} : index");
    let _ = writeln!(out, "      %c_wg = arith.constant {wg_size} : index");
    let _ = writeln!(out, "      %c_wg_stride = arith.constant {wg_stride} : index");
    let _ = writeln!(
        out,
        "      %c_last_lane = arith.constant {} : index",
        wg_size.saturating_sub(1)
    );
    let _ = writeln!(
        out,
        "      %c_last_lane_b2 = arith.constant {} : index",
        wg_stride + wg_size.saturating_sub(1)
    );
    let mut st = 1usize;
    while st < wg_size {
        let _ = writeln!(out, "      %c_st_{st} = arith.constant {st} : index");
        st <<= 1;
    }

    if dynamic_capacity {
        let _ = writeln!(
            out,
            "      %cap_i32 = memref.load %meta[%c0] : memref<{meta_len}xi32, #spirv.storage_class<StorageBuffer>>"
        );
        let _ = writeln!(
            out,
            "      %c_cap = arith.index_cast %cap_i32 : i32 to index"
        );
    } else {
        let _ = writeln!(out, "      %c_cap = arith.constant {cap} : index");
    }

    let _ = writeln!(out, "      %c_cap_i32 = arith.index_cast %c_cap : index to i32");
    let _ = writeln!(out, "      %zero_f32 = arith.constant 0.000000000e+00 : f32");
    let _ = writeln!(out, "      %c0_i32 = arith.constant 0 : i32");
    let _ = writeln!(out, "      %false_i1 = arith.constant false");
    let mut scalar_param_env: HashMap<String, String> = HashMap::new();
    emit_gpu_params_prolog(&mut out, "      ", params, dynamic_capacity, meta_len, &mut scalar_param_env);
    let _ = writeln!(out, "      %c1_i32 = arith.constant 1 : i32");
    let _ = writeln!(out, "      %c_neg1_i32 = arith.constant -1 : i32");
    if k_red <= 1 {
        let _ = writeln!(
            out,
            "      %ident_f = arith.constant {} : f32",
            fmt_mlir_f32(ident_f)
        );
    } else {
        let _ = writeln!(out, "      %c_k_red = arith.constant {k_red} : index");
        for (rk, (rop, _)) in lowered_reduces.iter().enumerate() {
            let _ = writeln!(
                out,
                "      %ident_f_{rk} = arith.constant {} : f32",
                fmt_mlir_f32(rop.identity_f32())
            );
            let _ = writeln!(out, "      %c_rk_{rk} = arith.constant {rk} : index");
        }
    }
    for (si, sc) in lowered_scans.iter().enumerate() {
        emit_mlir_monoid_ident_const(
            &mut out,
            "      ",
            &format!("%scan_ident_{si}"),
            sc.op,
            sc.dst_ty,
            sc.decl_ty,
        );
    }
    let _ = writeln!(out, "      %tx_gt0 = arith.cmpi ugt, %tx, %c0 : index");
    let _ = writeln!(out, "      %is_t0 = arith.cmpi eq, %tx, %c0 : index");

    let _ = writeln!(out, "      scf.for %step = %c0 to %c_steps step %c1 {{");

    let total_t_args = k_red + lowered_scans.len() + lowered_compacts.len();
    let t_lhs = if total_t_args == 1 {
        "%t_res".to_string()
    } else {
        format!("%t_res:{total_t_args}")
    };
    let mut t_bindings: Vec<String> = Vec::with_capacity(total_t_args);
    let mut t_tys: Vec<String> = Vec::with_capacity(total_t_args);
    if k_red == 1 {
        t_bindings.push("%red_carry = %ident_f".to_string());
        t_tys.push("f32".to_string());
    } else {
        for rk in 0..k_red {
            t_bindings.push(format!("%red_carry_{rk} = %ident_f_{rk}"));
            t_tys.push("f32".to_string());
        }
    }
    for (si, sc) in lowered_scans.iter().enumerate() {
        t_bindings.push(format!("%scarry_{si} = %scan_ident_{si}"));
        t_tys.push(sc.dst_ty.mlir_scalar().to_string());
    }
    for ci in 0..lowered_compacts.len() {
        t_bindings.push(format!("%ccarry_{ci} = %c0_i32"));
        t_tys.push("i32".to_string());
    }

    let _ = writeln!(
        out,
        "        {t_lhs} = scf.for %tile_base = %c0 to %c_cap step %c_wg iter_args({}) -> ({}) {{",
        t_bindings.join(", "),
        t_tys.join(", ")
    );
    let _ = writeln!(out, "          %idx = arith.addi %tile_base, %tx : index");
    let _ = writeln!(
        out,
        "          %in_bounds = arith.cmpi ult, %idx, %c_cap : index"
    );

    let mut env: HashMap<String, String> = scalar_param_env;
    let rhs_read_cols = collect_kernel_rhs_read_cols(
        lowered_reduces,
        lowered_updates,
        lowered_scans,
        lowered_compacts,
    );
    for col in hot_cols {
        let is_pure_compact_dst = lowered_compacts.iter().any(|c| c.dst_col == col.name)
            && !lowered_updates.iter().any(|(u, _)| u == &col.name);
        if is_pure_compact_dst && !rhs_read_cols.contains(&col.name) {
            continue;
        }
        let st_elem = col.ir_ty.mlir_storage_scalar();
        let val_elem = col.ir_ty.mlir_scalar();
        let z = match col.ir_ty {
            IrType::F32 => "%zero_f32",
            IrType::Bool => "%false_i1",
            IrType::I32 | IrType::U32 => "%c0_i32",
        };
        let reg = format!("%cur_{}", col.name);
        let _ = writeln!(out, "          {reg} = scf.if %in_bounds -> ({val_elem}) {{");
        let _ = writeln!(
            out,
            "            %ld_{} = memref.load %col_{}[%idx] : memref<{col_dim}x{st_elem}, #spirv.storage_class<StorageBuffer>>",
            col.name, col.name
        );
        if col.ir_ty == IrType::Bool {
            let _ = writeln!(
                out,
                "            %ldb_{} = arith.cmpi ne, %ld_{}, %c0_i32 : i32",
                col.name, col.name
            );
            let _ = writeln!(out, "            scf.yield %ldb_{} : {val_elem}", col.name);
        } else {
            let _ = writeln!(out, "            scf.yield %ld_{} : {val_elem}", col.name);
        }
        let _ = writeln!(out, "          }} else {{");
        let _ = writeln!(out, "            scf.yield {z} : {val_elem}");
        let _ = writeln!(out, "          }}");
        env.insert(col.name.clone(), reg);
    }

    // Phase A: evaluate `reduce` and `updates` from step-start tile registers
    let mut emitter_a = SsaEmitter::new_scalar("          ");
    emitter_a.set_memref_ctx(&col_dim, true);
    let mut red_sample_regs: Vec<String> = Vec::with_capacity(k_red);
    for (rk, (_, red_expr)) in lowered_reduces.iter().enumerate() {
        let raw = emitter_a.emit_expr(red_expr, &env)?;
        let masked = emitter_a.fresh(&format!("rmask_{rk}_"));
        let ident_r = if k_red == 1 {
            "%ident_f".to_string()
        } else {
            format!("%ident_f_{rk}")
        };
        let _ = writeln!(
            emitter_a.buf,
            "          {masked} = arith.select %in_bounds, {raw}, {ident_r} : f32"
        );
        red_sample_regs.push(masked);
    }

    let mut next_u_regs: Vec<(String, IrType, String)> = Vec::with_capacity(lowered_updates.len());
    for (u_col, u_expr) in lowered_updates {
        let r = emitter_a.emit_expr(u_expr, &env)?;
        let uty = hot_cols
            .iter()
            .find(|c| &c.name == u_col)
            .map(|c| c.ir_ty)
            .unwrap_or(IrType::F32);
        next_u_regs.push((u_col.clone(), uty, r));
    }
    out.push_str(&emitter_a.buf);

    if !next_u_regs.is_empty() {
        let _ = writeln!(out, "          scf.if %in_bounds {{");
        for (u_col, uty, u_reg) in &next_u_regs {
            let elem = uty.mlir_storage_scalar();
            let sreg = if *uty == IrType::Bool {
                let ext = format!("%uext_{u_col}");
                let _ = writeln!(out, "            {ext} = arith.extui {u_reg} : i1 to i32");
                ext
            } else {
                u_reg.clone()
            };
            let _ = writeln!(
                out,
                "            memref.store {sreg}, %col_{u_col}[%idx] : memref<{col_dim}x{elem}, #spirv.storage_class<StorageBuffer>>"
            );
        }
        let _ = writeln!(out, "          }}");
        for (u_col, _, u_reg) in &next_u_regs {
            env.insert(u_col.clone(), u_reg.clone());
        }
    }

    let mut t_yields: Vec<String> = Vec::with_capacity(total_t_args);

    if k_red == 1 {
        let (red_op, _) = &lowered_reduces[0];
        let rmasked = &red_sample_regs[0];
        let _ = writeln!(
            out,
            "          memref.store {rmasked}, %wg_f32[%tx] : memref<{sram_elems}xf32, #spirv.storage_class<Workgroup>>"
        );
        let _ = writeln!(out, "          gpu.barrier");
        let in_b2 = emit_gpu_hillis_steele_stages(
            &mut out,
            "          ",
            "red",
            wg_size,
            sram_elems,
            "%wg_f32",
            "f32",
            *red_op,
            IrType::F32,
        );
        let last_idx = if in_b2 {
            "%c_last_lane_b2"
        } else {
            "%c_last_lane"
        };
        let _ = writeln!(
            out,
            "          %tile_red = memref.load %wg_f32[{last_idx}] : memref<{sram_elems}xf32, #spirv.storage_class<Workgroup>>"
        );
        emit_scalar_reduce_combine(
            &mut out,
            "          ",
            *red_op,
            "%red_carry",
            "%tile_red",
            "%next_red_carry",
            "%red_ccmp",
        );
        let _ = writeln!(out, "          gpu.barrier");
        t_yields.push("%next_red_carry".to_string());
    } else {
        for (rk, (red_op, _)) in lowered_reduces.iter().enumerate() {
            let rmasked = &red_sample_regs[rk];
            let _ = writeln!(
                out,
                "          memref.store {rmasked}, %wg_f32[%tx] : memref<{sram_elems}xf32, #spirv.storage_class<Workgroup>>"
            );
            let _ = writeln!(out, "          gpu.barrier");
            let in_b2 = emit_gpu_hillis_steele_stages(
                &mut out,
                "          ",
                &format!("red{rk}"),
                wg_size,
                sram_elems,
                "%wg_f32",
                "f32",
                *red_op,
                IrType::F32,
            );
            let last_idx = if in_b2 {
                "%c_last_lane_b2"
            } else {
                "%c_last_lane"
            };
            let _ = writeln!(
                out,
                "          %tile_red_{rk} = memref.load %wg_f32[{last_idx}] : memref<{sram_elems}xf32, #spirv.storage_class<Workgroup>>"
            );
            emit_scalar_reduce_combine(
                &mut out,
                "          ",
                *red_op,
                &format!("%red_carry_{rk}"),
                &format!("%tile_red_{rk}"),
                &format!("%next_red_carry_{rk}"),
                &format!("%red_ccmp_{rk}"),
            );
            let _ = writeln!(out, "          gpu.barrier");
            t_yields.push(format!("%next_red_carry_{rk}"));
        }
    }

    // Phase B: evaluate `scan` inputs & `compact` predicates on post-update register state
    let mut emitter_b = SsaEmitter::new_scalar("          ");
    emitter_b.next_id = 10_000;
    emitter_b.set_memref_ctx(&col_dim, true);
    let mut scan_raw_regs: Vec<String> = Vec::with_capacity(lowered_scans.len());
    for sc in lowered_scans {
        scan_raw_regs.push(emitter_b.emit_expr(&sc.expr, &env)?);
    }
    let mut comp_raw_regs: Vec<String> = Vec::with_capacity(lowered_compacts.len());
    for cp in lowered_compacts {
        comp_raw_regs.push(emitter_b.emit_expr(&cp.pred, &env)?);
    }
    out.push_str(&emitter_b.buf);

    for (si, sc) in lowered_scans.iter().enumerate() {
        let elem = sc.dst_ty.mlir_scalar();
        let wg_buf = if sc.dst_ty == IrType::F32 {
            "%wg_f32"
        } else {
            "%wg_i32"
        };
        let ident_r = format!("%scan_ident_{si}");
        let masked_r = format!("%smask_{si}");
        let _ = writeln!(
            out,
            "          {masked_r} = arith.select %in_bounds, {}, {ident_r} : {elem}",
            scan_raw_regs[si]
        );
        let _ = writeln!(
            out,
            "          memref.store {masked_r}, {wg_buf}[%tx] : memref<{sram_elems}x{elem}, #spirv.storage_class<Workgroup>>"
        );
        let _ = writeln!(out, "          gpu.barrier");
        let in_b2 = emit_gpu_hillis_steele_stages(
            &mut out,
            "          ",
            &format!("sc{si}"),
            wg_size,
            sram_elems,
            wg_buf,
            elem,
            sc.op,
            sc.dst_ty,
        );
        let f_tx = if in_b2 {
            let r = format!("%sc{si}_ftx");
            let _ = writeln!(out, "          {r} = arith.addi %tx, %c_wg_stride : index");
            r
        } else {
            "%tx".to_string()
        };
        let local_val = match sc.mode {
            ScanMode::Inclusive => {
                let r = format!("%sc{si}_lincl");
                let _ = writeln!(
                    out,
                    "          {r} = memref.load {wg_buf}[{f_tx}] : memref<{sram_elems}x{elem}, #spirv.storage_class<Workgroup>>"
                );
                r
            }
            ScanMode::Exclusive => {
                let r = format!("%sc{si}_lexcl");
                let _ = writeln!(out, "          {r} = scf.if %tx_gt0 -> ({elem}) {{");
                let _ = writeln!(
                    out,
                    "            %sc{si}_pidx = arith.subi {f_tx}, %c1 : index"
                );
                let _ = writeln!(
                    out,
                    "            %sc{si}_pval = memref.load {wg_buf}[%sc{si}_pidx] : memref<{sram_elems}x{elem}, #spirv.storage_class<Workgroup>>"
                );
                let _ = writeln!(out, "            scf.yield %sc{si}_pval : {elem}");
                let _ = writeln!(out, "          }} else {{");
                let _ = writeln!(out, "            scf.yield {ident_r} : {elem}");
                let _ = writeln!(out, "          }}");
                r
            }
        };
        let gout = format!("%sc{si}_gout");
        let gcmp = format!("%sc{si}_gcmp");
        emit_typed_monoid_combine(
            &mut out,
            "          ",
            sc.op,
            sc.dst_ty,
            &format!("%scarry_{si}"),
            &local_val,
            &gout,
            &gcmp,
        );
        let _ = writeln!(out, "          scf.if %in_bounds {{");
        let gout_w = emit_mlir_narrow_wrap(
            &mut out,
            "            ",
            &gout,
            sc.decl_ty,
            &format!("sc{si}_w"),
        );
        let _ = writeln!(
            out,
            "            memref.store {gout_w}, %col_{}[%idx] : memref<{col_dim}x{elem}, #spirv.storage_class<StorageBuffer>>",
            sc.dst_col
        );
        let _ = writeln!(out, "          }}");
        let last_idx = if in_b2 {
            "%c_last_lane_b2"
        } else {
            "%c_last_lane"
        };
        let ttot = format!("%sc{si}_ttot");
        let ncarry = format!("%sc{si}_ncarry");
        let ncmp = format!("%sc{si}_ncmp");
        let _ = writeln!(
            out,
            "          {ttot} = memref.load {wg_buf}[{last_idx}] : memref<{sram_elems}x{elem}, #spirv.storage_class<Workgroup>>"
        );
        emit_typed_monoid_combine(
            &mut out,
            "          ",
            sc.op,
            sc.dst_ty,
            &format!("%scarry_{si}"),
            &ttot,
            &ncarry,
            &ncmp,
        );
        let _ = writeln!(out, "          gpu.barrier");
        t_yields.push(ncarry);
    }

    for (ci, cp) in lowered_compacts.iter().enumerate() {
        let cact = format!("%cp{ci}_act");
        let cflg = format!("%cp{ci}_flg");
        let _ = writeln!(
            out,
            "          {cact} = arith.andi %in_bounds, {} : i1",
            comp_raw_regs[ci]
        );
        let _ = writeln!(
            out,
            "          {cflg} = arith.select {cact}, %c1_i32, %c0_i32 : i32"
        );
        let _ = writeln!(
            out,
            "          memref.store {cflg}, %wg_i32[%tx] : memref<{sram_elems}xi32, #spirv.storage_class<Workgroup>>"
        );
        let _ = writeln!(out, "          gpu.barrier");
        let in_b2 = emit_gpu_hillis_steele_stages(
            &mut out,
            "          ",
            &format!("cp{ci}"),
            wg_size,
            sram_elems,
            "%wg_i32",
            "i32",
            ReduceOp::Add,
            IrType::I32,
        );
        let f_tx = if in_b2 {
            let r = format!("%cp{ci}_ftx");
            let _ = writeln!(out, "          {r} = arith.addi %tx, %c_wg_stride : index");
            r
        } else {
            "%tx".to_string()
        };
        let loff = format!("%cp{ci}_loff");
        let _ = writeln!(out, "          {loff} = scf.if %tx_gt0 -> (i32) {{");
        let _ = writeln!(
            out,
            "            %cp{ci}_pidx = arith.subi {f_tx}, %c1 : index"
        );
        let _ = writeln!(
            out,
            "            %cp{ci}_pval = memref.load %wg_i32[%cp{ci}_pidx] : memref<{sram_elems}xi32, #spirv.storage_class<Workgroup>>"
        );
        let _ = writeln!(out, "            scf.yield %cp{ci}_pval : i32");
        let _ = writeln!(out, "          }} else {{");
        let _ = writeln!(out, "            scf.yield %c0_i32 : i32");
        let _ = writeln!(out, "          }}");
        let wpos_i32 = format!("%cp{ci}_wposi");
        let _ = writeln!(
            out,
            "          {wpos_i32} = arith.addi %ccarry_{ci}, {loff} : i32"
        );
        let _ = writeln!(out, "          scf.if {cact} {{");
        let _ = writeln!(
            out,
            "            %cp{ci}_wpos = arith.index_cast {wpos_i32} : i32 to index"
        );
        let _ = writeln!(
            out,
            "            %cp{ci}_idxi = arith.index_cast %idx : index to i32"
        );
        let _ = writeln!(
            out,
            "            memref.store %cp{ci}_idxi, %col_{}[%cp{ci}_wpos] : memref<{col_dim}xi32, #spirv.storage_class<StorageBuffer>>",
            cp.dst_col
        );
        let _ = writeln!(out, "          }}");
        let last_idx = if in_b2 {
            "%c_last_lane_b2"
        } else {
            "%c_last_lane"
        };
        let tcnt = format!("%cp{ci}_tcnt");
        let ncarry = format!("%cp{ci}_ncarry");
        let _ = writeln!(
            out,
            "          {tcnt} = memref.load %wg_i32[{last_idx}] : memref<{sram_elems}xi32, #spirv.storage_class<Workgroup>>"
        );
        let _ = writeln!(
            out,
            "          {ncarry} = arith.addi %ccarry_{ci}, {tcnt} : i32"
        );
        let _ = writeln!(out, "          gpu.barrier");
        t_yields.push(ncarry);
    }

    let _ = writeln!(
        out,
        "          scf.yield {} : {}",
        t_yields.join(", "),
        t_tys.join(", ")
    );
    let _ = writeln!(out, "        }}");

    if k_red == 1 {
        let red_final = if total_t_args == 1 {
            "%t_res"
        } else {
            "%t_res#0"
        };
        let _ = writeln!(out, "        scf.if %is_t0 {{");
        let _ = writeln!(
            out,
            "          memref.store {red_final}, %out[%step] : memref<{out_dim}xf32, #spirv.storage_class<StorageBuffer>>"
        );
        let _ = writeln!(out, "        }}");
    } else if k_red > 1 {
        let _ = writeln!(out, "        scf.if %is_t0 {{");
        let _ = writeln!(
            out,
            "          %ro_base = arith.muli %step, %c_k_red : index"
        );
        for rk in 0..k_red {
            let red_final = format!("%t_res#{rk}");
            let _ = writeln!(
                out,
                "          %ro_slot_{rk} = arith.addi %ro_base, %c_rk_{rk} : index"
            );
            let _ = writeln!(
                out,
                "          memref.store {red_final}, %out[%ro_slot_{rk}] : memref<{out_dim}xf32, #spirv.storage_class<StorageBuffer>>"
            );
        }
        let _ = writeln!(out, "        }}");
    }

    let comp_base_idx = k_red + lowered_scans.len();
    for (ci, cp) in lowered_compacts.iter().enumerate() {
        let arg_i = comp_base_idx + ci;
        let cnt_i32 = if total_t_args == 1 {
            "%t_res".to_string()
        } else {
            format!("%t_res#{arg_i}")
        };
        let _ = writeln!(
            out,
            "        %matched_idx_{ci} = arith.index_cast {cnt_i32} : i32 to index"
        );
        let _ = writeln!(
            out,
            "        %tail_start_{ci} = arith.addi %matched_idx_{ci}, %tx : index"
        );
        let _ = writeln!(
            out,
            "        scf.for %tail_{ci} = %tail_start_{ci} to %c_cap step %c_wg {{"
        );
        let _ = writeln!(
            out,
            "          memref.store %c_neg1_i32, %col_{}[%tail_{ci}] : memref<{col_dim}xi32, #spirv.storage_class<StorageBuffer>>",
            cp.dst_col
        );
        let _ = writeln!(out, "        }}");
    }

    let _ = writeln!(out, "        gpu.barrier");
    let _ = writeln!(out, "      }}");

    if need_f32_sram {
        let _ = writeln!(
            out,
            "      memref.dealloc %wg_f32 : memref<{sram_elems}xf32, #spirv.storage_class<Workgroup>>"
        );
    }
    if need_i32_sram {
        let _ = writeln!(
            out,
            "      memref.dealloc %wg_i32 : memref<{sram_elems}xi32, #spirv.storage_class<Workgroup>>"
        );
    }

    let _ = writeln!(out, "      gpu.return");
    let _ = writeln!(out, "    }}");
    let _ = writeln!(out, "  }}");
    let _ = writeln!(out, "}}");
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_gpu_spirv_plan(
    entry_sym: &str,
    cap: usize,
    wg_size: usize,
    num_wgs: usize,
    tile_steps: usize,
    stage_shared: bool,
    tree_reduce: bool,
    dynamic_capacity: bool,
    hot_cols: &[HotColPlan],
    params: &[ParamSpec],
    lowered_reduces: &[(ReduceOp, LoweredExpr)],
    lowered_updates: &[(String, LoweredExpr)],
) -> Result<String, String> {
    if tree_reduce {
        return emit_gpu_vgpr_tiled_sram_reduce_plan(
            entry_sym,
            cap,
            wg_size,
            num_wgs,
            tile_steps,
            dynamic_capacity,
            hot_cols,
            params,
            lowered_reduces,
            lowered_updates,
        );
    }

    let k_red = lowered_reduces.len();
    let out_elems = tile_steps * k_red.max(1) * cap;
    let col_dim = if dynamic_capacity { "?".to_string() } else { cap.to_string() };
    let out_dim = if dynamic_capacity { "?".to_string() } else { out_elems.to_string() };
    let meta_len = 1 + params.len();
    let eff_stage_shared = stage_shared && !dynamic_capacity;

    let mut out = String::new();
    let _ = writeln!(out, "module attributes {{");
    let _ = writeln!(out, "  gpu.container_module,");
    let _ = writeln!(
        out,
        "  spirv.target_env = #spirv.target_env<#spirv.vce<v1.3, [Shader], [SPV_KHR_storage_buffer_storage_class]>, #spirv.resource_limits<>>"
    );
    let _ = writeln!(out, "}} {{");
    let _ = writeln!(out, "  gpu.module @kernels {{");
    let _ = writeln!(out, "    gpu.func @{entry_sym}(");

    for (b_idx, col) in hot_cols.iter().enumerate() {
        let elem = col.ir_ty.mlir_storage_scalar();
        let _ = writeln!(
            out,
            "      %col_{}: memref<{col_dim}x{elem}, #spirv.storage_class<StorageBuffer>> {{spirv.interface_var_abi = #spirv.interface_var_abi<(0, {b_idx})>}},",
            col.name
        );
    }
    let out_binding = hot_cols.len();
    if dynamic_capacity {
        let meta_binding = out_binding + 1;
        let _ = writeln!(
            out,
            "      %out: memref<{out_dim}xf32, #spirv.storage_class<StorageBuffer>> {{spirv.interface_var_abi = #spirv.interface_var_abi<(0, {out_binding})>}},"
        );
        let _ = writeln!(
            out,
            "      %meta: memref<{meta_len}xi32, #spirv.storage_class<StorageBuffer>> {{spirv.interface_var_abi = #spirv.interface_var_abi<(0, {meta_binding})>}}"
        );
    } else {
        let _ = writeln!(
            out,
            "      %out: memref<{out_dim}xf32, #spirv.storage_class<StorageBuffer>> {{spirv.interface_var_abi = #spirv.interface_var_abi<(0, {out_binding})>}}"
        );
    }
    let _ = writeln!(
        out,
        "    ) kernel attributes {{ spirv.entry_point_abi = #spirv.entry_point_abi<workgroup_size = [{wg_size}, 1, 1]> }} {{"
    );

    if eff_stage_shared {
        for col in hot_cols {
            let elem = col.ir_ty.mlir_storage_scalar();
            let _ = writeln!(
                out,
                "      %wg_{} = memref.alloc() : memref<{wg_size}x{elem}, #spirv.storage_class<Workgroup>>",
                col.name
            );
        }
    }

    let _ = writeln!(out, "      %bx = gpu.block_id x");
    let _ = writeln!(out, "      %bd = gpu.block_dim x");
    let _ = writeln!(out, "      %tx = gpu.thread_id x");
    let _ = writeln!(out, "      %wb = arith.muli %bx, %bd : index");
    let _ = writeln!(out, "      %idx = arith.addi %wb, %tx : index");
    let _ = writeln!(out, "      %c0 = arith.constant 0 : index");
    let _ = writeln!(out, "      %c1 = arith.constant 1 : index");
    let _ = writeln!(out, "      %c_steps = arith.constant {tile_steps} : index");
    if dynamic_capacity {
        let _ = writeln!(
            out,
            "      %cap_i32 = memref.load %meta[%c0] : memref<{meta_len}xi32, #spirv.storage_class<StorageBuffer>>"
        );
        let _ = writeln!(out, "      %c_cap = arith.index_cast %cap_i32 : i32 to index");
    } else {
        let _ = writeln!(out, "      %c_cap = arith.constant {cap} : index");
    }
    let mut scalar_param_env = HashMap::new();
    let _ = writeln!(out, "      %c_cap_i32 = arith.index_cast %c_cap : index to i32");
    emit_gpu_params_prolog(&mut out, "      ", params, dynamic_capacity, meta_len, &mut scalar_param_env);
    let _ = writeln!(out, "      %in_bounds = arith.cmpi ult, %idx, %c_cap : index");

    if eff_stage_shared {
        let _ = writeln!(out, "      scf.if %in_bounds {{");
        for col in hot_cols {
            let elem = col.ir_ty.mlir_storage_scalar();
            let _ = writeln!(
                out,
                "        %ld_{} = memref.load %col_{}[%idx] : memref<{col_dim}x{elem}, #spirv.storage_class<StorageBuffer>>",
                col.name, col.name
            );
            let _ = writeln!(
                out,
                "        memref.store %ld_{}, %wg_{}[%tx] : memref<{wg_size}x{elem}, #spirv.storage_class<Workgroup>>",
                col.name, col.name
            );
        }
        let _ = writeln!(out, "      }}");
        let _ = writeln!(out, "      gpu.barrier");
    }

    let _ = writeln!(out, "      scf.for %step = %c0 to %c_steps step %c1 {{");
    let _ = writeln!(out, "        scf.if %in_bounds {{");

    let mut env: HashMap<String, String> = scalar_param_env;
    for col in hot_cols {
        let reg = format!("%val_{}", col.name);
        let st_elem = col.ir_ty.mlir_storage_scalar();
        if eff_stage_shared {
            if col.ir_ty == IrType::Bool {
                let raw = format!("%val_raw_{}", col.name);
                let z = format!("%val_z_{}", col.name);
                let _ = writeln!(
                    out,
                    "          {raw} = memref.load %wg_{}[%tx] : memref<{wg_size}x{st_elem}, #spirv.storage_class<Workgroup>>",
                    col.name
                );
                let _ = writeln!(out, "          {z} = arith.constant 0 : i32");
                let _ = writeln!(out, "          {reg} = arith.cmpi ne, {raw}, {z} : i32");
            } else {
                let _ = writeln!(
                    out,
                    "          {reg} = memref.load %wg_{}[%tx] : memref<{wg_size}x{st_elem}, #spirv.storage_class<Workgroup>>",
                    col.name
                );
            }
        } else if col.ir_ty == IrType::Bool {
            let raw = format!("%val_raw_{}", col.name);
            let z = format!("%val_z_{}", col.name);
            let _ = writeln!(
                out,
                "          {raw} = memref.load %col_{}[%idx] : memref<{col_dim}x{st_elem}, #spirv.storage_class<StorageBuffer>>",
                col.name
            );
            let _ = writeln!(out, "          {z} = arith.constant 0 : i32");
            let _ = writeln!(out, "          {reg} = arith.cmpi ne, {raw}, {z} : i32");
        } else {
            let _ = writeln!(
                out,
                "          {reg} = memref.load %col_{}[%idx] : memref<{col_dim}x{st_elem}, #spirv.storage_class<StorageBuffer>>",
                col.name
            );
        }
        env.insert(col.name.clone(), reg);
    }

    let mut emitter = SsaEmitter::new_scalar("          ");
    emitter.set_memref_ctx(&col_dim, true);
    if k_red == 1 {
        let (_, red_expr) = &lowered_reduces[0];
        let sample_reg = emitter.emit_expr(red_expr, &env)?;
        let step_off = emitter.fresh("soff_");
        let out_idx = emitter.fresh("oidx_");
        let _ = writeln!(
            emitter.buf,
            "          {step_off} = arith.muli %step, %c_cap : index"
        );
        let _ = writeln!(
            emitter.buf,
            "          {out_idx} = arith.addi {step_off}, %idx : index"
        );
        let _ = writeln!(
            emitter.buf,
            "          memref.store {sample_reg}, %out[{out_idx}] : memref<{out_dim}xf32, #spirv.storage_class<StorageBuffer>>"
        );
    } else if k_red > 1 {
        let c_k = emitter.fresh("ckred_");
        let step_k = emitter.fresh("skred_");
        let _ = writeln!(emitter.buf, "          {c_k} = arith.constant {k_red} : index");
        let _ = writeln!(
            emitter.buf,
            "          {step_k} = arith.muli %step, {c_k} : index"
        );
        for (rk, (_, red_expr)) in lowered_reduces.iter().enumerate() {
            let sample_reg = emitter.emit_expr(red_expr, &env)?;
            let c_rk = emitter.fresh(&format!("crk_{rk}_"));
            let slot = emitter.fresh(&format!("oslot_{rk}_"));
            let step_off = emitter.fresh(&format!("soff_{rk}_"));
            let out_idx = emitter.fresh(&format!("oidx_{rk}_"));
            let _ = writeln!(emitter.buf, "          {c_rk} = arith.constant {rk} : index");
            let _ = writeln!(
                emitter.buf,
                "          {slot} = arith.addi {step_k}, {c_rk} : index"
            );
            let _ = writeln!(
                emitter.buf,
                "          {step_off} = arith.muli {slot}, %c_cap : index"
            );
            let _ = writeln!(
                emitter.buf,
                "          {out_idx} = arith.addi {step_off}, %idx : index"
            );
            let _ = writeln!(
                emitter.buf,
                "          memref.store {sample_reg}, %out[{out_idx}] : memref<{out_dim}xf32, #spirv.storage_class<StorageBuffer>>"
            );
        }
    }

    let mut next_regs: Vec<(String, IrType, String)> = Vec::new();
    for (u_col, u_expr) in lowered_updates {
        let r = emitter.emit_expr(u_expr, &env)?;
        next_regs.push((u_col.clone(), u_expr.ty(), r));
    }

    out.push_str(&emitter.buf);

    for (u_col, uty, r) in &next_regs {
        let elem = uty.mlir_storage_scalar();
        let sreg = if *uty == IrType::Bool {
            let ext = format!("%ext_{u_col}");
            let _ = writeln!(out, "          {ext} = arith.extui {r} : i1 to i32");
            ext
        } else {
            r.clone()
        };
        if eff_stage_shared {
            let _ = writeln!(
                out,
                "          memref.store {sreg}, %wg_{u_col}[%tx] : memref<{wg_size}x{elem}, #spirv.storage_class<Workgroup>>"
            );
        } else {
            let _ = writeln!(
                out,
                "          memref.store {sreg}, %col_{u_col}[%idx] : memref<{col_dim}x{elem}, #spirv.storage_class<StorageBuffer>>"
            );
        }
    }

    let _ = writeln!(out, "        }}");
    if eff_stage_shared {
        let _ = writeln!(out, "        gpu.barrier");
    }
    let _ = writeln!(out, "      }}");

    if eff_stage_shared {
        let _ = writeln!(out, "      scf.if %in_bounds {{");
        for col in hot_cols.iter().filter(|c| c.mutated) {
            let elem = col.ir_ty.mlir_storage_scalar();
            let _ = writeln!(
                out,
                "        %wb_{} = memref.load %wg_{}[%tx] : memref<{wg_size}x{elem}, #spirv.storage_class<Workgroup>>",
                col.name, col.name
            );
            let _ = writeln!(
                out,
                "        memref.store %wb_{}, %col_{}[%idx] : memref<{col_dim}x{elem}, #spirv.storage_class<StorageBuffer>>",
                col.name, col.name
            );
        }
        let _ = writeln!(out, "      }}");
        for col in hot_cols {
            let elem = col.ir_ty.mlir_storage_scalar();
            let _ = writeln!(
                out,
                "      memref.dealloc %wg_{} : memref<{wg_size}x{elem}, #spirv.storage_class<Workgroup>>",
                col.name
            );
        }
    }

    let _ = writeln!(out, "      gpu.return");
    let _ = writeln!(out, "    }}");
    let _ = writeln!(out, "  }}");
    let _ = writeln!(out, "}}");
    Ok(out)
}

