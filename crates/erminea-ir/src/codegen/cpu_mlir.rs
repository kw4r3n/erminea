use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_cpu_scan_compact_plan(
    entry_sym: &str,
    cap: usize,
    lanes: usize,
    tile_steps: usize,
    dynamic_capacity: bool,
    hot_cols: &[HotColPlan],
    params: &[ParamSpec],
    lowered_reduces: &[(ReduceOp, LoweredExpr)],
    lowered_updates: &[(String, LoweredExpr)],
    lowered_scans: &[LoweredScan],
    lowered_compacts: &[LoweredCompact],
) -> Result<String, String> {
    let cap_dim = if dynamic_capacity {
        "?".to_string()
    } else {
        cap.to_string()
    };
    if lanes < 2 || (!dynamic_capacity && !cap.is_multiple_of(lanes)) {
        return Err(format!(
            "table capacity ({cap}) must be divisible by AoSoA SIMD lanes ({lanes} >= 2)"
        ));
    }

    let k_red = lowered_reduces.len();
    let out_stride = k_red.max(1);
    let out_len = tile_steps * out_stride;
    let ident_f = lowered_reduces
        .first()
        .map(|(op, _)| op.identity_f32())
        .unwrap_or(0.0);

    let mut out = String::new();
    let _ = writeln!(out, "module {{");
    let _ = writeln!(out, "  func.func @{entry_sym}(");
    for col in hot_cols {
        let elem = col.ir_ty.mlir_storage_scalar();
        let _ = writeln!(
            out,
            "    %col_{}: memref<{cap_dim}x{elem}> {{llvm.noalias}},",
            col.name
        );
    }
    if dynamic_capacity && !params.is_empty() {
        let _ = writeln!(
            out,
            "    %out: memref<{out_len}xf32> {{llvm.noalias}},"
        );
        let _ = writeln!(
            out,
            "    %params: memref<{}xi32> {{llvm.noalias}}",
            params.len()
        );
    } else {
        let _ = writeln!(
            out,
            "    %out: memref<{out_len}xf32> {{llvm.noalias}}"
        );
    }
    let _ = writeln!(out, "  ) attributes {{ llvm.emit_c_interface }} {{");
    let _ = writeln!(out, "    %c0 = arith.constant 0 : index");
    let _ = writeln!(out, "    %c1 = arith.constant 1 : index");
    let _ = writeln!(out, "    %c_steps = arith.constant {tile_steps} : index");
    if k_red > 1 {
        let _ = writeln!(out, "    %c_k_red = arith.constant {k_red} : index");
    }
    if dynamic_capacity {
        let c0_name = &hot_cols[0].name;
        let c0_elem = hot_cols[0].ir_ty.mlir_storage_scalar();
        let _ = writeln!(
            out,
            "    %c_cap = memref.dim %col_{c0_name}, %c0 : memref<?x{c0_elem}>"
        );
    } else {
        let _ = writeln!(out, "    %c_cap = arith.constant {cap} : index");
    }
    let _ = writeln!(out, "    %c_cap_i32 = arith.index_cast %c_cap : index to i32");
    let _ = writeln!(out, "    %c_lanes = arith.constant {lanes} : index");
    if k_red <= 1 {
        let _ = writeln!(
            out,
            "    %ident_f = arith.constant {} : f32",
            fmt_mlir_f32(ident_f)
        );
    } else {
        for (rk, (rop, _)) in lowered_reduces.iter().enumerate() {
            let _ = writeln!(
                out,
                "    %ident_f_{rk} = arith.constant {} : f32",
                fmt_mlir_f32(rop.identity_f32())
            );
        }
    }
    let _ = writeln!(out, "    %c_neg1_i32 = arith.constant -1 : i32");
    let mut vec_param_env: HashMap<String, String> = HashMap::new();
    let mut scalar_param_env: HashMap<String, String> = HashMap::new();
    emit_cpu_params_prolog(
        &mut out,
        "    ",
        params,
        lanes,
        dynamic_capacity,
        &mut vec_param_env,
        &mut scalar_param_env,
    );

    for (si, sc) in lowered_scans.iter().enumerate() {
        emit_mlir_monoid_ident_const(
            &mut out,
            "    ",
            &format!("%scan_ident_{si}"),
            sc.op,
            sc.dst_ty,
            sc.decl_ty,
        );
    }

    let _ = writeln!(out, "    scf.for %step = %c0 to %c_steps step %c1 {{");

    // Phase A: SIMD-vectorized map + reduction over `%i = 0 .. %c_cap step %c_lanes`
    let has_phase_a = !lowered_reduces.is_empty() || !lowered_updates.is_empty();
    if has_phase_a {
        let _ = writeln!(out, "      %c_pa_rem = arith.remui %c_cap, %c_lanes : index");
        let _ = writeln!(out, "      %c_vec_end = arith.subi %c_cap, %c_pa_rem : index");
        if k_red == 1 {
            let _ = writeln!(
                out,
                "      %step_red_v = scf.for %i = %c0 to %c_vec_end step %c_lanes iter_args(%racc = %ident_f) -> (f32) {{"
            );
        } else if k_red > 1 {
            let ib: Vec<String> = (0..k_red).map(|rk| format!("%racc_{rk} = %ident_f_{rk}")).collect();
            let rt: Vec<&str> = vec!["f32"; k_red];
            let _ = writeln!(
                out,
                "      %step_red_v:{k_red} = scf.for %i = %c0 to %c_vec_end step %c_lanes iter_args({}) -> ({}) {{",
                ib.join(", "),
                rt.join(", ")
            );
        } else {
            let _ = writeln!(
                out,
                "      scf.for %i = %c0 to %c_vec_end step %c_lanes {{"
            );
        }

        let mut vec_env: HashMap<String, String> = vec_param_env.clone();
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
            let st_vty = format!("vector<{lanes}x{st_elem}>");
            let reg = format!("%va_{}", col.name);
            if col.ir_ty == IrType::Bool {
                let raw = format!("%va_raw_{}", col.name);
                let z = format!("%va_z_{}", col.name);
                let _ = writeln!(
                    out,
                    "        {raw} = vector.load %col_{}[%i] : memref<{cap_dim}x{st_elem}>, {st_vty}",
                    col.name
                );
                let _ = writeln!(out, "        {z} = arith.constant dense<0> : {st_vty}");
                let _ = writeln!(out, "        {reg} = arith.cmpi ne, {raw}, {z} : {st_vty}");
            } else {
                let _ = writeln!(
                    out,
                    "        {reg} = vector.load %col_{}[%i] : memref<{cap_dim}x{st_elem}>, {st_vty}",
                    col.name
                );
            }
            vec_env.insert(col.name.clone(), reg);
        }

        let mut vec_emitter = SsaEmitter::new_vector(lanes, "        ");
        vec_emitter.set_memref_ctx(&cap_dim, false);
        vec_emitter.set_row_idx("%i");
        let mut red_yield_regs: Vec<String> = Vec::with_capacity(k_red);
        for (rk, (red_op, red_expr)) in lowered_reduces.iter().enumerate() {
            let red_vec = vec_emitter.emit_expr(red_expr, &vec_env)?;
            let chunk_val = vec_emitter.fresh("red_v_");
            let next_acc = vec_emitter.fresh("racc_n_");
            let cmp_tmp = vec_emitter.fresh("rcmp_");
            let f_vec_ty = IrType::F32.mlir_vec(lanes);
            let vec_red_kind = match red_op {
                ReduceOp::Add | ReduceOp::Count => "add",
                ReduceOp::Min => "minnumf",
                ReduceOp::Max => "maxnumf",
            };
            let racc_name = if k_red == 1 {
                "%racc".to_string()
            } else {
                format!("%racc_{rk}")
            };
            let _ = writeln!(
                vec_emitter.buf,
                "        {chunk_val} = vector.reduction <{vec_red_kind}>, {red_vec} : {f_vec_ty} into f32"
            );
            emit_scalar_reduce_combine(
                &mut vec_emitter.buf,
                "        ",
                *red_op,
                &racc_name,
                &chunk_val,
                &next_acc,
                &cmp_tmp,
            );
            red_yield_regs.push(next_acc);
        }

        let mut update_vec_regs: Vec<(&str, IrType, String)> = Vec::new();
        for (u_col, u_expr) in lowered_updates {
            let r = vec_emitter.emit_expr(u_expr, &vec_env)?;
            let uty = hot_cols
                .iter()
                .find(|c| &c.name == u_col)
                .map(|c| c.ir_ty)
                .unwrap_or(IrType::F32);
            update_vec_regs.push((u_col.as_str(), uty, r));
        }
        out.push_str(&vec_emitter.buf);

        for (u_col, uty, u_reg) in &update_vec_regs {
            let elem = uty.mlir_storage_scalar();
            let st_vty = format!("vector<{lanes}x{elem}>");
            let sreg = if *uty == IrType::Bool {
                let ext = format!("%va_ext_{u_col}");
                let _ = writeln!(
                    out,
                    "        {ext} = arith.extui {u_reg} : vector<{lanes}xi1> to {st_vty}"
                );
                ext
            } else {
                u_reg.clone()
            };
            let _ = writeln!(
                out,
                "        vector.store {sreg}, %col_{u_col}[%i] : memref<{cap_dim}x{elem}>, {st_vty}"
            );
        }

        if k_red > 0 {
            let rt: Vec<&str> = vec!["f32"; k_red];
            let _ = writeln!(
                out,
                "        scf.yield {} : {}",
                red_yield_regs.join(", "),
                rt.join(", ")
            );
        }
        let _ = writeln!(out, "      }}");

        // Scalar tail loop for remaining `capacity % lanes` elements (prevents OOB vector.load/store)
        if k_red == 1 {
            let _ = writeln!(
                out,
                "      %step_red = scf.for %it = %c_vec_end to %c_cap step %c1 iter_args(%racc_t = %step_red_v) -> (f32) {{"
            );
        } else if k_red > 1 {
            let ib: Vec<String> = (0..k_red)
                .map(|rk| format!("%racc_t_{rk} = %step_red_v#{rk}"))
                .collect();
            let rt: Vec<&str> = vec!["f32"; k_red];
            let _ = writeln!(
                out,
                "      %step_red:{k_red} = scf.for %it = %c_vec_end to %c_cap step %c1 iter_args({}) -> ({}) {{",
                ib.join(", "),
                rt.join(", ")
            );
        } else {
            let _ = writeln!(
                out,
                "      scf.for %it = %c_vec_end to %c_cap step %c1 {{"
            );
        }
        let mut t_env: HashMap<String, String> = scalar_param_env.clone();
        for col in hot_cols {
            let is_pure_compact_dst = lowered_compacts.iter().any(|c| c.dst_col == col.name)
                && !lowered_updates.iter().any(|(u, _)| u == &col.name);
            if is_pure_compact_dst && !rhs_read_cols.contains(&col.name) {
                continue;
            }
            let st_elem = col.ir_ty.mlir_storage_scalar();
            let reg = format!("%ta_{}", col.name);
            if col.ir_ty == IrType::Bool {
                let raw = format!("%ta_raw_{}", col.name);
                let z = format!("%ta_z_{}", col.name);
                let _ = writeln!(
                    out,
                    "        {raw} = memref.load %col_{}[%it] : memref<{cap_dim}x{st_elem}>",
                    col.name
                );
                let _ = writeln!(out, "        {z} = arith.constant 0 : i32");
                let _ = writeln!(out, "        {reg} = arith.cmpi ne, {raw}, {z} : i32");
            } else {
                let _ = writeln!(
                    out,
                    "        {reg} = memref.load %col_{}[%it] : memref<{cap_dim}x{st_elem}>",
                    col.name
                );
            }
            t_env.insert(col.name.clone(), reg);
        }
        let mut t_emitter = SsaEmitter::new_scalar("        ");
        t_emitter.set_memref_ctx(&cap_dim, false);
        t_emitter.set_row_idx("%it");
        let mut t_red_yields: Vec<String> = Vec::with_capacity(k_red);
        for (rk, (red_op, red_expr)) in lowered_reduces.iter().enumerate() {
            let rv = t_emitter.emit_expr(red_expr, &t_env)?;
            let next_acc = t_emitter.fresh("racc_tn_");
            let cmp_tmp = t_emitter.fresh("rcmp_t_");
            let racc_name = if k_red == 1 {
                "%racc_t".to_string()
            } else {
                format!("%racc_t_{rk}")
            };
            emit_scalar_reduce_combine(
                &mut t_emitter.buf,
                "        ",
                *red_op,
                &racc_name,
                &rv,
                &next_acc,
                &cmp_tmp,
            );
            t_red_yields.push(next_acc);
        }
        let mut t_updates: Vec<(&str, IrType, String)> = Vec::new();
        for (u_col, u_expr) in lowered_updates {
            let r = t_emitter.emit_expr(u_expr, &t_env)?;
            let uty = hot_cols
                .iter()
                .find(|c| &c.name == u_col)
                .map(|c| c.ir_ty)
                .unwrap_or(IrType::F32);
            t_updates.push((u_col.as_str(), uty, r));
        }
        out.push_str(&t_emitter.buf);
        for (u_col, uty, u_reg) in &t_updates {
            let elem = uty.mlir_storage_scalar();
            let sreg = if *uty == IrType::Bool {
                let ext = format!("%ta_ext_{u_col}");
                let _ = writeln!(out, "        {ext} = arith.extui {u_reg} : i1 to i32");
                ext
            } else {
                u_reg.clone()
            };
            let _ = writeln!(
                out,
                "        memref.store {sreg}, %col_{u_col}[%it] : memref<{cap_dim}x{elem}>"
            );
        }
        if k_red > 0 {
            let rt: Vec<&str> = vec!["f32"; k_red];
            let _ = writeln!(
                out,
                "        scf.yield {} : {}",
                t_red_yields.join(", "),
                rt.join(", ")
            );
        }
        let _ = writeln!(out, "      }}");

        if k_red == 1 {
            let _ = writeln!(
                out,
                "      memref.store %step_red, %out[%step] : memref<{out_len}xf32>"
            );
        } else if k_red > 1 {
            let _ = writeln!(
                out,
                "      %out_base = arith.muli %step, %c_k_red : index"
            );
            for rk in 0..k_red {
                let _ = writeln!(out, "      %c_rk_{rk} = arith.constant {rk} : index");
                let _ = writeln!(
                    out,
                    "      %out_slot_{rk} = arith.addi %out_base, %c_rk_{rk} : index"
                );
                let _ = writeln!(
                    out,
                    "      memref.store %step_red#{rk}, %out[%out_slot_{rk}] : memref<{out_len}xf32>"
                );
            }
        } else {
            let _ = writeln!(
                out,
                "      memref.store %ident_f, %out[%step] : memref<{out_len}xf32>"
            );
        }
    } else {
        let _ = writeln!(
            out,
            "      memref.store %ident_f, %out[%step] : memref<{out_len}xf32>"
        );
    }

    // Phase B: Fused L1-resident prefix scan (`exclusive`/`inclusive`) & stream compaction
    let total_b_args = lowered_scans.len() + lowered_compacts.len();
    let pb_lhs = if total_b_args == 1 {
        "%pb_res".to_string()
    } else {
        format!("%pb_res:{total_b_args}")
    };
    let mut pb_bindings: Vec<String> = Vec::with_capacity(total_b_args);
    let mut pb_tys: Vec<String> = Vec::with_capacity(total_b_args);
    for (si, sc) in lowered_scans.iter().enumerate() {
        pb_bindings.push(format!("%sacc_{si} = %scan_ident_{si}"));
        pb_tys.push(sc.dst_ty.mlir_scalar().to_string());
    }
    for ci in 0..lowered_compacts.len() {
        pb_bindings.push(format!("%ccnt_{ci} = %c0"));
        pb_tys.push("index".to_string());
    }

    let _ = writeln!(
        out,
        "      {pb_lhs} = scf.for %r = %c0 to %c_cap step %c1 iter_args({}) -> ({}) {{",
        pb_bindings.join(", "),
        pb_tys.join(", ")
    );

    let rhs_read_cols = collect_kernel_rhs_read_cols(
        lowered_reduces,
        lowered_updates,
        lowered_scans,
        lowered_compacts,
    );
    let mut s_env: HashMap<String, String> = scalar_param_env.clone();
    for col in hot_cols {
        if lowered_compacts.iter().any(|c| c.dst_col == col.name)
            && !rhs_read_cols.contains(&col.name)
            && !lowered_updates.iter().any(|(u, _)| u == &col.name)
            && !lowered_scans.iter().any(|s| s.dst_col == col.name)
        {
            continue;
        }
        let st_elem = col.ir_ty.mlir_storage_scalar();
        let reg = format!("%sb_{}", col.name);
        if col.ir_ty == IrType::Bool {
            let raw = format!("%sb_raw_{}", col.name);
            let z = format!("%sb_z_{}", col.name);
            let _ = writeln!(
                out,
                "        {raw} = memref.load %col_{}[%r] : memref<{cap_dim}x{st_elem}>",
                col.name
            );
            let _ = writeln!(out, "        {z} = arith.constant 0 : i32");
            let _ = writeln!(out, "        {reg} = arith.cmpi ne, {raw}, {z} : i32");
        } else {
            let _ = writeln!(
                out,
                "        {reg} = memref.load %col_{}[%r] : memref<{cap_dim}x{st_elem}>",
                col.name
            );
        }
        s_env.insert(col.name.clone(), reg);
    }

    let mut sc_emitter = SsaEmitter::new_scalar("        ");
    sc_emitter.set_memref_ctx(&cap_dim, false);
    sc_emitter.set_row_idx("%r");
    let mut scan_val_regs: Vec<String> = Vec::with_capacity(lowered_scans.len());
    for sc in lowered_scans {
        scan_val_regs.push(sc_emitter.emit_expr(&sc.expr, &s_env)?);
    }
    let mut comp_pred_regs: Vec<String> = Vec::with_capacity(lowered_compacts.len());
    for cp in lowered_compacts {
        comp_pred_regs.push(sc_emitter.emit_expr(&cp.pred, &s_env)?);
    }
    out.push_str(&sc_emitter.buf);

    let mut pb_yields: Vec<String> = Vec::with_capacity(total_b_args);
    for (si, sc) in lowered_scans.iter().enumerate() {
        let elem = sc.dst_ty.mlir_scalar();
        let snext = format!("%snext_{si}");
        let scmp = format!("%scmp_{si}");
        emit_typed_monoid_combine(
            &mut out,
            "        ",
            sc.op,
            sc.dst_ty,
            &format!("%sacc_{si}"),
            &scan_val_regs[si],
            &snext,
            &scmp,
        );
        let store_val = match sc.mode {
            ScanMode::Exclusive => format!("%sacc_{si}"),
            ScanMode::Inclusive => snext.clone(),
        };
        let store_wrapped = emit_mlir_narrow_wrap(
            &mut out,
            "        ",
            &store_val,
            sc.decl_ty,
            &format!("sc{si}"),
        );
        let _ = writeln!(
            out,
            "        memref.store {store_wrapped}, %col_{}[%r] : memref<{cap_dim}x{elem}>",
            sc.dst_col
        );
        pb_yields.push(snext);
    }

    if !lowered_compacts.is_empty() {
        let _ = writeln!(out, "        %r_i32 = arith.index_cast %r : index to i32");
    }
    for (ci, cp) in lowered_compacts.iter().enumerate() {
        let cnext = format!("%cnext_{ci}");
        let pred_r = &comp_pred_regs[ci];
        let _ = writeln!(out, "        {cnext} = scf.if {pred_r} -> (index) {{");
        let _ = writeln!(
            out,
            "          memref.store %r_i32, %col_{}[%ccnt_{ci}] : memref<{cap_dim}xi32>",
            cp.dst_col
        );
        let _ = writeln!(
            out,
            "          %cinc_{ci} = arith.addi %ccnt_{ci}, %c1 : index"
        );
        let _ = writeln!(out, "          scf.yield %cinc_{ci} : index");
        let _ = writeln!(out, "        }} else {{");
        let _ = writeln!(out, "          scf.yield %ccnt_{ci} : index");
        let _ = writeln!(out, "        }}");
        pb_yields.push(cnext);
    }

    let _ = writeln!(
        out,
        "        scf.yield {} : {}",
        pb_yields.join(", "),
        pb_tys.join(", ")
    );
    let _ = writeln!(out, "      }}");

    for (ci, cp) in lowered_compacts.iter().enumerate() {
        let res_idx = lowered_scans.len() + ci;
        let final_cnt = if total_b_args == 1 {
            "%pb_res".to_string()
        } else {
            format!("%pb_res#{res_idx}")
        };
        let _ = writeln!(
            out,
            "      scf.for %tail_{ci} = {final_cnt} to %c_cap step %c1 {{"
        );
        let _ = writeln!(
            out,
            "        memref.store %c_neg1_i32, %col_{}[%tail_{ci}] : memref<{cap_dim}xi32>",
            cp.dst_col
        );
        let _ = writeln!(out, "      }}");
    }

    let _ = writeln!(out, "    }}");
    let _ = writeln!(out, "    return");
    let _ = writeln!(out, "  }}");
    let _ = writeln!(out, "}}");
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_cpu_vector_plan(
    entry_sym: &str,
    cap: usize,
    lanes: usize,
    tile_steps: usize,
    dynamic_capacity: bool,
    hot_cols: &[HotColPlan],
    params: &[ParamSpec],
    lowered_reduces: &[(ReduceOp, LoweredExpr)],
    lowered_updates: &[(String, LoweredExpr)],
) -> Result<String, String> {
    let cap_dim = if dynamic_capacity { "?".to_string() } else { cap.to_string() };
    if lanes < 2 || (!dynamic_capacity && !cap.is_multiple_of(lanes)) {
        return Err(format!(
            "table capacity ({cap}) must be divisible by AoSoA SIMD lanes ({lanes} >= 2)"
        ));
    }

    let k_red = lowered_reduces.len();
    let out_stride = k_red.max(1);
    let out_len = tile_steps * out_stride;
    let ident_f = lowered_reduces
        .first()
        .map(|(op, _)| op.identity_f32())
        .unwrap_or(0.0);

    let mut out = String::new();
    let _ = writeln!(out, "module {{");
    let _ = writeln!(out, "  func.func @{entry_sym}(");
    for col in hot_cols {
        let elem = col.ir_ty.mlir_storage_scalar();
        let _ = writeln!(
            out,
            "    %col_{}: memref<{cap_dim}x{elem}> {{llvm.noalias}},",
            col.name
        );
    }
    if dynamic_capacity && !params.is_empty() {
        let _ = writeln!(
            out,
            "    %out: memref<{out_len}xf32> {{llvm.noalias}},"
        );
        let _ = writeln!(
            out,
            "    %params: memref<{}xi32> {{llvm.noalias}}",
            params.len()
        );
    } else {
        let _ = writeln!(
            out,
            "    %out: memref<{out_len}xf32> {{llvm.noalias}}"
        );
    }
    let _ = writeln!(out, "  ) attributes {{ llvm.emit_c_interface }} {{");
    let _ = writeln!(out, "    %c0 = arith.constant 0 : index");
    let _ = writeln!(out, "    %c1 = arith.constant 1 : index");
    let _ = writeln!(out, "    %c_steps = arith.constant {tile_steps} : index");
    if k_red > 1 {
        let _ = writeln!(out, "    %c_k_red = arith.constant {k_red} : index");
    }
    let _ = writeln!(out, "    %c_lanes = arith.constant {lanes} : index");
    if dynamic_capacity {
        let c0_name = &hot_cols[0].name;
        let c0_elem = hot_cols[0].ir_ty.mlir_storage_scalar();
        let _ = writeln!(out, "    %c_cap = memref.dim %col_{c0_name}, %c0 : memref<?x{c0_elem}>");
        let _ = writeln!(out, "    %c_rem = arith.remui %c_cap, %c_lanes : index");
        let _ = writeln!(out, "    %c_vec_end = arith.subi %c_cap, %c_rem : index");
    } else {
        let _ = writeln!(out, "    %c_cap = arith.constant {cap} : index");
        let _ = writeln!(out, "    %c_vec_end = arith.constant {cap} : index");
    }
    let _ = writeln!(out, "    %c_cap_i32 = arith.index_cast %c_cap : index to i32");
    if k_red <= 1 {
        let _ = writeln!(
            out,
            "    %ident_f = arith.constant {} : f32",
            fmt_mlir_f32(ident_f)
        );
    } else {
        for (rk, (rop, _)) in lowered_reduces.iter().enumerate() {
            let _ = writeln!(
                out,
                "    %ident_f_{rk} = arith.constant {} : f32",
                fmt_mlir_f32(rop.identity_f32())
            );
        }
    }

    let mut vec_param_env = HashMap::new();
    let mut scalar_param_env = HashMap::new();
    emit_cpu_params_prolog(
        &mut out,
        "    ",
        params,
        lanes,
        dynamic_capacity,
        &mut vec_param_env,
        &mut scalar_param_env,
    );

    let _ = writeln!(out, "    scf.for %s_init = %c0 to %c_steps step %c1 {{");
    if k_red <= 1 {
        let _ = writeln!(
            out,
            "      memref.store %ident_f, %out[%s_init] : memref<{out_len}xf32>"
        );
    } else {
        let _ = writeln!(out, "      %si_base = arith.muli %s_init, %c_k_red : index");
        for rk in 0..k_red {
            let _ = writeln!(out, "      %c_si_rk_{rk} = arith.constant {rk} : index");
            let _ = writeln!(out, "      %si_slot_{rk} = arith.addi %si_base, %c_si_rk_{rk} : index");
            let _ = writeln!(
                out,
                "      memref.store %ident_f_{rk}, %out[%si_slot_{rk}] : memref<{out_len}xf32>"
            );
        }
    }
    let _ = writeln!(out, "    }}");

    let _ = writeln!(out, "    scf.for %i = %c0 to %c_vec_end step %c_lanes {{");
    for col in hot_cols {
        let st_elem = col.ir_ty.mlir_storage_scalar();
        let st_vty = format!("vector<{lanes}x{st_elem}>");
        if col.ir_ty == IrType::Bool {
            let _ = writeln!(
                out,
                "      %init_raw_{} = vector.load %col_{}[%i] : memref<{cap_dim}x{st_elem}>, {st_vty}",
                col.name, col.name
            );
            let _ = writeln!(
                out,
                "      %init_z_{} = arith.constant dense<0> : {st_vty}",
                col.name
            );
            let _ = writeln!(
                out,
                "      %init_{} = arith.cmpi ne, %init_raw_{}, %init_z_{} : {st_vty}",
                col.name, col.name, col.name
            );
        } else {
            let _ = writeln!(
                out,
                "      %init_{} = vector.load %col_{}[%i] : memref<{cap_dim}x{st_elem}>, {st_vty}",
                col.name, col.name
            );
        }
    }

    let mut_cols: Vec<&HotColPlan> = hot_cols.iter().filter(|c| c.mutated).collect();

    if mut_cols.is_empty() {
        let _ = writeln!(out, "      scf.for %step = %c0 to %c_steps step %c1 {{");
    } else {
        let lhs = if mut_cols.len() == 1 {
            "%final".to_string()
        } else {
            format!("%final:{}", mut_cols.len())
        };
        let iter_bindings: Vec<String> = mut_cols
            .iter()
            .map(|c| format!("%cur_{} = %init_{}", c.name, c.name))
            .collect();
        let ret_tys: Vec<String> = mut_cols.iter().map(|c| c.ir_ty.mlir_vec(lanes)).collect();
        let _ = writeln!(
            out,
            "      {lhs} = scf.for %step = %c0 to %c_steps step %c1 iter_args({}) -> ({}) {{",
            iter_bindings.join(", "),
            ret_tys.join(", ")
        );
    }

    let mut env: HashMap<String, String> = vec_param_env;
    for col in hot_cols {
        if col.mutated {
            env.insert(col.name.clone(), format!("%cur_{}", col.name));
        } else {
            env.insert(col.name.clone(), format!("%init_{}", col.name));
        }
    }

    let mut emitter = SsaEmitter::new_vector(lanes, "        ");
    emitter.set_memref_ctx(&cap_dim, false);
    emitter.set_row_idx("%i");
    for (rk, (red_op, red_expr)) in lowered_reduces.iter().enumerate() {
        let red_vec = emitter.emit_expr(red_expr, &env)?;
        let chunk_val = emitter.fresh("red_v_");
        let prev_out = emitter.fresh("prev_out_");
        let next_out = emitter.fresh("next_out_");
        let cmp_tmp = emitter.fresh("rcmp_");
        let f_vec_ty = IrType::F32.mlir_vec(lanes);
        let vec_red_kind = match red_op {
            ReduceOp::Add | ReduceOp::Count => "add",
            ReduceOp::Min => "minnumf",
            ReduceOp::Max => "maxnumf",
        };
        let slot_reg = if k_red == 1 {
            "%step".to_string()
        } else {
            let base = emitter.fresh("ob_");
            let off = emitter.fresh("oo_");
            let sl = emitter.fresh("os_");
            let _ = writeln!(emitter.buf, "        {base} = arith.muli %step, %c_k_red : index");
            let _ = writeln!(emitter.buf, "        {off} = arith.constant {rk} : index");
            let _ = writeln!(emitter.buf, "        {sl} = arith.addi {base}, {off} : index");
            sl
        };
        let _ = writeln!(
            emitter.buf,
            "        {chunk_val} = vector.reduction <{vec_red_kind}>, {red_vec} : {f_vec_ty} into f32"
        );
        let _ = writeln!(
            emitter.buf,
            "        {prev_out} = memref.load %out[{slot_reg}] : memref<{out_len}xf32>"
        );
        emit_scalar_reduce_combine(
            &mut emitter.buf,
            "        ",
            *red_op,
            &prev_out,
            &chunk_val,
            &next_out,
            &cmp_tmp,
        );
        let _ = writeln!(
            emitter.buf,
            "        memref.store {next_out}, %out[{slot_reg}] : memref<{out_len}xf32>"
        );
    }

    let mut next_regs: HashMap<String, String> = HashMap::new();
    for (u_col, u_expr) in lowered_updates {
        let r = emitter.emit_expr(u_expr, &env)?;
        next_regs.insert(u_col.clone(), r);
    }

    out.push_str(&emitter.buf);

    if !mut_cols.is_empty() {
        let yield_vals: Vec<String> = mut_cols
            .iter()
            .map(|c| next_regs[&c.name].clone())
            .collect();
        let yield_tys: Vec<String> = mut_cols.iter().map(|c| c.ir_ty.mlir_vec(lanes)).collect();
        let _ = writeln!(
            out,
            "        scf.yield {} : {}",
            yield_vals.join(", "),
            yield_tys.join(", ")
        );
    }
    let _ = writeln!(out, "      }}");

    for (idx, col) in mut_cols.iter().enumerate() {
        let val_ref = if mut_cols.len() == 1 {
            "%final".to_string()
        } else {
            format!("%final#{idx}")
        };
        let elem = col.ir_ty.mlir_storage_scalar();
        let st_vty = format!("vector<{lanes}x{elem}>");
        let sreg = if col.ir_ty == IrType::Bool {
            let ext = format!("%final_ext_{}", col.name);
            let _ = writeln!(
                out,
                "      {ext} = arith.extui {val_ref} : vector<{lanes}xi1> to {st_vty}"
            );
            ext
        } else {
            val_ref
        };
        let _ = writeln!(
            out,
            "      vector.store {sreg}, %col_{}[%i] : memref<{cap_dim}x{elem}>, {st_vty}",
            col.name
        );
    }
    let _ = writeln!(out, "    }}");

    if dynamic_capacity {
        let _ = writeln!(out, "    scf.for %it = %c_vec_end to %c_cap step %c1 {{");
        for col in hot_cols {
            let st_elem = col.ir_ty.mlir_storage_scalar();
            if col.ir_ty == IrType::Bool {
                let _ = writeln!(
                    out,
                    "      %tinit_raw_{} = memref.load %col_{}[%it] : memref<{cap_dim}x{st_elem}>",
                    col.name, col.name
                );
                let _ = writeln!(
                    out,
                    "      %tinit_z_{} = arith.constant 0 : i32",
                    col.name
                );
                let _ = writeln!(
                    out,
                    "      %tinit_{} = arith.cmpi ne, %tinit_raw_{}, %tinit_z_{} : i32",
                    col.name, col.name, col.name
                );
            } else {
                let _ = writeln!(
                    out,
                    "      %tinit_{} = memref.load %col_{}[%it] : memref<{cap_dim}x{st_elem}>",
                    col.name, col.name
                );
            }
        }
        if mut_cols.is_empty() {
            let _ = writeln!(out, "      scf.for %tstep = %c0 to %c_steps step %c1 {{");
        } else {
            let lhs = if mut_cols.len() == 1 {
                "%tfinal".to_string()
            } else {
                format!("%tfinal:{}", mut_cols.len())
            };
            let iter_bindings: Vec<String> = mut_cols
                .iter()
                .map(|c| format!("%tcur_{} = %tinit_{}", c.name, c.name))
                .collect();
            let ret_tys: Vec<&str> = mut_cols.iter().map(|c| c.ir_ty.mlir_scalar()).collect();
            let _ = writeln!(
                out,
                "      {lhs} = scf.for %tstep = %c0 to %c_steps step %c1 iter_args({}) -> ({}) {{",
                iter_bindings.join(", "),
                ret_tys.join(", ")
            );
        }
        let mut tenv: HashMap<String, String> = scalar_param_env;
        for col in hot_cols {
            if col.mutated {
                tenv.insert(col.name.clone(), format!("%tcur_{}", col.name));
            } else {
                tenv.insert(col.name.clone(), format!("%tinit_{}", col.name));
            }
        }
        let mut temitter = SsaEmitter::new_scalar("        ");
        temitter.set_prefix("tl_");
        temitter.set_memref_ctx(&cap_dim, false);
        temitter.set_row_idx("%it");
        for (rk, (red_op, red_expr)) in lowered_reduces.iter().enumerate() {
            let red_s = temitter.emit_expr(red_expr, &tenv)?;
            let prev_out = temitter.fresh("pout_");
            let next_out = temitter.fresh("nout_");
            let cmp_tmp = temitter.fresh("rcmp_");
            let slot_reg = if k_red == 1 {
                "%tstep".to_string()
            } else {
                let base = temitter.fresh("tob_");
                let off = temitter.fresh("too_");
                let sl = temitter.fresh("tos_");
                let _ = writeln!(temitter.buf, "        {base} = arith.muli %tstep, %c_k_red : index");
                let _ = writeln!(temitter.buf, "        {off} = arith.constant {rk} : index");
                let _ = writeln!(temitter.buf, "        {sl} = arith.addi {base}, {off} : index");
                sl
            };
            let _ = writeln!(
                temitter.buf,
                "        {prev_out} = memref.load %out[{slot_reg}] : memref<{out_len}xf32>"
            );
            emit_scalar_reduce_combine(
                &mut temitter.buf,
                "        ",
                *red_op,
                &prev_out,
                &red_s,
                &next_out,
                &cmp_tmp,
            );
            let _ = writeln!(
                temitter.buf,
                "        memref.store {next_out}, %out[{slot_reg}] : memref<{out_len}xf32>"
            );
        }
        let mut tnext_regs: HashMap<String, String> = HashMap::new();
        for (u_col, u_expr) in lowered_updates {
            let r = temitter.emit_expr(u_expr, &tenv)?;
            tnext_regs.insert(u_col.clone(), r);
        }
        out.push_str(&temitter.buf);
        if !mut_cols.is_empty() {
            let yield_vals: Vec<String> = mut_cols
                .iter()
                .map(|c| tnext_regs[&c.name].clone())
                .collect();
            let yield_tys: Vec<&str> = mut_cols.iter().map(|c| c.ir_ty.mlir_scalar()).collect();
            let _ = writeln!(
                out,
                "        scf.yield {} : {}",
                yield_vals.join(", "),
                yield_tys.join(", ")
            );
        }
        let _ = writeln!(out, "      }}");
        for (idx, col) in mut_cols.iter().enumerate() {
            let val_ref = if mut_cols.len() == 1 {
                "%tfinal".to_string()
            } else {
                format!("%tfinal#{idx}")
            };
            let elem = col.ir_ty.mlir_storage_scalar();
            let sreg = if col.ir_ty == IrType::Bool {
                let ext = format!("%tfinal_ext_{}", col.name);
                let _ = writeln!(out, "      {ext} = arith.extui {val_ref} : i1 to i32");
                ext
            } else {
                val_ref
            };
            let _ = writeln!(
                out,
                "      memref.store {sreg}, %col_{}[%it] : memref<{cap_dim}x{elem}>",
                col.name
            );
        }
        let _ = writeln!(out, "    }}");
    }

    let _ = writeln!(out, "    return");
    let _ = writeln!(out, "  }}");
    let _ = writeln!(out, "}}");
    Ok(out)
}

