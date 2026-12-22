use erminea_cli::{init_proj, load_spec_and_sched, max_slice_abs_diff, next_tmp_seq, verify_spec_protocols};
use erminea_ir::{action_codegen, compile_kernel_plan, host_proto_c, probe_mlir_toolchain};
use erminea_judge::host_autotune;
use erminea_judge::{
    check_kernel_columns_and_reduce_equivalence, prove_host_protocol_smt,
    prove_kernel_schedule_smt, prove_spec_actions_smt_with_lock,
    run_dynamic_cpu_words_kernel_so, VulkanComputeRunner,
};
use erminea_spec::host_proto::validate_host_spec_and_schedule;
use erminea_spec::{parse_spec_sexp_from_path, synthesize_typed_columns};
use std::env;
use std::fs;
use std::path::Path;

use erminea_ir::parse_schedule_sexp;
use erminea_judge::prove_spec_actions_smt;
use erminea_spec::host_proto::{load_host_schedule_sexp, load_host_spec_sexp};
use erminea_spec::{expand_spec_sexp_from_path, parse_spec_sexp, run_spec_kernel_typed};
use std::path::PathBuf;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn parses_and_compiles_all_poly_synth_example_sexps() {
    let dir = repo_root().join("examples/poly_synth");
    let spec_p = dir.join("synth.spec.sexp");
    let spec_str = spec_p.to_string_lossy().into_owned();

    for sched_file in [
        "synth_cpu_avx2_tiled.sched.sexp",
        "synth_cpu_avx512.sched.sexp",
        "synth_gpu_vulkan.sched.sexp",
        "synth_bad_approx.sched.sexp",
    ] {
        let sched_p = dir.join(sched_file);
        let sched_str = sched_p.to_string_lossy().into_owned();
        let (spec, sched) =
            load_spec_and_sched(&spec_str, &sched_str).expect("parse example sexp");
        let (proto_ok, _) = verify_spec_protocols(&spec);
        assert!(proto_ok, "protocol must hold for {sched_file}");
        let plan = compile_kernel_plan(&spec, &sched, None).expect("compile mlir plan");
        assert!(!plan.mlir_source.is_empty());

        let tbl = &spec.tables[0];
        let kern = &spec.kernels[0];
        let mut cols = synthesize_typed_columns(tbl);
        let outs = run_spec_kernel_typed(tbl, kern, &mut cols, plan.tile_steps)
            .expect("run spec interpreter");
        assert_eq!(outs.len(), plan.tile_steps);
    }
}

#[test]
fn parses_and_interprets_priority3_event_and_layout_specs() {
    for rel in [
        "examples/event_analytics/telemetry_sla.spec.sexp",
        "examples/event_analytics/telemetry_count.spec.sexp",
        "examples/box_layout/flex_layout.spec.sexp",
    ] {
        let p = repo_root().join(rel);
        let spec = parse_spec_sexp_from_path(&p).expect("parse priority-3 spec");
        let (proto_ok, _) = verify_spec_protocols(&spec);
        assert!(proto_ok, "protocol check failed for {rel}");

        let tbl = &spec.tables[0];
        let kern = &spec.kernels[0];
        let mut cols = synthesize_typed_columns(tbl);
        let outs = run_spec_kernel_typed(tbl, kern, &mut cols, 4).expect("run typed spec");
        assert_eq!(outs.len(), 4);
        assert!(outs.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn proves_rhifill_core_spec_and_catches_last_pane_session_clobber_bug() {
    let dir = repo_root().join("examples/rhifill_core");
    let spec_p = dir.join("rhifill_core.spec.sexp");
    let spec = parse_spec_sexp_from_path(&spec_p).expect("parse rhifill_core.spec.sexp via includes");
    let spec_src = expand_spec_sexp_from_path(&spec_p).expect("expand rhifill_core.spec.sexp");

    let (proto_ok, _) = verify_spec_protocols(&spec);
    assert!(proto_ok, "AsyncPtySessionSave protocol must pass BFS");

    let act_rep = prove_spec_actions_smt(&spec);
    assert!(act_rep.all_proved, "all 24 QF_ABVFP obligations must pass: {act_rep:?}");
    assert_eq!(act_rep.obligations.len(), 24);

    for sched_name in ["rhifill_core_cpu.sched.sexp", "rhifill_core_gpu.sched.sexp"] {
        let sched_src = fs::read_to_string(dir.join(sched_name)).expect("read rhifill sched");
        let sched = parse_schedule_sexp(&sched_src).expect("parse rhifill sched");
        let plan = compile_kernel_plan(&spec, &sched, None).expect("compile rhifill plan");
        assert_eq!(plan.hot_columns.len(), 4);
    }

    // Plant historical Rhifill commit f952019 bug: clobber saved session count with 0 on last exit
    let buggy_src = spec_src.replace(
        "(set_state session_freeze (if (> session_epoch 0) 1 session_freeze))",
        "(set_state session_saved_slots 0)",
    );
    let mut buggy_spec = parse_spec_sexp(&buggy_src).expect("parse buggy rhifill spec");
    buggy_spec.discrete_actions.retain(|a| a.name == "reap_last_slot");
    let buggy_rep = prove_spec_actions_smt(&buggy_spec);
    assert!(!buggy_rep.all_proved, "Bitwuzla must reject empty session clobber bug");
    let reap_ob = buggy_rep
        .obligations
        .iter()
        .find(|o| o.name == "action::reap_last_slot")
        .expect("reap_last_slot obligation");
    assert!(!reap_ob.passed);
    assert_eq!(
        reap_ob.violated_clause.as_deref(),
        Some("invariant:inv_session_protected_on_last_pane_exit")
    );
}

#[test]
fn catches_rhifill_2d_drag_focus_and_busy_modal_mutations() {
    let spec_p = repo_root().join("examples/rhifill_core/rhifill_core.spec.sexp");
    let spec_src = expand_spec_sexp_from_path(&spec_p).expect("expand rhifill_core.spec.sexp");

    // 1) Plant a 2D divider-drag min-size clamp bug (allow first child width to collapse to 0px)
    let unclamped_src = spec_src.replace(
        "(at min_w_px (at child_first div_node))\n           (- (- (at pane_width_px div_node) 4) (at min_w_px (at child_second div_node))))",
        "0\n             (- (at pane_width_px div_node) 4))",
    );
    assert_ne!(unclamped_src, spec_src, "unclamped replacement must match");
    let mut unclamped_spec = parse_spec_sexp(&unclamped_src).expect("parse unclamped 2D drag spec");
    unclamped_spec.discrete_actions.retain(|a| a.name == "drag_divider_horizontal");
    let unclamped_rep = prove_spec_actions_smt(&unclamped_spec);
    assert!(
        !unclamped_rep.all_proved,
        "Bitwuzla must reject unclamped 2D divider drag violating subtree minimum size"
    );
    let drag_ob = unclamped_rep
        .obligations
        .iter()
        .find(|o| o.name == "action::drag_divider_horizontal")
        .expect("drag_divider_horizontal obligation");
    assert!(!drag_ob.passed);

    // 2) Plant a 2D directional focus bug: allow `focus_direction_2d` to land on internal split nodes (`node_kind != 0`)
    let dir_idx = spec_src.find("(action focus_direction_2d").expect("focus_direction_2d in spec");
    let nonleaf_focus_src = format!(
        "{}{}",
        &spec_src[..dir_idx],
        spec_src[dir_idx..].replacen(
            "(= (at node_kind target) 1)\n                 (= (& (at slot_flags target) 0x01) 1)",
            "(!= (at node_kind target) 0)",
            1
        )
    );
    assert_ne!(nonleaf_focus_src, spec_src, "non-leaf focus replacement must match");
    let mut nonleaf_spec = parse_spec_sexp(&nonleaf_focus_src).expect("parse non-leaf focus spec");
    nonleaf_spec.discrete_actions.retain(|a| a.name == "focus_direction_2d");
    let nonleaf_rep = prove_spec_actions_smt(&nonleaf_spec);
    assert!(
        !nonleaf_rep.all_proved,
        "Bitwuzla must reject 2D directional focus transition to non-leaf internal split nodes"
    );
    let nav_ob = nonleaf_rep
        .obligations
        .iter()
        .find(|o| o.name == "action::focus_direction_2d")
        .expect("focus_direction_2d obligation");
    assert!(!nav_ob.passed);
    assert_eq!(
        nav_ob.violated_clause.as_deref(),
        Some("invariant:inv_focus_always_live_and_tab_synced")
    );

    // 3) Plant a busy-modal dangling-slot bug in `confirm_close_split_leaf_2d`: forget to clear `confirm_mode = 0`
    let csplit_idx = spec_src
        .find("(action confirm_close_split_leaf_2d")
        .expect("confirm_close_split_leaf_2d in spec");
    let dangling_modal_src = format!(
        "{}{}",
        &spec_src[..csplit_idx],
        spec_src[csplit_idx..].replacen("(set_state confirm_mode 0)", "(set_state confirm_mode 1)", 1)
    );
    assert_ne!(dangling_modal_src, spec_src, "dangling modal replacement must match");
    let mut dangling_spec = parse_spec_sexp(&dangling_modal_src).expect("parse dangling modal spec");
    dangling_spec.discrete_actions.retain(|a| a.name == "confirm_close_split_leaf_2d");
    let dangling_rep = prove_spec_actions_smt(&dangling_spec);
    assert!(
        !dangling_rep.all_proved,
        "Bitwuzla must reject leaving confirm_mode=1 after freeing busy 2D split leaf"
    );
    let csplit_ob = dangling_rep
        .obligations
        .iter()
        .find(|o| o.name == "action::confirm_close_split_leaf_2d")
        .expect("confirm_close_split_leaf_2d obligation");
    assert!(!csplit_ob.passed);
    assert_eq!(
        csplit_ob.violated_clause.as_deref(),
        Some("invariant:inv_confirm_modal_guards_live_busy_agent")
    );
}

#[test]
fn proves_and_executes_box_layout_scan_and_compact_on_cpu_and_gpu_silicon() {
    let dir = repo_root().join("examples/box_layout");
    let spec = parse_spec_sexp_from_path(&dir.join("flex_layout.spec.sexp"))
        .expect("parse flex_layout.spec.sexp");
    let act_rep = prove_spec_actions_smt(&spec);
    assert!(act_rep.all_proved, "flex_layout QF_ABVFP actions must pass");

    let tbl = &spec.tables[0];
    let kern = &spec.kernels[0];
    assert_eq!(kern.scans.len(), 1);
    assert_eq!(kern.compacts.len(), 1);

    let init_cols = synthesize_typed_columns(tbl);

    for (sched_file, is_gpu) in [
        ("flex_layout_cpu.sched.sexp", false),
        ("flex_layout_gpu.sched.sexp", true),
    ] {
        let sched_src = fs::read_to_string(dir.join(sched_file)).expect("read flex sched");
        let sched = parse_schedule_sexp(&sched_src).expect("parse flex sched");
        let smt_rep = prove_kernel_schedule_smt(tbl, kern, &sched.kernel_schedules[0]);
        assert!(
            smt_rep.all_proved,
            "Bitwuzla QF_BVFP kernel obligations failed for {sched_file}: {smt_rep:?}"
        );
        assert_eq!(smt_rep.obligations.len(), 7);

        let plan = compile_kernel_plan(&spec, &sched, None).expect("compile flex plan");
        let mut spec_cols = init_cols.clone();
        let spec_outs = run_spec_kernel_typed(tbl, kern, &mut spec_cols, plan.tile_steps)
            .expect("run spec oracle");

        // Check Oracle `visible_ids` partition structure and `computed_x` prefix invariant
        let erminea_spec::ColBuffer::U32(ref oracle_vis) = spec_cols["visible_ids"] else {
            panic!("visible_ids must be U32");
        };
        let erminea_spec::ColBuffer::U32(ref oracle_flags) = spec_cols["style_flags"] else {
            panic!("style_flags must be U32");
        };
        let erminea_spec::ColBuffer::F32(ref oracle_w) = spec_cols["computed_w"] else {
            panic!("computed_w must be F32");
        };
        let erminea_spec::ColBuffer::F32(ref oracle_x) = spec_cols["computed_x"] else {
            panic!("computed_x must be F32");
        };
        let expected_vis: Vec<u32> = (0..tbl.capacity)
            .filter(|&r| (oracle_flags[r] & 1) == 1)
            .map(|r| r as u32)
            .collect();
        assert!(!expected_vis.is_empty() && expected_vis.len() < tbl.capacity);
        assert_eq!(&oracle_vis[..expected_vis.len()], expected_vis.as_slice());
        assert!(oracle_vis[expected_vis.len()..]
            .iter()
            .all(|&v| v == u32::MAX));
        assert_eq!(oracle_x[0], 0.0);
        let total_w_f32: f32 = oracle_w.iter().copied().fold(0.0f32, |a, b| a + b);
        let total_w_f64: f64 = oracle_w.iter().map(|&w| w as f64).sum();
        let last_end_f32 = oracle_x[tbl.capacity - 1] + oracle_w[tbl.capacity - 1];
        let last_end = (oracle_x[tbl.capacity - 1] as f64) + (oracle_w[tbl.capacity - 1] as f64);
        assert_eq!(
            last_end_f32, total_w_f32,
            "f32 exclusive scan tail must match sequential f32 sum (last_end={last_end}, total_f64={total_w_f64})"
        );
        assert!(
            (last_end - total_w_f64).abs() < 2.0,
            "f32 exclusive scan drift vs f64 unexpectedly large: {}",
            (last_end - total_w_f64).abs()
        );

        let (Some(tc), _) = probe_mlir_toolchain() else {
            continue;
        };
        let mut hw_col_words: Vec<Vec<u32>> = plan
            .hot_columns
            .iter()
            .map(|hc| init_cols[&hc.name].to_raw_u32_words())
            .collect();

        if !is_gpu {
            let so_path = env::temp_dir().join(format!(
                "erminea_test_flex_cpu_{}_{}.so",
                std::process::id(),
                next_tmp_seq()
            ));
            tc.compile_cpu_shared_lib(&plan.mlir_source, &so_path)
                .expect("compile CPU flex .so");
            let mut hw_outs = vec![0.0f32; plan.output_buffer_len];
            {
                let mut slices: Vec<&mut [u32]> =
                    hw_col_words.iter_mut().map(|v| v.as_mut_slice()).collect();
                run_dynamic_cpu_words_kernel_so(
                    &so_path,
                    &plan.entry_symbol,
                    &mut slices,
                    &mut hw_outs,
                    2,
                )
                .expect("run CPU flex .so");
            }
            let _ = fs::remove_file(&so_path);
            let max_red_err = max_slice_abs_diff(&spec_outs, &hw_outs);
            let (ok, _, _, _) = check_kernel_columns_and_reduce_equivalence(
                kern,
                &plan.hot_columns,
                plan.capacity,
                plan.tile_steps,
                &spec_outs,
                &hw_outs,
                max_red_err,
                &spec_cols,
                &hw_col_words,
                hw_outs.iter().all(|v| v.is_finite()),
            );
            assert!(ok, "CPU silicon equivalence failed for flex_layout");
            let vis_pos = plan
                .hot_columns
                .iter()
                .position(|c| c.name == "visible_ids")
                .unwrap();
            assert_eq!(
                hw_col_words[vis_pos], *oracle_vis,
                "CPU visible_ids compaction must match Oracle bit-for-bit"
            );
        } else if let Ok(runner) = VulkanComputeRunner::new() {
            let spv_path = env::temp_dir().join(format!(
                "erminea_test_flex_gpu_{}_{}.spv",
                std::process::id(),
                next_tmp_seq()
            ));
            let spv_words = tc
                .compile_gpu_spirv(&plan.mlir_source, &spv_path)
                .expect("compile GPU flex .spv");
            let _ = fs::remove_file(&spv_path);
            let ident_bits = plan.reduce_op.unwrap().identity_f32().to_bits();
            let mut gpu_raw = vec![ident_bits; plan.output_buffer_len];
            {
                let mut bindings: Vec<&mut [u32]> =
                    hw_col_words.iter_mut().map(|v| v.as_mut_slice()).collect();
                bindings.push(gpu_raw.as_mut_slice());
                runner
                    .run_word_storage_kernel_ext(
                        &spv_words,
                        &plan.entry_symbol,
                        plan.gpu_num_workgroups as u32,
                        &mut bindings,
                        2,
                        plan.device_local_vram,
                    )
                    .expect("run GPU flex .spv");
            }
            let hw_outs: Vec<f32> = gpu_raw.iter().map(|&w| f32::from_bits(w)).collect();
            let max_red_err = max_slice_abs_diff(&spec_outs, &hw_outs);
            let (ok, _, _, _) = check_kernel_columns_and_reduce_equivalence(
                kern,
                &plan.hot_columns,
                plan.capacity,
                plan.tile_steps,
                &spec_outs,
                &hw_outs,
                max_red_err,
                &spec_cols,
                &hw_col_words,
                hw_outs.iter().all(|v| v.is_finite()),
            );
            assert!(ok, "GPU silicon equivalence failed for flex_layout");
            let vis_pos = plan
                .hot_columns
                .iter()
                .position(|c| c.name == "visible_ids")
                .unwrap();
            assert_eq!(
                hw_col_words[vis_pos], *oracle_vis,
                "GPU visible_ids compaction must match Oracle bit-for-bit"
            );
        }
    }
}


#[test]
fn proves_and_executes_def_lookup_sqrt_log2_exp2_on_cpu_and_gpu_silicon() {
    use erminea_ir::parse_schedule_sexp;
    use erminea_judge::{check_kernel_columns_and_reduce_equivalence, VulkanComputeRunner};
    use erminea_spec::{run_spec_kernel_typed, ColBuffer};

    let spec_src = r#"
    (spec dsp_lut_silicon
      (def (sq u) (* u u))
      (def (rms2 a b) (sqrt (* 0.5 (+ (sq a) (sq b)))))
      (def (db_to_lin db) (exp2 (* db 0.1660964)))
      (def (lin_to_db lin) (* (log2 lin) 6.0205999))

      (table AudioGrid (key id u32) (capacity 64)
        (grid gw gh)
        (param gw i32 8 (range 1 1024))
        (param gh i32 8 (range 1 1024))
        (param delay i32 5 (range 0 63))
        (col ring f32 (range -1.0 1.0))
        (col curve_2d f32 (range -12.0 12.0))
        (col out_sig f32 (range -64.0 64.0)))

      (kernel synth_fx (table AudioGrid)
        (equivalence (max_abs_err 5.0e-4) (forbid_nan_inf true))
        (update out_sig
          (let ((tap_a (lookup ring (- (to_i32 id) delay) wrap))
                (tap_b (lookup ring (+ (to_i32 id) 2) clamp))
                (gx (& (to_i32 id) 7))
                (gy (>> (to_i32 id) 3))
                (db (lookup_2d curve_2d (- gx 2) (+ gy 1) reflect101))
                (env (rms2 tap_a tap_b)))
            (* (db_to_lin db) (+ tap_a (* 0.05 (lin_to_db (+ env 0.125)))))))
        (reduce add out_sig)))
    "#;
    let cpu_sched_src = r#"
    (schedule cpu_s (binds_spec dsp_lut_silicon)
      (layout AudioGrid
        (hot (aosoa (lanes 8) (align 64)) (cols ring curve_2d out_sig)))
      (kernel_schedule synth_fx
        (target cpu "+avx2,+fma")
        (tile_steps 1)
        (contract_fma true)))
    "#;
    let gpu_sched_src = r#"
    (schedule gpu_s (binds_spec dsp_lut_silicon)
      (layout AudioGrid
        (hot (gpu_tiled (workgroup 64) (tile_items 64)) (cols ring curve_2d out_sig)))
      (kernel_schedule synth_fx
        (target gpu "vulkan1.3")
        (tile_steps 1)
        (contract_fma true)))
    "#;

    let spec = parse_spec_sexp(spec_src).unwrap();
    let tbl = &spec.tables[0];
    let kern = &spec.kernels[0];

    let mut init_cols = std::collections::HashMap::new();
    let ring_vals: Vec<f32> = (0..64)
        .map(|i| ((i as f32) * 0.37).sin() * 0.85)
        .collect();
    let lut_vals: Vec<f32> = (0..64)
        .map(|i| -9.0 + 18.0 * ((i as f32) / 63.0))
        .collect();
    init_cols.insert("ring".to_string(), ColBuffer::F32(ring_vals));
    init_cols.insert("curve_2d".to_string(), ColBuffer::F32(lut_vals));
    init_cols.insert("out_sig".to_string(), ColBuffer::F32(vec![0.0; 64]));

    let mut spec_cols = init_cols.clone();
    let spec_outs = run_spec_kernel_typed(tbl, kern, &mut spec_cols, 1).unwrap();
    assert!(spec_outs[0].is_finite());

    for (is_gpu, sched_src) in [(false, cpu_sched_src), (true, gpu_sched_src)] {
        let sched = parse_schedule_sexp(sched_src).unwrap();
        let ks = &sched.kernel_schedules[0];
        let smt = prove_kernel_schedule_smt(tbl, kern, ks);
        assert!(smt.all_proved, "Bitwuzla proof failed (gpu={is_gpu}): {smt:?}");

        let plan = compile_kernel_plan(&spec, &sched, Some("synth_fx")).unwrap();
        let (Some(tc), _) = probe_mlir_toolchain() else {
            continue;
        };
        let mut hw_col_words: Vec<Vec<u32>> = plan
            .hot_columns
            .iter()
            .map(|hc| init_cols[&hc.name].to_raw_u32_words())
            .collect();

        if !is_gpu {
            let so_path = env::temp_dir().join(format!(
                "erminea_test_dsp_lut_cpu_{}_{}.so",
                std::process::id(),
                next_tmp_seq()
            ));
            tc.compile_cpu_shared_lib(&plan.mlir_source, &so_path)
                .expect("compile CPU dsp_lut .so");
            let mut hw_outs = vec![0.0f32; plan.output_buffer_len];
            {
                let mut slices: Vec<&mut [u32]> =
                    hw_col_words.iter_mut().map(|v| v.as_mut_slice()).collect();
                run_dynamic_cpu_words_kernel_so(
                    &so_path,
                    &plan.entry_symbol,
                    &mut slices,
                    &mut hw_outs,
                    2,
                )
                .expect("run CPU dsp_lut .so");
            }
            let _ = fs::remove_file(&so_path);
            let max_red_err = (spec_outs[0] - hw_outs[0]).abs() as f64;
            let (ok, _, _, max_col_err) = check_kernel_columns_and_reduce_equivalence(
                kern,
                &plan.hot_columns,
                plan.capacity,
                plan.tile_steps,
                &spec_outs,
                &hw_outs,
                max_red_err,
                &spec_cols,
                &hw_col_words,
                hw_outs.iter().all(|v| v.is_finite()),
            );
            assert!(
                ok && max_col_err < 1e-5,
                "CPU silicon parity failed: ok={ok} max_col_err={max_col_err} max_red_err={max_red_err}"
            );
        } else if let Ok(runner) = VulkanComputeRunner::new() {
            let spv_path = env::temp_dir().join(format!(
                "erminea_test_dsp_lut_gpu_{}_{}.spv",
                std::process::id(),
                next_tmp_seq()
            ));
            let spv_words = tc
                .compile_gpu_spirv(&plan.mlir_source, &spv_path)
                .expect("compile GPU dsp_lut .spv");
            let _ = fs::remove_file(&spv_path);
            let ident_bits = plan.reduce_op.unwrap().identity_f32().to_bits();
            let mut gpu_raw = vec![ident_bits; plan.output_buffer_len];
            {
                let mut bindings: Vec<&mut [u32]> =
                    hw_col_words.iter_mut().map(|v| v.as_mut_slice()).collect();
                bindings.push(gpu_raw.as_mut_slice());
                runner
                    .run_word_storage_kernel_ext(
                        &spv_words,
                        &plan.entry_symbol,
                        plan.gpu_num_workgroups as u32,
                        &mut bindings,
                        2,
                        plan.device_local_vram,
                    )
                    .expect("run GPU dsp_lut .spv");
            }
            let hw_outs: Vec<f32> = gpu_raw.iter().map(|&w| f32::from_bits(w)).collect();
            let max_red_err = (spec_outs[0] - hw_outs[0]).abs() as f64;
            let (ok, _, _, max_col_err) = check_kernel_columns_and_reduce_equivalence(
                kern,
                &plan.hot_columns,
                plan.capacity,
                plan.tile_steps,
                &spec_outs,
                &hw_outs,
                max_red_err,
                &spec_cols,
                &hw_col_words,
                hw_outs.iter().all(|v| v.is_finite()),
            );
            assert!(
                ok && max_col_err < 1e-5,
                "GPU silicon parity failed: ok={ok} max_col_err={max_col_err} max_red_err={max_red_err}"
            );
        }
    }
}

#[test]
fn proves_gradual_bounded_and_assumed_actions_with_lock_and_c11_asserts() {
    let src = r#"
    (spec gradual_demo
      (table Nodes (key id u32) (capacity 64)
        (col width_px u32 (range 0 16384))
        (col term_cols u32 (range 0 2048)))
      (state active_node u32 (init 1) (range 0 63))

      (action resize_proved (table Nodes)
        (verify proved)
        (params (id u32) (w u32 (range 64 4096)))
        (requires (< id capacity))
        (set_col width_px id w)
        (ensures (>= (at width_px id) 64)))

      (action rebalance_small_scope (table Nodes)
        (verify (bounded 8))
        (params (id u32))
        (requires (< id capacity))
        (set_col width_px id 128)
        (ensures (= (at width_px id) 128)))

      (action sync_pty_ioctl (table Nodes)
        (verify assumed)
        (modifies term_cols)
        (c_unsafe "c_ioctl_sync_cols")
        (params (id u32))
        (requires (< id capacity))
        (ensures (>= (at term_cols id) 8))))
    "#;
    let spec = erminea_spec::parse_spec_sexp(src).expect("parse gradual_demo");
    let rep_forbid = prove_spec_actions_smt_with_lock(&spec, Some(&[]));
    assert!(!rep_forbid.all_proved);

    let allowed = vec![
        "rebalance_small_scope".to_string(),
        "sync_pty_ioctl".to_string(),
    ];
    let rep_ok = prove_spec_actions_smt_with_lock(&spec, Some(&allowed));
    assert!(rep_ok.all_proved, "expected gradual actions proved: {rep_ok:?}");

    let hdr = action_codegen::emit_c11_state_and_actions("gradual_demo", &spec, &spec.tables[0]);
    assert!(hdr.contains("typedef void (*c_ioctl_sync_cols_fn)"));
    assert!(hdr.contains("const uint32_t * restrict col_width_px"));
    assert!(hdr.contains("uint32_t * restrict col_term_cols"));
    assert!(hdr.contains("ERMINEA_ACTION_ENSURES_ASSERT"));
}

#[test]
fn proves_and_emits_host_lease_protocol_aos_and_soa_headers() {
    let spec_src = include_str!("../../../examples/host_lease/async_dma_ring.spec.ermn");
    let soa_src = include_str!("../../../examples/host_lease/layout_soa.sched.ermn");
    let aos_src = include_str!("../../../examples/host_lease/layout_aos.sched.ermn");

    let hspec = load_host_spec_sexp(spec_src).unwrap();
    let soa = load_host_schedule_sexp(soa_src).unwrap();
    let aos = load_host_schedule_sexp(aos_src).unwrap();
    validate_host_spec_and_schedule(&hspec, Some(&soa)).unwrap();
    validate_host_spec_and_schedule(&hspec, Some(&aos)).unwrap();

    let rep = prove_host_protocol_smt(&hspec).unwrap();
    assert!(rep.all_proved);

    let hdr_soa = host_proto_c::emit_host_protocol_c11_header(&hspec, &soa);
    let hdr_aos = host_proto_c::emit_host_protocol_c11_header(&hspec, &aos);
    assert!(hdr_soa.contains("_priv_col_pcm_buf"));
    assert!(hdr_aos.contains("_priv_rows"));
}

#[test]
fn host_single_owner_soa_and_aos_restrict_views_prove_and_emit() {
    let spec_src = r#"
        (host_spec cell_grid_test
          (table TestCellGrid (cap dynamic)
            (field tags  u8  (class hot))
            (field pos_x i32 (class hot))
            (field pos_w i32 (class hot))
            (field style u16 (class cold))
            (field bear  i16 (class cold)))
          (context hot_layout (forbid alloc lock syscall))
          (single_owner
            (target TestCellGrid)
            (pass layout_pass
              (ctx hot_layout)
              (read tags)
              (write pos_x pos_w))))
    "#;
    let soa = load_host_schedule_sexp("(host_schedule s_soa (layout TestCellGrid (mode soa)))").unwrap();
    let aos = load_host_schedule_sexp("(host_schedule s_aos (layout TestCellGrid (mode aos)))").unwrap();
    let hspec = load_host_spec_sexp(spec_src).unwrap();
    validate_host_spec_and_schedule(&hspec, Some(&soa)).unwrap();
    validate_host_spec_and_schedule(&hspec, Some(&aos)).unwrap();

    let rep = prove_host_protocol_smt(&hspec).unwrap();
    assert!(rep.all_proved);

    let hdr_soa = host_proto_c::emit_host_protocol_c11_header(&hspec, &soa);
    let hdr_aos = host_proto_c::emit_host_protocol_c11_header(&hspec, &aos);
    assert!(hdr_soa.contains("cell_grid_test_layout_pass_get_tags"));
    assert!(hdr_soa.contains("cell_grid_test_layout_pass_set_pos_x"));
    assert!(!hdr_soa.contains("cell_grid_test_layout_pass_get_style"));
    assert!(hdr_aos.contains("TestCellGrid_AosRow"));
    assert!(hdr_aos.contains("cell_grid_test_layout_pass_set_pos_x"));

    // Verify restrict read+write aliasing violation is rejected statically
    let bad_alias = r#"
        (host_spec bad_alias
          (table T (cap 16) (field x i32))
          (context c (forbid alloc))
          (single_owner (target T) (pass p (ctx c) (read x) (write x))))
    "#;
    let bad_spec = load_host_spec_sexp(bad_alias).unwrap();
    assert!(validate_host_spec_and_schedule(&bad_spec, None).is_err());
}

#[test]
fn host_autotuner_synthesizes_groups_proves_and_benchmarks_checksum_invariant() {
    let spec_src = r#"
        (host_spec glyph_tune_test
          (table TuneGlyphs (cap 1024)
            (field key       u64 (class hot))
            (field epoch_occ u32 (class hot))
            (field stamp     u64 (class hot))
            (field tex_x     u16 (class cold))
            (field tex_y     u16 (class cold))
            (field w         u16 (class cold))
            (field h         u16 (class cold))
            (field bear_x    i16 (class cold))
            (field bear_y    i16 (class cold))
            (field scale     f32 (class cold))
            (field flags     u8  (class cold)))
          (context hot_ui (forbid alloc lock syscall))
          (single_owner
            (target TuneGlyphs)
            (pass probe_pass  (ctx hot_ui) (read key epoch_occ) (write stamp))
            (pass clear_pass  (ctx hot_ui) (write epoch_occ))
            (pass render_pass (ctx hot_ui) (read tex_x tex_y w h bear_x bear_y scale flags))))
    "#;
    let hspec = load_host_spec_sexp(spec_src).unwrap();
    let cands = erminea_spec::host_proto::synthesize_candidate_host_schedules(&hspec);
    // Must synthesize AoS, SoA, and at least 2 distinct column-group hybrid schedules!
    assert!(cands.len() >= 4, "expected >=4 candidate layouts, got {}", cands.len());
    for c in &cands {
        let round = load_host_schedule_sexp(&c.to_sexp_string()).unwrap();
        assert_eq!(&round, c);
        validate_host_spec_and_schedule(&hspec, Some(&round)).unwrap();
    }
    let meas = host_autotune::benchmark_candidates_synthetic(&hspec, &cands, 2).unwrap();
    assert_eq!(meas.len(), cands.len());
    let ref_chk = meas[0].checksum.expect("expected checksum");
    for m in &meas {
        assert_eq!(m.checksum, Some(ref_chk));
        assert!(m.median_score > 0.0);
    }
}

#[test]
fn host_proc_proves_and_executes_c11_across_aos_soa_and_groups() {
    let spec_src = r#"
        (host_spec proc_domain_test
          (foreign_table LfoBank (cap 8)
            (field gain f32))
          (table RouteTbl (cap 16)
            (field tag     u8  (class hot))
            (field src_lfo u32 (class hot) (fk LfoBank))
            (field accum   u32 (class cold))
            (field out_mod f32 (class cold)))
          (context rt_ctx (forbid alloc lock syscall))
          (single_owner
            (target RouteTbl)
            (proc parse_tlv_and_modulate
              (ctx rt_ctx)
              (read tag src_lfo)
              (write accum out_mod)
              (fk_read (LfoBank gain))
              (params (pkt (slice u8 pkt_len)) (pkt_len u32) (slot u32))
              (returns u32)
              (requires { slot < table_cap })
              (ensures  { result <= pkt_len })
              (var pos u32 0)
              (var sum u32 0)
              (for step 0 4
                (invariant { pos <= pkt_len })
                (when { pkt_len - pos >= 4 }
                  (let kind u8  { read_u8(pkt, pos) })
                  (let plen u32 { to_u32(read_u16_le(pkt, pos + 2)) })
                  (let rem  u32 { (pkt_len - pos) - 4 })
                  (when { plen <= rem }
                    (set_var sum { sum + to_u32(kind) + plen })
                    (set_var pos { (pos + 4) + plen }))))
              (when { (tag[slot] & 1) == 1 }
                (let fk_idx u32 { src_lfo[slot] })
                (let g f32 { LfoBank.gain[fk_idx] })
                (set_col accum slot sum)
                (set_col out_mod slot { to_f32(sum) * g }))
              (return pos))))
    "#;
    let hspec = load_host_spec_sexp(spec_src).expect("parse proc_domain_test");
    validate_host_spec_and_schedule(&hspec, None).expect("validate proc_domain_test");
    let rep = prove_host_protocol_smt(&hspec).expect("run bitwuzla on proc");
    assert!(rep.all_proved, "expected all proc obligations proved: {rep:?}");

    let cands = erminea_spec::host_proto::synthesize_candidate_host_schedules(&hspec);
    assert!(cands.len() >= 3);

    let tmp_dir = std::env::temp_dir().join(format!(
        "erminea_proc_test_{}_{}",
        std::process::id(),
        next_tmp_seq()
    ));
    let _ = fs::create_dir_all(&tmp_dir);
    let driver_c = r#"
        #include <assert.h>
        #include <math.h>
        #include <stdio.h>
        #include "test_proc_host.h"
        int main(void) {
            RouteTbl tbl;
            LfoBank lfo;
            proc_domain_test_init(&tbl);
            LfoBank_init(&lfo);
            LfoBank_set_gain(&lfo, 5u, 2.5f);
            RouteTbl_set_tag(&tbl, 3u, 1u);
            RouteTbl_set_src_lfo(&tbl, 3u, 5u);
            /* 2 TLV records: [kind=7, pad=0, plen=2, 0xAA, 0xBB] (6B) + [kind=3, pad=0, plen=0] (4B) = 10B */
            const uint8_t pkt[10] = { 7, 0, 2, 0, 0xAA, 0xBB, 3, 0, 0, 0 };
            uint32_t consumed = proc_domain_test_proc_parse_tlv_and_modulate(&tbl, &lfo, pkt, 10u, 3u);
            assert(consumed == 10u);
            assert(RouteTbl_get_accum(&tbl, 3u) == 12u);
            assert(fabsf(RouteTbl_get_out_mod(&tbl, 3u) - 30.0f) < 1e-5f);
            printf("ok=%u\n", consumed);
            return 0;
        }
    "#;
    let c_path = tmp_dir.join("driver.c");
    fs::write(&c_path, driver_c).unwrap();

    for cand in &cands {
        let hdr = host_proto_c::emit_host_protocol_c11_header(&hspec, cand);
        fs::write(tmp_dir.join("test_proc_host.h"), &hdr).unwrap();
        let bin = tmp_dir.join("driver_bin");
        let st = std::process::Command::new("clang")
            .args(["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-I"])
            .arg(&tmp_dir)
            .arg(&c_path)
            .arg("-lm")
            .arg("-o")
            .arg(&bin)
            .status()
            .unwrap();
        assert!(st.success(), "clang failed for layout `{}`", cand.name);
        let out = std::process::Command::new(&bin).output().unwrap();
        assert!(out.status.success());
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "ok=10");
    }
    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn host_proc_bitwuzla_catches_slice_wraparound_oob_underflow_and_bad_fk() {
    // 1. Off-by-one byte-slice over-read (`pkt_len >= 3` for 4-byte `read_u32_le`)
    let oob_slice = r#"
        (host_spec bug_oob_slice
          (table T (cap 4) (field x u32))
          (context c (forbid alloc))
          (single_owner (target T)
            (proc bad (ctx c) (params (pkt (slice u8 len)) (len u32)) (returns u32)
              (requires { len >= 3 })
              (return { read_u32_le(pkt, 0) }))))
    "#;
    let rep1 = prove_host_protocol_smt(&load_host_spec_sexp(oob_slice).unwrap()).unwrap();
    assert!(!rep1.all_proved);
    assert!(rep1.obligations.iter().any(|o| o.detail.contains("slice_bounds:pkt(4B)")));

    // 2. Classic 32-bit `pos + 4 <= len` integer wraparound vulnerability (`pos = 0xFFFFFFFE`)
    let wrap_slice = r#"
        (host_spec bug_wrap_slice
          (table T (cap 4) (field x u32))
          (context c (forbid alloc))
          (single_owner (target T)
            (proc bad_wrap (ctx c) (params (pkt (slice u8 len)) (len u32) (pos u32)) (returns u32)
              (when { pos + 4 <= len }
                (return { read_u32_le(pkt, pos) }))
              (return 0))))
    "#;
    let rep2 = prove_host_protocol_smt(&load_host_spec_sexp(wrap_slice).unwrap()).unwrap();
    assert!(!rep2.all_proved);
    assert!(rep2.obligations.iter().any(|o| o.detail.contains("slice_bounds:pkt(4B)")));

    // 3. Unsigned subtraction underflow (`len - 4` without proving `len >= 4`)
    let sub_uf = r#"
        (host_spec bug_sub_uf
          (table T (cap 4) (field x u32))
          (context c (forbid alloc))
          (single_owner (target T)
            (proc bad_sub (ctx c) (params (len u32)) (returns u32)
              (return { len - 4 }))))
    "#;
    let rep3 = prove_host_protocol_smt(&load_host_spec_sexp(sub_uf).unwrap()).unwrap();
    assert!(!rep3.all_proved);
    assert!(rep3.obligations.iter().any(|o| o.detail.contains("unsigned_sub_underflow")));

    // 4. Dangling foreign-key write (`val` not bounded `< LfoBank.cap`)
    let bad_fk = r#"
        (host_spec bug_bad_fk
          (foreign_table LfoBank (cap 8) (field gain f32))
          (table T (cap 4) (field lfo_id u32 (fk LfoBank)))
          (context c (forbid alloc))
          (single_owner (target T)
            (proc write_bad_fk (ctx c) (write lfo_id) (params (raw_id u32)) (returns u32)
              (requires { raw_id <= 8 })
              (set_col lfo_id 0 raw_id)
              (return 1))))
    "#;
    let rep4 = prove_host_protocol_smt(&load_host_spec_sexp(bad_fk).unwrap()).unwrap();
    assert!(!rep4.all_proved);
    assert!(rep4.obligations.iter().any(|o| o.detail.contains("fk_integrity_write:lfo_id->LfoBank")));
}

#[test]
fn host_proc_writes_roundtrip_copy_fill_and_modular_calls_prove_and_run() {
    let spec_src = r#"
        (host_spec codec_write_test
          (table EncoderStats (cap 8)
            (field frames_out u32 (class hot))
            (field bytes_out  u32 (class cold)))
          (context io_worker (forbid alloc lock syscall))
          (single_owner
            (target EncoderStats)

            ;; 1. Proves bit-exact BE+LE 14-byte wire header round-trip for ALL 2^112 (magic, seq, ts64)!
            (proc write_wire_hdr_14b
              (ctx io_worker)
              (params (out (mut_slice u8 out_cap)) (out_cap u32) (magic u16) (seq u32) (ts64 u64))
              (returns u32)
              (requires { out_cap >= 14 })
              (ensures  { result == 14
                          && read_u16_be(out, 0) == magic
                          && read_u32_le(out, 2) == seq
                          && read_u64_le(out, 6) == ts64 })
              (write_u16_be out 0 magic)
              (write_u32_le out 2 seq)
              (write_u64_le out 6 ts64)
              (return 14))

            ;; 2. Void procedure zeroing/filling typed `mut_slice i32` + setting element
            (proc init_seg_widths
              (ctx io_worker)
              (params (segs (mut_slice i32 n_segs)) (n_segs u32) (head_w i32))
              (returns void)
              (requires { n_segs >= 1 })
              (fill_slice segs 0 n_segs 0)
              (set_slice segs 0 head_w))

            ;; 3. Modular caller chaining `write_wire_hdr_14b` + `copy_slice` + `fill_slice` + `init_seg_widths`
            (proc encode_full_packet
              (ctx io_worker)
              (write frames_out bytes_out)
              (params
                (out (mut_slice u8 out_cap)) (out_cap u32)
                (pay (slice u8 pay_len)) (pay_len u32)
                (segs (mut_slice i32 n_segs)) (n_segs u32)
                (chan u32) (seq u32))
              (returns u32)
              (requires { chan < 8 && n_segs >= 2 && out_cap >= 18 && pay_len <= out_cap - 18 })
              (ensures  { result == 18 + pay_len && result <= out_cap })
              (call init_seg_widths segs n_segs 42)
              (set_slice segs 1 { segs[0] + 8 })
              (var pos u32 { write_wire_hdr_14b(out, out_cap, 0x4552, seq, 0x0102030405060708) })
              (copy_slice out pos pay 0 pay_len)
              (set_var pos { pos + pay_len })
              (fill_slice out pos 4 0xAA)
              (set_var pos { pos + 4 })
              (set_col frames_out chan { frames_out[chan] + 1 })
              (set_col bytes_out  chan pos)
              (return pos))))
    "#;
    let hspec = load_host_spec_sexp(spec_src).expect("parse codec_write_test");
    validate_host_spec_and_schedule(&hspec, None).expect("validate codec_write_test");
    let rep = prove_host_protocol_smt(&hspec).expect("prove codec_write_test");
    assert!(rep.all_proved, "expected write/roundtrip/modular procs proved: {rep:?}");

    let sched = load_host_schedule_sexp("(host_schedule s (layout EncoderStats (mode soa)))").unwrap();
    let hdr = host_proto_c::emit_host_protocol_c11_header(&hspec, &sched);

    let tmp_dir = std::env::temp_dir().join(format!(
        "erminea_write_test_{}_{}",
        std::process::id(),
        next_tmp_seq()
    ));
    let _ = fs::create_dir_all(&tmp_dir);
    fs::write(tmp_dir.join("codec_host.h"), &hdr).unwrap();
    let driver = r#"
        #include <assert.h>
        #include <stdio.h>
        #include <string.h>
        #include "codec_host.h"
        int main(void) {
            EncoderStats st;
            codec_write_test_init(&st);
            uint8_t out[64];
            memset(out, 0, sizeof(out));
            const uint8_t pay[5] = { 10, 20, 30, 40, 50 };
            int32_t segs[4] = { -1, -1, -1, -1 };
            uint32_t n = codec_write_test_proc_encode_full_packet(&st, out, 64u, pay, 5u, segs, 4u, 2u, 0xCAFEBABEu);
            assert(n == 23u);
            /* Big-endian magic 0x4552 -> 0x45, 0x52 */
            assert(out[0] == 0x45u && out[1] == 0x52u);
            assert(erminea_read_u32_le(out, 2u) == 0xCAFEBABEu);
            assert(erminea_read_u64_le(out, 6u) == 0x0102030405060708ull);
            assert(memcmp(out + 14, pay, 5) == 0);
            assert(out[19] == 0xAAu && out[22] == 0xAAu);
            assert(segs[0] == 42 && segs[1] == 50 && segs[2] == 0 && segs[3] == 0);
            assert(EncoderStats_get_frames_out(&st, 2u) == 1u);
            assert(EncoderStats_get_bytes_out(&st, 2u) == 23u);
            printf("write_ok=%u\n", n);
            return 0;
        }
    "#;
    let c_path = tmp_dir.join("driver.c");
    let bin_path = tmp_dir.join("driver_bin");
    fs::write(&c_path, driver).unwrap();
    let st = std::process::Command::new("clang")
        .args(["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-I"])
        .arg(&tmp_dir)
        .arg(&c_path)
        .arg("-o")
        .arg(&bin_path)
        .status()
        .unwrap();
    assert!(st.success());
    let out = std::process::Command::new(&bin_path).output().unwrap();
    assert!(out.status.success());
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "write_ok=23");
    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn host_proc_bitwuzla_catches_overlapping_serializer_fields_copy_overflow_and_bad_call() {
    // 1. Overlapping field offset bug: `seq` (4B at offset 2..6) clobbered by `ts64` written at offset 4..12!
    let overlap_bug = r#"
        (host_spec bug_overlap
          (table T (cap 4) (field x u32))
          (context c (forbid alloc))
          (single_owner (target T)
            (proc bad_hdr
              (ctx c)
              (params (out (mut_slice u8 cap)) (cap u32) (seq u32) (ts64 u64))
              (returns void)
              (requires { cap >= 12 })
              (ensures  { read_u32_le(out, 2) == seq && read_u64_le(out, 4) == ts64 })
              (write_u32_le out 2 seq)
              (write_u64_le out 4 ts64))))
    "#;
    let r1 = prove_host_protocol_smt(&load_host_spec_sexp(overlap_bug).unwrap()).unwrap();
    assert!(!r1.all_proved);
    assert!(r1.obligations.iter().any(|o| o.detail.contains("ensures_postcondition")));

    // 2. `copy_slice` destination overflow (`dst_off + pay_len` exceeds `out_cap` by 1 byte)
    let copy_oob = r#"
        (host_spec bug_copy_oob
          (table T (cap 4) (field x u32))
          (context c (forbid alloc))
          (single_owner (target T)
            (proc bad_copy
              (ctx c)
              (params (out (mut_slice u8 out_cap)) (out_cap u32) (src (slice u8 slen)) (slen u32))
              (returns void)
              (requires { out_cap >= 13 && slen <= out_cap - 13 })
              (copy_slice out 14 src 0 slen))))
    "#;
    let r2 = prove_host_protocol_smt(&load_host_spec_sexp(copy_oob).unwrap()).unwrap();
    assert!(!r2.all_proved);
    assert!(r2.obligations.iter().any(|o| o.detail.contains("copy_slice_dst_bounds:out")));

    // 3. Modular call violating callee's `requires` precondition
    let bad_call = r#"
        (host_spec bug_call_req
          (table T (cap 4) (field x u32))
          (context c (forbid alloc))
          (single_owner (target T)
            (proc write_hdr (ctx c) (params (out (mut_slice u8 cap)) (cap u32)) (returns void)
              (requires { cap >= 16 })
              (write_u64_le out 8 0))
            (proc caller (ctx c) (params (out (mut_slice u8 cap)) (cap u32)) (returns void)
              (requires { cap >= 15 })
              (call write_hdr out cap))))
    "#;
    let r3 = prove_host_protocol_smt(&load_host_spec_sexp(bad_call).unwrap()).unwrap();
    assert!(!r3.all_proved);
    assert!(r3.obligations.iter().any(|o| o.detail.contains("call_requires:write_hdr")));
}

#[test]
fn host_proc_out_scalar_multi_output_and_forwarding_prove_and_run_c11() {
    let spec_src = r#"
        (host_spec out_demo
          (table Regs (cap 16) (field val u32))
          (context rt (forbid alloc lock syscall))
          (single_owner (target Regs)
            ;; Callee writes three `(out ...)` parameters and returns status flag (1 = ok, 0 = short)
            (proc parse_u16_u32
              (ctx rt)
              (params
                (pkt (slice u8 len))
                (len u32)
                (pos u32)
                (tag_out (out u16))
                (pay_out (out u32))
                (next_pos (out u32)))
              (returns u32)
              (requires { pos <= len })
              (ensures {
                (result == 0 && next_pos == pos)
                || (result == 1 && next_pos == pos + 6 && next_pos <= len)
              })
              (set_out tag_out 0)
              (set_out pay_out 0)
              (set_out next_pos pos)
              (when { len - pos < 6 }
                (return 0))
              (set_out tag_out { read_u16_le(pkt, pos) })
              (set_out pay_out { read_u32_le(pkt, pos + 2) })
              (set_out next_pos { pos + 6 })
              (return 1))

            ;; Caller passes mutable `var`s and forwards its own `(out u32)` cursor `end_pos`!
            (proc parse_pair_sum
              (ctx rt)
              (params
                (pkt (slice u8 len))
                (len u32)
                (sum_out (out u32))
                (end_pos (out u32)))
              (returns u32)
              (ensures { end_pos <= len })
              (var tag1 u16 0)
              (var pay1 u32 0)
              (var cur u32 0)
              (let st1 u32 { parse_u16_u32(pkt, len, 0, tag1, pay1, cur) })
              (when { st1 == 0 }
                (set_out sum_out 0)
                (set_out end_pos cur)
                (return 0))
              (var tag2 u16 0)
              (var pay2 u32 0)
              (let st2 u32 { parse_u16_u32(pkt, len, cur, tag2, pay2, end_pos) })
              (when { st2 == 0 }
                (set_out sum_out pay1)
                (return 1))
              (set_out sum_out { pay1 + pay2 })
              (return 2))))
    "#;
    let sched_src = "(host_schedule out_demo_aos (layout Regs (mode aos)))";
    let spec = load_host_spec_sexp(spec_src).unwrap();
    let sched = load_host_schedule_sexp(sched_src).unwrap();
    validate_host_spec_and_schedule(&spec, Some(&sched)).unwrap();

    let rep = prove_host_protocol_smt(&spec).unwrap();
    assert!(rep.all_proved, "Bitwuzla proof failed: {:?}", rep.obligations);

    let hdr = host_proto_c::emit_host_protocol_c11_header(&spec, &sched);
    assert!(hdr.contains("uint16_t * restrict _out_tag_out"));
    assert!(hdr.contains("uint32_t * restrict _out_end_pos"));

    let tmp_dir = std::env::temp_dir().join(format!(
        "erminea_out_c11_{}_{}",
        std::process::id(),
        next_tmp_seq()
    ));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();
    fs::write(tmp_dir.join("out_demo.h"), &hdr).unwrap();

    let driver = r#"
        #include <assert.h>
        #include <stdio.h>
        #include "out_demo.h"
        int main(void) {
            Regs r;
            out_demo_init(&r);
            const uint8_t pkt[12] = {
                0x11, 0x22,  100, 0, 0, 0,
                0x33, 0x44,  250, 0, 0, 0
            };
            uint32_t sum = 0, endp = 0;
            uint32_t cnt = out_demo_proc_parse_pair_sum(&r, pkt, 12u, &sum, &endp);
            assert(cnt == 2u && sum == 350u && endp == 12u);

            uint32_t sum_partial = 999u, end_partial = 999u;
            uint32_t cnt2 = out_demo_proc_parse_pair_sum(&r, pkt, 8u, &sum_partial, &end_partial);
            assert(cnt2 == 1u && sum_partial == 100u && end_partial == 6u);
            printf("out_ok=%u:%u\n", sum, endp);
            return 0;
        }
    "#;
    let c_path = tmp_dir.join("driver.c");
    let bin_path = tmp_dir.join("driver_bin");
    fs::write(&c_path, driver).unwrap();
    let st = std::process::Command::new("clang")
        .args(["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-I"])
        .arg(&tmp_dir)
        .arg(&c_path)
        .arg("-o")
        .arg(&bin_path)
        .status()
        .unwrap();
    assert!(st.success());
    let out = std::process::Command::new(&bin_path).output().unwrap();
    assert!(out.status.success());
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "out_ok=350:12");
    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn host_proc_catches_uninitialized_out_early_return_read_before_write_and_aliasing() {
    // 1. Forgot `set_out` on early error return -> Bitwuzla catches `out_uninitialized_on_return:val_out`
    let early_ret_bug = r#"
        (host_spec bug_out_ret
          (table T (cap 4) (field x u32))
          (context c (forbid alloc))
          (single_owner (target T)
            (proc bad_early (ctx c) (params (flag u32) (val_out (out u32))) (returns u32)
              (when { flag == 0 }
                (return 0))
              (set_out val_out 42)
              (return 1))))
    "#;
    let r1 = prove_host_protocol_smt(&load_host_spec_sexp(early_ret_bug).unwrap()).unwrap();
    assert!(!r1.all_proved);
    assert!(r1
        .obligations
        .iter()
        .any(|o| !o.proved && o.detail.contains("out_uninitialized_on_return:val_out")));

    // 2. Reading `(out ...)` before initializing it -> Bitwuzla catches `out_read_uninitialized:acc_out`
    let read_uninit_bug = r#"
        (host_spec bug_out_read
          (table T (cap 4) (field x u32))
          (context c (forbid alloc))
          (single_owner (target T)
            (proc bad_read (ctx c) (params (acc_out (out u32))) (returns void)
              (set_out acc_out { acc_out + 1 }))))
    "#;
    let r2 = prove_host_protocol_smt(&load_host_spec_sexp(read_uninit_bug).unwrap()).unwrap();
    assert!(!r2.all_proved);
    assert!(r2
        .obligations
        .iter()
        .any(|o| !o.proved && o.detail.contains("out_read_uninitialized:acc_out")));

    // 3. Passing the same `var` to two `(out ...)` slots violates C11 `restrict` non-aliasing
    let alias_bug = r#"
        (host_spec bug_out_alias
          (table T (cap 4) (field x u32))
          (context c (forbid alloc))
          (single_owner (target T)
            (proc two_outs (ctx c) (params (a (out u32)) (b (out u32))) (returns void)
              (set_out a 1)
              (set_out b 2))
            (proc caller (ctx c) (params) (returns u32)
              (var same u32 0)
              (call two_outs same same)
              (return same))))
    "#;
    let err = load_host_spec_sexp(alias_bug).unwrap_err();
    assert!(
        err.contains("RestrictAliasingViolation"),
        "unexpected error: {err}"
    );
}

#[test]
fn proc_schedule_roundtrip_pragmas_and_stage2_autotune_work() {
    let spec_src = r#"
        (host_spec loop_sched_demo
          (table Slots (cap 64) (field tag u32) (field hits u32))
          (context rt (forbid alloc lock syscall))
          (single_owner (target Slots)
            (proc find_tag (ctx rt) (read tag) (params (needle u32)) (returns u32)
              (for i 0 8
                (when { tag[i] == needle }
                  (return i)))
              (return 4294967295))
            (proc clear_hits (ctx rt) (write hits) (params) (returns void)
              (for i 0 64
                (set_col hits i 0)))))
    "#;
    let sched_src = r#"
        (host_schedule loop_sched_tuned
          (layout Slots (mode soa))
          (proc_schedule find_tag   (unroll 4) (vectorize off))
          (proc_schedule clear_hits (unroll 8) (vectorize force)))
    "#;
    let spec = load_host_spec_sexp(spec_src).unwrap();
    let sched = load_host_schedule_sexp(sched_src).unwrap();
    validate_host_spec_and_schedule(&spec, Some(&sched)).unwrap();

    let roundtrip = load_host_schedule_sexp(&sched.to_sexp_string()).unwrap();
    assert_eq!(roundtrip, sched);

    let hdr = host_proto_c::emit_host_protocol_c11_header(&spec, &sched);
    assert!(hdr.contains("#pragma clang loop vectorize(disable)"));
    assert!(hdr.contains("#pragma clang loop unroll_count(4)"));
    assert!(hdr.contains("#pragma clang loop vectorize(enable)"));
    assert!(hdr.contains("#pragma clang loop interleave_count(8)"));

    let s1 = erminea_spec::host_proto::synthesize_candidate_host_schedules(&spec);
    let variants = erminea_spec::host_proto::synthesize_proc_loop_schedule_variants(&spec, &s1[0]);
    assert_eq!(variants.len(), 3);
    let meas = host_autotune::benchmark_candidates_synthetic(&spec, &variants, 1).unwrap();
    assert_eq!(meas.len(), 3);
    assert_eq!(meas[0].checksum, meas[1].checksum);
    assert_eq!(meas[1].checksum, meas[2].checksum);
}

#[test]
fn erminea_init_scaffolds_proves_compiles_and_runs_cleanly() {
    let tmp_dir = std::env::temp_dir().join(format!(
        "erminea_init_test_{}_{}",
        std::process::id(),
        next_tmp_seq()
    ));
    let _ = fs::remove_dir_all(&tmp_dir);
    let created = init_proj::scaffold_erminea_project(&tmp_dir, "packet_cache", false).unwrap();
    assert_eq!(created.len(), 5);

    let spec_src = fs::read_to_string(tmp_dir.join("spec/packet_cache.spec.ermn")).unwrap();
    let sched_src = fs::read_to_string(tmp_dir.join("spec/packet_cache.sched.ermn")).unwrap();
    let spec = load_host_spec_sexp(&spec_src).unwrap();
    let sched = load_host_schedule_sexp(&sched_src).unwrap();
    validate_host_spec_and_schedule(&spec, Some(&sched)).unwrap();

    let rep = prove_host_protocol_smt(&spec).unwrap();
    assert!(rep.all_proved, "init template proof failed: {:?}", rep.obligations);

    let hdr = host_proto_c::emit_host_protocol_c11_header(&spec, &sched);
    fs::write(tmp_dir.join("generated/packet_cache_host.h"), &hdr).unwrap();

    let bin_path = tmp_dir.join("build_app");
    let st = std::process::Command::new("clang")
        .args(["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror"])
        .arg(tmp_dir.join("src/main.c"))
        .arg("-o")
        .arg(&bin_path)
        .status()
        .unwrap();
    assert!(st.success());

    let out_test = std::process::Command::new(&bin_path).output().unwrap();
    assert!(out_test.status.success());
    assert!(String::from_utf8_lossy(&out_test.stdout).contains("[OK] packet_cache"));

    let out_bench = std::process::Command::new(&bin_path).arg("--bench").output().unwrap();
    assert!(out_bench.status.success());
    let bench_str = String::from_utf8_lossy(&out_bench.stdout);
    assert!(bench_str.contains("lookup_and_decay_us="));
    assert!(bench_str.contains("erminea_bench_sink="));

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn char_literals_named_consts_and_slice_string_predicates_prove_and_run_c11() {
    let spec_src = r#"
        (host_spec readable_spec_demo
          (table ParserSt (cap 1) (field state u8))
          (const PROTO_NONE  u8 0)
          (const PROTO_FILE  u8 1)
          (const PROTO_KITTY u8 { PROTO_FILE + 1 })
          (const ASCII_ESC   u8 '')
          (context c (forbid alloc lock syscall))
          (single_owner (target ParserSt)
            (const ACT_SPLIT_RIGHT u8 2)
            (proc classify_uri_and_cmd
              (ctx c)
              (params
                (raw (slice u8 len)) (len u32)
                (cmd (slice u8 clen)) (clen u32)
                (out_proto (out u8))
                (out_act (out u8)))
              (returns u8)
              (requires { len <= 4096 && clen <= 4096 })
              (ensures  { result <= 1 && out_proto <= PROTO_KITTY && out_act <= ACT_SPLIT_RIGHT })
              (set_out out_proto PROTO_NONE)
              (set_out out_act 0)
              (when { len >= 2 && raw[0] == ASCII_ESC && raw[1] == '[' }
                (return 0))
              (if_stmt { starts_with(raw, 0, "file://") }
                (then (set_out out_proto PROTO_FILE))
                (else
                  (when { starts_with_ci(raw, 0, "Kitty-Shell-Cwd://") }
                    (set_out out_proto PROTO_KITTY))))
              (when { eq_ascii_ci(cmd, 0, clen, "split_right") || eq_bytes(cmd, 0, clen, "vsplit") }
                (set_out out_act ACT_SPLIT_RIGHT)
                (return 1))
              (return 0))))
    "#;
    // 1. Canonical S-expression round-trip
    let canon = erminea_spec::sexp::parse_sexp_single(spec_src)
        .unwrap()
        .to_canonical_string();
    let spec = load_host_spec_sexp(&canon).unwrap();
    let sched = load_host_schedule_sexp("(host_schedule s (layout ParserSt (mode aos)))").unwrap();
    validate_host_spec_and_schedule(&spec, Some(&sched)).unwrap();

    // 2. Bitwuzla SMT proof
    let rep = prove_host_protocol_smt(&spec).unwrap();
    assert!(rep.all_proved, "proof failed: {:?}", rep.obligations);

    // 3. Negative soundness check: claiming `"file://"` yields `out_proto == PROTO_KITTY` MUST fail!
    let bad_src = spec_src.replace(
        "out_proto <= PROTO_KITTY",
        r#"(starts_with(raw, 0, "file://") ==> out_proto == PROTO_KITTY)"#,
    );
    let bad_spec = load_host_spec_sexp(&bad_src).unwrap();
    let bad_rep = prove_host_protocol_smt(&bad_spec).unwrap();
    assert!(!bad_rep.all_proved, "false string predicate postcondition must be rejected");

    // 4. C11 emission + `#define` export + execution
    let hdr = host_proto_c::emit_host_protocol_c11_header(&spec, &sched);
    assert!(hdr.contains("#define READABLE_SPEC_DEMO_PROTO_KITTY ((uint8_t)2u)"));
    assert!(hdr.contains("#define READABLE_SPEC_DEMO_ACT_SPLIT_RIGHT ((uint8_t)2u)"));

    let tmp_dir = std::env::temp_dir().join(format!(
        "erminea_readable_spec_{}_{}",
        std::process::id(),
        next_tmp_seq()
    ));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();
    fs::write(tmp_dir.join("gen.h"), &hdr).unwrap();
    let c_main = r#"
        #include "gen.h"
        #include <assert.h>
        int main(void) {
            uint8_t proto = 99, act = 99;
            const uint8_t u1[] = "file://localhost/tmp";
            const uint8_t c1[] = "Split_Right";
            assert(readable_spec_demo_proc_classify_uri_and_cmd(
                NULL, u1, sizeof(u1) - 1u, c1, sizeof(c1) - 1u, &proto, &act) == 1u);
            assert(proto == READABLE_SPEC_DEMO_PROTO_FILE);
            assert(act == READABLE_SPEC_DEMO_ACT_SPLIT_RIGHT);

            const uint8_t u2[] = "KITTY-SHELL-CWD://host/work";
            const uint8_t c2[] = "vsplit";
            assert(readable_spec_demo_proc_classify_uri_and_cmd(
                NULL, u2, sizeof(u2) - 1u, c2, sizeof(c2) - 1u, &proto, &act) == 1u);
            assert(proto == READABLE_SPEC_DEMO_PROTO_KITTY);
            assert(act == READABLE_SPEC_DEMO_ACT_SPLIT_RIGHT);

            const uint8_t csi[] = "[31m";
            assert(readable_spec_demo_proc_classify_uri_and_cmd(
                NULL, csi, sizeof(csi) - 1u, c2, sizeof(c2) - 1u, &proto, &act) == 0u);
            assert(proto == READABLE_SPEC_DEMO_PROTO_NONE && act == 0u);
            return 0;
        }
    "#;
    fs::write(tmp_dir.join("main.c"), c_main).unwrap();
    let bin = tmp_dir.join("app");
    let st = std::process::Command::new("clang")
        .args(["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror"])
        .arg(tmp_dir.join("main.c"))
        .arg("-o")
        .arg(&bin)
        .status()
        .unwrap();
    assert!(st.success());
    assert!(std::process::Command::new(&bin).status().unwrap().success());
    let _ = fs::remove_dir_all(&tmp_dir);
}
