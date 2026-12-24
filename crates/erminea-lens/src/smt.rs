//! `QF_ABV` SMT-LIB2 proof obligation generator for `erminea-lens`.
//!
//! Produces self-contained queries over symbolic `(Array (_ BitVec 32) (_ BitVec 8))` + `buf_len`
//! (no fixed 16-byte truncation!):
//! 1. `quotient_default`: every `(quotient <sub_lens> (default ...))` default byte sequence is
//!    accepted by `<sub_lens>` with exact full consumption (`next_cur == W`).
//! 2. `alt_disjoint`: every pair of branches `(i < j)` inside every `(alt ...)` has NO common
//!    accepted prefix byte array (`Phi_i && Phi_j` is `UNSAT`).

use crate::ast::{Endian, LensExpr, ScalarKind};
use crate::check::{CheckedLensModule, MAX_FRAME_BYTES};
use std::fmt::Write as _;

#[derive(Debug, Clone)]
pub struct LensSmtObligation {
    pub name: String,
    pub kind: &'static str,
    pub detail_on_sat: String,
    pub smt2: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LensSmtReply {
    Unsat,
    Sat { model: String },
    Error(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LensProofSummary {
    pub quotient_checks: usize,
    pub alt_pair_checks: usize,
    pub total_obligations: usize,
}

struct SymEnc<'a> {
    ctx: &'a CheckedLensModule,
    decls: String,
    seq: usize,
}

impl<'a> SymEnc<'a> {
    fn new(ctx: &'a CheckedLensModule) -> Self {
        Self {
            ctx,
            decls: String::with_capacity(2048),
            seq: 0,
        }
    }

    fn fresh(&mut self, prefix: &str) -> String {
        self.seq += 1;
        format!("_{prefix}_{}", self.seq)
    }

    fn def_bool(&mut self, prefix: &str, expr: &str) -> String {
        let nm = self.fresh(prefix);
        let _ = writeln!(self.decls, "(define-fun {nm} () Bool {expr})");
        nm
    }

    fn def_bv32(&mut self, prefix: &str, expr: &str) -> String {
        let nm = self.fresh(prefix);
        let _ = writeln!(self.decls, "(define-fun {nm} () (_ BitVec 32) {expr})");
        nm
    }

    fn def_bv(&mut self, prefix: &str, bits: u32, expr: &str) -> String {
        let nm = self.fresh(prefix);
        let _ = writeln!(self.decls, "(define-fun {nm} () (_ BitVec {bits}) {expr})");
        nm
    }

    fn decl_bv32(&mut self, prefix: &str) -> String {
        let nm = self.fresh(prefix);
        let _ = writeln!(self.decls, "(declare-const {nm} (_ BitVec 32))");
        nm
    }

    fn and2(a: &str, b: &str) -> String {
        if a == "false" || b == "false" {
            "false".to_string()
        } else if a == "true" {
            b.to_string()
        } else if b == "true" || a == b {
            a.to_string()
        } else {
            format!("(and {a} {b})")
        }
    }

    fn or_all(terms: &[String]) -> String {
        match terms.len() {
            0 => "false".to_string(),
            1 => terms[0].clone(),
            _ => format!("(or {})", terms.join(" ")),
        }
    }

    fn bv_lit(bits: u32, val: u128) -> String {
        match bits {
            8 => format!("#x{:02x}", val as u8),
            16 => format!("#x{:04x}", val as u16),
            32 => format!("#x{:08x}", val as u32),
            64 => format!("#x{:016x}", val as u64),
            _ => unreachable!(),
        }
    }

    fn read_scalar(&mut self, cur: &str, scalar: ScalarKind) -> String {
        let w = scalar.byte_len() as u32;
        let bits = scalar.bit_width();
        let byte_at = |k: u32| -> String {
            if k == 0 {
                format!("(select buf {cur})")
            } else {
                format!("(select buf (bvadd {cur} #x{k:08x}))")
            }
        };
        let raw = if w == 1 {
            byte_at(0)
        } else if matches!(scalar.endian(), Endian::Big) {
            let mut acc = byte_at(w - 1);
            for k in (0..(w - 1)).rev() {
                acc = format!("(concat {} {acc})", byte_at(k));
            }
            acc
        } else {
            let mut acc = byte_at(0);
            for k in 1..w {
                acc = format!("(concat {} {acc})", byte_at(k));
            }
            acc
        };
        self.def_bv("rd", bits, &raw)
    }

    fn to_bv32(sym: &str, bits: u32) -> String {
        if bits == 32 {
            sym.to_string()
        } else {
            format!("((_ zero_extend {}) {sym})", 32 - bits)
        }
    }

    fn has_bytes(&mut self, cur: &str, bound_len: &str, n_expr: &str) -> (String, String) {
        let ok = self.def_bool(
            "hb",
            &format!("(and (bvule {cur} {bound_len}) (bvule {n_expr} (bvsub {bound_len} {cur})))"),
        );
        let next = self.def_bv32("nc", &format!("(bvadd {cur} {n_expr})"));
        (ok, next)
    }

    fn has_const_bytes(&mut self, cur: &str, bound_len: &str, n: u64) -> (String, String) {
        self.has_bytes(cur, bound_len, &format!("#x{:08x}", n as u32))
    }

    fn expr_contains_dep_array(&self, expr: &LensExpr) -> bool {
        match expr {
            LensExpr::DepArray { .. } | LensExpr::RepeatUntilEnd { .. } => true,
            LensExpr::Array { elem, .. }
            | LensExpr::Quotient { sub: elem, .. }
            | LensExpr::LengthPrefixed { sub: elem, .. } => self.expr_contains_dep_array(elem),
            LensExpr::Seq(fs) => fs.iter().any(|f| self.expr_contains_dep_array(&f.lens)),
            LensExpr::Alt(bs) => bs.iter().any(|b| self.expr_contains_dep_array(&b.lens)),
            LensExpr::Ref(n) => self.expr_contains_dep_array(&self.ctx.find_lens(n).expr),
            _ => false,
        }
    }

    fn encode_prefix(
        &mut self,
        expr: &LensExpr,
        cur: &str,
        bound_len: &str,
    ) -> (String, String) {
        match expr {
            LensExpr::Scalar(sk) => {
                let (ok_b, next) = self.has_const_bytes(cur, bound_len, sk.byte_len());
                if sk.is_finite_float() {
                    let bits = sk.bit_width();
                    let v = self.read_scalar(cur, *sk);
                    let fin = match bits {
                        32 => format!("(not (= ((_ extract 30 23) {v}) #xff))"),
                        64 => format!("(not (= ((_ extract 62 52) {v}) #x7ff))"),
                        _ => "true".to_string(),
                    };
                    let ok = self.def_bool("fok", &Self::and2(&ok_b, &fin));
                    (ok, next)
                } else {
                    (ok_b, next)
                }
            }
            LensExpr::IntIn { scalar, lo, hi } => {
                let (ok_b, next) = self.has_const_bytes(cur, bound_len, scalar.byte_len());
                let bits = scalar.bit_width();
                let v = self.read_scalar(cur, *scalar);
                let ge = if scalar.is_signed_int() {
                    "bvsge"
                } else {
                    "bvuge"
                };
                let le = if scalar.is_signed_int() {
                    "bvsle"
                } else {
                    "bvule"
                };
                let lo_lit = Self::bv_lit(bits, *lo as u128);
                let hi_lit = Self::bv_lit(bits, *hi as u128);
                let rng = format!("(and ({ge} {v} {lo_lit}) ({le} {v} {hi_lit}))");
                let ok = self.def_bool("rok", &Self::and2(&ok_b, &rng));
                (ok, next)
            }
            LensExpr::IntExcept { scalar, excluded } => {
                let (ok_b, next) = self.has_const_bytes(cur, bound_len, scalar.byte_len());
                let bits = scalar.bit_width();
                let v = self.read_scalar(cur, *scalar);
                let mut conj = ok_b;
                for &ex in excluded {
                    let ex_lit = Self::bv_lit(bits, ex as u128);
                    conj = Self::and2(&conj, &format!("(not (= {v} {ex_lit}))"));
                }
                let ok = self.def_bool("exok", &conj);
                (ok, next)
            }
            LensExpr::AsEnum { enum_name, scalar } => {
                let (ok_b, next) = self.has_const_bytes(cur, bound_len, scalar.byte_len());
                let bits = scalar.bit_width();
                let v = self.read_scalar(cur, *scalar);
                let ed = self.ctx.find_enum(enum_name);
                let alts: Vec<String> = ed
                    .variants
                    .iter()
                    .map(|(_, dv)| format!("(= {v} {})", Self::bv_lit(bits, *dv as u128)))
                    .collect();
                let ok = self.def_bool("eok", &Self::and2(&ok_b, &Self::or_all(&alts)));
                (ok, next)
            }
            LensExpr::AsBitflags { flags_name, scalar } => {
                let (ok_b, next) = self.has_const_bytes(cur, bound_len, scalar.byte_len());
                let bits = scalar.bit_width();
                let v = self.read_scalar(cur, *scalar);
                let bf = self.ctx.find_bitflags(flags_name);
                let width_mask = if bits == 64 {
                    u64::MAX
                } else {
                    (1u64 << bits) - 1
                };
                let invalid = (!bf.all_mask) & width_mask;
                if invalid == 0 {
                    (ok_b, next)
                } else {
                    let pred = format!(
                        "(= (bvand {v} {}) {})",
                        Self::bv_lit(bits, invalid as u128),
                        Self::bv_lit(bits, 0)
                    );
                    let ok = self.def_bool("bfok", &Self::and2(&ok_b, &pred));
                    (ok, next)
                }
            }
            LensExpr::ConstBytes(pat) => {
                let (ok_b, next) = self.has_const_bytes(cur, bound_len, pat.len() as u64);
                let mut conj = ok_b;
                for (k, &pb) in pat.iter().enumerate() {
                    let idx_e = if k == 0 {
                        cur.to_string()
                    } else {
                        format!("(bvadd {cur} #x{:08x})", k as u32)
                    };
                    let eq = format!("(= (select buf {idx_e}) #x{pb:02x})");
                    conj = Self::and2(&conj, &eq);
                }
                let ok = self.def_bool("cok", &conj);
                (ok, next)
            }
            LensExpr::FixedBytes(n) | LensExpr::CStrPadded(n) => {
                self.has_const_bytes(cur, bound_len, *n as u64)
            }
            LensExpr::PadBytes {
                count,
                fill,
                strict_fill,
            } => {
                let (ok_b, next) = self.has_const_bytes(cur, bound_len, *count as u64);
                if *strict_fill && *count <= 32 {
                    let mut conj = ok_b;
                    for k in 0..*count {
                        let idx_e = if k == 0 {
                            cur.to_string()
                        } else {
                            format!("(bvadd {cur} #x{k:08x})")
                        };
                        conj = Self::and2(
                            &conj,
                            &format!("(= (select buf {idx_e}) #x{fill:02x})"),
                        );
                    }
                    let ok = self.def_bool("pok", &conj);
                    (ok, next)
                } else {
                    (ok_b, next)
                }
            }
            LensExpr::AlignPad {
                align,
                fill,
                strict_fill,
            } => {
                let a = *align as u32;
                let mask = a - 1;
                let pad = self.def_bv32(
                    "apad",
                    &format!("(bvand (bvsub #x{a:08x} (bvand {cur} #x{mask:08x})) #x{mask:08x})"),
                );
                let (ok_b, next) = self.has_bytes(cur, bound_len, &pad);
                if *strict_fill {
                    let mut conj = ok_b;
                    for k in 0..mask {
                        let idx_e = if k == 0 {
                            cur.to_string()
                        } else {
                            format!("(bvadd {cur} #x{k:08x})")
                        };
                        let chk = format!(
                            "(=> (bvult #x{k:08x} {pad}) (= (select buf {idx_e}) #x{fill:02x}))"
                        );
                        conj = Self::and2(&conj, &chk);
                    }
                    let ok = self.def_bool("apok", &conj);
                    (ok, next)
                } else {
                    (ok_b, next)
                }
            }
            LensExpr::WireOffset => ("true".to_string(), cur.to_string()),
            LensExpr::Quotient { sub, .. } => self.encode_prefix(sub, cur, bound_len),
            LensExpr::Ref(name) => {
                let target = self.ctx.find_lens(name).expr.clone();
                self.encode_prefix(&target, cur, bound_len)
            }
            LensExpr::Seq(fields) => {
                let mut acc_ok = "true".to_string();
                let mut c = cur.to_string();
                for f in fields {
                    let (fok, nc) = self.encode_prefix(&f.lens, &c, bound_len);
                    acc_ok = self.def_bool("seq_ok", &Self::and2(&acc_ok, &fok));
                    c = nc;
                }
                (acc_ok, c)
            }
            LensExpr::DepSlice { len_codec, max_len } => {
                let (ok_h, after_hdr) =
                    self.has_const_bytes(cur, bound_len, len_codec.header_bytes());
                let raw = self.read_scalar(cur, len_codec.scalar);
                let len32 = Self::to_bv32(&raw, len_codec.scalar.bit_width());
                let hi = len_codec.hi.min(*max_len);
                let len_ok = self.def_bool(
                    "sl_rng",
                    &format!("(and (bvuge {len32} #x{:08x}) (bvule {len32} #x{hi:08x}))", len_codec.lo),
                );
                let (ok_p, next) = self.has_bytes(&after_hdr, bound_len, &len32);
                let ok = self.def_bool(
                    "sl_ok",
                    &Self::and2(&Self::and2(&ok_h, &len_ok), &ok_p),
                );
                (ok, next)
            }
            LensExpr::LengthPrefixed { len_codec, sub } => {
                let (ok_h, after_hdr) =
                    self.has_const_bytes(cur, bound_len, len_codec.header_bytes());
                let raw = self.read_scalar(cur, len_codec.scalar);
                let len32 = Self::to_bv32(&raw, len_codec.scalar.bit_width());
                let len_ok = self.def_bool(
                    "lp_rng",
                    &format!(
                        "(and (bvuge {len32} #x{:08x}) (bvule {len32} #x{:08x}))",
                        len_codec.lo, len_codec.hi
                    ),
                );
                let (ok_span, sub_end) = self.has_bytes(&after_hdr, bound_len, &len32);
                let (sub_ok, sub_next) = self.encode_prefix(sub, &after_hdr, &sub_end);
                let exact = self.def_bool("lp_ex", &format!("(= {sub_next} {sub_end})"));
                let all = Self::and2(
                    &Self::and2(&ok_h, &len_ok),
                    &Self::and2(&ok_span, &Self::and2(&sub_ok, &exact)),
                );
                let ok = self.def_bool("lp_ok", &all);
                (ok, sub_end)
            }
            LensExpr::Array { count, elem } => {
                if *count <= 16 && !self.expr_contains_dep_array(elem) {
                    let mut acc_ok = "true".to_string();
                    let mut c = cur.to_string();
                    for _ in 0..*count {
                        let (eok, nc) = self.encode_prefix(elem, &c, bound_len);
                        acc_ok = self.def_bool("arr_ok", &Self::and2(&acc_ok, &eok));
                        c = nc;
                    }
                    (acc_ok, c)
                } else {
                    let em = self.ctx.expr_metrics(elem).expect("checked metrics");
                    let min_total = (*count as u64).saturating_mul(em.min_wire_bytes);
                    let max_total = (*count as u64).saturating_mul(em.max_wire_bytes);
                    let (ok_min, _) = self.has_const_bytes(cur, bound_len, min_total);
                    let (e0_ok, _) = self.encode_prefix(elem, cur, bound_len);
                    let next = self.decl_bv32("arr_nc");
                    let bounds = format!(
                        "(and (bvuge {next} (bvadd {cur} #x{:08x})) (bvule {next} (bvadd {cur} #x{:08x})) (bvule {next} {bound_len}))",
                        min_total as u32, max_total.min(MAX_FRAME_BYTES) as u32
                    );
                    let ok = self.def_bool(
                        "arr_ok",
                        &Self::and2(&Self::and2(&ok_min, &e0_ok), &bounds),
                    );
                    (ok, next)
                }
            }
            LensExpr::DepArray {
                cnt_codec,
                max_count,
                elem,
            } => {
                let (ok_h, after_hdr) =
                    self.has_const_bytes(cur, bound_len, cnt_codec.header_bytes());
                let raw = self.read_scalar(cur, cnt_codec.scalar);
                let cnt32 = Self::to_bv32(&raw, cnt_codec.scalar.bit_width());
                let hi = cnt_codec.hi.min(*max_count);
                let cnt_ok = self.def_bool(
                    "da_rng",
                    &format!("(and (bvuge {cnt32} #x{:08x}) (bvule {cnt32} #x{hi:08x}))", cnt_codec.lo),
                );
                if hi <= 16 && !self.expr_contains_dep_array(elem) {
                    let mut acc_ok = Self::and2(&ok_h, &cnt_ok);
                    let mut c = after_hdr;
                    for idx in 0..hi {
                        let active = self.def_bool(
                            "da_act",
                            &format!("(bvult #x{idx:08x} {cnt32})"),
                        );
                        let (eok, ec) = self.encode_prefix(elem, &c, bound_len);
                        let step_ok = format!("(=> {active} {eok})");
                        acc_ok = self.def_bool("da_ok", &Self::and2(&acc_ok, &step_ok));
                        c = self.def_bv32("da_nc", &format!("(ite {active} {ec} {c})"));
                    }
                    (acc_ok, c)
                } else {
                    let em = self.ctx.expr_metrics(elem).expect("checked metrics");
                    let cnt64 = format!("((_ zero_extend 32) {cnt32})");
                    let cur64 = format!("((_ zero_extend 32) {after_hdr})");
                    let bnd64 = format!("((_ zero_extend 32) {bound_len})");
                    let min_tot64 = format!("(bvmul {cnt64} #x{:016x})", em.min_wire_bytes);
                    let max_tot64 = format!("(bvmul {cnt64} #x{:016x})", em.max_wire_bytes);
                    let fits_min = format!("(bvule (bvadd {cur64} {min_tot64}) {bnd64})");
                    let (e0_ok, _) = self.encode_prefix(elem, &after_hdr, bound_len);
                    let e0_guard = format!("(=> (bvugt {cnt32} #x00000000) {e0_ok})");
                    let next = self.decl_bv32("da_nc");
                    let next64 = format!("((_ zero_extend 32) {next})");
                    let next_bnd = format!(
                        "(and (bvuge {next64} (bvadd {cur64} {min_tot64})) (bvule {next64} (bvadd {cur64} {max_tot64})) (bvule {next} {bound_len}))"
                    );
                    let ok = self.def_bool(
                        "da_ok",
                        &Self::and2(
                            &Self::and2(&ok_h, &cnt_ok),
                            &Self::and2(&fits_min, &Self::and2(&e0_guard, &next_bnd)),
                        ),
                    );
                    (ok, next)
                }
            }
            LensExpr::RepeatUntilEnd { max_count, elem } => {
                if *max_count <= 16 && !self.expr_contains_dep_array(elem) {
                    let cnt32 = self.decl_bv32("rue_cnt");
                    let mut acc_ok = format!("(bvule {cnt32} #x{max_count:08x})");
                    let mut c = cur.to_string();
                    for idx in 0..*max_count {
                        let active = self.def_bool(
                            "rue_act",
                            &format!("(bvult #x{idx:08x} {cnt32})"),
                        );
                        let (eok, ec) = self.encode_prefix(elem, &c, bound_len);
                        let step_ok = format!("(=> {active} {eok})");
                        acc_ok = self.def_bool("rue_ok", &Self::and2(&acc_ok, &step_ok));
                        c = self.def_bv32("rue_nc", &format!("(ite {active} {ec} {c})"));
                    }
                    let exact = format!("(= {c} {bound_len})");
                    let ok = self.def_bool("rue_done", &Self::and2(&acc_ok, &exact));
                    (ok, bound_len.to_string())
                } else {
                    let em = self.ctx.expr_metrics(elem).expect("checked metrics");
                    let max_total = (*max_count as u64).saturating_mul(em.max_wire_bytes);
                    let cur_le = format!("(bvule {cur} {bound_len})");
                    let max_chk = if max_total < MAX_FRAME_BYTES {
                        format!("(bvule (bvsub {bound_len} {cur}) #x{:08x})", max_total as u32)
                    } else {
                        "true".to_string()
                    };
                    let (e0_ok, _) = self.encode_prefix(elem, cur, bound_len);
                    let e0_guard = format!("(=> (bvult {cur} {bound_len}) {e0_ok})");
                    let ok = self.def_bool(
                        "rue_ok",
                        &Self::and2(&cur_le, &Self::and2(&max_chk, &e0_guard)),
                    );
                    (ok, bound_len.to_string())
                }
            }
            LensExpr::Alt(branches) => {
                let mut ok_terms = Vec::with_capacity(branches.len());
                let mut next_chain: Option<String> = None;
                for b in branches.iter().rev() {
                    let (bok, bnc) = self.encode_prefix(&b.lens, cur, bound_len);
                    ok_terms.push(bok.clone());
                    next_chain = Some(match next_chain {
                        None => bnc,
                        Some(prev) => self.def_bv32("alt_nc", &format!("(ite {bok} {bnc} {prev})")),
                    });
                }
                let ok = self.def_bool("alt_ok", &Self::or_all(&ok_terms));
                (ok, next_chain.unwrap())
            }
        }
    }
}

fn expr_needs_cur_mod8(ctx: &CheckedLensModule, expr: &LensExpr) -> bool {
    match expr {
        LensExpr::AlignPad { .. } => true,
        LensExpr::Ref(n) => ctx.metrics[n].has_align_pad,
        LensExpr::Array { elem, .. }
        | LensExpr::Quotient { sub: elem, .. }
        | LensExpr::DepArray { elem, .. }
        | LensExpr::LengthPrefixed { sub: elem, .. } => expr_needs_cur_mod8(ctx, elem),
        LensExpr::Seq(fs) => fs.iter().any(|f| expr_needs_cur_mod8(ctx, &f.lens)),
        LensExpr::Alt(bs) => bs.iter().any(|b| expr_needs_cur_mod8(ctx, &b.lens)),
        _ => false,
    }
}

fn collect_obligations_in_expr(
    ctx: &CheckedLensModule,
    owner: &str,
    expr: &LensExpr,
    out: &mut Vec<LensSmtObligation>,
    quotient_checks: &mut usize,
    alt_pair_checks: &mut usize,
) {
    match expr {
        LensExpr::Quotient { sub, default_bytes } => {
            let mut enc = SymEnc::new(ctx);
            let w = default_bytes.len() as u32;
            let _ = writeln!(
                enc.decls,
                "(declare-const buf (Array (_ BitVec 32) (_ BitVec 8)))"
            );
            let _ = writeln!(
                enc.decls,
                "(define-fun buf_len () (_ BitVec 32) #x{w:08x})"
            );
            for (k, &db) in default_bytes.iter().enumerate() {
                let _ = writeln!(
                    enc.decls,
                    "(assert (= (select buf #x{:08x}) #x{db:02x}))",
                    k as u32
                );
            }
            let (ok, next) = enc.encode_prefix(sub, "#x00000000", "buf_len");
            let smt2 = format!(
                "(set-logic QF_ABV)\n{}(assert (not (and {ok} (= {next} buf_len))))\n(check-sat)\n",
                enc.decls
            );
            *quotient_checks += 1;
            out.push(LensSmtObligation {
                name: format!("{owner}::quotient_default#{quotient_checks}"),
                kind: "quotient_default",
                detail_on_sat: format!(
                    "in lens `{owner}`: quotient default bytes are not accepted by sub-lens with exact full consumption"
                ),
                smt2,
            });
            collect_obligations_in_expr(ctx, owner, sub, out, quotient_checks, alt_pair_checks);
        }
        LensExpr::Alt(branches) => {
            let needs_cur = branches.iter().any(|b| expr_needs_cur_mod8(ctx, &b.lens));
            for i in 0..branches.len() {
                for j in (i + 1)..branches.len() {
                    let bi = &branches[i];
                    let bj = &branches[j];
                    let mut enc = SymEnc::new(ctx);
                    let _ = writeln!(
                        enc.decls,
                        "(declare-const buf (Array (_ BitVec 32) (_ BitVec 8)))"
                    );
                    let _ = writeln!(enc.decls, "(declare-const buf_len (_ BitVec 32))");
                    let _ = writeln!(
                        enc.decls,
                        "(assert (bvule buf_len #x{:08x}))",
                        MAX_FRAME_BYTES as u32
                    );
                    let cur0 = if needs_cur {
                        let _ = writeln!(enc.decls, "(declare-const cur0 (_ BitVec 32))");
                        let _ = writeln!(enc.decls, "(assert (bvult cur0 #x00000008))");
                        "cur0"
                    } else {
                        "#x00000000"
                    };
                    let (ok_i, _) = enc.encode_prefix(&bi.lens, cur0, "buf_len");
                    let (ok_j, _) = enc.encode_prefix(&bj.lens, cur0, "buf_len");
                    let mut get_terms = vec!["buf_len".to_string()];
                    if needs_cur {
                        get_terms.push("cur0".to_string());
                    }
                    for k in 0..32u32 {
                        get_terms.push(format!("(select buf #x{k:08x})"));
                    }
                    let smt2 = format!(
                        "(set-option :produce-models true)\n(set-logic QF_ABV)\n{}(assert (and {ok_i} {ok_j}))\n(check-sat)\n(get-value ({}))\n",
                        enc.decls,
                        get_terms.join(" ")
                    );
                    *alt_pair_checks += 1;
                    out.push(LensSmtObligation {
                        name: format!("{owner}::alt_disjoint::{}::vs::{}", bi.name, bj.name),
                        kind: "alt_disjoint",
                        detail_on_sat: format!(
                            "in lens `{owner}`: branches `{}` and `{}` overlap (both accept a common prefix byte sequence)",
                            bi.name, bj.name
                        ),
                        smt2,
                    });
                }
            }
            for b in branches {
                collect_obligations_in_expr(
                    ctx,
                    owner,
                    &b.lens,
                    out,
                    quotient_checks,
                    alt_pair_checks,
                );
            }
        }
        LensExpr::Array { elem, .. }
        | LensExpr::DepArray { elem, .. }
        | LensExpr::LengthPrefixed { sub: elem, .. } => {
            collect_obligations_in_expr(ctx, owner, elem, out, quotient_checks, alt_pair_checks);
        }
        LensExpr::Seq(fields) => {
            for f in fields {
                collect_obligations_in_expr(
                    ctx,
                    owner,
                    &f.lens,
                    out,
                    quotient_checks,
                    alt_pair_checks,
                );
            }
        }
        _ => {}
    }
}

pub fn build_lens_smt_obligations(ctx: &CheckedLensModule) -> Vec<LensSmtObligation> {
    let mut out = Vec::new();
    let mut q_cnt = 0usize;
    let mut a_cnt = 0usize;
    for name in &ctx.topo_order {
        let def = ctx.find_lens(name);
        collect_obligations_in_expr(ctx, name, &def.expr, &mut out, &mut q_cnt, &mut a_cnt);
    }
    out
}

pub fn prove_lens_obligations<F>(
    ctx: &CheckedLensModule,
    mut run_smt: F,
) -> Result<LensProofSummary, String>
where
    F: FnMut(&str) -> LensSmtReply,
{
    let obs = build_lens_smt_obligations(ctx);
    let mut quotient_checks = 0usize;
    let mut alt_pair_checks = 0usize;
    for ob in &obs {
        match ob.kind {
            "quotient_default" => quotient_checks += 1,
            "alt_disjoint" => alt_pair_checks += 1,
            _ => {}
        }
        match run_smt(&ob.smt2) {
            LensSmtReply::Unsat => {}
            LensSmtReply::Sat { model } => {
                let compact = model.split_whitespace().collect::<Vec<_>>().join(" ");
                return Err(format!(
                    "SMT proof failed [{}] {}: counterexample={compact}",
                    ob.name, ob.detail_on_sat
                ));
            }
            LensSmtReply::Error(detail) => {
                return Err(format!("SMT solver error on [{}]: {detail}", ob.name));
            }
        }
    }
    Ok(LensProofSummary {
        quotient_checks,
        alt_pair_checks,
        total_obligations: obs.len(),
    })
}
