//! Zero-dependency MCP (Model Context Protocol) stdio JSON-RPC 2.0 server for Erminea.
//!
//! Supports both `Content-Length:` framed JSON-RPC (LSP/MCP standard) and newline-delimited
//! JSON-RPC 2.0, auto-detected per incoming message. Uses only `erminea_spec::json`.

use crate::{
    doctor_report_json, host_proof_report_to_json, load_and_prove_host_for_emit, probe_spec_path,
    write_lockfile,
};
use erminea_ir::host_proto_c;
use erminea_judge::host_autotune::benchmark_candidates_synthetic;
use erminea_judge::{prove_host_protocol_smt, prove_spec_actions_smt_with_lock};
use erminea_spec::host_proto::{
    load_host_schedule_from_path, load_host_spec_from_path, synthesize_candidate_host_schedules,
    synthesize_proc_loop_schedule_variants, validate_host_spec_and_schedule,
};
use erminea_spec::json::{parse_json, to_json_compact, JsonValue, ToJson};
use erminea_spec::{json_val, parse_sexp_many, parse_spec_sexp_from_path};
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::Path;

const MAX_CONTENT_LENGTH: usize = 64 * 1024 * 1024;
const DEFAULT_PROTOCOL_VERSION: &str = "2024-11-05";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Framing {
    Newline,
    ContentLength,
}

pub fn run_mcp_cmd(args: &[String]) -> i32 {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        eprintln!("Usage: erminea mcp");
        eprintln!("Runs the JSON-RPC 2.0 MCP server over stdin/stdout.");
        return 0;
    }
    if let Some(bad) = args.first() {
        eprintln!("unknown `mcp` argument `{bad}`");
        eprintln!("Usage: erminea mcp");
        return 1;
    }
    run_mcp_stdio()
}

pub fn run_mcp_stdio() -> i32 {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let reader = stdin.lock();
    let writer = stdout.lock();
    match handle_mcp_stream(reader, writer) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("erminea mcp error: {e}");
            1
        }
    }
}

pub fn handle_mcp_stream<R: BufRead, W: Write>(
    mut reader: R,
    mut writer: W,
) -> Result<(), String> {
    while let Some((framing, raw)) = read_next_message(&mut reader)? {
        let parsed = match parse_json(&raw) {
            Ok(v) => v,
            Err(e) => {
                let err_resp = jsonrpc_error(JsonValue::Null, -32700, &format!("Parse error: {e}"));
                write_message(&mut writer, framing, &to_json_compact(&err_resp))?;
                continue;
            }
        };

        if let Some(reply) = dispatch_jsonrpc(&parsed) {
            write_message(&mut writer, framing, &to_json_compact(&reply))?;
        }
    }
    Ok(())
}

fn read_next_message<R: BufRead>(reader: &mut R) -> Result<Option<(Framing, String)>, String> {
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("failed reading MCP input: {e}"))?;
        if n == 0 {
            return Ok(None);
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let first_header = parse_framed_header(trimmed)?;
        if !first_header.is_header {
            return Ok(Some((Framing::Newline, trimmed.to_string())));
        }

        let mut content_len: Option<usize> = first_header.content_length;
        loop {
            line.clear();
            let hn = reader
                .read_line(&mut line)
                .map_err(|e| format!("failed reading MCP header: {e}"))?;
            if hn == 0 {
                return Err("unexpected EOF while reading MCP Content-Length headers".to_string());
            }
            let htrim = line.trim();
            if htrim.is_empty() {
                break;
            }
            let next_header = parse_framed_header(htrim)?;
            if let Some(len) = next_header.content_length {
                content_len = Some(len);
            }
        }

        let len = content_len
            .ok_or_else(|| "missing `Content-Length` header in framed MCP message".to_string())?;
        if len > MAX_CONTENT_LENGTH {
            return Err(format!(
                "MCP Content-Length {len} exceeds limit {MAX_CONTENT_LENGTH}"
            ));
        }
        let mut body = vec![0u8; len];
        reader
            .read_exact(&mut body)
            .map_err(|e| format!("failed reading {len}-byte MCP message body: {e}"))?;
        let text = String::from_utf8(body)
            .map_err(|e| format!("MCP message body is not valid UTF-8: {e}"))?;
        return Ok(Some((Framing::ContentLength, text)));
    }
}

struct ParsedHeader {
    is_header: bool,
    content_length: Option<usize>,
}

fn parse_framed_header(header_line: &str) -> Result<ParsedHeader, String> {
    let Some((name, val)) = header_line.split_once(':') else {
        return Ok(ParsedHeader {
            is_header: false,
            content_length: None,
        });
    };
    let hname = name.trim();
    if hname.eq_ignore_ascii_case("content-type") {
        return Ok(ParsedHeader {
            is_header: true,
            content_length: None,
        });
    }
    if !hname.eq_ignore_ascii_case("content-length") {
        return Ok(ParsedHeader {
            is_header: false,
            content_length: None,
        });
    }
    let len = val
        .trim()
        .parse::<usize>()
        .map_err(|e| format!("invalid Content-Length value `{}`: {e}", val.trim()))?;
    Ok(ParsedHeader {
        is_header: true,
        content_length: Some(len),
    })
}

fn write_message<W: Write>(writer: &mut W, framing: Framing, payload: &str) -> Result<(), String> {
    match framing {
        Framing::Newline => {
            writer
                .write_all(payload.as_bytes())
                .and_then(|_| writer.write_all(b"\n"))
                .map_err(|e| format!("failed writing newline MCP reply: {e}"))?;
        }
        Framing::ContentLength => {
            write!(writer, "Content-Length: {}\r\n\r\n{}", payload.len(), payload)
                .map_err(|e| format!("failed writing framed MCP reply: {e}"))?;
        }
    }
    writer
        .flush()
        .map_err(|e| format!("failed flushing MCP reply: {e}"))
}

fn jsonrpc_ok(id: JsonValue, result: JsonValue) -> JsonValue {
    json_val!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result,
    })
}

fn jsonrpc_error(id: JsonValue, code: i64, message: &str) -> JsonValue {
    json_val!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message,
        },
    })
}

fn mcp_tool_result(payload: &JsonValue, is_error: bool) -> JsonValue {
    let text = to_json_compact(payload);
    let item = json_val!({
        "type": "text",
        "text": text,
    });
    json_val!({
        "content": [item],
        "isError": is_error,
    })
}

fn dispatch_jsonrpc(req: &JsonValue) -> Option<JsonValue> {
    if req.as_object().is_none() {
        return Some(jsonrpc_error(
            JsonValue::Null,
            -32600,
            "Invalid Request: expected JSON object",
        ));
    }
    let id = req.get("id").cloned();
    let Some(method) = req.get("method").and_then(JsonValue::as_str) else {
        return Some(jsonrpc_error(
            id.unwrap_or(JsonValue::Null),
            -32600,
            "Invalid Request: missing method",
        ));
    };

    // JSON-RPC 2.0 notifications omit `id` and never expect a reply.
    let req_id = id?;
    let params = req.get("params");

    match method {
        "initialize" => {
            let proto = params
                .and_then(|p| p.get("protocolVersion"))
                .and_then(JsonValue::as_str)
                .unwrap_or(DEFAULT_PROTOCOL_VERSION);
            Some(jsonrpc_ok(
                req_id,
                json_val!({
                    "protocolVersion": proto,
                    "capabilities": {
                        "tools": {},
                    },
                    "serverInfo": {
                        "name": "erminea-mcp",
                        "version": env!("CARGO_PKG_VERSION"),
                    },
                }),
            ))
        }
        "ping" => Some(jsonrpc_ok(req_id, json_val!({}))),
        "tools/list" => Some(jsonrpc_ok(
            req_id,
            json_val!({
                "tools": tool_definitions(),
            }),
        )),
        "tools/call" => {
            let Some(tool_name) = params
                .and_then(|p| p.get("name"))
                .and_then(JsonValue::as_str)
            else {
                return Some(jsonrpc_error(
                    req_id,
                    -32602,
                    "Invalid params: `tools/call` requires string `name`",
                ));
            };
            let empty = JsonValue::Object(Vec::new());
            let args = match params.and_then(|p| p.get("arguments")) {
                None | Some(JsonValue::Null) => &empty,
                Some(v) if v.as_object().is_some() => v,
                Some(_) => {
                    return Some(jsonrpc_error(
                        req_id,
                        -32602,
                        "Invalid params: `arguments` must be a JSON object",
                    ));
                }
            };
            let (payload, is_error) = call_tool(tool_name, args);
            Some(jsonrpc_ok(req_id, mcp_tool_result(&payload, is_error)))
        }
        other => Some(jsonrpc_error(
            req_id,
            -32601,
            &format!("Method not found: `{other}`"),
        )),
    }
}

fn tool_definitions() -> Vec<JsonValue> {
    vec![
        json_val!({
            "name": "erminea_doctor",
            "description": "Probe Bitwuzla/Z3 SMT solvers, MLIR/clang toolchain, and Vulkan GPU availability.",
            "inputSchema": {
                "type": "object",
                "properties": {},
            },
        }),
        json_val!({
            "name": "erminea_prove_host",
            "description": "Validate and formally prove a host_spec (.ermn/.sexp) and optional host_schedule via Bitwuzla.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "spec_path": { "type": "string" },
                    "sched_path": { "type": "string" },
                },
                "required": ["spec_path"],
            },
        }),
        json_val!({
            "name": "erminea_prove_actions",
            "description": "Verify protocol BFS model checking and discrete action SMT obligations for a spec.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "spec_path": { "type": "string" },
                    "forbid_assumed": { "type": "boolean" },
                    "lock_assumed": {
                        "type": "array",
                        "items": { "type": "string" },
                    },
                },
                "required": ["spec_path"],
            },
        }),
        json_val!({
            "name": "erminea_probe",
            "description": "Run SMT vacuity, under-constraint, and determinism probing on a host_spec or spec file.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "spec_path": { "type": "string" },
                },
                "required": ["spec_path"],
            },
        }),
        json_val!({
            "name": "erminea_emit_host_c",
            "description": "Prove a host_spec (+ optional host_schedule) via Bitwuzla and emit a single-header C11 file.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "spec_path": { "type": "string" },
                    "sched_path": { "type": "string" },
                    "out_path": { "type": "string" },
                },
                "required": ["spec_path", "out_path"],
            },
        }),
        json_val!({
            "name": "erminea_autotune_host",
            "description": "Synthesize and synthetically benchmark candidate host layouts (and loop schedules), optionally writing the winner.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "spec_path": { "type": "string" },
                    "trials": { "type": "integer" },
                    "out_path": { "type": "string" },
                },
                "required": ["spec_path"],
            },
        }),
        json_val!({
            "name": "erminea_canon_sexp",
            "description": "Lower infix `{ ... }` blocks in an .ermn/.sexp file to canonical S-expressions.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                },
                "required": ["path"],
            },
        }),
    ]
}

fn require_str<'a>(args: &'a JsonValue, key: &str) -> Result<&'a str, String> {
    args.get(key)
        .and_then(JsonValue::as_str)
        .ok_or_else(|| format!("missing required string argument `{key}`"))
}

fn optional_str<'a>(args: &'a JsonValue, key: &str) -> Result<Option<&'a str>, String> {
    match args.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(v) => v
            .as_str()
            .map(Some)
            .ok_or_else(|| format!("`{key}` must be a string")),
    }
}

fn optional_usize_range(
    args: &JsonValue,
    key: &str,
    min: i64,
    max: i64,
    default: usize,
) -> Result<usize, String> {
    match args.get(key) {
        None | Some(JsonValue::Null) => Ok(default),
        Some(v) => {
            let Some(n) = v.as_i64() else {
                return Err(format!("`{key}` must be an integer in [{min}, {max}]"));
            };
            if n < min || n > max {
                return Err(format!("`{key}` ({n}) must be in [{min}, {max}]"));
            }
            Ok(n as usize)
        }
    }
}

fn err_payload(msg: String) -> (JsonValue, bool) {
    (json_val!({ "ok": false, "error": msg }), true)
}

fn call_tool(name: &str, args: &JsonValue) -> (JsonValue, bool) {
    match name {
        "erminea_doctor" => {
            let (ready, report) = doctor_report_json();
            (report, !ready)
        }
        "erminea_prove_host" => tool_prove_host(args),
        "erminea_prove_actions" => tool_prove_actions(args),
        "erminea_probe" => tool_probe(args),
        "erminea_emit_host_c" => tool_emit_host_c(args),
        "erminea_autotune_host" => tool_autotune_host(args),
        "erminea_canon_sexp" => tool_canon_sexp(args),
        other => err_payload(format!("unknown tool `{other}`")),
    }
}

fn tool_prove_host(args: &JsonValue) -> (JsonValue, bool) {
    let spec_path = match require_str(args, "spec_path") {
        Ok(s) => s,
        Err(e) => return err_payload(e),
    };
    let sched_opt = match optional_str(args, "sched_path") {
        Ok(v) => v,
        Err(e) => return err_payload(e),
    };
    let spec = match load_host_spec_from_path(Path::new(spec_path)) {
        Ok(s) => s,
        Err(e) => return err_payload(format!("in `{spec_path}`: {e}")),
    };
    let sched = match sched_opt {
        Some(sp) => match load_host_schedule_from_path(Path::new(sp)) {
            Ok(sc) => Some(sc),
            Err(e) => return err_payload(format!("in `{sp}`: {e}")),
        },
        None => None,
    };
    if let Err(e) = validate_host_spec_and_schedule(&spec, sched.as_ref()) {
        return err_payload(format!("static check rejected: {e}"));
    }
    match prove_host_protocol_smt(&spec) {
        Ok(rep) => {
            let payload = host_proof_report_to_json(&spec.name, sched.as_ref().map(|s| s.name.as_str()), &rep);
            (payload, !rep.all_proved)
        }
        Err(e) => err_payload(format!("solver error: {e}")),
    }
}

fn tool_prove_actions(args: &JsonValue) -> (JsonValue, bool) {
    let spec_path = match require_str(args, "spec_path") {
        Ok(s) => s,
        Err(e) => return err_payload(e),
    };
    let forbid_assumed = match args.get("forbid_assumed") {
        None | Some(JsonValue::Null) => false,
        Some(JsonValue::Bool(b)) => *b,
        Some(_) => return err_payload("`forbid_assumed` must be a boolean".to_string()),
    };
    let lock_assumed: Option<Vec<String>> = match args.get("lock_assumed") {
        None | Some(JsonValue::Null) => None,
        Some(JsonValue::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let Some(s) = item.as_str() else {
                    return err_payload("`lock_assumed` entries must be strings".to_string());
                };
                out.push(s.to_string());
            }
            Some(out)
        }
        Some(_) => return err_payload("`lock_assumed` must be an array of strings".to_string()),
    };
    if forbid_assumed && lock_assumed.is_some() {
        return err_payload("cannot combine `forbid_assumed` and `lock_assumed`".to_string());
    }
    let spec = match parse_spec_sexp_from_path(Path::new(spec_path)) {
        Ok(s) => s,
        Err(e) => return err_payload(format!("in `{spec_path}`: {e}")),
    };
    let (proto_ok, proto_reports) = crate::verify_spec_protocols(&spec);
    let empty_lock: [String; 0] = [];
    let lock = if forbid_assumed {
        Some(&empty_lock[..])
    } else {
        lock_assumed.as_deref()
    };
    let action_report = prove_spec_actions_smt_with_lock(&spec, lock);
    let ok = proto_ok && action_report.all_proved;
    let payload = json_val!({
        "all_passed": ok,
        "spec": spec.name,
        "protocols": proto_reports,
        "discrete_actions": action_report,
    });
    (payload, !ok)
}

fn tool_probe(args: &JsonValue) -> (JsonValue, bool) {
    let spec_path = match require_str(args, "spec_path") {
        Ok(s) => s,
        Err(e) => return err_payload(e),
    };
    match probe_spec_path(spec_path) {
        Ok(rep) => {
            let ok = rep.ok;
            (rep.to_json(), !ok)
        }
        Err(e) => err_payload(e),
    }
}

fn tool_emit_host_c(args: &JsonValue) -> (JsonValue, bool) {
    let (spec_path, out_path) = match (require_str(args, "spec_path"), require_str(args, "out_path"))
    {
        (Ok(a), Ok(b)) => (a, b),
        (Err(e), _) | (_, Err(e)) => return err_payload(e),
    };
    let sched_path = match optional_str(args, "sched_path") {
        Ok(v) => v,
        Err(e) => return err_payload(e),
    };
    if let Err(e) = crate::reject_source_output_path(out_path) {
        return err_payload(e);
    }
    let (spec, sched, rep) = match load_and_prove_host_for_emit(spec_path, sched_path) {
        Ok(t) => t,
        Err((_, Some(j))) => return (j, true),
        Err((msg, None)) => return err_payload(msg),
    };
    let hdr = host_proto_c::emit_host_protocol_c11_header(&spec, &sched);
    if let Err(e) = write_lockfile(out_path, &hdr) {
        return err_payload(e);
    }
    let layout_lbl = crate::host_layout_label(&spec, &sched);
    (
        json_val!({
            "ok": true,
            "out_path": out_path,
            "bytes": hdr.len(),
            "layout": layout_lbl,
            "total_solver_ms": rep.total_solver_ms,
        }),
        false,
    )
}

fn tool_autotune_host(args: &JsonValue) -> (JsonValue, bool) {
    let spec_path = match require_str(args, "spec_path") {
        Ok(s) => s,
        Err(e) => return err_payload(e),
    };
    let trials = match optional_usize_range(args, "trials", 1, 31, 5) {
        Ok(n) => n,
        Err(e) => return err_payload(e),
    };
    let out_path = match optional_str(args, "out_path") {
        Ok(v) => v,
        Err(e) => return err_payload(e),
    };

    let spec = match load_host_spec_from_path(Path::new(spec_path)) {
        Ok(s) => s,
        Err(e) => return err_payload(format!("in `{spec_path}`: {e}")),
    };
    if let Err(e) = validate_host_spec_and_schedule(&spec, None) {
        return err_payload(format!("static check rejected: {e}"));
    }
    let rep = match prove_host_protocol_smt(&spec) {
        Ok(r) => r,
        Err(e) => return err_payload(format!("solver error: {e}")),
    };
    if !rep.all_proved {
        return (host_proof_report_to_json(&spec.name, None, &rep), true);
    }

    let cands = synthesize_candidate_host_schedules(&spec);
    let mut results = match benchmark_candidates_synthetic(&spec, &cands, trials) {
        Ok(r) => r,
        Err(e) => return err_payload(format!("autotune failed: {e}")),
    };
    let ref_chk = results.first().and_then(|r| r.checksum);
    if let Some(expected_chk) = ref_chk {
        for r in &results {
            if let Some(c) = r.checksum {
                if c != expected_chk {
                    return err_payload(format!(
                        "checksum mismatch between `{}` (0x{:x}) and `{}` (0x{:x})",
                        results[0].schedule.name, expected_chk, r.schedule.name, c
                    ));
                }
            }
        }
    }
    results.sort_by(|a, b| a.median_score.total_cmp(&b.median_score));
    let Some(mut winner) = results.first().cloned() else {
        return err_payload("autotune synthesized no candidate schedules".to_string());
    };

    let stage2_variants = synthesize_proc_loop_schedule_variants(&spec, &winner.schedule);
    if !stage2_variants.is_empty() {
        let mut s2 = match benchmark_candidates_synthetic(&spec, &stage2_variants, trials) {
            Ok(r) => r,
            Err(e) => return err_payload(format!("autotune stage-2 failed: {e}")),
        };
        if let Some(expected_chk) = ref_chk {
            for r in &s2 {
                if let Some(c) = r.checksum {
                    if c != expected_chk {
                        return err_payload(format!(
                            "stage-2 checksum mismatch between `{}` (0x{:x}) and `{}` (0x{:x})",
                            winner.schedule.name, expected_chk, r.schedule.name, c
                        ));
                    }
                }
            }
        }
        s2.sort_by(|a, b| a.median_score.total_cmp(&b.median_score));
        if let Some(best_s2) = s2.first() {
            if best_s2.median_score < winner.median_score {
                winner = best_s2.clone();
            }
        }
        results.extend(s2);
        results.sort_by(|a, b| a.median_score.total_cmp(&b.median_score));
    }

    if let Some(p) = out_path {
        if let Err(e) = write_lockfile(p, &winner.schedule.to_sexp_string()) {
            return err_payload(e);
        }
    }

    let ranked_json: Vec<JsonValue> = results
        .iter()
        .map(|r| {
            json_val!({
                "schedule": r.schedule.name,
                "layout": crate::host_layout_label(&spec, &r.schedule),
                "median_score": r.median_score,
                "unit": r.unit,
                "checksum": r.checksum,
            })
        })
        .collect();

    (
        json_val!({
            "ok": true,
            "spec": spec.name,
            "trials": trials,
            "winner": winner.schedule.name,
            "winner_layout": crate::host_layout_label(&spec, &winner.schedule),
            "winner_median_score": winner.median_score,
            "winner_unit": winner.unit,
            "out_path": out_path,
            "candidates": ranked_json,
        }),
        false,
    )
}

fn tool_canon_sexp(args: &JsonValue) -> (JsonValue, bool) {
    let path = match require_str(args, "path") {
        Ok(s) => s,
        Err(e) => return err_payload(e),
    };
    let src = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => return err_payload(format!("failed to read `{path}`: {e}")),
    };
    match parse_sexp_many(&src) {
        Ok(forms) => {
            let canonical: Vec<String> = forms.iter().map(|f| f.to_canonical_string()).collect();
            (
                json_val!({
                    "ok": true,
                    "path": path,
                    "canonical": canonical.join("\n"),
                    "forms": canonical,
                }),
                false,
            )
        }
        Err(e) => err_payload(format!("in `{path}`: {e}")),
    }
}
