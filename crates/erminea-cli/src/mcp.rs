//! Zero-dependency MCP (Model Context Protocol) stdio JSON-RPC 2.0 server for Erminea.
//!
//! Supports both `Content-Length:` framed JSON-RPC (LSP/MCP standard) and newline-delimited
//! JSON-RPC 2.0, auto-detected per incoming message. Uses only `erminea_spec::json`.

use crate::{
    check_paths_report, doctor_report_json, fmt_files_report, host_proof_report_to_json,
    load_and_prove_host_for_emit, probe_spec_path, write_lockfile,
};
use erminea_ir::host_proto_c;
use erminea_judge::host_autotune::{autotune_host_with_options, HostAutotuneOptions};
use erminea_judge::{prove_host_protocol_smt, prove_spec_actions_smt_with_lock};
use erminea_spec::host_proto::{
    load_host_schedule_from_path, load_host_spec_from_path, validate_host_spec_and_schedule,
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
    let mut allow_exec = false;
    for a in args {
        match a.as_str() {
            "-h" | "--help" => {
                eprintln!("Usage: erminea mcp [--allow-exec]");
                eprintln!("Runs the JSON-RPC 2.0 MCP server over stdin/stdout.");
                eprintln!("  --allow-exec  Allow external `build_cmd`/`bench_cmd` shell execution in MCP tools.");
                return 0;
            }
            "--allow-exec" => allow_exec = true,
            bad => {
                eprintln!("unknown `mcp` argument `{bad}`");
                eprintln!("Usage: erminea mcp [--allow-exec]");
                return 1;
            }
        }
    }
    run_mcp_stdio(allow_exec)
}

pub fn run_mcp_stdio(allow_exec: bool) -> i32 {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let reader = stdin.lock();
    let writer = stdout.lock();
    match handle_mcp_stream_with_options(reader, writer, allow_exec) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("erminea mcp error: {e}");
            1
        }
    }
}

pub fn handle_mcp_stream<R: BufRead, W: Write>(reader: R, writer: W) -> Result<(), String> {
    handle_mcp_stream_with_options(reader, writer, false)
}

pub fn handle_mcp_stream_with_options<R: BufRead, W: Write>(
    mut reader: R,
    mut writer: W,
    allow_exec: bool,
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

        if let Some(reply) = dispatch_jsonrpc(&parsed, allow_exec) {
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
        let (first_is_hdr, mut content_len) = parse_framed_header(trimmed)?;
        if !first_is_hdr {
            return Ok(Some((Framing::Newline, trimmed.to_string())));
        }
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
            if let (_, Some(len)) = parse_framed_header(htrim)? {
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

fn parse_framed_header(header_line: &str) -> Result<(bool, Option<usize>), String> {
    let Some((name, val)) = header_line.split_once(':') else {
        return Ok((false, None));
    };
    let hname = name.trim();
    if hname.eq_ignore_ascii_case("content-type") {
        return Ok((true, None));
    }
    if !hname.eq_ignore_ascii_case("content-length") {
        return Ok((false, None));
    }
    let len = val
        .trim()
        .parse::<usize>()
        .map_err(|e| format!("invalid Content-Length value `{}`: {e}", val.trim()))?;
    Ok((true, Some(len)))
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

fn dispatch_jsonrpc(req: &JsonValue, allow_exec: bool) -> Option<JsonValue> {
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
            let (payload, is_error) = call_tool(tool_name, args, allow_exec);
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
            "name": "erminea_emit_actions_c",
            "description": "Verify protocols and discrete actions via Bitwuzla and emit a freestanding pure-C11 single header.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "spec_path": { "type": "string" },
                    "out_path": { "type": "string" },
                    "forbid_assumed": { "type": "boolean" },
                    "lock_assumed": {
                        "type": "array",
                        "items": { "type": "string" },
                    },
                },
                "required": ["spec_path", "out_path"],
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
            "name": "erminea_emit_ctrl_c",
            "description": "Structurally check a `.ctrl.ermn` host control-plane spec (not SMT-proved) and emit a freestanding C11 single header.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "ctrl_path": { "type": "string" },
                    "out_path": { "type": "string" },
                },
                "required": ["ctrl_path", "out_path"],
            },
        }),
        json_val!({
            "name": "erminea_emit_lens_c",
            "description": "[Experimental] Verify a `.lens.ermn` bounded quotient lens spec with Bitwuzla QF_ABV and emit a freestanding C11 single header.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "lens_path": { "type": "string" },
                    "out_path": { "type": "string" },
                },
                "required": ["lens_path", "out_path"],
            },
        }),
        json_val!({
            "name": "erminea_autotune_host",
            "description": "Synthesize and benchmark candidate host layouts and loop schedules (synthetic C11 or live app via header_out + bench_cmd + metric; `build_cmd`/`bench_cmd` require `erminea mcp --allow-exec`).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "spec_path": { "type": "string" },
                    "trials": { "type": "integer" },
                    "no_loop_tune": { "type": "boolean" },
                    "out_path": { "type": "string" },
                    "header_out": { "type": "string" },
                    "build_cmd": { "type": "string" },
                    "bench_cmd": { "type": "string" },
                    "metric": {
                        "oneOf": [
                            json_val!({ "type": "string" }),
                            json_val!({
                                "type": "array",
                                "items": { "type": "string" },
                            }),
                        ],
                    },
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
        json_val!({
            "name": "erminea_fmt",
            "description": "Losslessly format .ermn/.sexp files (or check formatting when `check` is true) with canonical AST equivalence verification.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "paths": {
                        "type": "array",
                        "items": { "type": "string" },
                    },
                    "check": { "type": "boolean" },
                },
                "required": ["paths"],
            },
        }),
        json_val!({
            "name": "erminea_init",
            "description": "Scaffold a standalone project or embed an `erminea.ermn` manifest and starter spec into an existing repository.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "target_dir": { "type": "string" },
                    "embed": { "type": "boolean" },
                    "template": { "type": "string" },
                    "name": { "type": "string" },
                    "umbrella": { "type": "string" },
                    "sync": { "type": "boolean" },
                    "force": { "type": "boolean" },
                },
            },
        }),
        json_val!({
            "name": "erminea_sync",
            "description": "Verify and idempotently regenerate all targets declared in `erminea.ermn` (or check drift when `check` is true).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "check": { "type": "boolean" },
                    "autotune": { "type": "boolean" },
                    "forbid_assumed": { "type": "boolean" },
                    "no_probe": { "type": "boolean" },
                },
            },
        }),
        json_val!({
            "name": "erminea_check",
            "description": "Batch-discover and verify `*.spec.ermn`/`*.spec.sexp` files in parallel (Bitwuzla proofs + companion schedule check + optional probe & fmt_check).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "paths": {
                        "type": "array",
                        "items": { "type": "string" },
                    },
                    "no_probe": { "type": "boolean" },
                    "fmt_check": { "type": "boolean" },
                    "forbid_assumed": { "type": "boolean" },
                },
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

fn call_tool(name: &str, args: &JsonValue, allow_exec: bool) -> (JsonValue, bool) {
    match name {
        "erminea_doctor" => {
            let (ready, report) = doctor_report_json();
            (report, !ready)
        }
        "erminea_prove_host" => tool_prove_host(args),
        "erminea_prove_actions" => tool_prove_actions(args),
        "erminea_probe" => tool_probe(args),
        "erminea_emit_actions_c" => tool_emit_actions_c(args),
        "erminea_emit_host_c" => tool_emit_host_c(args),
        "erminea_emit_ctrl_c" => tool_emit_ctrl_c(args),
        "erminea_emit_lens_c" => tool_emit_lens_c(args),
        "erminea_autotune_host" => tool_autotune_host(args, allow_exec),
        "erminea_canon_sexp" => tool_canon_sexp(args),
        "erminea_fmt" => tool_fmt(args),
        "erminea_init" => tool_init(args, allow_exec),
        "erminea_sync" => tool_sync(args, allow_exec),
        "erminea_check" => tool_check(args),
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
    let forbid_assumed = match optional_bool(args, "forbid_assumed", false) {
        Ok(b) => b,
        Err(e) => return err_payload(e),
    };
    let lock_assumed = match optional_str_array(args, "lock_assumed") {
        Ok(v) => v,
        Err(e) => return err_payload(e),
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

fn tool_emit_lens_c(args: &JsonValue) -> (JsonValue, bool) {
    let lens_path = match require_str(args, "lens_path") {
        Ok(s) => s,
        Err(e) => return err_payload(e),
    };
    let out_path = match require_str(args, "out_path") {
        Ok(s) => s,
        Err(e) => return err_payload(e),
    };
    if let Err(e) = crate::reject_source_output_path(out_path) {
        return err_payload(e);
    }
    let (checked, hdr, proof) = match crate::compile_and_prove_lens_path(Path::new(lens_path)) {
        Ok(triple) => triple,
        Err(e) => return err_payload(e),
    };
    if let Err(e) = write_lockfile(out_path, &hdr) {
        return err_payload(e);
    }
    (
        json_val!({
            "ok": true,
            "kind": "lens",
            "experimental": true,
            "verification": "qf_abv_disjoint_and_quotient",
            "smt_verified": true,
            "out_path": out_path,
            "bytes": hdr.len(),
            "lenses": checked.summary.lenses,
            "quotients": checked.summary.quotients,
            "alts": checked.summary.alts,
            "max_wire_bytes": checked.summary.max_wire_bytes,
            "quotient_checks": proof.quotient_checks,
            "alt_pair_checks": proof.alt_pair_checks,
        }),
        false,
    )
}

fn tool_emit_ctrl_c(args: &JsonValue) -> (JsonValue, bool) {
    let ctrl_path = match require_str(args, "ctrl_path") {
        Ok(s) => s,
        Err(e) => return err_payload(e),
    };
    let out_path = match require_str(args, "out_path") {
        Ok(s) => s,
        Err(e) => return err_payload(e),
    };
    if let Err(e) = crate::reject_source_output_path(out_path) {
        return err_payload(e);
    }
    let (checked, hdr) = match erminea_ctrl::compile_ctrl_path_to_c11(Path::new(ctrl_path)) {
        Ok(pair) => pair,
        Err(e) => return err_payload(e),
    };
    if let Err(e) = write_lockfile(out_path, &hdr) {
        return err_payload(e);
    }
    (
        json_val!({
            "ok": true,
            "kind": "ctrl",
            "verification": "structural_static",
            "smt_verified": false,
            "out_path": out_path,
            "bytes": hdr.len(),
            "states": checked.summary.states,
            "leaves": checked.summary.leaves,
            "preempts": checked.summary.preempts,
            "regions": checked.summary.regions,
            "holds": checked.summary.holds,
            "transitions": checked.summary.transitions,
        }),
        false,
    )
}

fn tool_emit_actions_c(args: &JsonValue) -> (JsonValue, bool) {
    let (spec_path, out_path) = match (require_str(args, "spec_path"), require_str(args, "out_path"))
    {
        (Ok(a), Ok(b)) => (a, b),
        (Err(e), _) | (_, Err(e)) => return err_payload(e),
    };
    let forbid_assumed = match optional_bool(args, "forbid_assumed", false) {
        Ok(b) => b,
        Err(e) => return err_payload(e),
    };
    let lock_assumed = match optional_str_array(args, "lock_assumed") {
        Ok(v) => v,
        Err(e) => return err_payload(e),
    };
    if forbid_assumed && lock_assumed.is_some() {
        return err_payload("cannot combine `forbid_assumed` and `lock_assumed`".to_string());
    }
    if let Err(e) = crate::reject_source_output_path(out_path) {
        return err_payload(e);
    }
    let empty_lock: [String; 0] = [];
    let lock = if forbid_assumed {
        Some(&empty_lock[..])
    } else {
        lock_assumed.as_deref()
    };
    let (spec, hdr, obligation_count, solver_ms) =
        match crate::prove_and_emit_actions_c11(spec_path, lock) {
            Ok(t) => t,
            Err((_, Some(j))) => return (j, true),
            Err((msg, None)) => return err_payload(msg),
        };
    if let Err(e) = write_lockfile(out_path, &hdr) {
        return err_payload(e);
    }
    (
        json_val!({
            "ok": true,
            "spec": spec.name,
            "out_path": out_path,
            "bytes": hdr.len(),
            "obligations": obligation_count,
            "bitwuzla_ms": solver_ms,
        }),
        false,
    )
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

fn optional_bool(args: &JsonValue, key: &str, default: bool) -> Result<bool, String> {
    match args.get(key) {
        None | Some(JsonValue::Null) => Ok(default),
        Some(JsonValue::Bool(b)) => Ok(*b),
        Some(_) => Err(format!("`{key}` must be a boolean")),
    }
}

fn optional_str_array(args: &JsonValue, key: &str) -> Result<Option<Vec<String>>, String> {
    match args.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let Some(s) = item.as_str() else {
                    return Err(format!("`{key}` entries must be strings"));
                };
                out.push(s.to_string());
            }
            Ok(Some(out))
        }
        Some(_) => Err(format!("`{key}` must be an array of strings")),
    }
}

fn tool_autotune_host(args: &JsonValue, allow_exec: bool) -> (JsonValue, bool) {
    let spec_path = match require_str(args, "spec_path") {
        Ok(s) => s,
        Err(e) => return err_payload(e),
    };
    let trials = match optional_usize_range(args, "trials", 1, 31, 5) {
        Ok(n) => n,
        Err(e) => return err_payload(e),
    };
    let no_loop_tune = match optional_bool(args, "no_loop_tune", false) {
        Ok(b) => b,
        Err(e) => return err_payload(e),
    };
    let out_path = match optional_str(args, "out_path") {
        Ok(v) => v,
        Err(e) => return err_payload(e),
    };
    let header_out = match optional_str(args, "header_out") {
        Ok(v) => v,
        Err(e) => return err_payload(e),
    };
    let build_cmd = match optional_str(args, "build_cmd") {
        Ok(v) => v,
        Err(e) => return err_payload(e),
    };
    let bench_cmd = match optional_str(args, "bench_cmd") {
        Ok(v) => v,
        Err(e) => return err_payload(e),
    };
    if !allow_exec && (build_cmd.is_some() || bench_cmd.is_some()) {
        return err_payload("external `build_cmd`/`bench_cmd` execution is disabled by default in `erminea mcp`; start the server with `erminea mcp --allow-exec` to enable live-app shell commands".to_string());
    }
    let metric_keys: Vec<String> = match args.get("metric") {
        None | Some(JsonValue::Null) => Vec::new(),
        Some(JsonValue::Str(m)) => m
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .collect(),
        Some(JsonValue::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let Some(s) = item.as_str() else {
                    return err_payload("`metric` entries must be strings".to_string());
                };
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    out.push(trimmed.to_string());
                }
            }
            out
        }
        Some(_) => return err_payload("`metric` must be a string or array of strings".to_string()),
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

    let opts = HostAutotuneOptions {
        trials,
        loop_tune: !no_loop_tune,
        out_sched_path: out_path,
        header_out_path: header_out,
        build_cmd,
        bench_cmd,
        metric_keys: &metric_keys,
    };
    match autotune_host_with_options(&spec, &opts) {
        Ok(payload) => (payload, false),
        Err(e) => err_payload(format!("autotune failed: {e}")),
    }
}

fn tool_fmt(args: &JsonValue) -> (JsonValue, bool) {
    let paths = match optional_str_array(args, "paths") {
        Ok(Some(v)) if !v.is_empty() => v,
        Ok(_) => return err_payload("`paths` requires at least one file path".to_string()),
        Err(e) => return err_payload(e),
    };
    let check = match optional_bool(args, "check", false) {
        Ok(b) => b,
        Err(e) => return err_payload(e),
    };
    let path_refs: Vec<&str> = paths.iter().map(String::as_str).collect();
    match fmt_files_report(&path_refs, check) {
        Ok((all_ok, rep)) => (rep, !all_ok),
        Err(e) => err_payload(e),
    }
}

fn tool_init(args: &JsonValue, allow_exec: bool) -> (JsonValue, bool) {
    let embed = match optional_bool(args, "embed", false) {
        Ok(b) => b,
        Err(e) => return err_payload(e),
    };
    let template_str = match optional_str(args, "template") {
        Ok(v) => v,
        Err(e) => return err_payload(e),
    };
    let template = match template_str {
        Some(t) => match crate::init_proj::InitTemplate::parse(t) {
            Ok(parsed) => parsed,
            Err(e) => return err_payload(e),
        },
        None if embed => crate::init_proj::InitTemplate::Host,
        None => crate::init_proj::InitTemplate::Standalone,
    };
    let effective_embed = embed || template != crate::init_proj::InitTemplate::Standalone;
    if effective_embed && template == crate::init_proj::InitTemplate::Standalone {
        return err_payload("`embed` cannot be combined with `template=\"standalone\"`".to_string());
    }
    let target_dir_str = match optional_str(args, "target_dir") {
        Ok(Some(d)) => d,
        Ok(None) if effective_embed => ".",
        Ok(None) => return err_payload("missing required string argument `target_dir`".to_string()),
        Err(e) => return err_payload(e),
    };
    let custom_name = match optional_str(args, "name") {
        Ok(v) => v,
        Err(e) => return err_payload(e),
    };
    let umbrella = match optional_str(args, "umbrella") {
        Ok(v) => v,
        Err(e) => return err_payload(e),
    };
    let do_sync = match optional_bool(args, "sync", false) {
        Ok(b) => b,
        Err(e) => return err_payload(e),
    };
    let force = match optional_bool(args, "force", false) {
        Ok(b) => b,
        Err(e) => return err_payload(e),
    };

    let target_dir = Path::new(target_dir_str);
    let derived_name = custom_name.map(str::to_string).unwrap_or_else(|| {
        let resolved = if target_dir.as_os_str() == "." || target_dir.file_name().is_none() {
            fs::canonicalize(target_dir)
                .or_else(|_| std::env::current_dir())
                .unwrap_or_else(|_| target_dir.to_path_buf())
        } else {
            target_dir.to_path_buf()
        };
        resolved
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("app_core")
            .to_string()
    });
    let outcome = match crate::init_proj::scaffold_with_options(&crate::init_proj::InitOptions {
        target_dir,
        mod_name: &derived_name,
        template,
        embed: effective_embed,
        umbrella,
        force,
    }) {
        Ok(o) => o,
        Err(e) => return err_payload(e),
    };
    let mut sync_json = JsonValue::Null;
    let mut sync_ok = true;
    if do_sync {
        let sync_opts = crate::sync_proj::SyncOptions {
            forbid_shell_exec: !allow_exec,
            ..Default::default()
        };
        match crate::sync_proj::sync_project(target_dir, sync_opts) {
            Ok((ok, rep)) => {
                sync_ok = ok;
                sync_json = rep;
            }
            Err(e) => return err_payload(e),
        }
    }
    let files: Vec<String> = outcome
        .files
        .iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    (
        json_val!({
            "ok": sync_ok,
            "module": outcome.module,
            "template": template.label(),
            "embed": effective_embed,
            "target_dir": target_dir_str,
            "gitignore_updated": outcome.gitignore_updated,
            "files": files,
            "synced": do_sync,
            "sync": sync_json,
        }),
        !sync_ok,
    )
}

fn tool_sync(args: &JsonValue, allow_exec: bool) -> (JsonValue, bool) {
    let path_str = match optional_str(args, "path") {
        Ok(Some(p)) => p,
        Ok(None) => ".",
        Err(e) => return err_payload(e),
    };
    let check_only = match optional_bool(args, "check", false) {
        Ok(b) => b,
        Err(e) => return err_payload(e),
    };
    let autotune = match optional_bool(args, "autotune", false) {
        Ok(b) => b,
        Err(e) => return err_payload(e),
    };
    let forbid_assumed = match optional_bool(args, "forbid_assumed", false) {
        Ok(b) => b,
        Err(e) => return err_payload(e),
    };
    let no_probe = match optional_bool(args, "no_probe", false) {
        Ok(b) => b,
        Err(e) => return err_payload(e),
    };
    let opts = crate::sync_proj::SyncOptions {
        check_only,
        autotune,
        forbid_assumed,
        no_probe,
        forbid_shell_exec: !allow_exec,
    };
    match crate::sync_proj::sync_project(Path::new(path_str), opts) {
        Ok((ok, rep)) => (rep, !ok),
        Err(e) => err_payload(e),
    }
}

fn tool_check(args: &JsonValue) -> (JsonValue, bool) {
    let paths = match optional_str_array(args, "paths") {
        Ok(opt) => opt.unwrap_or_default(),
        Err(e) => return err_payload(e),
    };
    let no_probe = match optional_bool(args, "no_probe", false) {
        Ok(b) => b,
        Err(e) => return err_payload(e),
    };
    let fmt_check = match optional_bool(args, "fmt_check", false) {
        Ok(b) => b,
        Err(e) => return err_payload(e),
    };
    let forbid_assumed = match optional_bool(args, "forbid_assumed", false) {
        Ok(b) => b,
        Err(e) => return err_payload(e),
    };
    match check_paths_report(&paths, !no_probe, fmt_check, forbid_assumed) {
        Ok((ok, rep)) => (rep, !ok),
        Err(e) => err_payload(e),
    }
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
