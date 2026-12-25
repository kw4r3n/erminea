use std::collections::BTreeSet;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

const BILINGUAL_PAIRS: &[(&str, &str)] = &[
    ("README.md", "README.ja.md"),
    ("AGENTS.md", "docs/ja/AGENTS.md"),
    ("CONTRIBUTING.md", "docs/ja/CONTRIBUTING.md"),
    ("SECURITY.md", "docs/ja/SECURITY.md"),
    ("docs/DESIGN-v0.md", "docs/ja/DESIGN-v0.md"),
    ("docs/MATHEMATICAL_FOUNDATIONS.md", "docs/ja/MATHEMATICAL_FOUNDATIONS.md"),
    ("docs/LANGUAGE_GUIDE.md", "docs/ja/LANGUAGE_GUIDE.md"),
    ("docs/RFC-surface-syntax.md", "docs/ja/RFC-surface-syntax.md"),
    ("docs/RFC-host-control-hsm.md", "docs/ja/RFC-host-control-hsm.md"),
    ("docs/RFC-quotient-lens.md", "docs/ja/RFC-quotient-lens.md"),
    ("docs/IDEAS.md", "docs/ja/IDEAS.md"),
];

const EXPECTED_CLI_SUBCOMMANDS: &[&str] = &[
    "init",
    "sync",
    "check",
    "probe",
    "fmt",
    "canon-sexp",
    "prove-actions",
    "prove-host",
    "emit-actions-c",
    "emit-host-c",
    "emit-ctrl-c",
    "emit-lens-c",
    "emit-model-c",
    "emit-host-wasm",
    "autotune-host",
    "emit-bundle",
    "autotune",
    "emit-mlir",
    "prove",
    "judge",
    "mcp",
    "doctor",
];

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("erminea-cli crate lives at <repo>/crates/erminea-cli")
        .to_path_buf()
}

fn read_text(path: &Path) -> String {
    fs::read_to_string(path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
}

fn normalize_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn relative_link(from_file: &str, to_file: &str) -> String {
    let from_dir = Path::new(from_file).parent().unwrap_or_else(|| Path::new(""));
    let from_parts: Vec<&str> = from_dir
        .components()
        .filter_map(|c| match c {
            Component::Normal(s) => s.to_str(),
            _ => None,
        })
        .collect();
    let to_parts: Vec<&str> = Path::new(to_file)
        .components()
        .filter_map(|c| match c {
            Component::Normal(s) => s.to_str(),
            _ => None,
        })
        .collect();
    let mut common = 0usize;
    while common < from_parts.len()
        && common < to_parts.len()
        && from_parts[common] == to_parts[common]
    {
        common += 1;
    }
    let mut segs = Vec::new();
    for _ in common..from_parts.len() {
        segs.push("..");
    }
    for part in &to_parts[common..] {
        segs.push(*part);
    }
    segs.join("/")
}

fn non_fenced_lines(text: &str) -> Vec<(usize, &str)> {
    let mut result = Vec::new();
    let mut fence_char: Option<char> = None;
    let mut fence_len = 0usize;
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim_start();
        if let Some(fc) = fence_char {
            let count = trimmed.chars().take_while(|&c| c == fc).count();
            if count >= fence_len && trimmed[count..].trim().is_empty() {
                fence_char = None;
                fence_len = 0;
            }
            continue;
        }
        let first = trimmed.chars().next();
        if matches!(first, Some('`') | Some('~')) {
            let fc = first.unwrap();
            let count = trimmed.chars().take_while(|&c| c == fc).count();
            if count >= 3 {
                fence_char = Some(fc);
                fence_len = count;
                continue;
            }
        }
        result.push((idx + 1, line));
    }
    result
}

fn extract_inline_links(line: &str) -> Vec<String> {
    let mut links = Vec::new();
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'`' {
            let start = i;
            while i < bytes.len() && bytes[i] == b'`' {
                i += 1;
            }
            let tick_len = i - start;
            let mut found = false;
            while i < bytes.len() {
                if bytes[i] == b'`' {
                    let close_start = i;
                    while i < bytes.len() && bytes[i] == b'`' {
                        i += 1;
                    }
                    if i - close_start == tick_len {
                        found = true;
                        break;
                    }
                } else {
                    i += 1;
                }
            }
            if !found {
                break;
            }
            continue;
        }
        if bytes[i] == b']' && i + 1 < bytes.len() && bytes[i + 1] == b'(' {
            let mut j = i + 2;
            let mut depth = 1usize;
            while j < bytes.len() && depth > 0 {
                match bytes[j] {
                    b'(' => depth += 1,
                    b')' => depth -= 1,
                    _ => {}
                }
                j += 1;
            }
            if depth == 0 {
                let raw = line[i + 2..j - 1].trim();
                let target = raw
                    .trim_start_matches('<')
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .trim_end_matches('>');
                if !target.is_empty() {
                    links.push(target.to_string());
                }
                i = j;
                continue;
            }
        }
        i += 1;
    }
    links
}

fn collect_md_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if path.is_dir() {
            if matches!(
                name,
                ".git" | "target" | ".erminea-cache" | "node_modules" | "generated"
            ) {
                continue;
            }
            collect_md_files(&path, out);
        } else if name.ends_with(".md") {
            out.push(path);
        }
    }
}

fn list_md_basenames(dir: &Path) -> BTreeSet<String> {
    let mut set = BTreeSet::new();
    let Ok(entries) = fs::read_dir(dir) else {
        return set;
    };
    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        if path.is_file() {
            if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
                if name.ends_with(".md") {
                    set.insert(name.to_string());
                }
            }
        }
    }
    set
}

fn extract_mcp_tool_names() -> Vec<String> {
    let req = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/list\",\"params\":{}}\n";
    let mut out = Vec::new();
    erminea_cli::handle_mcp_stream(req.as_bytes(), &mut out).expect("MCP tools/list succeeds");
    let reply = String::from_utf8(out).expect("MCP reply is valid UTF-8");
    let json = erminea_spec::json::parse_json(reply.trim()).expect("MCP reply is valid JSON");
    let tools = json
        .get("result")
        .and_then(|r| r.get("tools"))
        .and_then(|t| t.as_array())
        .expect("MCP tools/list returns result.tools array");
    tools
        .iter()
        .map(|t| {
            t.get("name")
                .and_then(|n| n.as_str())
                .expect("MCP tool has string name")
                .to_string()
        })
        .collect()
}

fn extract_help_subcommands() -> BTreeSet<String> {
    let bin = env!("CARGO_BIN_EXE_erminea");
    let output = Command::new(bin)
        .arg("--help")
        .output()
        .expect("failed to execute erminea --help");
    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let mut found = BTreeSet::new();
    for line in combined.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("erminea ") {
            if let Some(cmd) = rest.split_whitespace().next() {
                if cmd
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
                {
                    found.insert(cmd.to_string());
                }
            }
        }
    }
    found
}

#[test]
fn bilingual_pairs_and_switchers_are_complete() {
    let root = repo_root();
    let mut errors = Vec::new();

    for &(en, ja) in BILINGUAL_PAIRS {
        let en_path = root.join(en);
        let ja_path = root.join(ja);
        if !en_path.is_file() {
            errors.push(format!("missing English doc: {en}"));
            continue;
        }
        if !ja_path.is_file() {
            errors.push(format!("missing Japanese doc: {ja}"));
            continue;
        }
        let en_text = read_text(&en_path);
        let ja_text = read_text(&ja_path);
        if en_text.trim().is_empty() {
            errors.push(format!("empty English doc: {en}"));
        }
        if ja_text.trim().is_empty() {
            errors.push(format!("empty Japanese doc: {ja}"));
        }
        let en_head: String = en_text.lines().take(10).collect::<Vec<_>>().join("\n");
        let ja_head: String = ja_text.lines().take(10).collect::<Vec<_>>().join("\n");
        let en_to_ja = format!("]({})", relative_link(en, ja));
        let ja_to_en = format!("]({})", relative_link(ja, en));
        if !en_head.contains(&en_to_ja) {
            errors.push(format!("{en}: missing switcher link `{en_to_ja}` in first 10 lines"));
        }
        if !ja_head.contains(&ja_to_en) {
            errors.push(format!("{ja}: missing switcher link `{ja_to_en}` in first 10 lines"));
        }
    }

    let docs_en = list_md_basenames(&root.join("docs"));
    let docs_ja = list_md_basenames(&root.join("docs/ja"));
    for name in &docs_en {
        if !docs_ja.contains(name) {
            errors.push(format!("docs/{name} has no matching docs/ja/{name}"));
        }
    }
    let root_mirrored: BTreeSet<&str> = ["AGENTS.md", "CONTRIBUTING.md", "SECURITY.md"]
        .into_iter()
        .collect();
    for name in &docs_ja {
        if !docs_en.contains(name) && !root_mirrored.contains(name.as_str()) {
            errors.push(format!("docs/ja/{name} has no matching English doc"));
        }
    }

    assert!(errors.is_empty(), "bilingual doc errors:\n{}", errors.join("\n"));
}

#[test]
fn all_relative_markdown_links_resolve() {
    let root = repo_root();
    let mut errors = Vec::new();

    for &(en, ja) in BILINGUAL_PAIRS {
        for rel in [en, ja] {
            let path = root.join(rel);
            if !path.is_file() {
                errors.push(format!("missing doc for link check: {rel}"));
                continue;
            }
            let base_dir = path.parent().unwrap_or(&root);
            let text = read_text(&path);
            for (lineno, line) in non_fenced_lines(&text) {
                for target in extract_inline_links(line) {
                    if target.starts_with("http://")
                        || target.starts_with("https://")
                        || target.starts_with("mailto:")
                        || target.starts_with('#')
                    {
                        continue;
                    }
                    let path_part = target.split('#').next().unwrap_or("");
                    if path_part.is_empty() {
                        continue;
                    }
                    let resolved = normalize_path(&base_dir.join(path_part));
                    if !resolved.exists() {
                        errors.push(format!(
                            "{rel}:{lineno}: broken relative link `{target}` (resolved to {})",
                            resolved.display()
                        ));
                    }
                }
            }
        }
    }

    assert!(errors.is_empty(), "broken links:\n{}", errors.join("\n"));
}

#[test]
fn language_guides_cover_all_cli_subcommands_and_mcp_tools() {
    let root = repo_root();
    let help_cmds = extract_help_subcommands();
    let expected: BTreeSet<String> = EXPECTED_CLI_SUBCOMMANDS
        .iter()
        .map(|s| s.to_string())
        .collect();
    assert_eq!(
        help_cmds, expected,
        "CLI --help subcommands drifted from docs_integrity list"
    );

    let mcp_tools = extract_mcp_tool_names();
    assert_eq!(mcp_tools.len(), 14, "expected 14 MCP tools, got {mcp_tools:?}");

    let mut errors = Vec::new();
    for rel in ["docs/LANGUAGE_GUIDE.md", "docs/ja/LANGUAGE_GUIDE.md"] {
        let path = root.join(rel);
        if !path.is_file() {
            errors.push(format!("missing {rel}"));
            continue;
        }
        let text = read_text(&path);
        for cmd in &help_cmds {
            let needle = format!("erminea {cmd}");
            if !text.contains(&needle) {
                errors.push(format!("{rel}: missing CLI subcommand `{needle}`"));
            }
        }
        for tool in &mcp_tools {
            if !text.contains(tool) {
                errors.push(format!("{rel}: missing MCP tool `{tool}`"));
            }
        }
        for (lineno, line) in text.lines().enumerate() {
            if line.contains("emit-bundle") && (line.contains("`.py`") || line.contains("`.rs`")) {
                errors.push(format!(
                    "{rel}:{}: stale emit-bundle claim mentioning .py or .rs",
                    lineno + 1
                ));
            }
        }
    }

    assert!(errors.is_empty(), "LANGUAGE_GUIDE drift:\n{}", errors.join("\n"));
}

#[test]
fn markdown_docs_pass_sanitization_and_english_dash_checks() {
    let root = repo_root();
    let mut md_files = Vec::new();
    collect_md_files(&root, &mut md_files);
    md_files.sort();

    let forbidden = ["/home/", "work/Projects/", "PRODUCT.md", "rhifill-erminea"];
    let mut errors = Vec::new();

    for path in md_files {
        let rel = path
            .strip_prefix(&root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        let text = read_text(&path);
        for (lineno, line) in text.lines().enumerate() {
            for term in forbidden {
                if line.contains(term) {
                    errors.push(format!("{rel}:{}: contains forbidden term `{term}`", lineno + 1));
                }
            }
        }
    }

    for &(en, _) in BILINGUAL_PAIRS {
        let path = root.join(en);
        if !path.is_file() {
            continue;
        }
        let text = read_text(&path);
        for (lineno, line) in non_fenced_lines(&text) {
            if line.contains('\u{2014}') {
                errors.push(format!("{en}:{lineno}: contains em dash"));
            }
            if line.contains('\u{2013}') {
                errors.push(format!("{en}:{lineno}: contains en dash"));
            }
        }
    }

    assert!(
        errors.is_empty(),
        "sanitization/style errors:\n{}",
        errors.join("\n")
    );
}
