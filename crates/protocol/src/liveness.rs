use crate::error::ProtocolError;
use crate::explicit::{run_explicit_bfs, ExplicitOptions};
use crate::ir::ProtocolIr;
use crate::receipt::{LivenessTlcReport, ProtocolVerdict};
use crate::tlc::{default_tlc_work_root, discover_tlc_toolchain, run_tlc_configured, TlcOverrides};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use sv_ir::canonical_json::sha256_file;

#[derive(Debug, Clone)]
pub struct LivenessRunOutput {
    pub verdict: ProtocolVerdict,
    pub verdict_banner: String,
    pub report: LivenessTlcReport,
    pub detail: String,
}

pub fn locate_tla_pair(
    ir: &ProtocolIr,
    tla_override: Option<&Path>,
    cfg_override: Option<&Path>,
) -> Result<(PathBuf, PathBuf), ProtocolError> {
    if tla_override.is_some() != cfg_override.is_some() {
        return Err(ProtocolError::Tlc(
            "both TLA source and configuration are required".into(),
        ));
    }
    if let (Some(t), Some(c)) = (tla_override, cfg_override) {
        if !t.is_file() || !c.is_file() {
            return Err(ProtocolError::Tlc(format!(
                "explicit --tla-spec / --tla-cfg missing: {}, {}",
                t.display(),
                c.display()
            )));
        }
        return Ok((t.to_path_buf(), c.to_path_buf()));
    }
    let live = ir.liveness.as_ref().ok_or_else(|| {
        ProtocolError::Validation(format!(
            "protocol '{}' declares no liveness spec",
            ir.model_id
        ))
    })?;

    let mut search_dirs = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        search_dirs.push(cwd.join("protocols").join("tla"));
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..4 {
            if let Some(p) = cur {
                search_dirs.push(p.join("protocols").join("tla"));
                cur = p.parent();
            }
        }
    }

    for dir in search_dirs {
        let t = dir.join(&live.tla_module);
        let c = dir.join(&live.tla_config);
        if t.is_file() && c.is_file() {
            return Ok((t, c));
        }
    }

    Err(ProtocolError::Tlc(format!(
        "could not locate companion TLA+ pair ({}, {})",
        live.tla_module, live.tla_config
    )))
}

// Recognize the supported TLC companion fragment after stripping nested TLA comments.
// Only fairness conjuncts reachable through the configured temporal specification count.
fn source_without_comments(source: &str) -> String {
    let mut out = String::new();
    let mut chars = source.chars().peekable();
    let mut nesting = 0usize;
    let mut quoted = false;
    while let Some(c) = chars.next() {
        if c == '\n' {
            out.push(c);
            continue;
        }
        if !quoted && c == '(' && chars.peek() == Some(&'*') {
            chars.next();
            nesting += 1;
            out.push(' ');
            continue;
        }
        if nesting > 0 {
            if c == '*' && chars.peek() == Some(&')') {
                chars.next();
                nesting -= 1;
            }
            continue;
        }
        if !quoted && c == '\\' && chars.peek() == Some(&'*') {
            for ch in chars.by_ref() {
                if ch == '\n' {
                    out.push(ch);
                    break;
                }
            }
            continue;
        }
        if c == '"' {
            quoted = !quoted;
        }
        out.push(c);
        if quoted && c == '\\' {
            if let Some(next) = chars.next() {
                out.push(next);
            }
        }
    }
    out
}

fn definition(source: &str, name: &str) -> Option<String> {
    let mut parts = Vec::new();
    let mut found = false;
    for line in source.lines() {
        if let Some((lhs, rhs)) = line.split_once("==") {
            if lhs.trim() == name {
                found = true;
                parts.push(rhs);
                continue;
            }
            if found {
                break;
            }
        }
        if found {
            if line.starts_with("====") {
                break;
            }
            parts.push(line);
        }
    }
    found.then(|| parts.join(" "))
}
fn audit_fairness(ir: &ProtocolIr, tla: &str, cfg: &[&str]) -> Result<Vec<String>, ProtocolError> {
    let live = ir
        .liveness
        .as_ref()
        .ok_or_else(|| ProtocolError::Tlc("missing liveness declaration".into()))?;
    let source = source_without_comments(tla);
    let spec = cfg
        .windows(2)
        .find(|w| w[0] == "SPECIFICATION")
        .and_then(|w| definition(&source, w[1]))
        .unwrap_or_default();
    let compact = |s: &str| s.split_whitespace().collect::<String>();
    let fair = compact(&spec)
        .strip_prefix(r"Init/\[][Next]_vars/\")
        .map(str::to_owned)
        .and_then(|id| definition(&source, &id))
        .ok_or_else(|| {
            ProtocolError::Tlc(
                "unsupported active temporal specification or fairness definition".into(),
            )
        })?;
    let mut actual = Vec::new();
    for item in fair.split(r"/\").map(str::trim).filter(|s| !s.is_empty()) {
        let (dom, wf, var) = if let Some(q) = item.strip_prefix(r"\A") {
            let (binder, wf) = q
                .split_once(':')
                .ok_or_else(|| ProtocolError::Tlc("malformed WF quantifier".into()))?;
            let (var, domain) = binder
                .split_once(r"\in")
                .ok_or_else(|| ProtocolError::Tlc("malformed WF domain".into()))?;
            (
                Some(domain.trim().to_string()),
                compact(wf),
                Some(var.trim()),
            )
        } else {
            (None, compact(item), None)
        };
        let action = wf
            .strip_prefix("WF_vars(")
            .and_then(|x| x.strip_suffix(')'))
            .ok_or_else(|| ProtocolError::Tlc("unsupported fairness conjunct".into()))?;
        let action = match var {
            Some(v) => action
                .strip_suffix(&format!("({v})"))
                .ok_or_else(|| ProtocolError::Tlc("WF parameter mismatch".into()))?,
            None => action,
        };
        actual.push((action.to_string(), dom));
    }
    let mut missing = Vec::new();
    for wf in &live.weak_fairness {
        if let Some(i) = actual
            .iter()
            .position(|(a, d)| a == &wf.action_id && d == &wf.quantified_domain)
        {
            actual.remove(i);
        } else {
            missing.push(wf.action_id.clone());
        }
    }
    if !actual.is_empty() {
        return Err(ProtocolError::Tlc(
            "active TLA fairness contains undeclared assumptions".into(),
        ));
    }
    Ok(missing)
}

/// Honest Split-Track Liveness Verifier:
/// 1. Unconditionally forces `SYMMETRY = OFF` (never mixes temporal liveness with symmetry-folded Safety!).
/// 2. Runs Rust Bit-Packed Explicit Engine (`SYMMETRY = OFF`) to obtain exact `(states_generated, distinct_states, depth)`
///    AND verifies every declared `WF_vars(Action)` is non-vacuously enabled on reachable states.
/// 3. Verifies `.cfg` contains NO `SYMMETRY` directive and binds `PROPERTY <property_id>`, and `.tla` binds `WF_vars(...)`.
/// 4. Runs real native Java `tlc2.TLC` in an isolated `target/tlc_runs/` temp directory with `-metadir` and `-cleanup`.
/// 5. Enforces 100% transition-count consistency (`rust == tlc` for `states_generated`, `distinct_states`, and `depth`).
pub fn run_liveness_split_track(
    ir: &ProtocolIr,
    symmetry_was_requested: bool,
    tla_override: Option<&Path>,
    cfg_override: Option<&Path>,
    tlc_overrides: &TlcOverrides,
    deterministic: bool,
) -> Result<LivenessRunOutput, ProtocolError> {
    let live = ir.liveness.as_ref().ok_or_else(|| {
        ProtocolError::Validation(format!(
            "protocol '{}' does not declare a liveness property",
            ir.model_id
        ))
    })?;

    // Step 1: Run Rust explicit engine with SYMMETRY = OFF for exact transition graph & fairness audit.
    let rust_res = run_explicit_bfs(
        ir,
        None,
        &ExplicitOptions {
            check_deadlock: false,
            skip_safety: false,
            deterministic,
            max_depth_limit: None,
        },
    )?;

    let mut fairness_counts = BTreeMap::new();
    for wf in &live.weak_fairness {
        let cnt = rust_res
            .action_enabled_counts
            .get(&wf.action_id)
            .copied()
            .unwrap_or(0);
        fairness_counts.insert(wf.action_id.clone(), cnt);
    }

    let (tla_path, cfg_path) = locate_tla_pair(ir, tla_override, cfg_override)?;
    let tla_sha = sha256_file(&tla_path)?;
    let tla_txt = std::fs::read_to_string(&tla_path)?;
    let mut effective_cfg = std::fs::read_to_string(&cfg_path)?;
    if cfg_override.is_none() {
        effective_cfg = crate::templates::bind_template_config(ir, &effective_cfg)?;
    }
    let cfg_sha = sv_ir::sha256_hex(effective_cfg.as_bytes());

    // Fail-closed: `.cfg` MUST NOT contain SYMMETRY when checking Liveness!
    let cfg_txt = source_without_comments(&effective_cfg);
    let tokens: Vec<_> = cfg_txt.split_whitespace().collect();
    let cfg_has_symmetry = tokens.contains(&"SYMMETRY");
    if cfg_has_symmetry {
        let report = LivenessTlcReport {
            property_id: live.property_id.clone(),
            symmetry_forced_off: true,
            cfg_symmetry_absent: false,
            fairness_actions_checked: fairness_counts,
            tla_sha256: tla_sha,
            cfg_sha256: cfg_sha,
            tlc_jar_sha256: None,
            java_version: None,
            tlc_available: false,
            tlc_temporal_checked: false,
            rust_states_generated: rust_res.stats.states_generated,
            rust_distinct_states: rust_res.stats.distinct_states,
            rust_depth: rust_res.stats.max_depth,
            tlc_states_generated: None,
            tlc_distinct_states: None,
            tlc_depth: None,
            transition_counts_match: false,
            labelled_edges_checked: None,
            detail: Some("Refusing Liveness run: .cfg contains SYMMETRY directive".into()),
        };
        return Ok(LivenessRunOutput {
            verdict: ProtocolVerdict::ToolError,
            verdict_banner: "TOOL_ERROR(liveness_cfg_has_symmetry)".to_string(),
            report,
            detail: "Liveness .cfg must not contain SYMMETRY".to_string(),
        });
    }

    // Verify `.cfg` declares the target PROPERTY.
    let directives = [
        "SPECIFICATION",
        "CONSTANT",
        "CONSTANTS",
        "INVARIANT",
        "INVARIANTS",
        "PROPERTY",
        "PROPERTIES",
    ];
    let mut props = tokens
        .iter()
        .skip_while(|t| **t != "PROPERTY")
        .skip(1)
        .take_while(|t| !directives.contains(t));
    let prop_declared = props.next() == Some(&live.property_id.as_str())
        && props.next().is_none()
        && tokens
            .iter()
            .filter(|t| matches!(**t, "PROPERTY" | "PROPERTIES"))
            .count()
            == 1
        && tokens.iter().filter(|t| **t == "SPECIFICATION").count() == 1
        && !cfg_txt.contains("<-");
    if !prop_declared {
        return Err(ProtocolError::Tlc(format!(
            "cfg {} does not declare 'PROPERTY {}'",
            cfg_path.display(),
            live.property_id
        )));
    }

    // Verify `.tla` mentions WF_vars for declared weak fairness actions (note: negative-control test may intentionally omit WF to test TLC violation).
    let wf_missing_in_tla = audit_fairness(ir, &tla_txt, &tokens)?;

    // Step 2: Discover Java + tla2tools.jar; if unavailable, honestly report TLC_UNAVAILABLE (never forge!).
    let Some(tc) = discover_tlc_toolchain(tlc_overrides)? else {
        let report = LivenessTlcReport {
            property_id: live.property_id.clone(),
            symmetry_forced_off: true,
            cfg_symmetry_absent: true,
            fairness_actions_checked: fairness_counts,
            tla_sha256: tla_sha,
            cfg_sha256: cfg_sha,
            tlc_jar_sha256: None,
            java_version: None,
            tlc_available: false,
            tlc_temporal_checked: false,
            rust_states_generated: rust_res.stats.states_generated,
            rust_distinct_states: rust_res.stats.distinct_states,
            rust_depth: rust_res.stats.max_depth,
            tlc_states_generated: None,
            tlc_distinct_states: None,
            tlc_depth: None,
            transition_counts_match: false,
            labelled_edges_checked: None,
            detail: Some(
                "TLC_UNAVAILABLE: Java runtime or tla2tools.jar not found; refusing to fabricate Liveness proof"
                    .to_string(),
            ),
        };
        return Ok(LivenessRunOutput {
            verdict: ProtocolVerdict::TlcUnavailable,
            verdict_banner: "TLC_UNAVAILABLE".to_string(),
            report,
            detail: "Java or tla2tools.jar unavailable; Liveness split-track honestly marked TLC_UNAVAILABLE".to_string(),
        });
    };

    // Step 3: Execute real native Java TLC in isolated target/tlc_runs/ copy with SYMMETRY = OFF.
    let work_root = default_tlc_work_root(tlc_overrides);
    let tlc_out = run_tlc_configured(
        &tc,
        &tla_path,
        &cfg_path,
        ir,
        &work_root,
        !ir.check_deadlock_default,
        Some(&effective_cfg),
    )?;

    let counts_match = tlc_out
        .graph
        .as_ref()
        .is_some_and(|g| g.nodes as u64 == rust_res.stats.distinct_states)
        && tlc_out.states_generated == Some(rust_res.stats.states_generated)
        && tlc_out.distinct_states == Some(rust_res.stats.distinct_states)
        && tlc_out.depth == Some(rust_res.stats.max_depth);

    if let Some(graph) = &tlc_out.graph {
        for wf in &live.weak_fairness {
            let count = if let Some(d) = &wf.quantified_domain {
                (1..=ir.domain_size(d)?)
                    .map(|i| {
                        graph
                            .enabled_instances
                            .get(&format!("{}({i})", wf.action_id))
                            .copied()
                            .unwrap_or(0)
                    })
                    .collect::<Vec<_>>()
            } else {
                vec![graph
                    .enabled_instances
                    .get(&wf.action_id)
                    .copied()
                    .unwrap_or(0)]
            };
            if count.contains(&0) {
                return Err(ProtocolError::Tlc(format!(
                    "vacuous fairness instance for {}",
                    wf.action_id
                )));
            }
            fairness_counts.insert(wf.action_id.clone(), count.iter().sum());
        }
    }
    let sym_note = if symmetry_was_requested {
        " (CLI --enable-symmetry forced OFF for Liveness split-track)"
    } else {
        ""
    };

    let mut detail_notes = Vec::new();
    if !wf_missing_in_tla.is_empty() {
        detail_notes.push(format!(
            "WF_vars absent in TLA+ for: {}",
            wf_missing_in_tla.join(", ")
        ));
    }
    if tlc_out.temporal_violated {
        detail_notes
            .push("Native Java TLC reported: Temporal properties were violated.".to_string());
    } else if !counts_match {
        detail_notes.push(format!(
            "Transition-graph mismatch: Rust=({},{},{}) vs TLC=({:?},{:?},{:?})",
            rust_res.stats.states_generated,
            rust_res.stats.distinct_states,
            rust_res.stats.max_depth,
            tlc_out.states_generated,
            tlc_out.distinct_states,
            tlc_out.depth
        ));
    }

    let report = LivenessTlcReport {
        property_id: live.property_id.clone(),
        symmetry_forced_off: true,
        cfg_symmetry_absent: true,
        fairness_actions_checked: fairness_counts.clone(),
        tla_sha256: tla_sha,
        cfg_sha256: cfg_sha,
        tlc_jar_sha256: Some(tc.tla_jar_sha256),
        java_version: Some(tc.java_version),
        tlc_available: true,
        tlc_temporal_checked: tlc_out.temporal_checked,
        rust_states_generated: rust_res.stats.states_generated,
        rust_distinct_states: rust_res.stats.distinct_states,
        rust_depth: rust_res.stats.max_depth,
        tlc_states_generated: tlc_out.states_generated,
        tlc_distinct_states: tlc_out.distinct_states,
        tlc_depth: tlc_out.depth,
        transition_counts_match: counts_match,
        labelled_edges_checked: tlc_out.graph.as_ref().map(|g| g.edges),
        detail: if detail_notes.is_empty() {
            None
        } else {
            Some(detail_notes.join("; "))
        },
    };

    if tlc_out.temporal_violated && counts_match {
        return Ok(LivenessRunOutput {
            verdict: ProtocolVerdict::Violation,
            verdict_banner: "VIOLATION".to_string(),
            report,
            detail: format!(
                "Native Java TLC falsified Liveness property '{}' (SYMMETRY=OFF){sym_note}",
                live.property_id
            ),
        });
    }

    if !tlc_out.no_error_found || !tlc_out.temporal_checked {
        return Ok(LivenessRunOutput {
            verdict: ProtocolVerdict::ToolError,
            verdict_banner: "TOOL_ERROR(tlc_liveness_error)".to_string(),
            report,
            detail: format!(
                "Native Java TLC did not complete temporal check cleanly (exit={}, temporal_checked={})",
                tlc_out.exit_code, tlc_out.temporal_checked
            ),
        });
    }

    if !counts_match || !wf_missing_in_tla.is_empty() {
        return Ok(LivenessRunOutput {
            verdict: ProtocolVerdict::ToolError,
            verdict_banner: "TOOL_ERROR(transition_graph_mismatch)".to_string(),
            report,
            detail: "Refusing Liveness proof: TLC state/depth counts did not match Protocol IR explicit graph".to_string(),
        });
    }

    if !wf_missing_in_tla.is_empty() || fairness_counts.values().any(|&c| c == 0) {
        return Ok(LivenessRunOutput {
            verdict: ProtocolVerdict::ToolError,
            verdict_banner: "TOOL_ERROR(fairness_audit_failed)".to_string(),
            report,
            detail: "Fairness binding check failed (missing WF_vars in TLA+ or dead fair action)"
                .to_string(),
        });
    }

    let bounds_str = ir.bounds_summary()?;
    Ok(LivenessRunOutput {
        verdict: ProtocolVerdict::FiniteLivenessProven,
        verdict_banner: format!("FINITE_LIVENESS_PROVEN({bounds_str}, SYMMETRY=OFF)"),
        report,
        detail: format!(
            "Native Java TLC proved Liveness property '{}' with SYMMETRY=OFF and 100% transition-graph consistency ({} gen / {} distinct / depth {}){sym_note}",
            live.property_id,
            rust_res.stats.states_generated,
            rust_res.stats.distinct_states,
            rust_res.stats.max_depth
        ),
    })
}
