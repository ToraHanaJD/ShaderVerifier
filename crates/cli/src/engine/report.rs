//! One finding per failing obligation, shared by the CI and PR formats.
use super::*;
use std::fmt::Write;

const SCHEMA: &str =
    "https://docs.oasis-open.org/sarif/sarif/v2.1.0/os/schemas/sarif-schema-2.1.0.json";

#[derive(Debug)]
struct Finding {
    rule: String,
    verdict: String,
    message: String,
    counterexample: String,
    locations: Vec<(String, u32)>,
}

fn string(v: &Value) -> &str {
    v.as_str().unwrap_or_default()
}

fn short(text: &str, limit: usize) -> String {
    let mut chars = text.chars();
    let mut s = chars
        .by_ref()
        .take(limit)
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect::<String>();
    if chars.next().is_some() {
        s.push('…');
    }
    s
}

fn counterexample(value: &Value) -> String {
    let Some(obj) = value.as_object() else {
        return String::new();
    };
    let mut fields = vec![];
    let keys = [
        "observable",
        "lane",
        "old_value",
        "new_value",
        "shared_buffer",
        "index",
        "element_count",
        "addr",
        "conflict_kind",
        "tid_x_a",
        "tid_y_a",
        "tid_z_a",
        "tid_x_b",
        "tid_y_b",
        "tid_z_b",
        "divergent_lanes",
        "tid_x",
        "tid_y",
        "tid_z",
        "precision_model",
    ];
    for name in keys
        .into_iter()
        .chain(obj.keys().map(String::as_str).filter(|s| !keys.contains(s)))
    {
        if let Some(v) = obj.get(name) {
            fields.push(format!("{name}={v}"));
        }
        if fields.len() == 10 {
            break;
        }
    }
    short(&fields.join(", "), 320)
}

fn original(file: &str, line: u32, map: &Value, backend: &str) -> (String, u32) {
    if backend == "spirv"
        || line == 0
        || (backend == "dxil"
            && map["entries"]
                .as_array()
                .is_some_and(|a| a.iter().any(|m| m["file"] == file)))
    {
        return (file.into(), line);
    }
    if let Some(m) = map["entries"].as_array().and_then(|a| {
        a.iter()
            .rev()
            .find(|m| m["pp_line"].as_u64().is_some_and(|n| n <= u64::from(line)))
    }) {
        if let (Some(start), Some(pp), Some(name)) = (
            m["line"].as_u64(),
            m["pp_line"].as_u64(),
            m["file"].as_str(),
        ) {
            if let Some(n) = start
                .checked_add(u64::from(line) - pp)
                .and_then(|n| u32::try_from(n).ok())
            {
                return (name.into(), n);
            }
        }
    }
    (file.into(), line)
}

fn path_for(entry: &Value) -> String {
    entry["source_path"]
        .as_str()
        .or_else(|| entry["binary_path"].as_str())
        .unwrap_or_else(|| string(&entry["logical_name"]))
        .replace('\\', "/")
}

fn read_doc(path: &Value) -> Result<Value, EngineError> {
    match path.as_str() {
        Some(p) => Ok(serde_json::from_slice(&fs::read(p)?)?),
        None => Ok(Value::Null),
    }
}

fn collect(summary: &Value) -> Result<Vec<Finding>, EngineError> {
    let mut list = Vec::new();
    for job in summary["jobs"].as_array().into_iter().flatten() {
        let doc = read_doc(&job["receipt"])?;
        let maps = [
            read_doc(&job["artifact"]["sourcemap"])?,
            read_doc(&job["compare_artifact"]["sourcemap"])?,
        ];
        let before = list.len();
        for ob in doc["obligations"].as_array().into_iter().flatten() {
            let verdict = string(&ob["verdict"]);
            if matches!(verdict, "PROVEN" | "CONDITIONAL_PROVEN") {
                continue;
            }
            let rhs = ob["pass_id"] == "pass4" && job["compare_entry"].is_object();
            let entry = if rhs {
                &job["compare_entry"]
            } else {
                &job["entry"]
            };
            let map = &maps[usize::from(rhs)];
            let mut locations = Vec::new();
            for site in ob["provenance"].as_array().into_iter().flatten() {
                if site["mapping_missing"] == true {
                    continue;
                }
                let file = string(&site["file"]);
                if file.is_empty() {
                    continue;
                }
                let line = site["line"]
                    .as_u64()
                    .and_then(|n| u32::try_from(n).ok())
                    .unwrap_or_default();
                // SPIR-V provenance already incorporates word-offset mappings.
                let loc = if job["dedup_of"].is_string() && site["backend_kind"] == "dxil" {
                    // Equivalent code may originate at a different virtual line.
                    let key = string(&site["backend_inst_ref"]);
                    let Some(physical) = map["dxil_locations"][key][0].as_u64() else {
                        continue;
                    };
                    original(&path_for(entry), physical as u32, map, "physical")
                } else {
                    original(file, line, map, string(&site["backend_kind"]))
                };
                if !locations.contains(&loc) {
                    locations.push(loc);
                }
            }
            if locations.is_empty() {
                locations.push((path_for(entry), 0));
            }
            list.push(Finding {
                rule: string(&ob["check_id"]).into(),
                verdict: verdict.into(),
                message: short(
                    ob["detail"]
                        .as_str()
                        .unwrap_or_else(|| string(&ob["check_id"])),
                    480,
                ),
                counterexample: counterexample(&ob["counterexample"]),
                locations,
            });
        }
        if list.len() == before && job["exit_code"] != 0 {
            list.push(Finding {
                rule: "engine.verification".into(),
                verdict: job["verdict"].as_str().unwrap_or("TOOL_ERROR").into(),
                message: short(
                    job["error"].as_str().unwrap_or("Verification incomplete"),
                    480,
                ),
                counterexample: String::new(),
                locations: vec![(path_for(&job["entry"]), 0)],
            });
        }
    }
    for key in ["only_in_old", "only_in_new"] {
        for entry in summary[key].as_array().into_iter().flatten() {
            list.push(Finding {
                rule: format!("engine.{key}"),
                verdict: "UNKNOWN".into(),
                message: format!("Unmatched shader ({key})"),
                counterexample: String::new(),
                locations: vec![(path_for(entry), 0)],
            });
        }
    }
    if list.is_empty() && summary["total_jobs"] == 0 {
        list.push(Finding {
            rule: "engine.empty".into(),
            verdict: "UNKNOWN".into(),
            message: "No shaders to verify".into(),
            counterexample: String::new(),
            locations: vec![],
        });
    }
    list.sort_by_key(|f| f.verdict != "VIOLATION");
    Ok(list)
}

fn uri(path: &str) -> String {
    let path = path.replace('\\', "/");
    let cwd = std::env::current_dir().ok();
    let relative = cwd
        .as_ref()
        .and_then(|p| Path::new(&path).strip_prefix(p).ok())
        .and_then(Path::to_str)
        .unwrap_or(&path);
    let mut encoded = if relative.as_bytes().get(1) == Some(&b':') {
        String::from("file:///")
    } else {
        String::new()
    };
    for b in relative.bytes() {
        if b.is_ascii_alphanumeric() || b"-._~/:".contains(&b) {
            encoded.push(char::from(b));
        } else {
            let _ = write!(encoded, "%{b:02X}");
        }
    }
    encoded
}

fn sarif(findings: &[Finding]) -> Value {
    let mut rules = Vec::new();
    let mut ids = BTreeMap::new();
    let mut results = Vec::new();
    for f in findings {
        let idx=*ids.entry(&f.rule).or_insert_with(||{
            let n=rules.len();
            rules.push(json!({"id":f.rule,"shortDescription":{"text":format!("{} verification · {}", if f.rule.starts_with("protocol.") {"Protocol"} else {"Shader"}, f.rule)}}));
            n
        });
        let mut msg = format!("{} · {}", f.verdict, f.message);
        if !f.counterexample.is_empty() {
            msg.push_str(&format!(" | Counterexample: {}", f.counterexample));
        }
        let mut result = json!({"ruleId":f.rule,"ruleIndex":idx,
            "level":if f.verdict=="VIOLATION"{"error"}else{"warning"},"message":{"text":msg},
            "properties":{"verdict":f.verdict,"counterexample":f.counterexample}});
        let mut related = vec![];
        for (i, (path, line)) in f.locations.iter().enumerate() {
            let mut loc = json!({"artifactLocation":{"uri":uri(path)}});
            if *line > 0 {
                loc["region"] = json!({"startLine":line})
            }
            if i == 0 {
                result["locations"] = json!([{"physicalLocation":loc}]);
            } else {
                related.push(
                    json!({"id":i,"physicalLocation":loc,"message":{"text":"Related access"}}),
                );
            }
        }
        if !related.is_empty() {
            result["relatedLocations"] = json!(related);
        }
        results.push(result);
    }
    json!({"$schema":SCHEMA,"version":"2.1.0","runs":[{"tool":{"driver":{"name":"shader-verifier",
        "version":env!("CARGO_PKG_VERSION"),"semanticVersion":env!("CARGO_PKG_VERSION"),"rules":rules}},"results":results}]})
}

fn markdown(summary: &Value, list: &[Finding]) -> String {
    let mut counts = BTreeMap::new();
    for job in summary["jobs"].as_array().into_iter().flatten() {
        *counts
            .entry(job["verdict"].as_str().unwrap_or("TOOL_ERROR"))
            .or_insert(0usize) += 1;
    }
    let errors = list.iter().filter(|f| f.verdict == "VIOLATION").count();
    let mut md=format!("## shader-verifier {} · {}\n\n| Jobs | PROVEN | CONDITIONAL_PROVEN | VIOLATION | Other | Errors | Warnings |\n|---:|---:|---:|---:|---:|---:|---:|\n",
        env!("CARGO_PKG_VERSION"),string(&summary["engine"]));
    let (ok, conditional, bad) = ("PROVEN", "CONDITIONAL_PROVEN", "VIOLATION");
    let count = |s: &str| counts.get(s).copied().unwrap_or(0);
    let total = counts.values().sum::<usize>();
    let _ = writeln!(
        md,
        "| {total} | {} | {} | {} | {} | {errors} | {} |\n",
        count(ok),
        count(conditional),
        count(bad),
        total - count(ok) - count(conditional) - count(bad),
        list.len() - errors
    );
    let _ = writeln!(md, "| total_entries | unique_verified | deduplicated | UNKNOWN | TIMEOUT |\n|---:|---:|---:|---:|---:|\n| {total} | {} | {} | {} | {} |\n",
        summary["unique_verified"], summary["deduplicated"], count("UNKNOWN"), count("TIMEOUT"));
    if list.is_empty() {
        md.push_str("No findings.\n");
        return md;
    }
    let safe = |s: &str| {
        short(s, 520)
            .replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
            .replace(char::from(96), "'")
            .replace('|', "&#124;")
    };
    for f in list {
        let spots = f
            .locations
            .iter()
            .map(|(file, n)| {
                if *n > 0 {
                    format!("{file}:{n}")
                } else {
                    file.clone()
                }
            })
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(
            md,
            "- **{}** `{}` · `{}` — {}",
            f.verdict,
            safe(&f.rule),
            safe(&spots),
            safe(&f.message)
        );
        if !f.counterexample.is_empty() {
            let _ = writeln!(md, "  - Counterexample `{}`", safe(&f.counterexample));
        }
    }
    md
}

pub(super) fn write(
    doc: &Value,
    sarif_out: Option<&Path>,
    md_out: Option<&Path>,
) -> Result<(), EngineError> {
    if sarif_out.is_none() && md_out.is_none() {
        return Ok(());
    }
    let list = collect(doc)?;
    write_reports(&list, sarif_out, md_out, || markdown(doc, &list))
}

pub(crate) fn pipeline(
    receipt: &EvidenceReceipt,
    capabilities: Option<&Path>,
    state: Option<&Path>,
    sarif_out: Option<&Path>,
    md_out: Option<&Path>,
) -> Result<(), EngineError> {
    if sarif_out.is_none() && md_out.is_none() {
        return Ok(());
    }
    let mut list = vec![];
    for ob in receipt.obligations() {
        if matches!(ob.verdict(), Verdict::Proven | Verdict::ConditionalProven) {
            continue;
        }
        let path = if ob.check_id.starts_with("pass1.cap") {
            capabilities
        } else {
            state
        };
        let locations = path
            .and_then(Path::file_name)
            .map(|p| (p.to_string_lossy().into_owned(), 0))
            .into_iter()
            .collect();
        list.push(Finding {
            rule: ob.check_id.clone(),
            verdict: ob.verdict().as_str().into(),
            message: short(ob.detail.as_deref().unwrap_or(&ob.check_id), 480),
            counterexample: counterexample(&json!(ob.counterexample)),
            locations,
        });
    }
    write_reports(&list, sarif_out, md_out, || {
        let mut md = format!(
            "## Pipeline verification · {}\n\n| Check | Verdict | Detail |\n|---|---|---|\n",
            receipt.verdict().as_str()
        );
        for ob in receipt.obligations() {
            let mut detail = ob.detail.clone().unwrap_or_default();
            if ob.counterexample.is_some() {
                let _ = write!(detail, " · {}", counterexample(&json!(ob.counterexample)));
            }
            let safe = short(&detail, 820)
                .replace('&', "&amp;")
                .replace('<', "&lt;")
                .replace('>', "&gt;")
                .replace('|', "&#124;")
                .replace(char::from(96), "'");
            let _ = writeln!(
                md,
                "| `{}` | {} | {} |",
                ob.check_id,
                ob.verdict().as_str(),
                safe
            );
        }
        md
    })
}

pub(crate) fn variants(
    receipt: &EvidenceReceipt,
    summary: &VariantSummary,
    sarif_out: Option<&Path>,
    md_out: Option<&Path>,
) -> Result<(), EngineError> {
    if sarif_out.is_none() && md_out.is_none() {
        return Ok(());
    }
    let mut list = vec![];
    let mut add = |rule: &str, verdict: &str, message: &str, row: Value| {
        list.push(Finding {
            rule: rule.into(),
            verdict: verdict.into(),
            message: message.into(),
            counterexample: if row.is_null() {
                String::new()
            } else {
                row.to_string()
            },
            locations: vec![],
        });
    };
    for row in &summary.missing_variants {
        add(
            VARIANT_COVERAGE,
            "VIOLATION",
            "Missing reachable variant",
            json!(row),
        );
    }
    let severity = if summary.fail_on_dead_variants {
        "VIOLATION"
    } else {
        "WARNING"
    };
    for row in &summary.dead_variants {
        add(
            VARIANT_DEAD,
            severity,
            "Unreachable packaged variant",
            json!(row),
        );
    }
    for item in &summary.out_of_domain_entries {
        add(
            VARIANT_DEAD,
            severity,
            "Out-of-domain packaged entry",
            json!(item),
        );
    }
    for item in &summary.unmapped_entries {
        add(
            VARIANT_MAPPING,
            "UNKNOWN",
            "Unmapped packaged entry",
            json!(item),
        );
    }
    for ob in receipt.obligations() {
        if matches!(
            ob.verdict(),
            Verdict::Unknown | Verdict::Timeout | Verdict::ToolError
        ) && ob.check_id != VARIANT_MAPPING
        {
            add(
                &ob.check_id,
                ob.verdict().as_str(),
                ob.detail.as_deref().unwrap_or("Inconclusive check"),
                Value::Null,
            );
        }
    }
    write_reports(&list, sarif_out, md_out, || {
        let mut md = format!(
            "## Variant reachability · {}\n\n| Axes | Packaged entries | Unique in domain | Unmapped | Out of domain | Coverage complete |\n|---:|---:|---:|---:|---:|---|\n| {} | {} | {} | {} | {} | {} |\n\n",
            receipt.verdict().as_str(), summary.reachable_axes,summary.packaged_entries,summary.unique_valid_packaged,
            summary.unmapped_entries.len(),summary.out_of_domain_entries.len(),summary.coverage_complete
        );
        let _ = writeln!(md, "Missing variants reported **{}** (truncated={}) · Dead variants reported **{}** (truncated={})\n",
            summary.missing_variants.len(),summary.missing_truncated,summary.dead_variants.len(),summary.dead_truncated);
        for ob in receipt.obligations() {
            let _ = writeln!(md, "- {} · `{}`", ob.verdict().as_str(), ob.check_id);
        }
        for f in &list {
            let safe = |s: &str| s.replace(char::from(96), "'").replace(['\n', '\r'], " ");
            let _ = writeln!(
                md,
                "\n- **{}** · `{}` `{}`",
                f.verdict,
                safe(&f.message),
                safe(&f.counterexample)
            );
        }
        md
    })
}

pub(crate) fn protocol(
    receipt: &sv_protocol::ProtocolEvidenceReceipt,
    source_label: &str,
    sarif_out: Option<&Path>,
    md_out: Option<&Path>,
) -> Result<(), EngineError> {
    if sarif_out.is_none() && md_out.is_none() {
        return Ok(());
    }
    let b = &receipt.body;
    let verdict = b.verdict.as_str();
    let mut findings = vec![];
    if b.verdict.exit_code() != 0 {
        let mut message = b.detail.clone();
        let mut rule = verdict;
        if let Some(trace) = &b.counterexample {
            rule = trace.violated_clause.as_deref().unwrap_or(verdict);
            let actions = trace
                .steps
                .iter()
                .map(|s| format!("step {}: {}", s.step, s.action.as_deref().unwrap_or("Init")))
                .collect::<Vec<_>>()
                .join(" -> ");
            let _ = write!(
                message,
                " ({} steps) {actions}",
                trace.steps.len().saturating_sub(1)
            );
        } else if let Some(cti) = &b.cti_witness {
            let _ = write!(message, " · {} · {}", cti.obligation_id, cti.detail);
        } else if let Some(live) = &b.liveness_report {
            if b.verdict == sv_protocol::ProtocolVerdict::Violation {
                rule = &live.property_id;
            }
            if let Some(detail) = &live.detail {
                let _ = write!(message, " · {detail}");
            }
        }
        findings.push(Finding {
            rule: format!("protocol.{}.{rule}", b.model_id),
            verdict: verdict.into(),
            message,
            counterexample: String::new(),
            locations: vec![(source_label.into(), 0)],
        });
    }
    write_report_files(
        sarif_out,
        md_out,
        || {
            let mut log = sarif(&findings);
            if let Some(result) = log["runs"][0]["results"]
                .as_array_mut()
                .and_then(|r| r.first_mut())
            {
                let props = &mut result["properties"];
                props["counterexample"] = json!(b.counterexample);
                if let Some(cti) = &b.cti_witness {
                    props["cti_witness"] = json!(cti);
                }
                if let Some(live) = &b.liveness_report {
                    props["liveness_report"] = json!(live);
                }
            }
            log
        },
        || protocol_markdown(b, source_label),
    )
}

fn protocol_markdown(b: &sv_protocol::ProtocolEvidenceBody, source: &str) -> String {
    let escape = |s: &str| {
        s.replace(['\n', '\r'], " ")
            .replace(char::from(96), "'")
            .replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
            .replace('|', "&#124;")
    };
    let mut md = format!(
        "## Protocol · {}\n\n**{}**\n\n",
        escape(&b.model_id),
        escape(&b.verdict_banner)
    );
    let _ = writeln!(
        md,
        "Mode {} · Verdict {} · Source {}\n\n{}\n",
        b.engine_mode.as_str(),
        b.verdict.as_str(),
        escape(source),
        escape(&b.detail)
    );
    if !b.bounds.is_empty() {
        md.push_str("| Bound | Value |\n|---|---:|\n");
        for (key, value) in &b.bounds {
            let _ = writeln!(md, "| {} | {value} |", escape(key));
        }
        md.push('\n');
    }
    if let Some(stats) = &b.explicit_stats {
        let _ = writeln!(
            md,
            "BFS generated {} states · {} distinct · depth {} · safety checked {}\n",
            stats.states_generated, stats.distinct_states, stats.max_depth, stats.safety_checked
        );
    }
    if let Some(live) = &b.liveness_report {
        let _ = writeln!(
            md,
            "Property {} · BFS {} distinct · TLC {} distinct · labelled edges checked {}\n",
            escape(&live.property_id),
            live.rust_distinct_states,
            live.tlc_distinct_states
                .map_or_else(|| "unavailable".into(), |n| n.to_string()),
            live.labelled_edges_checked.unwrap_or_default()
        );
    }
    if let Some(k) = b.bmc_bound {
        let _ = writeln!(md, "BMC prefixes 0 through {k}\n");
    }
    let _ = writeln!(md, "SMT queries dispatched {}\n", b.smt_queries_dispatched);
    if !b.smt_obligations.is_empty() {
        let mut counts = BTreeMap::new();
        for ob in &b.smt_obligations {
            *counts
                .entry((&ob.solver, &ob.logic, &ob.status))
                .or_insert(0usize) += 1;
        }
        md.push_str("| Solver | Logic | Status | Queries |\n|---|---|---|---:|\n");
        for ((solver, logic, status), n) in counts {
            let _ = writeln!(md, "| {solver} | {logic} | {status} | {n} |");
        }
        md.push('\n');
    }
    if let Some(trace) = &b.counterexample {
        let _ = writeln!(
            md,
            "### Counterexample · {}\n",
            escape(trace.violated_clause.as_deref().unwrap_or("Safety"))
        );
        md.push_str("| Step | Action | State |\n|---:|---|---|\n");
        for row in &trace.steps {
            let _ = writeln!(
                md,
                "| {} | {} | {} |",
                row.step,
                escape(row.action.as_deref().unwrap_or("Init")),
                escape(&json!(row.state).to_string())
            );
        }
    }
    if let Some(cti) = &b.cti_witness {
        let _ = writeln!(
            md,
            "### Counterexample to induction\n\n{} · {}\n\n{}\n",
            escape(&cti.action),
            escape(&cti.broken_clause),
            escape(&cti.detail)
        );
    }
    md
}

fn write_reports(
    list: &[Finding],
    sarif_out: Option<&Path>,
    md_out: Option<&Path>,
    render: impl FnOnce() -> String,
) -> Result<(), EngineError> {
    write_report_files(sarif_out, md_out, || sarif(list), render)
}

fn write_report_files(
    sarif_out: Option<&Path>,
    md_out: Option<&Path>,
    render_sarif: impl FnOnce() -> Value,
    render: impl FnOnce() -> String,
) -> Result<(), EngineError> {
    for p in [sarif_out, md_out].into_iter().flatten() {
        if let Some(dir) = p.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(dir)?;
        }
    }
    if let Some(p) = sarif_out {
        fs::write(p, serde_json::to_vec_pretty(&render_sarif())?)?;
    }
    if let Some(p) = md_out {
        fs::write(p, render())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn no_findings_has_a_valid_run_and_table() {
        let doc =
            json!({"engine":"threejs","total_jobs":1,"jobs":[{"verdict":"PROVEN","exit_code":0}]});
        let f = collect(&doc).unwrap();
        let log = sarif(&f);
        assert_eq!(log["version"], "2.1.0");
        assert_eq!(log["runs"][0]["results"], json!([]));
        assert_eq!(log["runs"][0]["tool"]["driver"]["rules"], json!([]));
        assert!(markdown(&doc, &f).contains("No findings."));
    }
    #[test]
    fn warnings_sort_after_errors_and_related_locations_are_preserved() {
        let findings = ["TIMEOUT", "VIOLATION", "UNKNOWN"].map(|v| Finding {
            rule: "pass3.oob".into(),
            verdict: v.into(),
            message: "unsafe <tag>".into(),
            counterexample: "index=10".into(),
            locations: vec![("res://test scene.glsl".into(), 42), ("a.glsl".into(), 55)],
        });
        let log = sarif(&findings);
        let r = &log["runs"][0];
        assert_eq!(r["tool"]["driver"]["rules"].as_array().unwrap().len(), 1);
        for (i, level) in ["warning", "error", "warning"].iter().enumerate() {
            let f = &r["results"][i];
            assert_eq!(f["level"], *level);
            assert_eq!(f["ruleIndex"], 0);
            assert_eq!(
                f["locations"][0]["physicalLocation"]["artifactLocation"]["uri"],
                "res://test%20scene.glsl"
            );
            assert_eq!(
                f["relatedLocations"][0]["physicalLocation"]["region"]["startLine"],
                55
            );
        }
        assert!(markdown(&json!({}), &findings).contains("&lt;tag&gt;"));
    }
    #[test]
    fn mapping_uses_last_applicable_directive_once() {
        let m = json!({"entries":[{"file":"a","pp_line":3,"line":7},{"file":"b","pp_line":9,"line":16}]});
        assert_eq!(original("x", 10, &m, "gles"), ("b".into(), 17));
        assert_eq!(original("b", 17, &m, "spirv"), ("b".into(), 17));
    }
}
