//! Exercise the complete CLI, including the real solver, evidence and reports.
#[path = "../../engines/tests/support/mod.rs"]
mod support;

use serde_json::{json, Value};
use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
    process::Command,
};
use support::Tree;
use sv_passes::{VARIANT_COVERAGE, VARIANT_DEAD, VARIANT_MAPPING, VARIANT_VACUITY};

const SPACE: &str = include_str!("../../../examples/variants/space.json");
const COMPLETE: &str = include_str!("../../../examples/variants/complete.json");
const INCOMPLETE: &str = include_str!("../../../examples/variants/incomplete.json");
const DEAD: &str = include_str!("../../../examples/variants/dead.json");
const MANIFEST: &[&str] = &["--manifest", "pack.json"];

fn setup(space: &str, manifest: &str) -> Tree {
    let t = Tree::new();
    t.put("space.json", space);
    t.put("pack.json", manifest);
    t
}

fn cli(t: &Tree) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_shader-verifier"));
    cmd.current_dir(&t.0).args([
        "verify-variants",
        "--space",
        "space.json",
        "--deterministic",
    ]);
    cmd
}

fn queries(t: &Tree) -> PathBuf {
    std::env::var_os("SV_VARIANTS_EXPORT_DIR")
        .map(|dir| PathBuf::from(dir).join(std::thread::current().name().unwrap()))
        .unwrap_or_else(|| t.dir("queries"))
}

fn doc(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn run(t: &Tree, args: &[&str], expected: i32) -> Value {
    let out = cli(t)
        .args(args)
        .args([
            "--receipt-out",
            "result.json",
            "--md-out",
            "result.md",
            "--sarif-out",
            "result.sarif",
            "--export-smt-dir",
        ])
        .arg(queries(t))
        .output()
        .unwrap();
    assert_eq!(
        out.status.code(),
        Some(expected),
        "{args:?} stdout={} stderr={} receipt={:?}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
        fs::read_to_string(t.dir("result.json"))
    );
    let receipt = doc(&t.dir("result.json"));
    assert_eq!(receipt["schema_version"], "evidence_receipt.v1");
    assert_eq!(receipt["inputs"]["vacuity_checked"], true);
    let findings = doc(&t.dir("result.sarif"));
    assert_eq!(findings["version"], "2.1.0");
    assert_eq!(
        findings["runs"][0]["tool"]["driver"]["name"],
        "shader-verifier"
    );
    let md = fs::read_to_string(t.dir("result.md")).unwrap();
    assert!(md.contains(receipt["verdict"].as_str().unwrap()));
    let mut hashes = BTreeSet::new();
    for file in fs::read_dir(queries(t)).unwrap() {
        let path = file.unwrap().path();
        if path.extension().is_some_and(|ext| ext == "smt2") {
            let text = fs::read_to_string(&path).unwrap();
            assert!(sv_smt::validate_portable_smt2(&text).is_empty());
            let core = sv_smt::strip_smt2_comments(&text);
            assert!(core.contains("(set-logic QF_BV)"));
            check_binary(&core);
            let hash = text
                .lines()
                .find_map(|line| line.strip_prefix("; query_sha256: "))
                .unwrap();
            assert_eq!(
                doc(&path.with_extension("result.json"))["query_sha256"],
                hash
            );
            hashes.insert(hash.to_owned());
        }
    }
    assert!(!hashes.is_empty());
    for ob in receipt["obligations"].as_array().unwrap() {
        if let Some(hash) = ob["query_sha256"].as_str() {
            assert!(hashes.contains(hash));
        }
    }
    receipt
}

// Portability permits n-ary connectives in other passes. Variant reachability uses exactly two.
fn check_binary(core: &str) {
    let tokens = core.replace('(', " ( ").replace(')', " ) ");
    let mut stack: Vec<(&str, usize)> = Vec::new();
    let mut max_depth = 0;
    for token in tokens.split_whitespace() {
        match token {
            "(" => {
                if let Some((_, n)) = stack.last_mut() {
                    *n += 1;
                }
                stack.push(("", 0));
                max_depth = max_depth.max(stack.len());
            }
            ")" => {
                let (op, n) = stack.pop().unwrap();
                if matches!(op, "and" | "or") {
                    assert_eq!(n, 2);
                }
            }
            word => {
                let (op, n) = stack.last_mut().unwrap();
                if op.is_empty() {
                    *op = word;
                } else {
                    *n += 1;
                }
            }
        }
    }
    assert!(stack.is_empty());
    assert!(max_depth < 32, "unbalanced query depth {max_depth}");
}

fn summary(receipt: &Value) -> Value {
    serde_json::from_str(
        receipt["inputs"]["extra_artifacts"]["variant_summary"]
            .as_str()
            .unwrap(),
    )
    .unwrap()
}
fn obligation<'a>(receipt: &'a Value, rule: &str) -> &'a Value {
    receipt["obligations"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["check_id"] == rule)
        .unwrap()
}
fn results(t: &Tree) -> Vec<Value> {
    doc(&t.dir("result.sarif"))["runs"][0]["results"]
        .as_array()
        .unwrap()
        .clone()
}

#[test]
fn full_coverage_is_bound_to_both_inputs_and_deterministic() {
    let t = setup(SPACE, COMPLETE);
    let receipt = run(&t, MANIFEST, 0);
    let bytes = fs::read(t.dir("result.json")).unwrap();
    assert_eq!(run(&t, MANIFEST, 0), receipt);
    assert_eq!(fs::read(t.dir("result.json")).unwrap(), bytes);
    let extra = &receipt["inputs"]["extra_artifacts"];
    assert_eq!(
        extra["variant_space_sha256"],
        sv_ir::load_variant_space(&t.dir("space.json"))
            .unwrap()
            .canonical_sha256()
            .unwrap()
    );
    assert_eq!(
        extra["manifest_sha256"],
        sv_ir::load_variant_manifest(&t.dir("pack.json"))
            .unwrap()
            .canonical_sha256()
            .unwrap()
    );
    assert_eq!(receipt["inputs"]["vacuity_sat"], true);
    assert_eq!(receipt["smt_queries_dispatched"], 3);
    for id in [VARIANT_COVERAGE, VARIANT_DEAD] {
        let ob = obligation(&receipt, id);
        assert_eq!(ob["verdict"], "CONDITIONAL_PROVEN");
        assert_eq!(ob["logic"], "QF_BV");
        assert_eq!(ob["query_sha256"].as_str().unwrap().len(), 64);
    }
    assert!(results(&t).is_empty());
    let s = summary(&receipt);
    assert_eq!(s["coverage_complete"], true);
    assert_eq!(s["reachable_axes"], 5);
    assert_eq!(s["unique_valid_packaged"], 31);
    assert_eq!(s["dead_variants"], json!([]));
    assert_eq!(s["missing_variants"], json!([]));
    let mut space = doc(&t.dir("space.json"));
    space["host_verified"] = json!(true);
    t.put("space.json", &space.to_string());
    let verified = run(&t, MANIFEST, 0);
    assert_eq!(verified["verdict"], "PROVEN");
    assert_ne!(
        extra["variant_space_sha256"],
        verified["inputs"]["extra_artifacts"]["variant_space_sha256"]
    );
}

#[test]
fn exact_missing_witnesses_and_lookahead_at_the_limit() {
    let t = setup(SPACE, INCOMPLETE);
    let receipt = run(&t, &["--manifest", "pack.json", "--max-missing", "3"], 1);
    let s = summary(&receipt);
    assert_eq!(s["unique_valid_packaged"], 28);
    assert_eq!(s["coverage_complete"], false);
    let cx = &obligation(&receipt, VARIANT_COVERAGE)["counterexample"];
    assert_eq!(cx["missing_count_reported"], 3);
    assert_eq!(cx["truncated"], false);
    assert_eq!(cx["missing_variants"], s["missing_variants"]);
    let rows = cx["missing_variants"].as_array().unwrap();
    assert_eq!(rows.len(), 3);
    for shadow in ["none", "pcf", "cascade"] {
        assert!(rows.contains(&json!({"shading_model":"lit","shadow_mode":shadow,"skinning":"skinned","fog":"exp","output_space":"srgb"})));
    }
    let findings = results(&t);
    assert_eq!(findings.len(), 3);
    assert!(findings
        .iter()
        .all(|f| f["level"] == "error" && f["ruleId"] == VARIANT_COVERAGE));
    let partial = run(&t, &["--manifest", "pack.json", "--max-missing", "2"], 1);
    let cx = &obligation(&partial, VARIANT_COVERAGE)["counterexample"];
    assert_eq!(cx["missing_count_reported"], 2);
    assert_eq!(cx["truncated"], true);
    assert_eq!(summary(&partial)["missing_truncated"], true);
}

#[test]
fn contradictory_domain_stops_before_coverage_even_when_verified() {
    let t = setup(SPACE, COMPLETE);
    let mut space = doc(&t.dir("space.json"));
    space["host_verified"] = json!(true);
    space["rules"] = json!([
        {"rule_id":"only","expr":{"op":"eq","axis":"fog","value":"exp"}},
        {"rule_id":"except","expr":{"op":"ne","axis":"fog","value":"exp"}}
    ]);
    t.put("space.json", &space.to_string());
    let receipt = run(&t, MANIFEST, 2);
    assert_eq!(receipt["inputs"]["vacuity_sat"], false);
    assert_eq!(receipt["verdict"], "UNKNOWN");
    assert_eq!(receipt["smt_queries_dispatched"], 1);
    assert_eq!(receipt["obligations"].as_array().unwrap().len(), 1);
    assert_eq!(obligation(&receipt, VARIANT_VACUITY)["verdict"], "UNKNOWN");
    assert_eq!(summary(&receipt)["coverage_complete"], false);
    assert_eq!(results(&t)[0]["level"], "warning");
}

#[test]
fn dead_and_out_of_domain_rows_are_never_certified() {
    let t = setup(SPACE, DEAD);
    let dead = doc(&t.dir("pack.json"))["variants"][31]["values"].clone();
    for (included, outside) in [(true, false), (false, true), (true, true)] {
        let mut inventory: Value =
            serde_json::from_str(if included { DEAD } else { COMPLETE }).unwrap();
        if outside {
            let mut row = inventory["variants"][0].clone();
            row["id"] = json!("invalid-fog");
            row["values"]["fog"] = json!("unknown");
            inventory["variants"].as_array_mut().unwrap().push(row);
        }
        t.put("pack.json", &inventory.to_string());
        let receipt = run(&t, MANIFEST, 0);
        let s = summary(&receipt);
        assert_eq!(s["coverage_complete"], true);
        assert_eq!(
            s["dead_variants"].as_array().unwrap().len(),
            usize::from(included)
        );
        assert_eq!(
            s["out_of_domain_entries"].as_array().unwrap().len(),
            usize::from(outside)
        );
        assert!(receipt["obligations"]
            .as_array()
            .unwrap()
            .iter()
            .all(|ob| ob["check_id"] != VARIANT_DEAD));
        let warnings = results(&t);
        assert_eq!(warnings.len(), usize::from(included) + usize::from(outside));
        assert!(warnings
            .iter()
            .all(|r| r["level"] == "warning" && r["ruleId"] == VARIANT_DEAD));
        let md = fs::read_to_string(t.dir("result.md")).unwrap();
        assert!(md.contains("WARNING"));
        let strict = run(
            &t,
            &["--manifest", "pack.json", "--fail-on-dead-variants"],
            1,
        );
        let ob = obligation(&strict, VARIANT_DEAD);
        assert_eq!(ob["verdict"], "VIOLATION");
        let cx = &ob["counterexample"];
        if included {
            assert_eq!(cx["dead_variants"], json!([dead]));
        }
        if outside {
            assert_eq!(cx["out_of_domain"][0]["source_id"], "invalid-fog");
        }
        assert_eq!(cx["truncated"], false);
        assert!(results(&t).iter().all(|f| f["level"] == "error"));
    }
}

#[test]
fn dump_mapping_conflicts_never_disappear_into_a_complete_subset() {
    let mut space = json!({"schema_version":"variant_space.v1","space_id":"dump","host_verified":true,
        "axes":[{"name":"material","values":["metal"]},{"name":"entry","values":["main"]}],
        "manifest_mapping":{"axis_sources":{"material":"mat","entry":"@entry_point"},"tag_separator":"::"}});
    let good = json!({"entry_point":"main","variant_tags":["mat::metal","mat::metal","extra::x"]});
    let valid = json!({"schema_version":"shader_dump.v1","entries":[good]});
    let t = setup(&space.to_string(), &valid.to_string());
    assert_eq!(run(&t, MANIFEST, 0)["verdict"], "PROVEN");
    for bad in [
        json!({"entry_point":"main","variant_tags":["mat::metal","mat::wood"]}),
        json!({"variant_tags":["mat::metal"]}),
        json!({"entry_point":"main","variant_tags":[]}),
        json!({"entry_point":"main","variant_tags":["mat::"]}),
    ] {
        t.put(
            "pack.json",
            &json!({"schema_version":"shader_dump.v1","entries":[good,bad]}).to_string(),
        );
        let receipt = run(&t, MANIFEST, 2);
        assert_eq!(receipt["verdict"], "UNKNOWN");
        assert_eq!(receipt["obligations"].as_array().unwrap().len(), 1);
        assert_eq!(obligation(&receipt, VARIANT_MAPPING)["verdict"], "UNKNOWN");
        let s = summary(&receipt);
        assert_eq!(s["coverage_complete"], false);
        assert_eq!(s["unique_valid_packaged"], 1);
        assert_eq!(s["unmapped_entries"].as_array().unwrap().len(), 1);
        assert_eq!(results(&t)[0]["level"], "warning");
    }
    space["manifest_mapping"]["ignore_unknown_tags"] = json!(false);
    t.put("space.json", &space.to_string());
    t.put("pack.json", &valid.to_string());
    let receipt = run(&t, MANIFEST, 2);
    assert!(obligation(&receipt, VARIANT_MAPPING)["detail"]
        .as_str()
        .unwrap()
        .contains("unknown tag extra"));
    t.put("pack.json",r#"{"schema_version":"variant_manifest.v1","manifest_id":"pack","variants":[{"values":{}}]}"#);
    assert_eq!(run(&t, MANIFEST, 2)["verdict"], "UNKNOWN");
}

#[test]
fn directory_discovery_handles_all_builtins_and_both_tag_sources() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/variants");
    for name in ["ue", "godot", "threejs"] {
        let dir = root.join(name);
        let t = setup(
            &fs::read_to_string(dir.join("space.json")).unwrap(),
            &fs::read_to_string(dir.join("manifest.json")).unwrap(),
        );
        let direct = run(&t, MANIFEST, 0);
        let args = [
            "--engine",
            name,
            "--dump-dir",
            dir.to_str().unwrap(),
            "--filter",
            "Color*",
        ];
        let live = run(&t, &args, 0);
        assert_eq!(summary(&direct), summary(&live));
        assert_eq!(live, run(&t, &args, 0));
        assert!(results(&t).is_empty());
    }
}

#[test]
fn live_scan_protects_its_shader_and_allows_repeat_reports() {
    let space = json!({"schema_version":"variant_space.v1","space_id":"live",
        "axes":[{"name":"stage","values":["cs"]}],
        "manifest_mapping":{"axis_sources":{"stage":"@stage"}}});
    let t = setup(&space.to_string(), "{}");
    let src = "@compute @workgroup_size(1) fn main() {}";
    let path = t.put("work.wgsl", src);
    let args = ["--engine", "threejs", "--dump-dir", "."];
    assert_eq!(run(&t, &args, 0), run(&t, &args, 0));
    let out = cli(&t)
        .args(args)
        .args(["--receipt-out", "work.wgsl"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(3));
    assert_eq!(fs::read_to_string(path).unwrap(), src);
    let empty = run(
        &t,
        &[
            "--engine",
            "threejs",
            "--dump-dir",
            ".",
            "--filter",
            "absent*",
        ],
        1,
    );
    assert_eq!(summary(&empty)["missing_variants"], json!([{"stage":"cs"}]));
}

#[test]
fn empty_inventory_and_truncated_dead_enumeration() {
    let mut space = json!({"schema_version":"variant_space.v1","space_id":"quality",
        "axes":[{"name":"quality","values":["a","b","c","d"]}]});
    let mut pack =
        json!({"schema_version":"variant_manifest.v1","manifest_id":"test","variants":[]});
    let t = setup(&space.to_string(), &pack.to_string());
    let empty = run(&t, MANIFEST, 1);
    assert_eq!(
        summary(&empty)["missing_variants"]
            .as_array()
            .unwrap()
            .len(),
        4
    );
    assert_eq!(
        obligation(&empty, VARIANT_DEAD)["verdict"],
        "CONDITIONAL_PROVEN"
    );
    space["rules"] = json!([{"rule_id":"limit","expr":{"op":"or","items":[
        {"op":"eq","axis":"quality","value":"a"},{"op":"bool_lit","value":false}
    ]}}]);
    pack["variants"] = json!(["a", "b", "b", "c", "d"].map(|q| json!({"values":{"quality":q}})));
    t.put("space.json", &space.to_string());
    t.put("pack.json", &pack.to_string());
    let receipt = run(
        &t,
        &[
            "--manifest",
            "pack.json",
            "--max-dead",
            "2",
            "--fail-on-dead-variants",
        ],
        1,
    );
    let s = summary(&receipt);
    assert_eq!(s["packaged_entries"], 5);
    assert_eq!(s["unique_valid_packaged"], 4);
    assert_eq!(s["dead_variants"].as_array().unwrap().len(), 2);
    assert_eq!(s["dead_truncated"], true);
    assert_eq!(
        obligation(&receipt, VARIANT_DEAD)["counterexample"]["truncated"],
        true
    );
    let all = run(&t, &["--manifest", "pack.json", "--max-dead", "3"], 0);
    assert_eq!(summary(&all)["dead_truncated"], false);
    assert_eq!(
        summary(&all)["dead_variants"],
        json!([{"quality":"b"},{"quality":"c"},{"quality":"d"}])
    );
}

#[test]
fn large_inventory_executes_with_logarithmic_connectives() {
    let values: Vec<_> = (0..512).map(|i| format!("v{i}")).collect();
    let space = json!({"schema_version":"variant_space.v1","space_id":"materials",
        "axes":[{"name":"material","values":values}],
        "rules":[{"rule_id":"all","expr":{"op":"in","axis":"material","values":values}}]});
    let rows: Vec<_> = values
        .iter()
        .map(|v| json!({"values":{"material":v}}))
        .collect();
    let pack =
        json!({"schema_version":"variant_manifest.v1","manifest_id":"large","variants":rows});
    let t = setup(&space.to_string(), &pack.to_string());
    assert_eq!(summary(&run(&t, MANIFEST, 0))["unique_valid_packaged"], 512);
}

#[test]
fn reject_source_conflicts_limits_schema_and_write_collisions_without_overwriting_inputs() {
    let t = setup(SPACE, COMPLETE);
    for bad in [
        &[][..],
        &["--engine", "ue"],
        &["--dump-dir", "."],
        &[
            "--manifest",
            "pack.json",
            "--engine",
            "ue",
            "--dump-dir",
            ".",
        ],
        &["--manifest", "pack.json", "--filter", "*"],
        &["--manifest", "pack.json", "--max-missing", "0"],
        &["--manifest", "pack.json", "--max-dead", "65"],
        &["--manifest", "pack.json", "--sarif-out", "./space.json"],
        &["--manifest", "pack.json", "--md-out", "pack.json"],
        &["--manifest", "pack.json", "--md-out", "r.json"],
        &["--manifest", "pack.json", "--md-out", "r.json/report.md"],
        &["--manifest", "pack.json", "--export-smt-dir", "./r.json"],
        &[
            "--engine",
            "generic",
            "--dump-dir",
            ".",
            "--md-out",
            "manifest.json",
        ],
    ] {
        let out = cli(&t)
            .args(bad)
            .args(["--receipt-out", "r.json"])
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(3), "{bad:?}");
    }
    assert_eq!(fs::read_to_string(t.dir("space.json")).unwrap(), SPACE);
    assert_eq!(fs::read_to_string(t.dir("pack.json")).unwrap(), COMPLETE);
    for invalid in [
        r#"{"schema_version":"other.v1","variants":[]}"#,
        r#"{"schema_version":"variant_manifest.v1","manifest_id":"p","variants":[{"values":{"quality":"low","quality":"high"}}]}"#,
        r#"{"schema_version":"shader_dump.v1","entries":[{"variant_tags":[],"variant_tags":[]}]}"#,
    ] {
        t.put("pack.json", invalid);
        let out = cli(&t)
            .args(MANIFEST)
            .args(["--receipt-out", "r.json"])
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(3));
    }
    t.put("pack.json", COMPLETE);
    let mut space = doc(&t.dir("space.json"));
    let mut expr = json!({"op":"bool_lit","value":true});
    for _ in 0..64 {
        expr = json!({"op":"not","expr":expr});
    }
    space["rules"][0]["expr"] = expr;
    t.put("space.json", &space.to_string());
    let out = cli(&t)
        .args(MANIFEST)
        .args(["--receipt-out", "r.json"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(3));
    assert!(!t.dir("r.json").exists());
}
