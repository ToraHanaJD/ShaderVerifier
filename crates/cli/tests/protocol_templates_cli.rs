#![forbid(unsafe_code)]
//! Exercise the shipped interface, validate concrete traces and replay every exported query.
#[path = "../../engines/tests/support/mod.rs"]
mod support;

use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};
use support::Tree;
use sv_protocol::{
    discover_tlc_toolchain, protocol_template_ir, CompiledProtocol, ProtocolEvidenceReceipt,
    ProtocolIr, TlcOverrides,
};

const EXE: &str = env!("CARGO_BIN_EXE_shader-verifier");
const TEMPLATES: [(&str, u64, u64, u64, &str); 10] = [
    (
        "async_queue_timeline_semaphore",
        35,
        56,
        16,
        "MaxTimeline=4",
    ),
    ("cross_thread_shared_state", 20, 41, 9, "NumWorkers=3"),
    (
        "parallel_encoding_retirement",
        3050,
        9248,
        17,
        "RetireDelay=2",
    ),
    ("render_graph_aliasing_barrier", 225, 421, 29, "MaxEpoch=3"),
    (
        "session_resource_conservation",
        19,
        46,
        9,
        "MaxPendingRetirements=3",
    ),
    ("ue_mesh_draw_commands", 630, 1591, 16, "InstanceLimit=2"),
    ("ue_pso_precache", 35, 60, 10, "MaxMaterials=5"),
    ("ue_rdg_texture_extraction", 23, 27, 11, "MaxGraphs=6"),
    ("ue_render_resource_fence", 1726, 4282, 29, "MaxFences=2"),
    ("ue_texture_readback", 169, 365, 15, "Height=4"),
];

const CONTROLS: [(&str, &str); 19] = [
    ("AsyncQueueTimeline_EarlyConsume", "NoEarlyGraphicsConsume"),
    (
        "AsyncQueueTimeline_CircularWait",
        "NoCircularOrUnsubmittedWait",
    ),
    (
        "RenderGraphAliasing_MissingBarrier",
        "AliasingBarrierBeforeReuse",
    ),
    (
        "RenderGraphAliasing_PrematureSlotReuse",
        "NoConcurrentAliasedUse",
    ),
    (
        "ParallelEncoding_PrematureDelete",
        "NoUseAfterFreeDuringEncode",
    ),
    (
        "ParallelEncoding_EarlyReclaim",
        "NoPrematureDeferredReclaim",
    ),
    ("SessionConservation_RollbackLeak", "ConservationAtClosed"),
    (
        "SessionConservation_DuplicateOpenLeak",
        "ActiveSessionConservation",
    ),
    (
        "CrossThreadSharedState_UnsyncRace",
        "NoConcurrentUnsyncReadWrite",
    ),
    ("UEMeshDrawCommands_StaleUniform", "BoundUniformStillCached"),
    ("UEMeshDrawCommands_MixedBindings", "IdenticalBindings"),
    ("UEPSOPrecache_PartialProxy", "ProxyRequiresBothPasses"),
    ("UEPSOPrecache_StaleCompletion", "IgnoreObsoletePSOs"),
    (
        "UERDGTextureExtraction_EarlyPublication",
        "NoEarlyPooledResult",
    ),
    ("UERDGTextureExtraction_ReusedHandle", "HandleLocalToGraph"),
    (
        "UERenderResourceFence_EarlyFinish",
        "FreeOnlyAfterRenderFence",
    ),
    ("UETextureReadback_PrematureLock", "MapOnlyReadyCopies"),
    ("UETextureReadback_TightStride", "UseReturnedRowPitch"),
    ("UETextureReadback_EarlyUnlock", "UnlockAfterLastRow"),
];

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn read(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn execute(cmd: &mut Command, code: i32) -> Output {
    let result = cmd.output().unwrap();
    assert_eq!(
        result.status.code(),
        Some(code),
        "{cmd:?}\n{}\n{}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
    result
}

#[test]
fn standalone_registry_and_missing_companions() {
    let t = Tree::new();
    // Keep the binary and working directory beyond the repository search depth.
    let dir = t.dir("a/b/c/d/e");
    fs::create_dir_all(&dir).unwrap();
    let exe = dir.join(Path::new(EXE).file_name().unwrap());
    fs::copy(EXE, &exe).unwrap();
    let cli = || {
        let mut cmd = Command::new(&exe);
        cmd.current_dir(&dir);
        cmd
    };
    let out = execute(cli().args(["list-protocol-templates", "--json"]), 0);
    let registry: Vec<Value> = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(registry.len(), TEMPLATES.len());
    let text = String::from_utf8(execute(cli().arg("list-protocol-templates"), 0).stdout).unwrap();
    for (row, (name, ..)) in registry.iter().zip(TEMPLATES) {
        assert_eq!(row["name"], name);
        assert!(text.contains(name) && text.contains(row["description"].as_str().unwrap()));
        for (k, v) in row["default_constants"].as_object().unwrap() {
            assert!(text.contains(&format!("{k}={v}")));
        }
    }
    let args = [
        "protocol",
        "--template",
        TEMPLATES[0].0,
        "--receipt-out",
        "standalone.json",
    ];
    execute(cli().args(args), 0);
    let before = fs::read(dir.join("standalone.json")).unwrap();
    assert_eq!(
        read(&dir.join("standalone.json"))["verdict"],
        "FINITE_MODEL_PROVEN"
    );
    execute(cli().args(args).args(["--mode", "liveness"]), 3);
    assert_eq!(before, fs::read(dir.join("standalone.json")).unwrap());
}

#[test]
fn rejects_bad_sources_bounds_and_output_aliases_before_writing() {
    let t = Tree::new();
    let model = include_str!("../../../protocols/templates/ParallelEncodingRetirement.json");
    let src = t.put("source.json", model);
    fs::hard_link(&src, t.dir("alias")).unwrap();
    let name = "parallel_encoding_retirement";
    for args in [
        vec![],
        vec!["--template", "missing"],
        vec!["--template", name, "--model", "source.json"],
        vec!["--template", name, "--const", "NumObjects=0"],
        vec!["--template", name, "--const", "MaxFrame=1"],
        vec!["--template", name, "--const", "RetireDelay=6"],
        vec!["--template", name, "--const", "Unknown=4"],
        vec![
            "--template",
            name,
            "--const",
            "RetireDelay=1",
            "--const",
            "RetireDelay=3",
        ],
        vec!["--template", name, "--sarif-out", "result.json"],
        vec![
            "--template",
            name,
            "--md-out",
            "out",
            "--sarif-out",
            "./out",
        ],
        vec![
            "--template",
            name,
            "--sarif-out",
            "out",
            "--md-out",
            "out/file.md",
        ],
        vec!["--template", name, "--export-smt-dir", "result.json"],
        vec!["--model", "source.json", "--md-out", "source.json"],
        vec!["--model", "source.json", "--sarif-out", "alias"],
        vec!["--model", "source.json", "--sarif-out", "./source.json"],
        vec![
            "--template",
            name,
            "--tla-cfg",
            "source.json",
            "--sarif-out",
            "source.json",
        ],
    ] {
        execute(
            Command::new(EXE)
                .current_dir(&t.0)
                .args(["protocol", "--receipt-out", "result.json"])
                .args(args),
            3,
        );
        assert_eq!(model, fs::read_to_string(&src).unwrap());
        assert!(!t.dir("result.json").exists() && !t.dir("out").exists());
    }
    execute(
        Command::new(EXE).current_dir(&t.0).args([
            "protocol",
            "--model",
            "source.json",
            "--receipt-out",
            "source.json",
        ]),
        3,
    );
    assert_eq!(model, fs::read_to_string(src).unwrap());
    let cfg = t.put("protocols/tla/ParallelEncodingRetirement.cfg", "preserve");
    t.put("protocols/tla/ParallelEncodingRetirement.tla", "preserve");
    execute(
        Command::new(EXE)
            .current_dir(&t.0)
            .args([
                "protocol",
                "--template",
                name,
                "--mode",
                "liveness",
                "--receipt-out",
                "result.json",
                "--md-out",
            ])
            .arg(&cfg),
        3,
    );
    assert_eq!(fs::read_to_string(cfg).unwrap(), "preserve");
}

fn run(base: &Path, id: &str, source: &str, mode: &str, extra: &[&str], verdict: &str) -> Value {
    let dir = base.join(id).join(mode);
    let (receipt, sarif, md) = (
        dir.join("receipt.json"),
        dir.join("result.sarif"),
        dir.join("result.md"),
    );
    let mut cmd = Command::new(EXE);
    cmd.current_dir(root())
        .arg("protocol")
        .arg(if source.ends_with(".json") {
            "--model"
        } else {
            "--template"
        })
        .arg(source)
        .args(["--mode", mode, "--deterministic", "--timeout-ms", "60000"])
        .args(extra)
        .arg("--receipt-out")
        .arg(&receipt)
        .arg("--sarif-out")
        .arg(&sarif)
        .arg("--md-out")
        .arg(&md);
    let queries = dir.join("queries");
    if matches!(mode, "bmc" | "induction") {
        cmd.arg("--export-smt-dir").arg(&queries);
    }
    let code = match verdict {
        "VIOLATION" => 1,
        "INDUCTION_FAILED" | "TOOL_ERROR" | "TLC_UNAVAILABLE" => 2,
        _ => 0,
    };
    execute(&mut cmd, code);
    let doc = read(&receipt);
    let typed: ProtocolEvidenceReceipt = serde_json::from_value(doc.clone()).unwrap();
    assert!(typed.verify_digest().unwrap());
    assert_eq!(doc["verdict"], verdict, "{id} {mode} {}", doc["detail"]);
    assert_eq!(doc["engine_mode"], mode);
    let log = read(&sarif);
    assert_eq!(log["version"], "2.1.0");
    let run = &log["runs"][0];
    assert_eq!(run["tool"]["driver"]["name"], "shader-verifier");
    let findings = run["results"].as_array().unwrap();
    assert_eq!(findings.len(), usize::from(code != 0));
    let markdown = fs::read_to_string(md).unwrap();
    for field in [verdict, mode, typed.body.model_id.as_str(), "SMT queries"] {
        assert!(markdown.contains(field), "{field} absent in {id}");
    }
    if code == 2 {
        let finding = &findings[0];
        assert_eq!(finding["level"], "warning");
        assert_eq!(
            finding["ruleId"],
            format!("protocol.{}.{verdict}", typed.body.model_id)
        );
        if verdict == "INDUCTION_FAILED" {
            assert_eq!(doc["cti_witness"]["is_reachable_violation"], false);
            assert_eq!(finding["properties"]["cti_witness"], doc["cti_witness"]);
            assert!(doc["counterexample"].is_null());
        }
    }
    if code == 1 {
        let trace = typed.body.counterexample.as_ref().unwrap();
        let clause = trace.violated_clause.as_deref().unwrap();
        let finding = &findings[0];
        assert_eq!(finding["level"], "error");
        assert_eq!(finding["ruleId"], format!("protocol.{id}.{clause}"));
        assert_eq!(
            finding["properties"]["counterexample"],
            doc["counterexample"]
        );
        assert!(markdown.contains(clause) && markdown.contains("| Step | Action | State |"));
        assert!(trace.init_validated && trace.transitions_validated && trace.steps.len() > 1);
        let compiled =
            CompiledProtocol::compile(&ProtocolIr::from_file(&root().join(source)).unwrap())
                .unwrap();
        let mut state = compiled.build_init_states::<6>().unwrap()[0];
        let mut sequence = vec![];
        for (i, step) in trace.steps.iter().enumerate() {
            assert_eq!(step.step, i);
            let label = step.action.as_deref().unwrap_or("Init");
            if i != 0 {
                let index = compiled
                    .atomic_instances
                    .iter()
                    .position(|a| a.display_label == label)
                    .unwrap();
                state = compiled.apply_instance(&state, index).unwrap().unwrap();
            }
            assert_eq!(compiled.layout.decode_to_json(&state).unwrap(), step.state);
            assert!(markdown.contains(&format!("| {i} | {label} |")));
            sequence.push(format!("step {i}: {label}"));
        }
        assert_eq!(
            compiled.check_safety(&state).unwrap().as_deref(),
            Some(clause)
        );
        assert!(finding["message"]["text"]
            .as_str()
            .unwrap()
            .contains(&sequence.join(" -> ")));
    }
    if matches!(mode, "bmc" | "induction") {
        let obligations = &typed.body.smt_obligations;
        assert!(!obligations.is_empty());
        assert_eq!(obligations.len() as u64, typed.body.smt_queries_dispatched);
        let mut actual = BTreeMap::new();
        for entry in fs::read_dir(&queries).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_some_and(|ext| ext == "smt2") {
                let query = fs::read_to_string(&path).unwrap();
                let problems = sv_smt::validate_portable_smt2(&query);
                assert!(problems.is_empty(), "{path:?}: {problems:?}");
                let header = |prefix| {
                    query
                        .lines()
                        .find_map(|l| l.strip_prefix(prefix))
                        .unwrap()
                        .to_owned()
                };
                let sidecar = read(&path.with_extension("result.json"));
                assert_eq!(sidecar["query_sha256"], header("; query_sha256: "));
                assert!(actual.insert(header("; check_id: "), sidecar).is_none());
            }
        }
        assert_eq!(actual.len(), obligations.len());
        for ob in obligations {
            assert_eq!(actual[&ob.obligation_id]["query_sha256"], ob.query_sha256);
            assert_eq!(actual[&ob.obligation_id]["status"], ob.status);
            if code == 0 {
                assert_eq!(ob.status, ob.expected);
            }
        }
    }
    doc
}

fn replay(base: &Path) {
    let tools =
        sv_ir::ResolvedToolchain::resolve_solver_tools(None, &Default::default(), true, true, true);
    execute(
        Command::new(tools.python_bin.unwrap())
            .current_dir(base)
            .env("SV_Z3_BIN", tools.z3_bin.unwrap())
            .arg("-B")
            .arg(root().join("scripts/replay_smt_queries.py"))
            .args([
                ".",
                "replay.json",
                "--workers",
                "4",
                "--timeout-ms",
                "90000",
            ]),
        0,
    );
    let replay = read(&base.join("replay.json"));
    assert_eq!(replay["failures"], 0);
    assert_eq!(replay["conflicts"], 0);
    let results = replay["results"].as_object().unwrap();
    assert!(!results.is_empty());
    for (path, row) in results {
        let status = read(&base.join(path).with_extension("result.json"))["status"].clone();
        for solver in ["z3", "bitwuzla", "cvc5"] {
            assert_eq!(row[solver], status, "{path} {solver}");
        }
    }
}

#[test]
fn protocols_and_controls_with_independent_solver_replay() {
    let t = Tree::new();
    let base = std::env::var_os("SV_PROTOCOL_EXPORT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| t.dir("evidence"));
    fs::create_dir_all(&base).unwrap();
    let base = std::path::absolute(base).unwrap();
    let tlc = discover_tlc_toolchain(&TlcOverrides::default())
        .unwrap()
        .is_some();
    for (name, distinct, generated, depth, param) in TEMPLATES {
        for (id, opts) in [
            (name.to_string(), vec![]),
            (format!("{name}-override"), vec!["--const", param]),
        ] {
            let ex = run(&base, &id, name, "explicit", &opts, "FINITE_MODEL_PROVEN");
            let stats = &ex["explicit_stats"];
            let bmc = run(&base, &id, name, "bmc", &opts, "BOUNDED_PROVEN");
            assert_eq!(ex["model_sha256"], bmc["model_sha256"]);
            assert_eq!(bmc["bmc_bound"], 10);
            if opts.is_empty() {
                assert_eq!(stats["distinct_states"], distinct);
                assert_eq!(stats["states_generated"], generated);
                assert_eq!(stats["max_depth"], depth);
                assert_eq!(
                    ex["model_sha256"],
                    protocol_template_ir(name)
                        .unwrap()
                        .canonical_sha256()
                        .unwrap()
                );
            } else {
                let (k, v) = param.split_once('=').unwrap();
                assert_eq!(ex["bounds"][k], v.parse::<u64>().unwrap());
                assert_ne!(stats["distinct_states"], distinct);
            }
            if tlc {
                let live = run(
                    &base,
                    &id,
                    name,
                    "liveness",
                    &opts,
                    "FINITE_LIVENESS_PROVEN",
                );
                let report = &live["liveness_report"];
                assert_eq!(live["model_sha256"], ex["model_sha256"]);
                assert_eq!(report["transition_counts_match"], true);
                assert_eq!(report["tlc_temporal_checked"], true);
                assert_eq!(report["tlc_distinct_states"], stats["distinct_states"]);
                assert_eq!(report["tlc_states_generated"], stats["states_generated"]);
                assert_eq!(report["tlc_depth"], stats["max_depth"]);
                assert_eq!(
                    report["labelled_edges_checked"],
                    stats["states_generated"].as_u64().unwrap() - 1
                );
                assert!(report["fairness_actions_checked"]
                    .as_object()
                    .unwrap()
                    .values()
                    .all(|v| v.as_u64().unwrap() > 0));
            }
        }
        if name == "ue_mesh_draw_commands" {
            // Explicit finite sequences have no unbounded encoding. Refuse, even for a safe example.
            let dst = base.join("unsupported-sequence.json");
            let out = execute(
                Command::new(EXE)
                    .current_dir(root())
                    .args([
                        "protocol",
                        "--template",
                        name,
                        "--mode",
                        "induction",
                        "--receipt-out",
                    ])
                    .arg(&dst),
                2,
            );
            assert!(String::from_utf8_lossy(&out.stderr).contains("does not support bounded seq"));
            assert!(!dst.exists());
        } else {
            run(&base, name, name, "induction", &[], "PROVEN");
        }
    }
    for (id, clause) in CONTROLS {
        for mode in ["explicit", "bmc"] {
            let model = format!("protocols/controls/{id}.json");
            let bad = run(&base, id, &model, mode, &[], "VIOLATION");
            assert_eq!(bad["counterexample"]["violated_clause"], clause);
        }
    }
    let mut invalid = json!(protocol_template_ir("session_resource_conservation").unwrap());
    let drain = invalid["actions"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|a| a["id"] == "DrainOneRetirement")
        .unwrap();
    drain["guard"] = json!({"op":"bool_lit","value":true});
    let file = t.put("underflow.json", &invalid.to_string());
    let doc = run(
        &base,
        "underflow",
        file.to_str().unwrap(),
        "bmc",
        &[],
        "TOOL_ERROR",
    );
    assert_eq!(doc["smt_obligations"][1]["obligation_id"], "bmc.defined");
    assert_eq!(doc["smt_obligations"][1]["status"], "sat");
    let graph = run(
        &base,
        "graph",
        TEMPLATES[0].0,
        "explicit",
        &["--skip-safety"],
        "GRAPH_ENUMERATED",
    );
    assert_eq!(graph["explicit_stats"]["safety_checked"], false);
    run(
        &base,
        "no-tlc",
        TEMPLATES[0].0,
        "liveness",
        &["--tla-jar", "missing-tlc-test.jar"],
        "TLC_UNAVAILABLE",
    );
    replay(&base);
}
