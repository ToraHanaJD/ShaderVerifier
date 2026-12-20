#[path = "protocol_controls/audit.rs"]
mod audit;
#[path = "protocol_controls/count.rs"]
mod count;
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use sv_ir::to_canonical_json_string;
use sv_protocol::{
    discover_tlc_toolchain, execute_protocol_verification, run_explicit_bfs, ExplicitOptions,
    ProtocolEngineMode, ProtocolEvidenceReceipt, ProtocolIr, ProtocolRunRequest, ProtocolVerdict,
    SymmetryGroupKind, TlcOverrides,
};
use sv_smt::{SolverChoice, SolverConfig, SolverDispatcher};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

fn tla_dir() -> PathBuf {
    repo_root().join("protocols/tla")
}

fn load_model(rel: &str) -> ProtocolIr {
    let p = repo_root().join("protocols").join(rel);
    ProtocolIr::from_file(&p).unwrap_or_else(|e| panic!("failed to load {}: {e}", p.display()))
}

fn make_dispatcher(deterministic: bool) -> SolverDispatcher {
    dispatcher_with_timeout(deterministic, 30_000)
}

fn dispatcher_with_timeout(deterministic: bool, timeout_ms: u64) -> SolverDispatcher {
    SolverDispatcher::discover(SolverConfig {
        choice: SolverChoice::Auto,
        timeout_ms,
        memory_limit_mb: 2_048,
        cvc5_rlimit: 10_000_000,
        deterministic_timing: deterministic,
        ..Default::default()
    })
}

#[test]
fn gate1_five_protocols_exact_1to1_tlc_reconciliation() {
    let tc = discover_tlc_toolchain(&TlcOverrides::default())
        .expect("discover tlc")
        .expect("Java and tla2tools.jar required (SV_JAVA_BIN, SV_TLA_JAR)");
    let work_root = repo_root().join("target").join("tlc_runs_test");

    // Independent TLA+ modules must reproduce every labelled transition, not just state totals.
    let cases = [
        ("UEMeshDrawCommands", 1591, 630, 16),
        ("UEPSOPrecache", 60, 35, 10),
        ("UERDGTextureExtraction", 27, 23, 11),
        ("UERenderResourceFence", 4282, 1726, 29),
        ("UETextureReadback", 365, 169, 15),
    ];
    for (model, exp_gen, exp_dist, exp_depth) in cases {
        let json_rel = format!("templates/{model}.json");
        let tla = tla_dir().join(format!("{model}.tla"));
        let cfg = tla_dir().join(format!("{model}.cfg"));
        let ir = load_model(&json_rel);
        let rust_out = run_explicit_bfs(
            &ir,
            None,
            &ExplicitOptions {
                check_deadlock: false,
                skip_safety: false,
                deterministic: false,
                max_depth_limit: None,
            },
        )
        .expect("rust explicit bfs");
        assert!(
            rust_out.violation.is_none(),
            "{json_rel} unexpectedly violated Safety"
        );
        assert_eq!(
            rust_out.stats.packed_words, 1,
            "{json_rel} should pack into 1 u64 word"
        );

        let tlc_out = sv_protocol::tlc::run_tlc_checked(&tc, &tla, &cfg, &ir, &work_root, true)
            .expect("run native tlc");
        assert!(
            tlc_out.no_error_found,
            "TLC error on {json_rel}: {} {}",
            tlc_out.stdout, tlc_out.stderr
        );
        assert_eq!(
            tlc_out.graph.as_ref().expect("full labelled graph").edges + 1,
            exp_gen
        );
        assert_eq!(
            tlc_out.states_generated,
            Some(exp_gen),
            "{json_rel} tlc gen"
        );
        assert_eq!(
            tlc_out.distinct_states,
            Some(exp_dist),
            "{json_rel} tlc dist"
        );
        assert_eq!(tlc_out.depth, Some(exp_depth), "{json_rel} tlc depth");

        assert_eq!(
            rust_out.stats.states_generated, exp_gen,
            "{json_rel}: Rust states_generated != TLC"
        );
        assert_eq!(
            rust_out.stats.distinct_states, exp_dist,
            "{json_rel}: Rust distinct_states != TLC"
        );
        assert_eq!(
            rust_out.stats.max_depth, exp_depth,
            "{json_rel}: Rust depth != TLC"
        );
    }

    // Recreate a referenced uniform buffer. Retain the full graph as a separate control.
    let stale = load_model("controls/UEMeshDrawCommands_StaleUniform.json");
    let violation = run_explicit_bfs(&stale, None, &ExplicitOptions::default())
        .unwrap()
        .violation
        .expect("live uniform binding must be retained");
    assert_eq!(violation.depth, 4); // Init, cache, gather, recreate.
    assert_eq!(
        violation.violated_clause.as_deref(),
        Some("BoundUniformStillCached")
    );
    let raw_full = run_explicit_bfs(
        &stale,
        None,
        &ExplicitOptions {
            skip_safety: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(raw_full.stats.states_generated, 6717);
    assert_eq!(raw_full.stats.distinct_states, 1792);
    assert_eq!(raw_full.stats.max_depth, 16);
}

#[test]
fn gate2_symmetry_admissibility_classification_and_negative_controls() {
    let disp = make_dispatcher(true);

    // 1. UERenderResourceFence: S_3 admissible and reduces distinct states dramatically
    let resources = load_model("templates/UERenderResourceFence.json");
    let rec_resources = execute_protocol_verification(
        &resources,
        &ProtocolRunRequest {
            mode: ProtocolEngineMode::Explicit,
            enable_symmetry: true,
            deterministic: true,
            ..Default::default()
        },
        &disp,
    )
    .expect("resources sym");
    assert_eq!(
        rec_resources.body.verdict,
        ProtocolVerdict::FiniteModelProven
    );
    assert!(rec_resources
        .body
        .verdict_banner
        .starts_with("FINITE_MODEL_PROVEN("));
    let sym = rec_resources.body.symmetry.as_ref().expect("sym report");
    assert!(sym.admissible && sym.applied);
    assert_eq!(sym.group, "S_N");
    let stats = rec_resources
        .body
        .explicit_stats
        .as_ref()
        .expect("explicit stats");
    assert!(
        stats.distinct_states < 1726 / 3,
        "S_3 should reduce distinct states by >3x"
    );

    // 2. UEMeshDrawCommands: S_2 admissible and reduces distinct states
    let batch = load_model("templates/UEMeshDrawCommands.json");
    let rec_batch = execute_protocol_verification(
        &batch,
        &ProtocolRunRequest {
            mode: ProtocolEngineMode::Explicit,
            enable_symmetry: true,
            deterministic: true,
            ..Default::default()
        },
        &disp,
    )
    .expect("mesh_draw sym");
    assert_eq!(rec_batch.body.verdict, ProtocolVerdict::FiniteModelProven);
    let sym_batch = rec_batch
        .body
        .symmetry
        .as_ref()
        .expect("mesh_draw sym report");
    assert!(sym_batch.admissible && sym_batch.applied);
    assert!(
        rec_batch
            .body
            .explicit_stats
            .as_ref()
            .expect("stats")
            .distinct_states
            < 630
    );

    // 3. UETextureReadback: free-slot policy admits S_2; 3-slot round-robin cursor rejects S_3 and accepts Z_3!
    let readback = load_model("templates/UETextureReadback.json");
    let rec_readback = execute_protocol_verification(
        &readback,
        &ProtocolRunRequest {
            mode: ProtocolEngineMode::Explicit,
            enable_symmetry: true,
            deterministic: true,
            ..Default::default()
        },
        &disp,
    )
    .expect("readback sym");
    assert_eq!(
        rec_readback.body.verdict,
        ProtocolVerdict::FiniteModelProven
    );
    assert!(rec_readback.body.symmetry.as_ref().expect("sym").admissible);
    assert!(
        rec_readback
            .body
            .explicit_stats
            .as_ref()
            .expect("stats")
            .distinct_states
            < 169
    );

    let rr_z3 = load_model("controls/UETextureReadback_CyclicAllocation.json");
    // Attempt forcing S_3 -> MUST BE REJECTED!
    let rec_rr_sn = execute_protocol_verification(
        &rr_z3,
        &ProtocolRunRequest {
            mode: ProtocolEngineMode::Explicit,
            enable_symmetry: true,
            symmetry_group_override: Some(SymmetryGroupKind::FullSymmetric),
            deterministic: true,
            ..Default::default()
        },
        &disp,
    )
    .expect("rr S_3 check");
    assert!(
        !rec_rr_sn.body.symmetry.as_ref().expect("sym").admissible,
        "round-robin N=3 must reject S_3"
    );
    assert!(!rec_rr_sn.body.symmetry.as_ref().expect("sym").applied);

    // Using Z_3 -> MUST BE PROVEN ADMISSIBLE AND REDUCE STATES BY ~3x!
    let rec_rr_zn = execute_protocol_verification(
        &rr_z3,
        &ProtocolRunRequest {
            mode: ProtocolEngineMode::Explicit,
            enable_symmetry: true,
            symmetry_group_override: Some(SymmetryGroupKind::Cyclic),
            deterministic: true,
            ..Default::default()
        },
        &disp,
    )
    .expect("rr Z_3 check");
    assert!(
        rec_rr_zn.body.symmetry.as_ref().expect("sym").admissible,
        "round-robin N=3 must accept Z_3"
    );
    assert!(rec_rr_zn.body.symmetry.as_ref().expect("sym").applied);
    assert_eq!(
        rec_rr_zn
            .body
            .explicit_stats
            .as_ref()
            .expect("zn")
            .distinct_states
            * 3,
        rec_rr_sn
            .body
            .explicit_stats
            .as_ref()
            .expect("sn")
            .distinct_states
    );

    // 4. UERDGTextureExtraction & UEPSOPrecache: forcing S_N MUST BE REJECTED by SMT admissibility!
    for model_name in [
        "templates/UERDGTextureExtraction.json",
        "templates/UEPSOPrecache.json",
    ] {
        let m = load_model(model_name);
        let rec = execute_protocol_verification(
            &m,
            &ProtocolRunRequest {
                mode: ProtocolEngineMode::Explicit,
                enable_symmetry: true,
                symmetry_group_override: Some(SymmetryGroupKind::FullSymmetric),
                deterministic: true,
                ..Default::default()
            },
            &disp,
        )
        .expect("monotonic sym reject");
        let sr = rec.body.symmetry.as_ref().expect("sym report");
        assert!(
            !sr.admissible && !sr.applied,
            "{model_name} must reject S_N"
        );
        assert_eq!(rec.body.verdict, ProtocolVerdict::FiniteModelProven);
    }

    // 5. Mandatory Negative Controls: UERenderResourceFence asymmetric slot-2 mutants
    let asym_rel = load_model("controls/UERenderResourceFence_AsymmetricFinish.json");
    let rec_asym_rel = execute_protocol_verification(
        &asym_rel,
        &ProtocolRunRequest {
            mode: ProtocolEngineMode::Explicit,
            enable_symmetry: true,
            deterministic: true,
            ..Default::default()
        },
        &disp,
    )
    .expect("asym slot 2 release");
    let sr_rel = rec_asym_rel.body.symmetry.as_ref().expect("sym");
    assert!(
        !sr_rel.admissible && !sr_rel.applied,
        "asymmetric FinishDestroy(2) must reject S_3"
    );
    assert_eq!(
        rec_asym_rel.body.verdict,
        ProtocolVerdict::Violation,
        "asymmetric FinishDestroy(2) must catch concrete premature CPU reclaim of an FRenderResource"
    );

    let asym_safe = load_model("controls/UERenderResourceFence_AsymmetricSafety.json");
    let rec_asym_safe = execute_protocol_verification(
        &asym_safe,
        &ProtocolRunRequest {
            mode: ProtocolEngineMode::Explicit,
            enable_symmetry: true,
            deterministic: true,
            ..Default::default()
        },
        &disp,
    )
    .expect("asym slot 2 safety");
    let sr_safe = rec_asym_safe.body.symmetry.as_ref().expect("sym");
    assert!(
        !sr_safe.admissible && !sr_safe.applied,
        "asymmetric Safety omitting slot 2 must reject S_3"
    );
}

#[test]
fn gate2_full_prefix_bmc_transient_and_mesh_draw_16_17_witnesses() {
    let disp = make_dispatcher(true);

    // 1. Transient violation negative control: violates at step 1, recovers at step 2 -> MUST be caught by 0..4 full-prefix BMC!
    let trans = load_model("controls/TransientStep1RecoverStep2.json");
    let rec_trans = execute_protocol_verification(
        &trans,
        &ProtocolRunRequest {
            mode: ProtocolEngineMode::Bmc,
            bmc_depth: 4,
            deterministic: true,
            ..Default::default()
        },
        &disp,
    )
    .expect("transient bmc");
    assert_eq!(rec_trans.body.verdict, ProtocolVerdict::Violation);
    let ce = rec_trans
        .body
        .counterexample
        .as_ref()
        .expect("counterexample");
    assert!(ce.init_validated && ce.transitions_validated);
    assert_eq!(
        ce.steps.len(),
        2,
        "must catch step 1 transient violation even when k=4"
    );

    // 2. A full instanced run and one trailing instance: UEMeshDrawCommands InstanceLimit=16, DrawCount=17 at k=20
    let batch = load_model("templates/UEMeshDrawCommands.json");
    let mut overrides = BTreeMap::new();
    overrides.insert("InstanceLimit".to_string(), 16);
    overrides.insert("DrawCount".to_string(), 17);
    // This 16+1 case checks two sequences and primitive IDs at all 21 prefixes.
    // Shared runners can exceed two minutes per query. Allow five minutes only
    // for this test. A timeout still fails the bounded proof assertion below.
    let mesh_solver = dispatcher_with_timeout(true, 300_000);
    let rec_batch = execute_protocol_verification(
        &batch,
        &ProtocolRunRequest {
            mode: ProtocolEngineMode::Bmc,
            const_overrides: overrides,
            bmc_depth: 20,
            witnesses: vec![
                "full_instance_run".to_string(),
                "final_partial_run".to_string(),
            ],
            deterministic: true,
            ..Default::default()
        },
        &mesh_solver,
    )
    .expect("mesh_draw 16/17 bmc");
    assert_eq!(
        rec_batch.body.verdict,
        ProtocolVerdict::BoundedProven,
        "{}",
        rec_batch.body.detail
    );
    assert_eq!(rec_batch.body.verdict_banner, "BOUNDED_PROVEN(0..20)");
    assert_eq!(rec_batch.body.witnesses.len(), 2);
    for w in &rec_batch.body.witnesses {
        assert!(w.reachable, "witness '{}' must be reachable", w.witness_id);
        let tr = w.trace.as_ref().expect("validated witness trace");
        assert!(tr.init_validated && tr.transitions_validated);
        let end = tr.steps.last().unwrap();
        match w.witness_id.as_str() {
            "full_instance_run" => assert_eq!(end.state["sawFull"], true),
            "final_partial_run" => {
                assert_eq!(end.state["sawFull"], true);
                assert_eq!(end.state["sawRemainder"], true);
                assert_eq!(end.state["gathered"], 17);
                assert_eq!(
                    tr.steps
                        .iter()
                        .filter(|s| s.action.as_deref() == Some("SubmitInstances"))
                        .count(),
                    2
                );
            }
            id => panic!("unexpected mesh witness {id}"),
        }
        assert!(
            tr.steps.len() >= 18,
            "witness '{}' trace too short",
            w.witness_id
        );
    }
}

#[test]
fn gate2_unbounded_induction_and_cti_honest_grading() {
    let disp = make_dispatcher(true);

    // 3 unbounded parameterized proofs -> PROVEN
    for model_name in [
        "templates/UERDGTextureExtraction.json",
        "templates/UEPSOPrecache.json",
        "templates/UERenderResourceFence.json",
    ] {
        let m = load_model(model_name);
        let rec = execute_protocol_verification(
            &m,
            &ProtocolRunRequest {
                mode: ProtocolEngineMode::Induction,
                deterministic: true,
                ..Default::default()
            },
            &disp,
        )
        .expect("unbounded induction");
        assert_eq!(
            rec.body.verdict,
            ProtocolVerdict::Proven,
            "{model_name} induction failed: {}",
            rec.body.detail
        );
        assert_eq!(rec.body.verdict_banner, "PROVEN");
    }

    // Weak invariant CTI negative control -> MUST return INDUCTION_FAILED / UNKNOWN, NEVER VIOLATION!
    let weak = load_model("controls/UEPSOPrecache_WeakInvariant.json");
    let rec_weak = execute_protocol_verification(
        &weak,
        &ProtocolRunRequest {
            mode: ProtocolEngineMode::Induction,
            deterministic: true,
            ..Default::default()
        },
        &disp,
    )
    .expect("weak cti");
    let good = load_model("templates/UEPSOPrecache.json");
    assert_eq!(weak.actions, good.actions);
    assert_eq!(weak.init, good.init);
    assert_eq!(weak.safety, good.safety);
    assert!(run_explicit_bfs(&weak, None, &ExplicitOptions::default())
        .unwrap()
        .violation
        .is_none());
    assert_eq!(rec_weak.body.verdict, ProtocolVerdict::InductionFailed);
    assert_eq!(rec_weak.body.verdict_banner, "INDUCTION_FAILED / UNKNOWN");
    assert!(rec_weak.body.counterexample.is_none());
    let cti = rec_weak.body.cti_witness.as_ref().expect("cti witness");
    assert!(!cti.is_reachable_violation);
    assert_eq!(cti.action, "CreateSceneProxy");
}

#[test]
fn gate2_c3_ownership_and_global_action_framing_controls() {
    let disp = make_dispatcher(true);

    let resources = load_model("templates/UERenderResourceFence.json");
    let rec_ok = execute_protocol_verification(
        &resources,
        &ProtocolRunRequest {
            mode: ProtocolEngineMode::C3,
            deterministic: true,
            ..Default::default()
        },
        &disp,
    )
    .expect("c3 ok");
    assert_eq!(
        rec_ok.body.verdict,
        ProtocolVerdict::Proven,
        "{}",
        rec_ok.body.detail
    );
    let c3 = rec_ok.body.c3_summary.as_ref().expect("c3 summary");
    assert!(c3
        .global_actions_verified
        .contains(&"BeginFence".to_string()));
    assert!(c3
        .global_actions_verified
        .contains(&"PassRenderFence".to_string()));
    assert!(c3.failed_obligations.is_empty());

    // Negative control 1: Bad BeginFence framing break
    let bad_sf = load_model("controls/UERenderResourceFence_MissingTicket.json");
    let rec_sf = execute_protocol_verification(
        &bad_sf,
        &ProtocolRunRequest {
            mode: ProtocolEngineMode::C3,
            deterministic: true,
            ..Default::default()
        },
        &disp,
    )
    .expect("c3 missing resource fence ticket");
    assert_eq!(rec_sf.body.verdict, ProtocolVerdict::InductionFailed);
    assert_eq!(rec_sf.body.verdict_banner, "INDUCTION_FAILED / UNKNOWN");
    assert!(rec_sf
        .body
        .c3_summary
        .as_ref()
        .expect("summary")
        .failed_obligations
        .contains(&"c3.global_frame.BeginFence".to_string()));

    // Negative control 2: Bad PassRenderFence invariant break
    let bad_dl = load_model("controls/UERenderResourceFence_DanglingReference.json");
    let rec_dl = execute_protocol_verification(
        &bad_dl,
        &ProtocolRunRequest {
            mode: ProtocolEngineMode::C3,
            deterministic: true,
            ..Default::default()
        },
        &disp,
    )
    .expect("c3 dangling render reference");
    assert_eq!(rec_dl.body.verdict, ProtocolVerdict::InductionFailed);
    assert_eq!(rec_dl.body.verdict_banner, "INDUCTION_FAILED / UNKNOWN");
    assert!(rec_dl
        .body
        .c3_summary
        .as_ref()
        .expect("summary")
        .failed_obligations
        .contains(&"c3.global_frame.PassRenderFence".to_string()));
}

#[test]
fn gate2_liveness_native_tlc_split_track_and_negative_controls() {
    let disp = make_dispatcher(true);

    // 1. Positive Liveness split-track on UERenderResourceFence (even if --enable-symmetry passed, forced SYMMETRY=OFF!)
    let resources = load_model("templates/UERenderResourceFence.json");
    let rec = execute_protocol_verification(
        &resources,
        &ProtocolRunRequest {
            mode: ProtocolEngineMode::Liveness,
            enable_symmetry: true,
            tla_spec: Some(tla_dir().join("UERenderResourceFence.tla")),
            tla_cfg: Some(tla_dir().join("UERenderResourceFence.cfg")),
            deterministic: true,
            ..Default::default()
        },
        &disp,
    )
    .expect("liveness resources");
    assert_eq!(
        rec.body.verdict,
        ProtocolVerdict::FiniteLivenessProven,
        "{}",
        rec.body.detail
    );
    let lr = rec.body.liveness_report.as_ref().expect("liveness report");
    assert!(lr.symmetry_forced_off && lr.cfg_symmetry_absent);
    assert!(lr.tlc_available && lr.tlc_temporal_checked && lr.transition_counts_match);
    assert_eq!(lr.tlc_states_generated, Some(4282));
    assert_eq!(lr.tlc_distinct_states, Some(1726));
    assert_eq!(lr.tlc_depth, Some(29));

    // 2. Broken-fairness negative control in target/ temp dir -> native Java TLC MUST report temporal VIOLATION!
    let tmp_dir = repo_root()
        .join("target")
        .join(format!("tlc_liveness_neg_test_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).expect("mkdir");
    let orig_tla = std::fs::read_to_string(tla_dir().join("UERenderResourceFence.tla"))
        .expect("read resources tla");
    assert_eq!(orig_tla.matches("WF_vars(FinishDestroy").count(), 1);
    let broken_tla = orig_tla
        .lines()
        .filter(|l| !l.contains("WF_vars(FinishDestroy"))
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    let broken_tla_p = tmp_dir.join("UERenderResourceFence.tla");
    let broken_cfg_p = tmp_dir.join("UERenderResourceFence.cfg");
    std::fs::write(&broken_tla_p, broken_tla).expect("write broken tla");
    std::fs::copy(tla_dir().join("UERenderResourceFence.cfg"), &broken_cfg_p).expect("copy cfg");

    let rec_neg = execute_protocol_verification(
        &resources,
        &ProtocolRunRequest {
            mode: ProtocolEngineMode::Liveness,
            tla_spec: Some(broken_tla_p),
            tla_cfg: Some(broken_cfg_p),
            deterministic: true,
            ..Default::default()
        },
        &disp,
    )
    .expect("liveness neg");
    assert_eq!(rec_neg.body.verdict, ProtocolVerdict::Violation);
    std::fs::remove_dir_all(tmp_dir).unwrap();

    // 3. Honest TLC_UNAVAILABLE when Java binary does not exist
    let rec_unavail = execute_protocol_verification(
        &resources,
        &ProtocolRunRequest {
            mode: ProtocolEngineMode::Liveness,
            tla_spec: Some(tla_dir().join("UERenderResourceFence.tla")),
            tla_cfg: Some(tla_dir().join("UERenderResourceFence.cfg")),
            tlc_overrides: TlcOverrides {
                java_bin: Some(repo_root().join("target/nonexistent_java_for_honest_test.exe")),
                tla_jar: Some(repo_root().join("target/nonexistent_tla.jar")),
                work_root: None,
            },
            deterministic: true,
            ..Default::default()
        },
        &disp,
    )
    .expect("liveness unavailable");
    assert_eq!(rec_unavail.body.verdict, ProtocolVerdict::TlcUnavailable);
    assert_eq!(rec_unavail.body.verdict_banner, "TLC_UNAVAILABLE");
}

#[test]
fn gate3_receipt_tamper_detection_and_deterministic_byte_identity() {
    let disp = make_dispatcher(true);
    let pso = load_model("templates/UEPSOPrecache.json");
    let req = ProtocolRunRequest {
        mode: ProtocolEngineMode::Induction,
        deterministic: true,
        ..Default::default()
    };
    let r1 = execute_protocol_verification(&pso, &req, &disp).expect("r1");
    let r2 = execute_protocol_verification(&pso, &req, &disp).expect("r2");
    let b1 = to_canonical_json_string(&r1).expect("json1");
    let b2 = to_canonical_json_string(&r2).expect("json2");
    assert_eq!(b1, b2, "--deterministic dual runs must match byte-for-byte");

    // Reload sealed receipt cleanly
    let parsed: ProtocolEvidenceReceipt = serde_json::from_str(&b1).expect("reload valid receipt");
    assert!(parsed.verify_digest().expect("verify"));

    // Mutate verdict leaf -> TryFrom MUST reject tampered receipt!
    let mut tampered: Value = serde_json::from_str(&b1).expect("val");
    tampered["verdict"] = Value::String("VIOLATION".to_string());
    assert!(
        serde_json::from_value::<ProtocolEvidenceReceipt>(tampered).is_err(),
        "tampered receipt must fail digest verification"
    );
}
