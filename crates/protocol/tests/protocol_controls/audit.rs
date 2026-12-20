use super::*;
use serde_json::json;
use std::collections::HashMap;
use sv_protocol::{build_orbit_table, BitLayout, CompiledProtocol, PackedState};

fn value(name: &str) -> Value {
    serde_json::to_value(load_model(name)).unwrap()
}
fn model(v: Value) -> ProtocolIr {
    ProtocolIr::parse_json(&v.to_string()).unwrap()
}
fn run(v: Value, mode: ProtocolEngineMode) -> ProtocolEvidenceReceipt {
    let ir = model(v);
    execute_protocol_verification(
        &ir,
        &ProtocolRunRequest {
            mode,
            deterministic: true,
            bmc_depth: 2,
            ..Default::default()
        },
        &make_dispatcher(true),
    )
    .unwrap()
}
fn custom() -> Value {
    json!({"schema_version":"protocol_ir.v1","model_id":"NewUserModel","variables":[{"name":"x","ty":{"kind":"bounded_int","min":0,"max":{"kind":"const","value":1}}}],
    "init":[{"kind":"int","var":"x","value":0}],"actions":[{"id":"Set","guard":{"op":"bool_lit","value":true},"updates":[{"kind":"scalar","var":"x","value":{"op":"int_lit","value":1}}]}],
    "safety":[{"id":"Nonzero","expr":{"op":"eq","lhs":{"op":"var_ref","name":"x"},"rhs":{"op":"int_lit","value":0}}}]})
}
#[test]
fn custom_packed_word_boundaries_and_bmc_replay() {
    for bits in [64, 65, 128, 129, 384, 385] {
        let mut v = custom();
        for i in 1..bits {
            let n = format!("bit{i}");
            v["variables"]
                .as_array_mut()
                .unwrap()
                .insert(0, json!({"name":n,"ty":{"kind":"bool"}}));
            v["init"]
                .as_array_mut()
                .unwrap()
                .push(json!({"kind":"bool","var":n,"value":i%2==0}));
        }
        let ir = model(v);
        let out = run_explicit_bfs(&ir, None, &Default::default());
        if bits > 384 {
            assert!(out.is_err());
            continue;
        }
        let out = out.unwrap();
        assert_eq!(out.stats.bit_width, bits);
        assert_eq!(out.violation.unwrap().depth, 2);
        if bits == 65 {
            let r = execute_protocol_verification(
                &ir,
                &ProtocolRunRequest {
                    mode: ProtocolEngineMode::Bmc,
                    bmc_depth: 2,
                    ..Default::default()
                },
                &make_dispatcher(true),
            )
            .unwrap();
            assert_eq!(r.body.counterexample.unwrap().steps[1].state["x"], 1);
        }
    }
    let mut st = PackedState::<3>([u64::MAX, 0, u64::MAX]);
    st.write_bits(63, 64, u64::MAX - 8);
    assert_eq!(st.read_bits(63, 64), u64::MAX - 8);
    assert_eq!(st.read_bits(0, 63), u64::MAX >> 1);
    assert_eq!(st.read_bits(127, 1), 0);
}
#[test]
fn finite_encoding_rejects_truncation_and_invalid_reads() {
    let mut v = custom();
    v["safety"][0]["expr"]["rhs"]["value"] = json!(256);
    let ir = model(v);
    assert!(sv_protocol::run_full_prefix_bmc(&ir, 0, &[], &make_dispatcher(true)).is_err());
    let mut v = custom();
    v["actions"][0]["updates"][0]["value"]["value"] = json!(2);
    let r = run(v, ProtocolEngineMode::Bmc);
    assert_eq!(r.body.verdict, ProtocolVerdict::ToolError);
    let mut v = custom();
    v["variables"][0]["ty"]["max"]["value"] = json!(255);
    v["safety"][0]["expr"]["lhs"] =
        json!({"op":"add","lhs":{"op":"var_ref","name":"x"},"rhs":{"op":"int_lit","value":1}});
    assert!(sv_protocol::run_full_prefix_bmc(&model(v), 1, &[], &make_dispatcher(true)).is_err());
}
#[test]
fn explicit_rejects_total_multiplicity_overflow() {
    let mut v = custom();
    let coin =
        json!({"op":"or","items":[{"op":"bool_lit","value":true},{"op":"bool_lit","value":true}]});
    v["actions"][0]["guard"] = json!({"op":"and","items":vec![coin; 63]});
    let mut second = v["actions"][0].clone();
    second["id"] = json!("Other");
    v["actions"].as_array_mut().unwrap().push(second);
    let err = run_explicit_bfs(&model(v), None, &Default::default()).unwrap_err();
    assert!(err.to_string().contains("count exceeds u64"));
}
#[test]
fn malformed_ir_and_atomic_overrides() {
    let mut v = custom();
    v["domains"] = json!({"A":{"size":{"kind":"domain_size","domain":"B"}},"B":{"size":{"kind":"domain_size","domain":"A"}}});
    assert!(ProtocolIr::parse_json(&v.to_string()).is_err());
    let mut v = custom();
    v["actions"][0]["updates"][0]["value"] = json!({"op":"bool_lit","value":true});
    assert!(ProtocolIr::parse_json(&v.to_string()).is_err());
    let mut v = custom();
    v["actions"][0]["guard"]["misspelled"] = json!(true);
    assert!(ProtocolIr::parse_json(&v.to_string()).is_err());
    let dup = custom().to_string().replace(
        "\"actions\":",
        "\"constants\":{\"A\":{\"value\":1},\"A\":{\"value\":2}},\"actions\":",
    );
    assert!(ProtocolIr::parse_json(&dup).is_err());
    let mut ir = load_model("templates/UEPSOPrecache.json");
    let old = ir.clone();
    assert!(ir
        .apply_const_overrides(&BTreeMap::from([("MaxMaterials".into(), 0)]))
        .is_err());
    assert_eq!(ir, old);
    let mut v = custom();
    v["domains"] = json!({"Huge":{"size":{"kind":"const","value":u64::MAX}}});
    assert!(ProtocolIr::parse_json(&v.to_string()).is_err());
}
#[test]
fn explicit_contracts_and_replay_require_complete_states() {
    let mut v = custom();
    v["assumptions"] = json!([{"id":"OnlyZero","expr":v["safety"][0]["expr"]}]);
    let ir = model(v.clone());
    let r = run_explicit_bfs(&ir, None, &Default::default()).unwrap();
    assert_eq!(r.stats.distinct_states, 1);
    assert_eq!(
        run(v.clone(), ProtocolEngineMode::Bmc).body.verdict,
        ProtocolVerdict::BoundedProven
    );
    v["assumptions"][0]["expr"] = json!({"op":"bool_lit","value":false});
    assert!(run_explicit_bfs(&model(v), None, &Default::default()).is_err());
    assert!(sv_protocol::validate_concrete_json_trace(
        &ir,
        &[BTreeMap::new()],
        "safety_violation",
        None
    )
    .is_err());
    v = custom();
    v["actions"][0]["guard"] = json!({"op":"bool_lit","value":false});
    assert!(sv_protocol::replay_and_validate_bmc_action_trace(
        &model(v),
        &BTreeMap::new(),
        &[(1, vec![])],
        "safety_violation",
        None
    )
    .is_err());
}
#[test]
fn second_generator_rejects_resource_three_and_orbits_are_injective() {
    let mut v = value("templates/UERenderResourceFence.json");
    v["model_id"] = json!("ThirdLaneOnly");
    let ac = v["actions"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|a| a["id"] == "BeginInitResource")
        .unwrap();
    ac["guard"]["items"].as_array_mut().unwrap().push(
        json!({"op":"ne","lhs":{"op":"var_ref","name":"r"},"rhs":{"op":"int_lit","value":3}}),
    );
    let ir = model(v);
    let (s, o) = sv_protocol::check_symmetry_admissibility(
        &ir,
        ProtocolEngineMode::Explicit,
        None,
        None,
        &make_dispatcher(true),
    )
    .unwrap();
    assert!(o.is_none());
    assert_eq!(s.generators_checked, 2);
    assert_eq!(s.obligations.len(), 8);
    assert!(s
        .obligations
        .iter()
        .any(|q| q.obligation_id.ends_with("cycle_3.next") && q.status == "sat"));
    assert!(s
        .obligations
        .iter()
        .any(|q| q.obligation_id.ends_with("swap_1_2.next") && q.status == "unsat"));
    let layout = BitLayout::compile(&ir).unwrap();
    let orbit = build_orbit_table("Resources", 3, SymmetryGroupKind::FullSymmetric).unwrap();
    let mut seen = HashMap::new();
    for mask in 0..64usize {
        let mut st = PackedState::<1>::zero();
        let mut signature = Vec::new();
        for lane in 0..3 {
            let a = ((mask >> (2 * lane)) & 1) as u64;
            let b = ((mask >> (2 * lane + 1)) & 1) as u64;
            layout
                .write_map(&mut st, layout.var_index["life"], lane + 1, a)
                .unwrap();
            layout
                .write_map(&mut st, layout.var_index["rtReference"], lane + 1, b)
                .unwrap();
            signature.push((a, b));
        }
        signature.sort();
        let k = orbit.canonicalize(&layout, &st).unwrap();
        if let Some(old) = seen.insert(k, signature.clone()) {
            assert_eq!(old, signature);
        }
        for i in 0..6 {
            assert_eq!(
                k,
                orbit
                    .canonicalize(&layout, &orbit.apply_perm(&layout, &st, i).unwrap())
                    .unwrap()
            );
        }
    }
    assert_eq!(seen.len(), 20);
}
#[test]
fn symbolic_u64_boundary_and_empty_antecedent() {
    let mut v = value("templates/UERDGTextureExtraction.json");
    v["model_id"] = json!("ExtractionSerialCeiling");
    let dispose = v["actions"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|a| a["id"] == "ExecuteConsumer")
        .unwrap();
    let update = dispose["updates"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|u| u["var"] == "rdgHandleGraph")
        .unwrap();
    update["value"] = json!({"op":"ite","cond":{"op":"eq","lhs":{"op":"const_ref","name":"MaxGraphs"},"rhs":{"op":"int_lit","value":u64::MAX}},
        "then_expr":{"op":"int_lit","value":1},"else_expr":{"op":"int_lit","value":0}});
    let r = run(v, ProtocolEngineMode::Induction);
    assert_eq!(r.body.verdict, ProtocolVerdict::InductionFailed);
    assert!(!r.body.cti_witness.unwrap().is_reachable_violation);
    let mut v = value("templates/UERDGTextureExtraction.json");
    v["actions"][0]["guard"] = json!({"op":"bool_lit","value":false});
    let r = run(v, ProtocolEngineMode::Induction);
    assert_ne!(r.body.verdict, ProtocolVerdict::Proven);
    assert!(r
        .body
        .smt_obligations
        .iter()
        .any(|q| q.phase == "premise_nonempty" && q.status == "unsat"));
    assert!(r.body.cti_witness.is_none());
}
#[test]
fn c3_rejects_sticky_release_and_global_token_loss() {
    for action in ["FinishDestroy", "BeginFence"] {
        let mut v = value("templates/UERenderResourceFence.json");
        let a = v["actions"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|a| a["id"] == action)
            .unwrap();
        if action == "FinishDestroy" {
            a["updates"] = json!([]);
        } else {
            // Steal an unrelated CPU ownership token while fencing another resource.
            let life = a["updates"]
                .as_array_mut()
                .unwrap()
                .iter_mut()
                .find(|u| u["var"] == "life")
                .unwrap();
            life["value"] = json!({"op":"ite","cond":{"op":"eq",
              "lhs":{"op":"map_index","map":"life","index":{"op":"var_ref","name":"r"}},
              "rhs":{"op":"enum_lit","enum_name":"Lifetime","variant":"initializing"}},
              "then_expr":{"op":"enum_lit","enum_name":"Lifetime","variant":"free"},
              "else_expr":life["value"].clone()});
        }
        let r = run(v, ProtocolEngineMode::C3);
        assert_eq!(r.body.verdict, ProtocolVerdict::InductionFailed);
        assert!(r.body.counterexample.is_none());
        assert!(!r.body.cti_witness.unwrap().is_reachable_violation);
        assert!(r
            .body
            .c3_summary
            .unwrap()
            .failed_obligations
            .iter()
            .any(|f| f.ends_with(action)));
    }
}
#[test]
fn labelled_graph_detects_equal_count_action_swap() {
    let mut v = custom();
    v["actions"][0]["id"] = json!("ResetLabel");
    let dir = repo_root()
        .join("target")
        .join(format!("label_control_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("graph.dot");
    let graph = r#"strict digraph DiskGraph {
1 [label="/\\ x = 0",style = filled]
2 [label="/\\ x = 1"];
1 -> 2 [label="ResetLabel"];
2 -> 2 [label="ResetLabel"];
}"#;
    std::fs::write(&p, graph).unwrap();
    let ir = model(v.clone());
    assert_eq!(
        sv_protocol::tlc_graph::check_graph(&ir, &p).unwrap().edges,
        2
    );
    std::fs::write(&p, graph.replace("1 -> 2", "1 -> 1")).unwrap();
    assert!(sv_protocol::tlc_graph::check_graph(&ir, &p).is_err());

    let mut lower = v["actions"][0].clone();
    lower["id"] = json!("Lower");
    lower["updates"][0]["value"]["value"] = json!(0);
    v["actions"].as_array_mut().unwrap().push(lower);
    let ir = model(v);
    let both = graph.replace(
        "2 -> 2",
        "1 -> 1 [label=\"Lower\"];\n2 -> 1 [label=\"Lower\"];\n2 -> 2",
    );
    std::fs::write(&p, &both).unwrap();
    assert_eq!(
        sv_protocol::tlc_graph::check_graph(&ir, &p).unwrap().edges,
        4
    );
    let swapped = both
        .replace("ResetLabel", "_tmp_")
        .replace("Lower", "ResetLabel")
        .replace("_tmp_", "Lower");
    std::fs::write(&p, swapped).unwrap();
    assert!(sv_protocol::tlc_graph::check_graph(&ir, &p).is_err());
    std::fs::remove_file(p).unwrap();
    std::fs::remove_dir(dir).unwrap();
}
#[test]
fn stale_uniform_complete_native_labelled_graph() {
    let source = std::fs::read_to_string(tla_dir().join("UEMeshDrawCommands.tla")).unwrap();
    let cfg = std::fs::read_to_string(tla_dir().join("UEMeshDrawCommands.cfg")).unwrap();
    let work = repo_root()
        .join("target")
        .join(format!("raw_graph_{}", std::process::id()));
    let input = work.join("input");
    std::fs::create_dir_all(&input).unwrap();
    let tla = input.join("UEMeshDrawCommands.tla");
    let conf = input.join("UEMeshDrawCommands.cfg");
    // Remove only the two guards that retain uniform buffers referenced by mesh commands.
    let guards = [
        r"  /\ \A i \in 1..Len(instanceRun) : instanceRun[i].binding # b",
        r"  /\ \A i \in 1..Len(passRefs) : passRefs[i].binding # b",
    ];
    let mut raw = source;
    for guard in guards {
        assert_eq!(raw.matches(guard).count(), 1);
        raw = raw.replace(guard, "");
    }
    std::fs::write(&tla, raw).unwrap();
    std::fs::write(
        &conf,
        cfg.lines()
            .filter(|s| !s.starts_with("INVARIANT") && !s.starts_with("PROPERTY"))
            .collect::<Vec<_>>()
            .join("\n"),
    )
    .unwrap();
    let tc = discover_tlc_toolchain(&Default::default())
        .unwrap()
        .unwrap();
    let ir = load_model("controls/UEMeshDrawCommands_StaleUniform.json");
    let out = sv_protocol::tlc::run_tlc_checked(&tc, &tla, &conf, &ir, &work.join("output"), true)
        .unwrap();
    assert_eq!(out.graph.unwrap().edges, 6716);
    assert_eq!(out.distinct_states, Some(1792));
    std::fs::remove_dir_all(work).unwrap();
}
#[test]
fn recursive_receipt_edits_rejected() {
    fn walk(v: &Value, path: &str, out: &mut Vec<String>) {
        out.push(path.to_owned());
        match v {
            Value::Object(m) => {
                for (k, v) in m {
                    walk(
                        v,
                        &format!("{path}/{}", k.replace('~', "~0").replace('/', "~1")),
                        out,
                    );
                }
            }
            Value::Array(a) => {
                for (i, v) in a.iter().enumerate() {
                    walk(v, &format!("{path}/{i}"), out);
                }
            }
            _ => {}
        }
    }
    let mut receipts: Vec<Value> = Vec::new();
    if let Some(dir) = std::env::var_os("SV_PROTOCOL_RECEIPTS") {
        for entry in std::fs::read_dir(dir).unwrap() {
            let p = entry.unwrap().path();
            if p.extension().is_some_and(|x| x == "json") {
                receipts.push(serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap());
            }
        }
    } else {
        let dispatcher = make_dispatcher(true);
        for name in [
            "templates/UERenderResourceFence",
            "templates/UEMeshDrawCommands",
            "templates/UETextureReadback",
            "templates/UERDGTextureExtraction",
            "templates/UEPSOPrecache",
            "controls/TransientStep1RecoverStep2",
        ] {
            let model = load_model(&format!("{name}.json"));
            let request = ProtocolRunRequest {
                mode: ProtocolEngineMode::Explicit,
                deterministic: true,
                ..Default::default()
            };
            let receipt = execute_protocol_verification(&model, &request, &dispatcher).unwrap();
            receipts.push(serde_json::to_value(receipt).unwrap());
        }
    }
    assert!(!receipts.is_empty());
    for orig in receipts {
        ProtocolEvidenceReceipt::try_from(orig.clone()).unwrap();
        let mut paths = Vec::new();
        walk(&orig, "", &mut paths);
        for path in paths {
            let mut altered = orig.clone();
            *altered.pointer_mut(&path).unwrap() = json!({"audit_mutation":true});
            assert!(
                ProtocolEvidenceReceipt::try_from(altered).is_err(),
                "{path}"
            );
        }
    }
}
#[test]
fn transient_recovery_uses_two_real_actions() {
    let ir = load_model("controls/TransientStep1RecoverStep2.json");
    let compiled = CompiledProtocol::compile(&ir).unwrap();
    let init = compiled.build_init_states::<1>().unwrap()[0];
    let hazard = compiled.apply_instance(&init, 0).unwrap().unwrap();
    assert_eq!(
        compiled.check_safety(&hazard).unwrap().as_deref(),
        Some("NoTransientHazard")
    );
    let recovery = compiled.apply_instance(&hazard, 1).unwrap().unwrap();
    assert!(compiled.check_safety(&recovery).unwrap().is_none());
    assert_eq!(
        compiled.layout.decode_to_json(&recovery).unwrap()["phase"],
        2
    );
}
