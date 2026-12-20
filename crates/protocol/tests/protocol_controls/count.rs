use super::*;
use serde_json::json;
use sv_protocol::{protocol_template_ir, Expr, VarUpdate};
use ProtocolEngineMode::{Bmc, Explicit, Induction};

fn shared() -> ProtocolIr {
    protocol_template_ir("cross_thread_shared_state").unwrap()
}

fn run(ir: &ProtocolIr, mode: ProtocolEngineMode, symmetry: bool) -> ProtocolEvidenceReceipt {
    execute_protocol_verification(
        ir,
        &ProtocolRunRequest {
            mode,
            enable_symmetry: symmetry,
            deterministic: true,
            bmc_depth: 3,
            ..Default::default()
        },
        &make_dispatcher(true),
    )
    .unwrap()
}

#[test]
fn count_is_exact_in_concrete_and_symbolic_states_and_under_permutation() {
    let mut ir = shared();
    ir.safety.push(ir.inductive_invariants[2].clone());
    let original = run(&ir, Explicit, false).body;
    assert_eq!(original.verdict, ProtocolVerdict::FiniteModelProven);
    assert_eq!(original.explicit_stats.unwrap().distinct_states, 20);
    let reduced = run(&ir, Explicit, true).body;
    assert!(reduced.symmetry.unwrap().applied);
    assert_eq!(reduced.verdict, ProtocolVerdict::FiniteModelProven);
    assert!(reduced.explicit_stats.unwrap().distinct_states < 20);
    assert_eq!(
        run(&ir, Bmc, false).body.verdict,
        ProtocolVerdict::BoundedProven
    );

    let Expr::Eq { lhs, .. } = &mut ir.safety[2].expr else {
        panic!()
    };
    **lhs = Expr::IntLit { value: 0 };
    for mode in [Explicit, Bmc] {
        let result = run(&ir, mode, false).body;
        assert_eq!(result.verdict, ProtocolVerdict::Violation);
        assert_eq!(
            result.counterexample.unwrap().violated_clause.as_deref(),
            Some("ReaderCountMatchesMap")
        );
    }
}

#[test]
fn induction_rejects_weak_invariant_lost_increment_and_total_replacement() {
    let mut weak = shared();
    weak.inductive_invariants.pop();
    let mut lost = shared();
    lost.actions[2]
        .updates
        .retain(|u| u.var_name() != "readerCount");
    let mut total = shared();
    total.actions[2].updates[1] = VarUpdate::MapTotal {
        var: "workerReading".into(),
        elem_var: "i".into(),
        domain: "Workers".into(),
        value: Expr::Eq {
            lhs: Box::new(Expr::VarRef { name: "i".into() }),
            rhs: Box::new(Expr::VarRef { name: "w".into() }),
        },
    };
    for (ir, action, clause) in [
        (weak, "OwnerAcquireWrite", "NoConcurrentUnsyncReadWrite"),
        (lost, "WorkerAcquireRead", "ReaderCountMatchesMap"),
        (total, "WorkerAcquireRead", "ReaderCountMatchesMap"),
    ] {
        let result = run(&ir, Induction, false).body;
        assert_eq!(
            result.verdict,
            ProtocolVerdict::InductionFailed,
            "{}",
            result.detail
        );
        let cti = result.cti_witness.unwrap();
        assert!(!cti.is_reachable_violation);
        assert!(result.counterexample.is_none());
        assert_eq!(cti.action, action);
        assert_eq!(cti.broken_clause, clause);
    }
}

#[test]
fn conditional_store_proof_checks_aliased_terms_in_a_singleton_domain() {
    let mut ir = shared();
    ir.constants.get_mut("NumWorkers").unwrap().value = 1;
    let act = &mut ir.actions[2];
    act.updates[1] = VarUpdate::MapCondPoint {
        var: "workerReading".into(),
        index: Expr::VarRef { name: "w".into() },
        value: Expr::BoolLit { value: true },
        cond: act.guard.clone(),
    };
    let result = run(&ir, Induction, false).body;
    assert_eq!(result.verdict, ProtocolVerdict::Proven, "{}", result.detail);
    assert!(result
        .smt_obligations
        .iter()
        .all(|ob| ob.expected == ob.status));
}

#[test]
fn count_requires_a_fresh_identifier_named_domain_and_boolean_predicate() {
    let ir = serde_json::to_value(shared()).unwrap();
    for (field, value) in [
        ("domain", json!("missing")),
        ("var", json!("bad name")),
        ("var", json!("readerCount")),
        ("body", json!({"op":"int_lit","value":1})),
        ("unknown", json!(0)),
    ] {
        let mut bad = ir.clone();
        bad["inductive_invariants"][2]["expr"]["rhs"][field] = value;
        assert!(ProtocolIr::parse_json(&bad.to_string()).is_err());
    }
    let mut shadow = ir.clone();
    shadow["actions"][2]["guard"] = ir["inductive_invariants"][2]["expr"].clone();
    assert!(ProtocolIr::parse_json(&shadow.to_string()).is_err());
}

#[test]
fn induction_distinguishes_captures_and_nonuniform_initial_predicates() {
    let mut ir = shared();
    let predicate = json!({"op":"count","domain":"Workers","var":"i","body":{
        "op":"eq","lhs":{"op":"var_ref","name":"i"},"rhs":{"op":"var_ref","name":"outer"}
    }});
    let bound =
        |n| json!({"op":"let","name":"outer","value":{"op":"int_lit","value":n},"body":predicate});
    let mut ctx = sv_protocol::smt_encode::UnboundedContext::new(&ir).unwrap();
    let mut encode = |prefix: &str, n| {
        let expr = serde_json::from_value(bound(n)).unwrap();
        ctx.encode_expr(prefix, &BTreeMap::new(), &expr, true)
            .unwrap()
            .code
    };
    let first = encode("s0", 1);
    assert_eq!(first, encode("s0", 1));
    assert_ne!(first, encode("s0", 2));
    assert_ne!(first, encode("s1", 1));
    ir.inductive_invariants[2].expr = serde_json::from_value(json!({
        "op":"eq","lhs":bound(1),"rhs":{"op":"domain_size","domain":"Workers"}
    }))
    .unwrap();
    let result = run(&ir, Induction, false).body;
    assert_eq!(result.verdict, ProtocolVerdict::InductionFailed);
    assert_eq!(result.cti_witness.unwrap().action, "Init");
}

#[test]
fn nested_quantified_predicate_is_not_approximated_in_one_polarity() {
    let mut ir = shared();
    let mut nested = ir.inductive_invariants[2].clone();
    nested.id = "BadNested".into();
    nested.expr = serde_json::from_value(json!({
        "op":"eq","lhs":{"op":"count","var":"i","domain":"Workers","body":{
            "op":"exists","var":"j","domain":{"kind":"named","domain":"Workers"},
            "body":{"op":"eq","lhs":{"op":"var_ref","name":"j"},"rhs":{"op":"var_ref","name":"i"}}
        }},"rhs":{"op":"int_lit","value":0}
    }))
    .unwrap();
    ir.inductive_invariants = vec![nested.clone()];
    ir.safety = vec![nested];
    for mode in [Explicit, Bmc] {
        assert_eq!(
            run(&ir, mode, false).body.verdict,
            ProtocolVerdict::Violation
        );
    }
    let result = run(&ir, Induction, false).body;
    assert_eq!(result.verdict, ProtocolVerdict::InductionFailed);
    assert_eq!(result.cti_witness.unwrap().action, "Init");
}
