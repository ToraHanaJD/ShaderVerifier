//! End-to-end boundary cases. Enable SV_FRONTIER_EXPORT_DIR to retain
//! every portable query next to the other independent solver controls.
#[path = "../../engines/tests/support/mod.rs"]
mod support;

use serde_json::{json, Value};
use std::{fs, path::Path, process::Command};
use support::Tree;

fn verify(
    case: &str,
    input: &str,
    backend: &str,
    pass: &str,
    other: Option<&str>,
    dc: Option<Value>,
    code: i32,
) -> Value {
    let t = Tree::new();
    let file = t.put(&format!("a.{backend}"), input);
    let receipt = t.dir("receipt.json");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_shader-verifier"));
    cmd.arg(format!("verify-{backend}"))
        .arg(format!("--{backend}"))
        .arg(file)
        .args(["--passes", pass, "--solver", "z3", "--receipt-out"])
        .arg(&receipt);
    if let Some(other) = other {
        cmd.arg(format!("--compare-{backend}"))
            .arg(t.put(&format!("b.{backend}"), other));
    }
    if let Some(domain) = dc {
        cmd.arg("--contracts")
            .arg(t.put("domain.json", &domain.to_string()));
    }
    if let Some(root) = std::env::var_os("SV_FRONTIER_EXPORT_DIR") {
        cmd.arg("--export-smt-dir")
            .arg(Path::new(&root).join(format!("arith-{case}")));
    }
    let result = cmd.output().unwrap();
    assert_eq!(result.status.code(), Some(code), "{case}: {result:?}");
    if code == 3 {
        assert!(!receipt.exists());
        return Value::String(String::from_utf8(result.stderr).unwrap());
    }
    serde_json::from_slice(&fs::read(receipt).unwrap()).unwrap()
}

fn expect_check(receipt: &Value, rule: &str, verdict: &str) {
    assert_eq!(receipt["verdict"], verdict, "{receipt}");
    assert!(
        receipt["obligations"]
            .as_array()
            .unwrap()
            .iter()
            .any(|o| o["check_id"] == rule
                && o["verdict"] == verdict
                && (verdict != "VIOLATION"
                    || o["counterexample"].is_object()
                    || rule.contains("contract_conflict"))),
        "{receipt}"
    );
}

fn ir(ops: Vec<Value>) -> String {
    json!({
        "schema_version":"core_ssa_ir.v1","unit_id":"boundary",
        "producer":{"name":"test","version":"1","frontend_sha256":"1".repeat(64),"artifact_sha256":"2".repeat(64)},
        "execution_model":{"stage":"cs","entry_point":"main","local_size":[1,1,1],
            "fp_model":{"mode":"StrictIEEE","allow_contraction":false,"native_fp16":false,
            "min_precision_as_fp16":false,"fp16_denorm":"preserve","fp32_denorm":"preserve"}},
        "shared_memory":[],"resources":[],"provenance_table":[],
        "functions":[{"id":"f","name":"main","is_entry":true,"params":[],"return_type":{"kind":"void"},
            "blocks":[{"id":"entry","phis":[],"instructions":ops,"terminator":{"kind":"return"}}]}]
    }).to_string()
}

fn int_op(op: &str, width: u16, x: i64, y: i64) -> Value {
    let signed = op.starts_with('s');
    let value = |v: i64| json!({"kind":"const_int","signed":signed,"value":v,"width":width});
    json!({"result":"r","ty":{"kind":"int","width":width,"signed":signed},
        "op":{"op":op,"lhs":value(x),"rhs":value(y)}})
}

#[test]
fn remainder_zero_and_signed_overflow() {
    for (op, rule) in [
        ("s_div", "sdiv"),
        ("s_rem", "srem"),
        ("s_mod", "smod"),
        ("u_mod", "umod"),
        ("u_div", "udiv"),
    ] {
        let rule = format!("pass3.domain.{rule}");
        for (x, y, width, fail) in [
            (7, 0, 32, true),
            (7, 2, 32, false),
            (-128, -1, 8, true),
            (-32768, -1, 16, true),
            (i64::from(i32::MIN), -1, 32, true),
            (i64::MIN, -1, 64, true),
            (-127, -1, 8, false),
        ] {
            if op.starts_with('u') && x < 0 {
                continue;
            }
            let doc = verify(
                &format!("{op}-{width}-{x}-{y}"),
                &ir(vec![int_op(op, width, x, y)]),
                "ir",
                "pass3",
                None,
                None,
                i32::from(fail),
            );
            expect_check(&doc, &rule, if fail { "VIOLATION" } else { "PROVEN" });
        }
    }
}

#[test]
fn invalid_division_types_are_rejected() {
    for field in ["operand", "width", "result", "missing"] {
        let mut op = int_op("s_div", 32, 9, 2);
        match field {
            "operand" => op["op"]["lhs"] = json!({"kind":"const_float","width":32,"bits":0}),
            "width" => op["op"]["rhs"]["width"] = json!(16),
            "result" => op["ty"] = json!({"kind":"float","width":32}),
            _ => op["ty"] = Value::Null,
        }
        let err = verify(field, &ir(vec![op]), "ir", "pass3", None, None, 3);
        assert!(
            err.as_str().unwrap().contains("division/remainder"),
            "{err}"
        );
    }
}

#[test]
fn frem_truncates_quotient_before_dependent_division() {
    let number = |v: f32| json!({"kind":"const_float","width":32,"bits":v.to_bits()});
    let var = |id: &str| json!({"kind":"ssa","id":id});
    let inst = |id: &str, op: &str, lhs: Value, rhs: Value| {
        json!({"result":id,
        "ty":{"kind":"float","width":32},"op":{"op":op,"lhs":lhs,"rhs":rhs}})
    };
    for (i, (x, y, z, fail)) in [
        (7., 4., 3., true),
        (-7., 4., -3., true),
        (7., -4., 3., true),
        (3., 2., 1., true),
        (7., 4., -1., false),
        (-8., 4., 0., true),
    ]
    .into_iter()
    .enumerate()
    {
        let src = ir(vec![
            inst("r", "f_rem", number(x), number(y)),
            inst("d", "f_sub", var("r"), number(z)),
            inst("q", "f_div", number(1.), var("d")),
        ]);
        let doc = verify(
            &format!("frem-{i}"),
            &src,
            "ir",
            "pass3",
            None,
            None,
            i32::from(fail),
        );
        expect_check(
            &doc,
            "pass3.domain.fdiv",
            if fail { "VIOLATION" } else { "PROVEN" },
        );
    }
    let src = ir(vec![inst("r", "f_rem", number(1.), number(-0.))]);
    expect_check(
        &verify("frem-zero", &src, "ir", "pass3", None, None, 1),
        "pass3.domain.frem",
        "VIOLATION",
    );
}

fn domain(i: u32) -> Value {
    json!({"schema_version":"domain_contract.v1","contract_set_id":"lane",
        "symbols":[{"name":"lane","ty":"u32","binding_source":"tid_x"}],
        "contracts":[{"contract_id":"lane","expression":format!("lane == {i}")}],
        "vacuity_guard":{"canonical_witness":{"lane":i}}})
}

fn shader(expr: &str) -> String {
    format!("@group(0) @binding(0) var<storage,read_write> dst:array<u32,1>;
        @compute @workgroup_size(1) fn main(@builtin(local_invocation_index) i:u32){{dst[0]={expr};}}")
}

#[test]
fn pass4_joint_hardware_domain() {
    let a = shader("0u");
    let bad = verify("vac", &a, "wgsl", "pass4", Some(&a), Some(domain(1)), 1);
    expect_check(&bad, "pass4.preflight.contract_conflict", "VIOLATION");
    for (expr, code, verdict) in [("i", 0, "PROVEN"), ("1u", 1, "VIOLATION")] {
        let doc = verify(
            &format!("hardware-{expr}"),
            &a,
            "wgsl",
            "pass4",
            Some(&shader(expr)),
            None,
            code,
        );
        assert_eq!(doc["verdict"], verdict, "{doc}");
    }
}

#[test]
fn pass4_requires_defined_arithmetic_on_both_sides() {
    let good = shader("7u % (i+1u)");
    let bad = shader("7u % i");
    let signed = shader("u32((-2147483647i-1i)/(i32(i)-1i))");
    for (i, (x, y)) in [(&bad, &good), (&good, &bad), (&signed, &signed)]
        .into_iter()
        .enumerate()
    {
        let doc = verify(
            &format!("defined-{i}"),
            x,
            "wgsl",
            "pass4",
            Some(y),
            None,
            2,
        );
        expect_check(&doc, "pass4.preflight.arithmetic", "UNKNOWN");
    }
    let doc = verify("defined-ok", &good, "wgsl", "pass4", Some(&good), None, 0);
    assert_eq!(doc["verdict"], "PROVEN");
}

#[test]
fn lane_restrictions_cannot_certify_a_workgroup() {
    for (name, src, pass, rule) in [
        (
            "race",
            include_str!("../../../examples/wgsl/race.wgsl"),
            "pass3",
            "pass3.race.workgroup",
        ),
        (
            "barrier",
            include_str!("../../../examples/wgsl/barrier.wgsl"),
            "pass2",
            "pass2.barrier_uniformity",
        ),
    ] {
        // Restricting only the first lane leaves an actual divergent or
        // racing partner. That witness must survive the coverage guard.
        let mut first = domain(0);
        first["symbols"][0]["binding_source"] = json!("tid_x_a");
        let partial = verify(
            &format!("{name}-witness"),
            src,
            "wgsl",
            pass,
            None,
            Some(first),
            1,
        );
        expect_check(&partial, rule, "VIOLATION");
        let free = verify(name, src, "wgsl", pass, None, None, 1);
        expect_check(&free, rule, "VIOLATION");
        let limited = verify(
            &format!("{name}-limited"),
            src,
            "wgsl",
            pass,
            None,
            Some(domain(0)),
            2,
        );
        assert_eq!(limited["verdict"], "UNKNOWN", "{limited}");
        assert!(limited["obligations"]
            .as_array()
            .unwrap()
            .iter()
            .any(|o| o["verdict"] == "UNKNOWN"));
    }
}

#[test]
fn raw_clause_connective_arity() {
    for (i, expr) in [
        "(and)",
        "(or)",
        "(and (= lane #x00000000))",
        "(or true (and false))",
    ]
    .into_iter()
    .enumerate()
    {
        let mut dc = domain(0);
        dc["contracts"][0]["smt2_expr"] = json!(expr);
        let err = verify(
            &format!("arity-{i}"),
            &shader("0u"),
            "wgsl",
            "pass3",
            None,
            Some(dc),
            3,
        );
        assert!(
            err.as_str().unwrap().contains("at least two operands"),
            "{err}"
        );
    }
    assert!(sv_ir::contract::valid_connective_arity(
        "(and (= a |(or)|) ; (or)\n (= b \"(and x)\"))"
    ));
}

#[test]
fn reject_nonrelative_manifest_components() {
    let t = Tree::new();
    t.put("root/child/main.wgsl", &shader("0u"));
    // Exercise drive-relative and device paths without depending on an installed volume.
    let names = [
        "child/../child/main.wgsl".to_string(),
        r"\\server\file".to_string(),
    ];
    let drives = ['C', 'z']
        .into_iter()
        .flat_map(|drive| [format!("{drive}:main.wgsl"), format!(r"\\?\{drive}:\file")]);
    for name in names.into_iter().chain(drives) {
        let m = t.put(
            "root/manifest.json",
            &json!({"entries":[{"path":name}]}).to_string(),
        );
        let result = Command::new(env!("CARGO_BIN_EXE_shader-verifier"))
            .args(["verify-engine", "--engine", "generic", "--dump-dir"])
            .arg(m)
            .arg("--out-dir")
            .arg(t.dir("out"))
            .output()
            .unwrap();
        assert_eq!(result.status.code(), Some(3), "{result:?}");
        assert!(String::from_utf8_lossy(&result.stderr).contains("invalid manifest path"));
    }
}
