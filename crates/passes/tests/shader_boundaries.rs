use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use sv_dxil_frontend::{DxilModule, DxilOp};
use sv_ir::*;
use sv_passes::*;
use sv_smt::*;
use sv_spirv_frontend::*;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn solver() -> SolverDispatcher {
    SolverDispatcher::discover(SolverConfig {
        choice: SolverChoice::Z3,
        ..Default::default()
    })
}

fn kernel(ops: Vec<Value>) -> CoreSsaIr {
    let uint = json!({"kind":"int","width":32,"signed":false});
    let res = |id, s| {
        json!({"id":id,"name":id,"kind":"storage_buffer","binding_or_slot":s,
                              "ty":uint,"element_count":8,"readable":true,"writable":true})
    };
    let ir = json!({
        "schema_version":"core_ssa_ir.v1","unit_id":"unseen_kernel",
        "producer":{"name":"audit_fixture","version":"1","frontend_sha256":"a".repeat(64),"artifact_sha256":"b".repeat(64)},
        "execution_model":{"stage":"cs","entry_point":"run","local_size":[8,1,1]},
        "resources":[res("a",0),res("b",1)],
        "shared_memory":[{"id":"scratch","name":"scratch","elem_type":uint,"element_count":8,"byte_size":32}],
        "functions":[{"id":"f","name":"run","is_entry":true,"return_type":{"kind":"void"},
                      "blocks":[{"id":"entry","instructions":ops,"terminator":{"kind":"return"}}]}]
    });
    parse_and_validate_core_ir(&ir.to_string()).unwrap()
}

fn int(x: u32) -> Value {
    serde_json::to_value(ValueRef::const_u32(x)).unwrap()
}

#[test]
fn storage_read_after_write_changes_observable() {
    let store = |res, value| {
        json!({"op":{"op":"store_resource","resource_id":res,
        "index":int(0),"component":null,"write_mask":1,"value":value}})
    };
    let load = json!({"result":"read","ty":{"kind":"int","signed":false,"width":32},
        "op":{"op":"load_resource","resource_id":"a","index":int(0),"component":null,"bounds_checked":false}});
    let a = store("a", int(1));
    let b = store("b", json!({"kind":"ssa","id":"read"}));
    let old = kernel(vec![a.clone(), load.clone(), b.clone()]);
    let new = kernel(vec![load, b, a]);
    let (records, _, _) = run_pass4_core_ir(&old, &new, None, &solver()).unwrap();
    assert!(records.iter().any(|o| o.check_id.contains("b1")
        && o.verdict() == Verdict::Violation
        && o.counterexample.is_some()));
}

#[test]
fn shared_oob_atomic_read_conflict_and_workgroup_barrier() {
    let load =
        json!({"op":{"op":"load_shared","shared_id":"scratch","index":int(0),"member_indices":[]}});
    let atomic = json!({"op":{"op":"atomic_shared","atomic_op":"add","shared_id":"scratch","index":int(0),"member_indices":[],"value":int(1)}});
    let store = json!({"op":{"op":"store_shared","shared_id":"scratch","index":int(8),"member_indices":[],"value":int(0)}});
    let run = |ops| run_pass3_core_ir(&kernel(ops), None, &solver()).unwrap();
    let unsafe_result = run(vec![atomic.clone(), load.clone(), store]);
    for check in ["pass3.oob.workgroup", "pass3.race.workgroup"] {
        assert!(unsafe_result
            .iter()
            .any(|o| o.check_id == check && o.verdict() == Verdict::Violation));
    }
    let memory = json!({"op":{"op":"memory_barrier","mem_scope":"Workgroup","semantics":264}});
    assert!(run(vec![atomic.clone(), memory, load.clone()])
        .iter()
        .any(|o| o.verdict() == Verdict::Violation));
    let group = json!({"op":{"op":"control_barrier","exec_scope":"Workgroup","mem_scope":"Workgroup","semantics":264}});
    assert!(run(vec![atomic, group, load])
        .iter()
        .all(|o| o.verdict() == Verdict::Proven));
}

#[test]
fn nested_discard_before_implicit_sample_and_opaque_control() {
    let module = SpirvModuleView::from_file(&fixture("nested_sample.spv")).unwrap();
    assert!(module.select_entry(Some("absent_entry")).is_err());
    let mut ir = lower_spirv_to_core_ir(
        &module,
        &SourceMapResolver::empty(module.sha256.clone()),
        &SpirvLowerOptions {
            unit_id: "renamed_fragment".into(),
            entry_name: Some("main".into()),
            fp_mode_override: None,
        },
    )
    .unwrap();
    let check = |ir: &CoreSsaIr| {
        run_pass2_core_ir(ir, &solver())
            .unwrap()
            .into_iter()
            .find(|ob| ob.check_id == "pass2.implicit_lod_uniformity")
            .unwrap()
            .verdict()
    };
    assert_eq!(check(&ir), Verdict::Violation);
    let entry = &mut ir.functions[0].blocks[0];
    let cond = entry
        .instructions
        .iter_mut()
        .find(|i| matches!(i.op, IrOp::FCmp { .. }))
        .unwrap();
    cond.op = IrOp::Opaque {
        op_name: "unmodeled predicate".into(),
        reason: "test".into(),
        operands: vec![],
        has_side_effects: false,
    };
    assert_eq!(check(&ir), Verdict::Unknown);
}

#[test]
fn raw_load4_store4_cover_slots_and_both_return_paths() {
    let m = DxilModule::from_file(&fixture("raw_paths.dxil")).unwrap();
    check_raw_paths(&m);
    let mut split = m.clone();
    let f = split
        .functions
        .values_mut()
        .find(|f| !f.blocks.is_empty())
        .unwrap();
    let exit = f
        .blocks
        .iter()
        .find(|b| b.instructions.len() == 1 && matches!(b.instructions[0].op, DxilOp::Ret { .. }))
        .unwrap()
        .index;
    let mut replaced = 0;
    for block in &mut f.blocks {
        if let Some(i) = block.instructions.last_mut() {
            if matches!(i.op, DxilOp::Br {target_bb} if target_bb==exit) {
                i.op = DxilOp::Ret { val: None };
                replaced += 1;
            }
        }
    }
    assert_eq!(replaced, 2);
    check_raw_paths(&split);
    let mut unknown = m;
    for f in unknown.functions.values_mut() {
        for i in f.blocks.iter_mut().flat_map(|b| &mut b.instructions) {
            if let DxilOp::Call {
                dx_op_id: op @ Some(68 | 139),
                callee_name,
                ..
            } = &mut i.op
            {
                *op = Some(98765);
                *callee_name = "dx.op.unmodeled.load".into();
            }
        }
    }
    let mut dag = SmtDag::new();
    let ex = execute_dxil_symbolic(&unknown, &mut dag, "renamed", false).unwrap();
    let roots: Vec<_> = ex.raw_uav_writes.values().map(|v| v.node).collect();
    assert!(!dag.collect_slice(&roots).opaque_refs.is_empty());
}

fn check_raw_paths(m: &DxilModule) {
    let mut dag = SmtDag::new();
    let trace = execute_dxil_symbolic(m, &mut dag, "other", false).unwrap();
    assert_eq!(
        trace.srv_word_nodes.keys().copied().collect::<Vec<_>>(),
        vec![4, 5, 6, 7]
    );
    assert_eq!(
        trace.raw_uav_writes.keys().copied().collect::<Vec<_>>(),
        vec![0, 4, 8, 12]
    );
    let out = &trace.raw_uav_writes[&0];
    let mut roots = vec![out.node, out.after_discard];
    if let Some(u4) = dag.node_by_name("raw_srv_u4") {
        roots.push(u4);
    }
    if let Some(u7) = dag.node_by_name("raw_srv_u7") {
        roots.push(u7);
    }
    let slice = dag.collect_slice(&roots);
    assert!(slice.opaque_refs.is_empty());
    let mut terms = slice.assertions;
    terms.extend(dag.relevant_extra_assertions(&slice.declarations));
    terms.push(format!(
        "(or (not {}) (distinct {} (ite (= raw_srv_u4 #x00000000) raw_srv_u7 raw_srv_u4)))",
        dag.name(out.after_discard),
        dag.name(out.node)
    ));
    let q = SmtQuerySpec::new(
        "paths",
        "test",
        "value",
        "unseen",
        slice.declarations,
        terms,
    );
    assert_eq!(solver().solve(&q).unwrap().status, SolverStatus::Unsat);
}

#[test]
fn a_bypassed_group_barrier_does_not_order_other_invocations() {
    let atomic = json!({"op":{"op":"atomic_shared","atomic_op":"add","shared_id":"scratch","index":int(0),"member_indices":[],"value":int(1)}});
    let read =
        json!({"op":{"op":"load_shared","shared_id":"scratch","index":int(0),"member_indices":[]}});
    let barrier = json!({"op":{"op":"control_barrier","exec_scope":"Workgroup","mem_scope":"Workgroup","semantics":264}});
    let mut ir = kernel(vec![atomic]);
    let mut sync = kernel(vec![barrier]).functions.remove(0).blocks.remove(0);
    let mut join = kernel(vec![read]).functions.remove(0).blocks.remove(0);
    sync.id = "sync".into();
    join.id = "join".into();
    sync.terminator = IrTerminator::Branch {
        target: "join".into(),
    };
    ir.functions[0].blocks[0].terminator = IrTerminator::CondBranch {
        cond: ValueRef::const_bool(false),
        true_target: "sync".into(),
        false_target: "join".into(),
    };
    ir.functions[0].blocks.extend([sync, join]);
    validate_core_ir(&ir).unwrap();
    assert!(run_pass3_core_ir(&ir, None, &solver())
        .unwrap()
        .iter()
        .any(|o| o.check_id == "pass3.race.workgroup" && o.verdict() == Verdict::Violation));
}

#[test]
fn storage_atomics_keep_bounds_and_opaque_observable_effects() {
    let op = json!({"op":{"op":"atomic_resource","resource_id":"a","atomic_op":"AtomicIAdd","index":int(8),"value":int(1)}});
    let ir = kernel(vec![op]);
    assert!(run_pass3_core_ir(&ir, None, &solver())
        .unwrap()
        .iter()
        .any(|o| o.check_id == "pass3.oob.buffer" && o.verdict() == Verdict::Violation));
    assert!(run_pass4_core_ir(&ir, &ir, None, &solver())
        .unwrap()
        .0
        .iter()
        .any(|o| o.verdict() == Verdict::Unknown));
}

#[test]
fn specialization_array_extent_stays_unknown_through_passes() {
    use rspirv::{
        binary::Assemble,
        dr::{Builder, Operand},
        spirv::*,
    };
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
    let uint = b.type_int(32, 0);
    let spec = b.spec_constant_bit32(uint, 8);
    b.decorate(spec, Decoration::SpecId, [Operand::LiteralBit32(3)]);
    let array = b.type_array(uint, spec);
    let ptr = b.type_pointer(None, StorageClass::Workgroup, array);
    let elem = b.type_pointer(None, StorageClass::Workgroup, uint);
    let shared = b.variable(ptr, None, StorageClass::Workgroup, None);
    let zero = b.constant_bit32(uint, 0);
    let void = b.type_void();
    let sig = b.type_function(void, []);
    let fun = b
        .begin_function(void, None, FunctionControl::NONE, sig)
        .unwrap();
    b.begin_block(None).unwrap();
    let addr = b.access_chain(elem, None, shared, [zero]).unwrap();
    b.store(addr, zero, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(ExecutionModel::GLCompute, fun, "main", []);
    b.execution_mode(fun, ExecutionMode::LocalSize, [1, 1, 1]);
    let bytes: Vec<_> = b
        .module()
        .assemble()
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let view = SpirvModuleView::from_bytes(&bytes).unwrap();
    let ir = lower_spirv_to_core_ir(
        &view,
        &SourceMapResolver::empty(view.sha256.clone()),
        &SpirvLowerOptions {
            unit_id: "specialized".into(),
            entry_name: Some("main".into()),
            fp_mode_override: None,
        },
    )
    .unwrap();
    let decl = ir.shared_memory.first().unwrap();
    assert_eq!((decl.element_count, decl.byte_size), (None, None));
    let disp = solver();
    let (abi, _) = run_pass1_core_ir(&ir, &disp).unwrap();
    assert_eq!(
        abi.iter().map(|ob| ob.verdict()).collect::<Vec<_>>(),
        [Verdict::Unknown]
    );
    let oobs = run_pass3_core_ir(&ir, None, &disp).unwrap();
    assert_eq!(
        oobs.iter()
            .filter(|ob| ob.check_id == "pass3.oob.workgroup")
            .map(|ob| ob.verdict())
            .collect::<Vec<_>>(),
        [Verdict::Unknown]
    );
}

#[test]
fn partially_known_shared_layout_cannot_certify_bounds_or_budget() {
    let store = json!({"op":{"op":"store_shared","shared_id":"scratch","index":int(0),"member_indices":[],"value":int(0)}});
    let disp = solver();
    for (count, bytes) in [(Some(8), None), (None, Some(32))] {
        let mut ir = kernel(vec![store.clone()]);
        ir.shared_memory[0].element_count = count;
        ir.shared_memory[0].byte_size = bytes;
        let ir = parse_and_validate_core_ir(&serde_json::to_string(&ir).unwrap()).unwrap();
        let (abi, _) = run_pass1_core_ir(&ir, &disp).unwrap();
        assert!(abi.iter().any(|ob| ob.verdict() == Verdict::Unknown));
        let obs = run_pass3_core_ir(&ir, None, &disp).unwrap();
        assert!(obs
            .iter()
            .any(|ob| ob.check_id == "pass3.oob.workgroup" && ob.verdict() == Verdict::Unknown));
    }
}
