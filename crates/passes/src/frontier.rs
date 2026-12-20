//! DXIL-specific execution retains typed LLVM pointers, the global resource
//! table and the entry ABI, which cannot be reconstructed from scalar SSA alone.
use crate::PassError;
use std::collections::{BTreeMap, BTreeSet};
use sv_dxil_frontend::*;
use sv_ir::*;
use sv_smt::{
    ObligationEvidence, ObligationReceipt, SmtQuerySpec, SolverDispatcher, UncheckedObligation,
    VacuityCheckInput,
};

mod execute;
use execute::*;
mod mesh;
mod ray;
pub use ray::select_entry as select_ray_entry;

type Analysis<T> = Result<T, String>;

use sv_ir::smt_expr::{and, bv, or, wide};
fn number(x: &str) -> Option<u32> {
    u32::from_str_radix(x.strip_prefix("#x")?, 16).ok()
}
fn ext(x: &str) -> String {
    format!("((_ zero_extend 32) {x})")
}
fn not(x: &str) -> String {
    match x {
        "true" => "false".into(),
        "false" => "true".into(),
        _ => format!("(not {x})"),
    }
}
fn eq(a: &str, b: &str) -> String {
    if a == b {
        "true".into()
    } else if number(a).is_some() && number(b).is_some() {
        "false".into()
    } else {
        format!("(= {a} {b})")
    }
}
fn ne(a: &str, b: &str) -> String {
    not(&eq(a, b))
}
fn le(a: &str, b: &str) -> String {
    format!("(bvule {a} {b})")
}
fn lt(a: &str, b: &str) -> String {
    format!("(bvult {a} {b})")
}
fn ite(c: &str, t: &str, f: &str) -> String {
    if t == f || c == "true" {
        t.into()
    } else if c == "false" {
        f.into()
    } else {
        format!("(ite {c} {t} {f})")
    }
}
#[derive(Default)]
struct Model {
    inputs: BTreeSet<String>,
    mesh_heap: Option<DescriptorHeap>,
    mesh_bindings: StaticBindings,
    mesh_cbvs: BTreeMap<String, String>,
    mesh_constants: BTreeSet<(usize, u64)>,
    mesh_arrays: BTreeSet<usize>,
    premises: BTreeSet<String>,
    hazards: BTreeMap<&'static str, Vec<String>>,
    work: usize,
    conditional: bool,
    axis_limit: u32,
    group_limit: u32,
}
impl Model {
    fn input(&mut self, name: impl Into<String>) -> String {
        let name = name.into();
        self.inputs.insert(name.clone());
        name
    }
    fn mesh_cbv(&mut self, space: u32, register: u32, row: u32, lane: u32) -> String {
        let word = self.input(format!("cb_s{space}_b{register}_r{row}_{lane}"));
        self.mesh_cbvs.insert(
            format!("ubo_s{space}_b{register}_{row}_f{lane}"),
            word.clone(),
        );
        self.mesh_cbvs.insert(word.clone(), word.clone());
        word
    }

    fn mesh_constant(&mut self, owner: usize, address: u64) -> String {
        self.mesh_constants.insert((owner, address));
        self.input(format!("mesh_srv_{owner}_{address}"))
    }
    fn mesh_select(&mut self, owner: usize, address: &str) -> String {
        self.mesh_arrays.insert(owner);
        format!("(select mesh_mem_{owner} (bvlshr {address} {}))", wide(2))
    }
    fn check(&mut self, id: &'static str, path: &str, bad: String) {
        let v = self.hazards.entry(id).or_default();
        if path != "false" && bad != "false" {
            v.push(and([path.into(), bad]));
        }
    }
    fn budget(&mut self, n: usize) -> Analysis<()> {
        self.work = self.work.saturating_add(n);
        if self.work > 250000 {
            Err("frontier execution budget exhausted".into())
        } else {
            Ok(())
        }
    }
    fn solve_abi(
        self,
        unit: &str,
        dc: Option<&DomainContract>,
        disp: &SolverDispatcher,
    ) -> Result<Vec<ObligationReceipt>, PassError> {
        let contract = dc.filter(|_| self.conditional);
        self.solve(unit, contract, disp)
    }
    fn solve(
        self,
        unit: &str,
        dc: Option<&DomainContract>,
        disp: &SolverDispatcher,
    ) -> Result<Vec<ObligationReceipt>, PassError> {
        let mut decls: Vec<_> = self
            .inputs
            .iter()
            .map(|x| format!("(declare-const {x} (_ BitVec 32))"))
            .collect();
        let mut premises: Vec<_> = self.premises.into_iter().collect();
        let mut pins = Vec::new();
        if let Some(dc) = dc.filter(|dc| !dc.symbols.is_empty() || !dc.contracts.is_empty()) {
            // Both the frontier and Core SSA spelling identify the same CBV word.
            let mut bound = dc.clone();
            let mut dag = sv_smt::SmtDag::new();
            for symbol in &mut bound.symbols {
                let source = symbol.binding_source.as_ref().unwrap_or(&symbol.name);
                if let Some(word) = self.mesh_cbvs.get(source) {
                    if !matches!(symbol.ty.as_str(), "u32" | "bv32" | "i32")
                        || dc.is_byte_length_symbol(&symbol.name)
                    {
                        return Ok(vec![gap(
                            "pass3.mesh.coverage",
                            "incompatible contract CBV binding".into(),
                        )]);
                    }
                    dag.declare_const(word, sv_smt::SmtSort::Bv(32));
                    symbol.binding_source = Some(word.clone());
                } else if symbol.binding_source.is_some()
                    || self.inputs.contains(&sanitize_smt_ident(&symbol.name))
                {
                    return Ok(vec![gap(
                        "pass3.mesh.coverage",
                        format!("unresolved mesh input {source}"),
                    )]);
                }
            }
            let (extra, clauses, names) =
                crate::pass4_equiv::build_contract_premises(&bound, unit, &dag)?;
            crate::pass4_equiv::merge_decls(&mut decls, &extra);
            premises.extend(clauses);
            pins = dc.witness_pins(&names)?;
        }
        // A backing allocation has one word array across all slots and lanes.
        // Link scalar reads here so the order of discovery cannot affect aliasing.
        for owner in &self.mesh_arrays {
            decls.push(format!(
                "(declare-fun mesh_mem_{owner} () (Array (_ BitVec 64) (_ BitVec 32)))"
            ));
        }
        for (owner, address) in self.mesh_constants {
            if self.mesh_arrays.contains(&owner) {
                premises.push(format!(
                    "(= mesh_srv_{owner}_{address} (select mesh_mem_{owner} {}))",
                    wide(address / 4)
                ));
            }
        }
        if premises.is_empty() {
            premises.push("true".into())
        }
        let mut out: Vec<ObligationReceipt> = vec![];
        let mut invalid_prerequisite = false;
        // Every value read via a finite descriptor selection is guarded by
        // this prerequisite. Never use a padding arm to certify mesh outputs.
        let mut checks: Vec<_> = self.hazards.into_iter().collect();
        checks.sort_by_key(|(id, _)| match *id {
            mesh::NO_WRAP => 0,
            mesh::HEAP_ACCESS => 1,
            _ => 2,
        });
        for (id, terms) in checks {
            if out.last().is_some_and(|o| {
                matches!(o.check_id.as_str(), mesh::NO_WRAP | mesh::HEAP_ACCESS)
                    && !matches!(o.verdict(), Verdict::Proven | Verdict::ConditionalProven)
            }) {
                out.push(gap(
                    "pass3.mesh.coverage",
                    "arithmetic and descriptor safety are required before using mesh reads".into(),
                ));
                break;
            }
            if id.starts_with("pass4.") && !invalid_prerequisite {
                invalid_prerequisite = out.iter().any(|o| {
                    o.pass_id != "pass4"
                        && !matches!(o.verdict(), Verdict::Proven | Verdict::ConditionalProven)
                });
                if invalid_prerequisite {
                    out.push(gap(
                        id,
                        "safety of both versions is required for equivalence".into(),
                    ));
                }
            }
            if invalid_prerequisite {
                continue;
            }
            let pass = id.split('.').next().unwrap_or("pass3");
            let vq = SmtQuerySpec::new(
                format!("{id}_domain"),
                pass,
                format!("{id}.domain"),
                unit,
                decls.clone(),
                premises.iter().chain(&pins).cloned().collect(),
            );
            let vac = UncheckedObligation::new(pass, id, unit)
                .audit_empty_opaque([])
                .verify_vacuity(
                    &VacuityCheckInput {
                        unit_id: unit.into(),
                        variant_id: unit.into(),
                        contract: dc.cloned(),
                        premise_sat_query: vq,
                        host_verified: !self.conditional,
                        has_conditional_assumptions: self.conditional,
                    },
                    disp,
                );
            let token = match vac {
                Ok(t) => t,
                Err(Ok(f)) => {
                    out.push(f.into_contract_receipt(dc));
                    continue;
                }
                Err(Err(e)) => return Err(e.into()),
            };
            let mut assertions = premises.clone();
            let mut declarations = decls.clone();
            // Select the offending event/path explicitly even for constant violations.
            declarations.push("(declare-fun witness_event () (_ BitVec 32))".into());
            assertions.push(or(terms
                .into_iter()
                .enumerate()
                .map(|(i, h)| and([eq("witness_event", &bv(i as u32)), h]))));
            let query = SmtQuerySpec::new(id, pass, id, unit, declarations, assertions);
            let detail = Some(format!("DXIL {id} / reachable counterexample search"));
            out.push(match token.verify_with_solver(&query, disp) {
                Ok(p) => p.bind_provenance(vec![], detail).finalize().into_receipt(),
                Err(Ok(f)) => f.into_receipt(None, vec![], detail),
                Err(Err(e)) => return Err(e.into()),
            });
        }
        Ok(out)
    }
}

pub(crate) fn requires_dxil(pass: &str) -> ObligationReceipt {
    gap(
        &format!("{pass}.frontier.coverage"),
        "use verify-dxil with the original externally validated artifact".into(),
    )
}

/// A descriptor index has no interpretation until its host heap exists.
/// Check before slicing, even when an earlier opaque branch would hide
/// the handle. Otherwise an unconstrained value could become a witness.
pub(crate) fn missing_semantics(
    pass: &str,
    ir: &CoreSsaIr,
    contract: Option<&DomainContract>,
) -> Option<ObligationReceipt> {
    if ir.execution_model.stage.is_frontier() {
        return Some(requires_dxil(pass));
    }
    ir.functions
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.instructions)
        .find_map(|i| match i.op {
            IrOp::CreateHeapHandle { heap, .. }
                if contract.and_then(|c| c.heap(heap)).is_none() =>
            {
                Some(gap(
                    &format!("{pass}.bindless.coverage"),
                    format!("missing {heap:?} descriptor heap snapshot for createHandleFromHeap"),
                ))
            }
            _ => None,
        })
}

fn gap(id: &str, reason: String) -> ObligationReceipt {
    ObligationEvidence {
        pass_id: id.split('.').next().unwrap_or("pass3").into(),
        check_id: id.into(),
        solver: "structural_static".into(),
        solver_version: "frontier".into(),
        execution_mode: "coverage".into(),
        logic: "N/A".into(),
        query_sha256: None,
        elapsed_ms: 0,
        counterexample: None,
        provenance: vec![],
        detail: Some(reason),
    }
    .unknown()
}

fn validated_abi(
    old: &DxilModule,
    new: Option<&DxilModule>,
    dc: Option<&DomainContract>,
    validation: &[DxilValidationReceipt],
    profile: Option<&EngineProfile>,
) -> Analysis<Model> {
    for (i, m) in std::iter::once(old).chain(new).enumerate() {
        if !validation.get(i).is_some_and(|v| {
            v.validator_status == "valid"
                && v.validated_input_sha256.as_ref() == Some(&m.container.container_sha256)
        }) {
            return Err("external validation of this artifact is required".into());
        }
        if ShaderStage::frontier_model(&m.shader_model) != Some(old.shader_stage)
            || m.shader_stage != old.shader_stage
        {
            return Err("unsupported or mismatched DXIL target".into());
        }
        if m.frontier
            .as_ref()
            .is_some_and(|f| !f.work_graph_nodes.is_empty())
        {
            return Err("WorkGraph node execution is not modeled".into());
        }
    }
    let mut abi = Model::default();
    for m in std::iter::once(old).chain(new) {
        match m.shader_stage {
            ShaderStage::Ms | ShaderStage::As => {
                let cap = profile
                    .and_then(|p| p.max_workgroup_invocations)
                    .unwrap_or(128);
                mesh::abi(&mut abi, m, cap);
            }
            ShaderStage::Lib => ray::abi(&mut abi, m, dc.and_then(|d| d.raytracing.as_ref()))?,
            _ => return Err("missing frontier shader".into()),
        }
    }
    Ok(abi)
}

fn check_selection(
    old: &DxilModule,
    new: Option<&DxilModule>,
    export: Option<&str>,
) -> Analysis<()> {
    if let Some(name) = export {
        if std::iter::once(old)
            .chain(new)
            .any(|m| m.ray_export(name).is_none())
        {
            return Err(format!("unresolved or ambiguous DXR export {name}"));
        }
    }
    Ok(())
}

pub fn run_frontier_pass1(
    old: &DxilModule,
    export: Option<&str>,
    dc: Option<&DomainContract>,
    unit: &str,
    disp: &SolverDispatcher,
    validation: &[DxilValidationReceipt],
    profile: Option<&EngineProfile>,
) -> Result<Vec<ObligationReceipt>, PassError> {
    let abi = match validated_abi(old, None, dc, validation, profile) {
        Ok(abi) => abi,
        Err(reason) => return Ok(vec![gap("pass1.frontier.coverage", reason)]),
    };
    let mut out = abi.solve_abi(unit, dc, disp)?;
    if let Err(reason) = check_selection(old, None, export) {
        out.push(gap("pass1.rt.coverage", reason));
    }
    Ok(out)
}

/// Called only with receipts for the exact byte strings parsed by the frontend.
/// A validation error, a missing side or a partial summary cannot certify Pass 4.
#[allow(clippy::too_many_arguments)]
pub fn run_frontier(
    old: &DxilModule,
    new: Option<&DxilModule>,
    export: Option<&str>,
    dc: Option<&DomainContract>,
    unit: &str,
    disp: &SolverDispatcher,
    validation: &[DxilValidationReceipt],
    profile: Option<&EngineProfile>,
) -> Result<Vec<ObligationReceipt>, PassError> {
    let id = match (new.is_some(), old.shader_stage) {
        (true, ShaderStage::Lib) => "pass4.rt.coverage",
        (true, _) => "pass4.mesh.coverage",
        (_, ShaderStage::Lib) => "pass3.rt.coverage",
        _ => "pass3.mesh.coverage",
    };
    let abi = match validated_abi(old, new, dc, validation, profile) {
        Ok(abi) => abi,
        Err(reason) => return Ok(vec![gap(id, reason)]),
    };
    let mut checks = abi.solve_abi(unit, dc, disp)?;
    if checks
        .iter()
        .any(|r| !matches!(r.verdict(), Verdict::Proven | Verdict::ConditionalProven))
    {
        return Ok(checks);
    }
    let mut model = Model {
        axis_limit: profile
            .and_then(|p| p.max_mesh_dispatch_axis)
            .unwrap_or(65535)
            .min(65535),
        group_limit: profile
            .and_then(|p| p.max_mesh_dispatch_groups)
            .unwrap_or(1 << 22)
            .min(1 << 22),
        ..Default::default()
    };
    let result = (|| -> Analysis<()> {
        check_selection(old, new, export)?;
        if dc.is_some_and(|c| {
            ((!c.symbols.is_empty() || !c.contracts.is_empty() || c.resource_heap.is_some())
                && (!matches!(old.shader_stage, ShaderStage::Ms | ShaderStage::As)
                    || new.is_some()))
                || c.sampler_heap.is_some()
                || !c.heap_mapping.is_empty()
        }) {
            return Err(
                "additional shader domain assumptions are not modeled for this stage".into(),
            );
        }
        if let Some(heap) = dc.and_then(|c| c.resource_heap.as_ref()) {
            if heap.async_replacement
                || !heap.synchronized
                || heap.slots.len() > 64
                || dc.is_none_or(|c| c.validate_heaps().is_err())
            {
                return Err("requires a synchronized finite resource heap snapshot".into());
            }
            model.mesh_bindings = old.static_bindings(heap);
            if !model.mesh_bindings.consistent(heap) {
                return Err("ambiguous or unresolved static buffer binding".into());
            }
            model.mesh_heap = Some(heap.clone());
            model.conditional = true;
        }
        match old.shader_stage {
            ShaderStage::Ms | ShaderStage::As => mesh::verify(&mut model, old, new),
            ShaderStage::Lib => ray::verify(
                &mut model,
                old,
                new,
                export,
                dc.and_then(|d| d.raytracing.as_ref()),
            ),
            _ => Err("missing frontier shader".into()),
        }
    })();
    if let Err(reason) = result {
        // Retain only checks made before execution. Partial paths and their
        // premises cannot certify any part of the execution summary.
        checks.push(gap(id, reason));
        return Ok(checks);
    }
    // A completed traversal can also check the ABI at dynamic call sites.
    // Report a single ABI obligation including those path-dependent failures.
    if model
        .hazards
        .get(ray::ABI)
        .is_some_and(|terms| !terms.is_empty())
    {
        checks.retain(|r| r.check_id != ray::ABI);
    } else {
        model.hazards.remove(ray::ABI);
    }
    checks.extend(model.solve(unit, dc, disp)?);
    Ok(checks)
}
