//! Pass 1 device limits and host creation policy.
mod reflection;
pub use reflection::{PsOutputSignature, ShaderCapabilityRequirements};

use crate::PassError;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use sv_ir::*;
use sv_smt::*;

pub(crate) struct Checks<'a> {
    pub unit: &'a str,
    pub dispatcher: &'a SolverDispatcher,
    pub receipts: Vec<ObligationReceipt>,
    pub baseline: VacuityChecked<Sat>,
}

/// Structural facts inherit only the trivial SAT domain. Symbolic rectangles
/// obtain independent tokens over their complete set of signed bounds.
pub(crate) fn with_baseline(
    unit: &str,
    dispatcher: &SolverDispatcher,
    scope: &str,
    host_verified: bool,
    run: impl FnOnce(&mut Checks<'_>) -> Result<(), PassError>,
) -> Result<Vec<ObligationReceipt>, PassError> {
    let mut input = crate::pass4_equiv::structural_vacuity(unit, scope, None)?;
    input.host_verified = host_verified;
    let ob =
        UncheckedObligation::new("pass1", format!("{scope}.vacuity"), unit).audit_empty_opaque([]);
    let baseline = match ob.verify_vacuity(&input, dispatcher) {
        Ok(v) => v,
        Err(Ok(f)) => return Ok(vec![f.into_receipt(vec![])]),
        Err(Err(e)) => return Err(e.into()),
    };
    let mut checks = Checks {
        unit,
        dispatcher,
        receipts: vec![],
        baseline,
    };
    run(&mut checks)?;
    if checks.receipts.is_empty() {
        checks.unresolved(
            scope,
            "no applicable requirements or creation categories supplied",
        );
    }
    Ok(checks.receipts)
}

impl Checks<'_> {
    pub fn unresolved(&mut self, id: &str, reason: impl Into<String>) {
        self.receipts.push(self.baseline.unresolved(id, reason));
    }
    pub fn check(
        &mut self,
        id: &str,
        ok: bool,
        detail: impl Into<String>,
        fields: Value,
    ) -> Result<(), PassError> {
        let q = SmtQuerySpec::new(
            format!("structural_{id}"),
            "pass1",
            id,
            self.unit,
            vec![],
            vec![(!ok).to_string()],
        );
        self.discharge(q, detail.into(), fields)
    }
    fn discharge(
        &mut self,
        q: SmtQuerySpec,
        detail: String,
        fields: Value,
    ) -> Result<(), PassError> {
        let token = UncheckedObligation::new("pass1", &q.check_id, self.unit)
            .audit_empty_opaque([])
            .inherit_verified_vacuity(&self.baseline, false)?;
        let receipt = match token.verify_with_solver(&q, self.dispatcher) {
            Ok(proof) => proof
                .bind_provenance(vec![], Some(detail))
                .finalize()
                .into_receipt(),
            Err(Ok(f @ NonProvenOutcome::Violation { .. })) => {
                let cx = fields
                    .as_object()
                    .map(|obj| obj.iter().map(|(k, v)| (k.clone(), v.clone())).collect());
                f.into_receipt(cx, vec![], Some(detail))
            }
            Err(Ok(f)) => f.into_receipt(None, vec![], None),
            Err(Err(e)) => return Err(e.into()),
        };
        self.receipts.push(receipt);
        Ok(())
    }
}

pub fn run_capability_checks(
    reqs: Option<&ShaderCapabilityRequirements>,
    caps: &CapabilityContract,
    pso: Option<&PipelineStateContract>,
    unit_id: &str,
    dispatcher: &SolverDispatcher,
) -> Result<Vec<ObligationReceipt>, PassError> {
    caps.validate()?;
    if let Some(p) = pso {
        p.validate()?;
    }
    with_baseline(unit_id, dispatcher, "pass1.cap", true, |checks| {
        if let Some(r) = reqs {
            shader_checks(checks, r, caps)?;
            if r.unresolved.contains("storage_image_format") {
                checks.unresolved(
                    "pass1.cap.format_support",
                    "unresolved storage image format or access",
                );
            }
            if r.stage == Some(ShaderStage::Unknown) && caps.supported_stages.is_none() {
                checks.unresolved("pass1.cap.stage", "shader stage is unknown");
            }
        }
        if let Some(stages) = &caps.supported_stages {
            let stage = reqs
                .and_then(|r| r.stage)
                .filter(|s| *s != ShaderStage::Unknown)
                .map(|s| s.as_str());
            let stage = if reqs.is_some() {
                stage
            } else {
                pso.and_then(|p| p.stage.as_deref())
            };
            if let Some(s) = stage {
                checks.check(
                    "pass1.cap.stage",
                    stages.contains(s),
                    format!("stage {s}, supported {stages:?}"),
                    json!({"stage":s,"supported_stages":stages}),
                )?;
            } else if reqs.is_some() || pso.is_some() {
                checks.unresolved("pass1.cap.stage", "shader stage is unknown");
            }
        }
        let mut formats = BTreeSet::new();
        if let Some(r) = reqs {
            for (name, usage) in &r.required_formats {
                formats.insert((name.to_ascii_uppercase(), usage.as_str()));
            }
        }
        if let Some(p) = pso {
            for rt in &p.render_targets {
                formats.insert((rt.format.clone(), "render_target"));
                if rt.blend.as_ref().is_some_and(|b| b.enabled) {
                    formats.insert((rt.format.clone(), "blendable"));
                }
            }
            if let Some(d) = &p.depth_stencil {
                formats.insert((d.format.clone(), "depth_stencil"));
            }
        }
        if !formats.is_empty() {
            check_formats(checks, caps, formats)?;
        }
        if let Some(w) = &caps.creation_whitelist {
            whitelist(checks, caps, w)?;
        }
        Ok(())
    })
}

fn shader_checks(
    c: &mut Checks<'_>,
    r: &ShaderCapabilityRequirements,
    caps: &CapabilityContract,
) -> Result<(), PassError> {
    if let Some(max) = caps
        .max_shader_model
        .as_deref()
        .and_then(parse_shader_model)
    {
        if let Some(sm) = r.shader_model {
            c.check(
                "pass1.cap.shader_model",
                sm <= max,
                format!("model {sm:?}, maximum {max:?}"),
                json!({"required":sm,"maximum":max}),
            )?;
        } else if r.unresolved.contains("shader_model") {
            c.unresolved("pass1.cap.shader_model", "invalid shader model metadata");
        }
    }
    let mut denied = Vec::new();
    let mut missing = Vec::new();
    for name in &r.required_features {
        match caps.features.get(name) {
            Some(true) => {}
            None if !caps.closed_feature_set => missing.push(name),
            _ => denied.push(name),
        }
    }
    let id = "pass1.cap.features";
    if !denied.is_empty() {
        c.check(
            id,
            false,
            format!("unsupported features {denied:?}"),
            json!({"unsupported":denied,"undeclared":missing}),
        )?;
    } else if !missing.is_empty() {
        c.unresolved(id, format!("open feature set omits {missing:?}"));
    } else if r.unresolved.contains("features") {
        c.unresolved(
            id,
            "opaque operations or unresolved heap flags prevent complete feature reflection",
        );
    } else {
        c.check(
            id,
            true,
            format!("supported features {:?}", r.required_features),
            Value::Null,
        )?;
    }
    let id = "pass1.cap.wave_size";
    if r.unresolved.contains("wave_size") {
        c.unresolved(id, "WaveSize is ranged or unresolved");
    } else if let Some(n) = r.wave_size {
        if let Some(sizes) = &caps.wave_sizes {
            c.check(
                id,
                sizes.contains(&n),
                format!("required wave size {n}, supported {sizes:?}"),
                json!({"wave_size":n,"supported":sizes}),
            )?;
        } else {
            c.unresolved(
                id,
                "shader declares WaveSize but supported wave_sizes are missing",
            );
        }
    }
    let id = "pass1.cap.workgroup_limits";
    let mut limits = BTreeMap::new();
    let mut exceeded = false;
    let mut unknown = Vec::new();
    for (name, n, limit) in [
        (
            "workgroup_invocations",
            r.workgroup_invocations,
            caps.max_workgroup_invocations,
        ),
        (
            "shared_memory_bytes",
            r.shared_memory_bytes,
            caps.max_shared_memory_bytes,
        ),
    ] {
        if let Some(max) = limit {
            if r.unresolved.contains(name) {
                unknown.push(name);
            } else if let Some(required) = n {
                exceeded |= required > max;
                limits.insert(name, json!({"required":required,"maximum":max}));
            }
        }
    }
    if !exceeded && !unknown.is_empty() {
        c.unresolved(id, format!("unresolved shader limits {unknown:?}"));
    } else if !limits.is_empty() {
        c.check(
            id,
            !exceeded,
            format!("device limits {}", json!(limits)),
            json!(limits),
        )?;
    }
    Ok(())
}

fn supports(f: &FormatCapability, usage: &str) -> Option<bool> {
    Some(match usage {
        "render_target" | "renderable" | "rt" => f.renderable,
        "sampled" | "sampleable" | "sample" => f.sampleable,
        "storage_read" => f.storage_read,
        "storage_write" => f.storage_write,
        "blendable" | "blend" => f.blendable,
        "filterable" | "filter" => f.filterable,
        "depth_stencil" => f.depth_stencil,
        _ => return None,
    })
}

fn check_formats(
    c: &mut Checks<'_>,
    caps: &CapabilityContract,
    formats: BTreeSet<(String, &str)>,
) -> Result<(), PassError> {
    let id = "pass1.cap.format_support";
    let mut denied = vec![];
    let mut missing = vec![];
    for (name, usage) in &formats {
        let supported = match caps.formats.get(name) {
            None if caps.closed_format_set => Some(false),
            Some(f) => match supports(f, usage) {
                Some(false) => Some(false),
                Some(true) if format_info(name).is_some() => Some(true),
                _ => None,
            },
            None => None,
        };
        let item = json!({"format":name,"usage":usage});
        match supported {
            Some(true) => {}
            Some(false) => denied.push(item),
            None => missing.push(item),
        }
    }
    if denied.is_empty() && !missing.is_empty() {
        c.unresolved(
            id,
            format!("unknown format, usage or device support {}", json!(missing)),
        );
    } else {
        c.check(
            id,
            denied.is_empty(),
            format!(
                "format requirements {formats:?}, unsupported {}",
                json!(denied)
            ),
            json!({"unsupported":denied,"unknown":missing}),
        )?;
    }
    Ok(())
}

fn whitelist(
    c: &mut Checks<'_>,
    caps: &CapabilityContract,
    w: &CreationWhitelist,
) -> Result<(), PassError> {
    for (category, usage, accepted) in [
        (
            "render_target_formats",
            "render_target",
            &w.render_target_formats,
        ),
        ("sampled_formats", "sampled", &w.sampled_formats),
        (
            "storage_read_formats",
            "storage_read",
            &w.storage_read_formats,
        ),
        (
            "storage_write_formats",
            "storage_write",
            &w.storage_write_formats,
        ),
        (
            "depth_stencil_formats",
            "depth_stencil",
            &w.depth_stencil_formats,
        ),
        ("blendable_formats", "blendable", &w.blendable_formats),
        ("features", "features", &w.features),
    ] {
        let Some(accepted) = accepted else { continue };
        let declared: BTreeMap<_, _> = if usage == "features" {
            caps.features.clone()
        } else {
            caps.formats
                .iter()
                .map(|(k, f)| (k.clone(), supports(f, usage) == Some(true)))
                .collect()
        };
        let names: BTreeSet<_> = declared.keys().chain(accepted).collect();
        let mut left = String::from("#b");
        let mut right = String::from("#b");
        let mut rejected = vec![];
        let mut undeclared = vec![];
        // One bit on each side for each name in exactly the same sorted order.
        for k in &names {
            let available = declared.get(*k) == Some(&true);
            let allowed = accepted.contains(*k);
            left.push(if available { '1' } else { '0' });
            right.push(if allowed { '1' } else { '0' });
            if available && !allowed {
                rejected.push(*k);
            }
            if allowed && !available {
                undeclared.push(*k);
            }
        }
        if names.is_empty() {
            left.push('0');
            right.push('0');
        }
        let id = "pass1.cap.whitelist_equivalence";
        let mut q = SmtQuerySpec::new(
            format!("whitelist_{category}"),
            "pass1",
            id,
            c.unit,
            vec![],
            vec![format!("(not (= {left} {right}))")],
        );
        q.metadata
            .insert("universe".into(), json!(names).to_string());
        c.discharge(q,format!("creation whitelist equivalence for {category}"),json!({
            "category":category,"declared_but_rejected":rejected,"accepted_but_undeclared":undeclared
        }))?;
    }
    Ok(())
}
