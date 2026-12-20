//! The JSON files are the single source of truth for the registry and the verifier.
use crate::{ProtocolError, ProtocolIr};
use serde::Serialize;
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ProtocolTemplateInfo {
    pub name: String,
    pub model_id: String,
    pub description: String,
    pub default_constants: BTreeMap<String, u64>,
    pub tla_spec_rel: String,
    pub tla_cfg_rel: String,
}

const TEMPLATES: [(&str, &str); 10] = [
    (
        "async_queue_timeline_semaphore",
        include_str!("../../../protocols/templates/AsyncQueueTimelineSemaphore.json"),
    ),
    (
        "cross_thread_shared_state",
        include_str!("../../../protocols/templates/CrossThreadSharedState.json"),
    ),
    (
        "parallel_encoding_retirement",
        include_str!("../../../protocols/templates/ParallelEncodingRetirement.json"),
    ),
    (
        "render_graph_aliasing_barrier",
        include_str!("../../../protocols/templates/RenderGraphAliasingBarrier.json"),
    ),
    (
        "session_resource_conservation",
        include_str!("../../../protocols/templates/SessionResourceConservation.json"),
    ),
    (
        "ue_mesh_draw_commands",
        include_str!("../../../protocols/templates/UEMeshDrawCommands.json"),
    ),
    (
        "ue_pso_precache",
        include_str!("../../../protocols/templates/UEPSOPrecache.json"),
    ),
    (
        "ue_rdg_texture_extraction",
        include_str!("../../../protocols/templates/UERDGTextureExtraction.json"),
    ),
    (
        "ue_render_resource_fence",
        include_str!("../../../protocols/templates/UERenderResourceFence.json"),
    ),
    (
        "ue_texture_readback",
        include_str!("../../../protocols/templates/UETextureReadback.json"),
    ),
];

pub fn protocol_template_ir(name: &str) -> Result<ProtocolIr, ProtocolError> {
    let (_, raw) = TEMPLATES
        .iter()
        .find(|(key, _)| *key == name)
        .ok_or_else(|| ProtocolError::Validation(format!("unknown protocol template '{name}'")))?;
    ProtocolIr::parse_json(raw)
}

pub fn protocol_template_info(name: &str) -> Option<ProtocolTemplateInfo> {
    let ir = protocol_template_ir(name).ok()?;
    let live = ir.liveness?;
    Some(ProtocolTemplateInfo {
        name: name.to_owned(),
        model_id: ir.model_id,
        description: ir.description,
        default_constants: ir
            .constants
            .into_iter()
            .map(|(k, c)| (k, c.value))
            .collect(),
        tla_spec_rel: format!("protocols/tla/{}", live.tla_module),
        tla_cfg_rel: format!("protocols/tla/{}", live.tla_config),
    })
}

pub fn list_protocol_templates() -> Vec<ProtocolTemplateInfo> {
    TEMPLATES
        .iter()
        .filter_map(|(name, _)| protocol_template_info(name))
        .collect()
}

// Only specialize the auto-discovered companion of a canonical template.
// Keep user-supplied configurations and other IR models verbatim.
pub(crate) fn bind_template_config(ir: &ProtocolIr, cfg: &str) -> Result<String, ProtocolError> {
    let Some(info) = list_protocol_templates()
        .into_iter()
        .find(|t| t.model_id == ir.model_id)
    else {
        return Ok(cfg.to_owned());
    };
    let mut canonical = protocol_template_ir(&info.name)?;
    for (name, decl) in &mut canonical.constants {
        if let Some(c) = ir.constants.get(name) {
            decl.value = c.value;
        }
    }
    if canonical != *ir {
        return Ok(cfg.to_owned());
    }
    let mut bound = cfg.to_owned();
    for (name, default) in info.default_constants {
        let value = ir.constants[&name].value;
        if value == default {
            continue;
        }
        let assignment = format!("{name} = {default}");
        let mut lines = bound.lines().map(str::to_owned).collect::<Vec<_>>();
        let mut matches = lines.iter_mut().filter(|line| line.trim() == assignment);
        let Some(line) = matches.next() else {
            return Err(ProtocolError::Tlc(format!(
                "missing template default for {name}"
            )));
        };
        if matches.next().is_some() {
            return Err(ProtocolError::Tlc(format!(
                "ambiguous template default for {name}"
            )));
        }
        *line = format!("  {name} = {value}");
        bound = lines.join("\n") + "\n";
    }
    Ok(bound)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{run_explicit_bfs, CompiledProtocol, ExplicitOptions, PackedState};
    use std::{fs, path::Path};

    #[test]
    fn sorted_registry_matches_checked_in_models_byte_for_byte() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let items = list_protocol_templates();
        assert_eq!(items.len(), 10);
        assert!(items.windows(2).all(|p| p[0].name < p[1].name));
        for (item, (name, raw)) in items.into_iter().zip(TEMPLATES) {
            assert_eq!(protocol_template_info(name), Some(item.clone()));
            let path = root
                .join("protocols/templates")
                .join(format!("{}.json", item.model_id));
            assert_eq!(fs::read(path).unwrap(), raw.as_bytes());
            assert!(root.join(&item.tla_spec_rel).is_file());
            let cfg = fs::read_to_string(root.join(&item.tla_cfg_rel)).unwrap();
            let ir = protocol_template_ir(name).unwrap();
            assert_eq!(ir.model_id, item.model_id);
            assert!(!item.description.is_empty());
            for (key, value) in item.default_constants {
                assert_eq!(ir.constants[&key].value, value);
                assert!(cfg.lines().any(|s| s.trim() == format!("{key} = {value}")));
            }
        }
        assert!(protocol_template_info("missing").is_none());
        assert!(protocol_template_ir("missing").is_err());
    }

    #[test]
    fn every_action_is_enabled_on_a_reachable_state() {
        for (name, _) in TEMPLATES {
            let mut ir = protocol_template_ir(name).unwrap();
            let run = run_explicit_bfs(&ir, None, &ExplicitOptions::default()).unwrap();
            assert!(run.violation.is_none());
            assert!(run.stats.distinct_states > 1);
            for action in &ir.actions {
                assert!(
                    run.action_enabled_counts[&action.id] > 0,
                    "{name}.{}",
                    action.id
                );
            }
            for (key, c) in ir.constants.clone() {
                let original = ir.clone();
                assert!(ir
                    .apply_const_overrides(&BTreeMap::from([(key, c.min_value - 1)]))
                    .is_err());
                assert_eq!(ir, original);
            }
        }
    }

    fn step(p: &CompiledProtocol, state: PackedState<1>, name: &str) -> Option<PackedState<1>> {
        let i = p
            .atomic_instances
            .iter()
            .position(|a| a.display_label == name)
            .unwrap();
        p.apply_instance(&state, i).unwrap()
    }

    #[test]
    fn rendering_overrides_keep_every_action_reachable() {
        for (name, key, value, states) in [
            ("async_queue_timeline_semaphore", "MaxTimeline", 4, 49),
            ("render_graph_aliasing_barrier", "MaxEpoch", 3, 484),
        ] {
            let mut ir = protocol_template_ir(name).unwrap();
            ir.apply_const_overrides(&BTreeMap::from([(key.to_owned(), value)]))
                .unwrap();
            let run = run_explicit_bfs(&ir, None, &ExplicitOptions::default()).unwrap();
            assert!(run.violation.is_none());
            assert_eq!(run.stats.distinct_states, states);
            for action in &ir.actions {
                assert!(
                    run.action_enabled_counts[&action.id] > 0,
                    "{name}.{}",
                    action.id
                );
            }
        }
    }

    #[test]
    fn alias_requires_both_layout_transition_and_a_fresh_barrier() {
        let ir = protocol_template_ir("render_graph_aliasing_barrier").unwrap();
        let p = CompiledProtocol::compile(&ir).unwrap();
        let mut state = p.build_init_states::<1>().unwrap()[0];
        for epoch in 1..=2 {
            for action in [
                "AllocateSlot(1)",
                "BeginPass(1)",
                "CompletePass(1)",
                "TransitionLayout(1)",
            ] {
                state = step(&p, state, action).unwrap();
                assert!(step(&p, state, "BeginAliasRead(1)").is_none());
                if action != "TransitionLayout(1)" {
                    assert!(step(&p, state, "IssueAliasingBarrier(1)").is_none());
                }
            }
            state = step(&p, state, "IssueAliasingBarrier(1)").unwrap();
            state = step(&p, state, "BeginAliasRead(1)").unwrap();
            assert!(step(&p, state, "BeginPass(1)").is_none());
            assert!(step(&p, state, "AllocateSlot(1)").is_none());
            assert!(step(&p, state, "AllocateSlot(2)").is_some());
            state = step(&p, state, "ReleaseSlot(1)").unwrap();
            let vars = p.layout.decode_to_json(&state).unwrap();
            assert_eq!(vars["epoch"]["1"], epoch);
            assert_eq!(vars["layout"]["1"], "free");
            assert_eq!(vars["barrierIssued"]["1"], false);
        }
        assert!(step(&p, state, "AllocateSlot(1)").is_none());
    }

    #[test]
    fn graphics_can_wait_before_signal_but_must_consume_in_order() {
        let ir = protocol_template_ir("async_queue_timeline_semaphore").unwrap();
        let p = CompiledProtocol::compile(&ir).unwrap();
        let mut state = p.build_init_states::<1>().unwrap()[0];
        assert!(step(&p, state, "RegisterGraphicsWait").is_none());
        state = step(&p, state, "SubmitCompute").unwrap();
        state = step(&p, state, "SubmitCompute").unwrap();
        assert!(step(&p, state, "SubmitCompute").is_none());
        for target in 1..=2 {
            state = step(&p, state, "RegisterGraphicsWait").unwrap();
            assert!(step(&p, state, "RegisterGraphicsWait").is_none());
            assert!(step(&p, state, "ConsumeGraphics").is_none());
            state = step(&p, state, "SignalCompute").unwrap();
            assert!(step(&p, state, "CompleteGraphics").is_none());
            state = step(&p, state, "ConsumeGraphics").unwrap();
            state = step(&p, state, "CompleteGraphics").unwrap();
            assert_eq!(
                p.layout.decode_to_json(&state).unwrap()["gfxCompleted"],
                target
            );
            assert!(step(&p, state, "SubmitCompute").is_some());
        }
        assert!(step(&p, state, "RegisterGraphicsWait").is_none());
    }

    #[test]
    fn retirement_requires_both_a_completed_deadline_and_quiescence() {
        let ir = protocol_template_ir("parallel_encoding_retirement").unwrap();
        let p = CompiledProtocol::compile(&ir).unwrap();
        let mut state = p.build_init_states::<1>().unwrap()[0];
        for action in [
            "AdvanceFrame",
            "SubmitForEncode(1)",
            "SubmitForEncode(2)",
            "BeginParallelEncode(2)",
            "BeginRetire(1)",
            "BeginRetire(2)",
        ] {
            state = step(&p, state, action).unwrap();
        }
        let json = p.layout.decode_to_json(&state).unwrap();
        assert_eq!(json["retireDeadline"]["1"], 4);
        assert_eq!(json["retireDeadline"]["2"], 4);
        assert!(step(&p, state, "SubmitForEncode(1)").is_none());
        for _ in 0..3 {
            state = step(&p, state, "AdvanceFrame").unwrap();
            state = step(&p, state, "GpuCompleteFrame").unwrap();
        }
        let quiet = step(&p, state, "FinishParallelEncode(2)").unwrap();
        assert!(step(&p, quiet, "ReclaimRetired(2)").is_none());
        state = step(&p, state, "GpuCompleteFrame").unwrap();
        assert!(step(&p, state, "ReclaimRetired(1)").is_none());
        assert!(step(&p, state, "ReclaimRetired(2)").is_none());
        state = step(&p, state, "BeginParallelEncode(1)").unwrap();
        for i in [1, 2] {
            state = step(&p, state, &format!("FinishParallelEncode({i})")).unwrap();
            state = step(&p, state, &format!("ReclaimRetired({i})")).unwrap();
        }
        assert!(p.check_safety(&state).unwrap().is_none());
    }

    #[test]
    fn duplicate_open_stutters_and_cleanup_releases_every_slot() {
        let mut ir = protocol_template_ir("session_resource_conservation").unwrap();
        let key = "MaxPendingRetirements".to_owned();
        assert!(ir
            .apply_const_overrides(&BTreeMap::from([(key, u64::MAX)]))
            .is_err());
        let p = CompiledProtocol::compile(&ir).unwrap();
        let init = p.build_init_states::<1>().unwrap()[0];
        let mut state = init;
        for action in [
            "BeginOpen",
            "AllocDepth",
            "AllocVertexBuffer",
            "FinishOpen",
            "RotateDescriptorPool",
            "RotateDescriptorPool",
        ] {
            state = step(&p, state, action).unwrap();
            assert_eq!(step(&p, state, "RejectDuplicateOpen"), Some(state));
        }
        assert!(step(&p, state, "RotateDescriptorPool").is_none());
        let lost = step(&p, state, "OnDeviceLost").unwrap();
        assert_eq!(step(&p, lost, "RecoverDeviceLost"), Some(init));
        state = step(&p, state, "BeginClose").unwrap();
        for pending in [2, 1] {
            let counts = p.layout.decode_to_json(&state).unwrap();
            assert_eq!(counts["descriptorPoolCount"], pending);
            assert!(step(&p, state, "FinishClose").is_none());
            state = step(&p, state, "DrainOneRetirement").unwrap();
        }
        assert_eq!(step(&p, state, "FinishClose"), Some(init));
    }
}
