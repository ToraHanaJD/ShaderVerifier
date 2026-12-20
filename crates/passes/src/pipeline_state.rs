//! Pass 1 pipeline and draw-state checks.
mod rectangle;
use crate::{
    capabilities::{with_baseline, Checks},
    PassError, ShaderCapabilityRequirements,
};
use serde_json::{json, Value};
use sv_ir::*;
use sv_smt::{ObligationReceipt, SolverDispatcher};

pub fn run_pipeline_state_checks(
    reqs: Option<&ShaderCapabilityRequirements>,
    pso: &PipelineStateContract,
    caps: Option<&CapabilityContract>,
    unit_id: &str,
    dispatcher: &SolverDispatcher,
) -> Result<Vec<ObligationReceipt>, PassError> {
    pso.validate()?;
    if let Some(c) = caps {
        c.validate()?;
    }
    with_baseline(unit_id, dispatcher, "pass1.pso", pso.host_verified, |c| {
        let sizes: Vec<_> = pso
            .render_targets
            .iter()
            .map(|rt| (rt.width, rt.height))
            .chain(pso.depth_stencil.iter().map(|ds| (ds.width, ds.height)))
            .collect();
        let size = sizes
            .first()
            .copied()
            .filter(|s| sizes.iter().all(|v| v == s));
        let dims = "pass1.pso.attachment_dimensions";
        if !sizes.is_empty() {
            c.check(
                dims,
                size.is_some(),
                format!("attachment dimensions {sizes:?}"),
                json!({"dimensions":sizes}),
            )?;
        } else if pso.viewport.is_some() || pso.scissor.is_some() {
            c.unresolved(dims, "no attachments for rectangle bounds");
        }
        if let Some(r) = reqs {
            let id = "pass1.pso.output_signature";
            match (r.stage, pso.stage.as_deref()) {
                (None | Some(ShaderStage::Unknown), _) | (_, None) => {
                    c.unresolved(id, "shader or pipeline stage is unknown")
                }
                (Some(s), Some(stage)) if s.as_str() != stage => {
                    c.check(
                        id,
                        false,
                        "shader and pipeline stages disagree",
                        json!({"shader_stage":s.as_str(),"pipeline_stage":stage}),
                    )?;
                }
                (Some(ShaderStage::Ps), _) => output_signature(c, r, pso)?,
                _ => {}
            }
        }
        attachment_formats(c, pso)?;
        if let Some(s) = &pso.scissor {
            rectangle::check(
                c,
                [s.x, s.y, s.width, s.height],
                s.dynamic,
                size,
                rectangle::Kind::Scissor(s.skip_draw_on_empty_intersection),
            )?;
        }
        if let Some(v) = &pso.viewport {
            rectangle::check(
                c,
                [v.x, v.y, v.width, v.height],
                v.dynamic,
                size,
                rectangle::Kind::Viewport,
            )?;
        }
        if let Some(spec) = pso.composition.as_ref().filter(|s| s.transparent_root) {
            composition(c, pso, spec)?;
        }
        Ok(())
    })
}

fn attachment_formats(c: &mut Checks<'_>, pso: &PipelineStateContract) -> Result<(), PassError> {
    for rt in &pso.render_targets {
        let info = format_info(&rt.format);
        let detail = format!("slot {} format {}", rt.slot, rt.format);
        let fields = json!({"slot":rt.slot,"format":rt.format});
        match info {
            None => c.unresolved("pass1.pso.attachment_format", format!("unknown {detail}")),
            Some(i) if i.is_depth_stencil => c.check(
                "pass1.pso.attachment_format",
                false,
                format!("depth format used as color at {detail}"),
                fields.clone(),
            )?,
            _ => {}
        }
        if let Some(space) = &rt.color_space {
            let id = "pass1.pso.color_space_mismatch";
            if let Some(i) = info {
                c.check(
                    id,
                    i.is_srgb == (space == "srgb"),
                    format!("{detail}, color space {space}"),
                    json!({"slot":rt.slot,"format":rt.format,"color_space":space}),
                )?;
            } else {
                c.unresolved(id, format!("unknown {detail}"));
            }
        }
        if rt.blend.as_ref().is_some_and(|b| b.enabled) {
            let id = "pass1.pso.blend_format_compat";
            if let Some(i) = info {
                c.check(
                    id,
                    i.blendable_by_spec,
                    format!("blending enabled at {detail}"),
                    fields,
                )?;
            } else {
                c.unresolved(id, format!("unknown {detail}"));
            }
        }
    }
    if let Some(ds) = &pso.depth_stencil {
        let id = "pass1.pso.attachment_format";
        if let Some(i) = format_info(&ds.format) {
            c.check(
                id,
                i.is_depth_stencil,
                format!("depth/stencil format {}", ds.format),
                json!({"format":ds.format}),
            )?;
        } else {
            c.unresolved(id, format!("unknown depth/stencil format {}", ds.format));
        }
    }
    Ok(())
}

fn output_signature(
    c: &mut Checks<'_>,
    r: &ShaderCapabilityRequirements,
    pso: &PipelineStateContract,
) -> Result<(), PassError> {
    use FormatNumericKind::*;
    let id = "pass1.pso.output_signature";
    if r.unresolved.contains("output_signature") {
        c.unresolved(id, "missing or ambiguous pixel shader output signature");
        return Ok(());
    }
    for rt in &pso.render_targets {
        let slot = rt.slot;
        let Some(info) = format_info(&rt.format) else {
            c.unresolved(id, format!("unknown format {} at slot {slot}", rt.format));
            continue;
        };
        let mask = rt.write_mask & ((1u8 << info.channels) - 1);
        let mut outputs = r.ps_outputs.iter().filter(|o| o.slot == slot);
        let Some(out) = outputs.next() else {
            if mask != 0 {
                c.check(
                    id,
                    false,
                    format!("enabled slot {slot} has no shader output"),
                    json!({"slot":slot,"format":rt.format,"required_mask":mask,"written_mask":0}),
                )?;
            }
            continue;
        };
        let kind = match info.numeric_kind {
            Float | Unorm | Snorm | Srgb => Float,
            k => k,
        };
        if outputs.next().is_some() || out.component_type == Unknown || out.written_mask > 15 {
            c.unresolved(id, format!("ambiguous output type or mask at slot {slot}"));
            continue;
        }
        let missing = mask & !out.written_mask;
        let ok = out.component_type == kind && missing == 0;
        let detail = format!(
            "slot {slot} {} expects {kind:?} mask {mask:#x}, shader {:?} mask {:#x}",
            rt.format, out.component_type, out.written_mask
        );
        c.check(id,ok,detail,json!({
            "slot":slot,"format":rt.format,"expected_kind":kind,"shader_kind":out.component_type,
            "required_mask":mask,"written_mask":out.written_mask,"missing_mask":missing
        }))?;
    }
    for out in &r.ps_outputs {
        if !pso.render_targets.iter().any(|rt| rt.slot == out.slot) {
            c.check(
                id,
                false,
                format!("shader output at unbound slot {}", out.slot),
                json!({"slot":out.slot,"unbound":true}),
            )?;
        }
    }
    Ok(())
}

fn composition(
    c: &mut Checks<'_>,
    pso: &PipelineStateContract,
    spec: &CompositionSpec,
) -> Result<(), PassError> {
    let id = "pass1.pso.transparent_composition";
    let path = &spec.presentation_path;
    if path == "unknown" {
        c.unresolved(id, "transparent root presentation path is unknown");
    } else if path == "direct_present"
        || (spec.require_offscreen_unpremultiply_for_transparent_root
            && path != "offscreen_unpremultiply")
    {
        c.check(
            id,
            false,
            format!("incompatible transparent root path {path}"),
            json!({"presentation_path":path}),
        )?;
    } else {
        let blend = pso
            .render_targets
            .iter()
            .find(|rt| rt.slot == 0)
            .and_then(|rt| rt.blend.as_ref())
            .filter(|b| b.enabled);
        if let Some(b) = blend {
            if let Some(src) = &b.src_color {
                let source = src.to_ascii_lowercase();
                if b.premultiplied_alpha.is_some()
                    && !matches!(source.as_str(), "one" | "src_alpha")
                {
                    c.unresolved(id, format!("unmodeled source color factor {src}"));
                    return Ok(());
                }
                if let Some(premul) = b.premultiplied_alpha {
                    if premul != (source == "one") {
                        return c.check(
                            id,
                            false,
                            "inconsistent source factor and alpha convention",
                            json!({"slot":0,"src_color":src,"premultiplied_alpha":premul}),
                        );
                    }
                }
            }
            if path == "offscreen_premultiplied"
                && (b.premultiplied_alpha == Some(false)
                    || (b.premultiplied_alpha.is_none()
                        && b.src_color
                            .as_deref()
                            .is_some_and(|s| s.eq_ignore_ascii_case("src_alpha"))))
            {
                return c.check(
                    id,
                    false,
                    "offscreen_premultiplied path contradicts non-premultiplied slot 0 blend",
                    json!({"slot":0,"presentation_path":path,"src_color":b.src_color,"premultiplied_alpha":b.premultiplied_alpha}),
                );
            }
        }
        c.check(
            id,
            true,
            format!("transparent root via {path}"),
            Value::Null,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{run_capability_checks, PsOutputSignature};
    use sv_smt::SolverConfig;

    fn solver() -> SolverDispatcher {
        SolverDispatcher::discover(SolverConfig::default())
    }

    fn state(rt: Value) -> PipelineStateContract {
        serde_json::from_value(
            json!({"schema_version":"pipeline_state.v1","pipeline_id":"ps",
        "render_targets":[rt]}),
        )
        .unwrap()
    }
    fn test_rt() -> Value {
        json!({"slot":0,"format":"RGBA8_UNORM","width":10,"height":20})
    }

    fn verdict(obs: &[ObligationReceipt]) -> Verdict {
        Verdict::combine(
            &obs.iter()
                .map(ObligationReceipt::verdict)
                .collect::<Vec<_>>(),
        )
    }

    #[test]
    fn composition_paths_and_source_factors() {
        let d = solver();
        for (path, enforce, expected) in [
            ("unknown", true, Verdict::Unknown),
            ("direct_present", false, Verdict::Violation),
            ("offscreen_premultiplied", true, Verdict::Violation),
            ("offscreen_premultiplied", false, Verdict::ConditionalProven),
            ("offscreen_unpremultiply", true, Verdict::ConditionalProven),
        ] {
            let mut p = state(test_rt());
            p.composition = Some(CompositionSpec {
                transparent_root: true,
                presentation_path: path.into(),
                require_offscreen_unpremultiply_for_transparent_root: enforce,
            });
            let obs = run_pipeline_state_checks(None, &p, None, "ps", &d).unwrap();
            assert_eq!(verdict(&obs), expected);
            assert!(obs
                .iter()
                .any(|o| o.check_id == "pass1.pso.transparent_composition"
                    && o.verdict() == expected));
        }
        for (premultiplied, src, expected) in [
            (true, "src_alpha", Verdict::Violation),
            (false, "one", Verdict::Violation),
            (true, "one", Verdict::Proven),
            (false, "src_alpha", Verdict::Proven),
        ] {
            let mut rt = test_rt();
            rt["blend"] =
                json!({"enabled":true,"src_color":src,"premultiplied_alpha":premultiplied});
            let mut p = state(rt);
            p.host_verified = true;
            p.composition = Some(
                serde_json::from_value(
                    json!({"transparent_root":true,"presentation_path":"offscreen_unpremultiply"}),
                )
                .unwrap(),
            );
            assert_eq!(
                verdict(&run_pipeline_state_checks(None, &p, None, "ps", &d).unwrap()),
                expected
            );
        }
    }

    #[test]
    fn slots_depth_and_unknowns() {
        let d = solver();
        let mut p = state(test_rt());
        let mut r = ShaderCapabilityRequirements {
            stage: Some(ShaderStage::Ps),
            ..Default::default()
        };
        let run = |p: &PipelineStateContract, r: &ShaderCapabilityRequirements| {
            verdict(&run_pipeline_state_checks(Some(r), p, None, "ps", &d).unwrap())
        };
        assert_eq!(run(&p, &r), Verdict::Violation);
        p.render_targets[0].write_mask = 0;
        assert_eq!(run(&p, &r), Verdict::ConditionalProven);
        p.render_targets[0].write_mask = 15;
        r.ps_outputs.push(PsOutputSignature {
            slot: 0,
            component_type: FormatNumericKind::Float,
            written_mask: 7,
        });
        assert_eq!(run(&p, &r), Verdict::Violation);
        p.render_targets[0].format = "R11G11B10_FLOAT".into();
        assert_eq!(run(&p, &r), Verdict::ConditionalProven);
        p.render_targets[0].format = "VENDOR_UNKNOWN".into();
        assert_eq!(run(&p, &r), Verdict::Unknown);
        p.render_targets[0].format = "RGBA8_UNORM_SRGB".into();
        p.render_targets[0].color_space = Some("linear".into());
        r.ps_outputs[0].written_mask = 15;
        assert_eq!(run(&p, &r), Verdict::Violation);
        p.render_targets[0].color_space = None;
        p.depth_stencil = Some(DepthStencilAttachment {
            width: 10,
            height: 21,
            format: "D32_FLOAT".into(),
            depth_write: true,
            depth_test: true,
        });
        assert_eq!(run(&p, &r), Verdict::Violation);
        p.render_targets.clear();
        assert_eq!(run(&p, &r), Verdict::Violation);
        p.depth_stencil = None;
        p.viewport =
            Some(serde_json::from_value(json!({"x":0,"y":0,"width":1,"height":1})).unwrap());
        assert_eq!(
            verdict(&run_pipeline_state_checks(None, &p, None, "ps", &d).unwrap()),
            Verdict::Unknown
        );
    }

    #[test]
    fn all_creation_categories_and_device_format_limits() {
        let d = solver();
        let mut caps:CapabilityContract=serde_json::from_value(json!({
        "schema_version":"capabilities.v1","profile_id":"all",
        "features":{"int64":true,"wave_ops":false},
        "formats":{"R32_UINT":{"storage_write":true,"storage_read":true},
            "RGBA8_UNORM":{"renderable":true,"sampleable":true,"blendable":true},"D16_UNORM":{"depth_stencil":true}},
        "creation_whitelist":{
            "features":["int64"],"render_target_formats":["rgba8_unorm"],"sampled_formats":["RGBA8_UNORM"],
            "storage_read_formats":["R32_UINT"],"storage_write_formats":["R32_UINT"],
            "depth_stencil_formats":["D16_UNORM"],"blendable_formats":["RGBA8_UNORM"]
        }
    })).unwrap();
        let obs = run_capability_checks(None, &caps, None, "policy", &d).unwrap();
        assert_eq!(obs.len(), 7);
        assert!(obs
            .iter()
            .all(|o| o.verdict() == Verdict::Proven && o.query_sha256.is_some()));
        let mut r = ShaderCapabilityRequirements {
            required_formats: vec![("r32_uint".into(), "storage_write".into())],
            ..Default::default()
        };
        let run = |r: &ShaderCapabilityRequirements, c: &CapabilityContract| {
            verdict(&run_capability_checks(Some(r), c, None, "ps", &d).unwrap())
        };
        assert_eq!(run(&r, &caps), Verdict::Proven);
        r.required_formats[0].1 = "sampled".into();
        assert_eq!(run(&r, &caps), Verdict::Violation);
        r.required_formats[0].0 = "BGRA8_UNORM".into();
        assert_eq!(run(&r, &caps), Verdict::Unknown);
        caps.closed_format_set = true;
        assert_eq!(run(&r, &caps), Verdict::Violation);
        r.required_formats.clear();
        caps.max_shared_memory_bytes = Some(16);
        r.shared_memory_bytes = Some(17);
        assert_eq!(run(&r, &caps), Verdict::Violation);
        r.shared_memory_bytes = None;
        r.unresolved.insert("shared_memory_bytes");
        assert_eq!(run(&r, &caps), Verdict::Unknown);
    }

    #[test]
    fn guard_audit_regressions() {
        let d = solver();
        // 1. Non-PS shader against PS pipeline state must be a stage mismatch violation.
        let p = state(test_rt());
        let cs_req = ShaderCapabilityRequirements {
            stage: Some(ShaderStage::Cs),
            ..Default::default()
        };
        let obs = run_pipeline_state_checks(Some(&cs_req), &p, None, "cs_vs_ps", &d).unwrap();
        assert!(obs.iter().any(
            |o| o.check_id == "pass1.pso.output_signature" && o.verdict() == Verdict::Violation
        ));

        // 2. High write_mask bits above a 1-channel RT have effective mask == 0 (no false violation).
        let mut p1 =
            state(json!({"slot":0,"format":"R32_FLOAT","width":4,"height":4,"write_mask":8}));
        let ps_req = ShaderCapabilityRequirements {
            stage: Some(ShaderStage::Ps),
            ..Default::default()
        };
        let obs1 = run_pipeline_state_checks(Some(&ps_req), &p1, None, "r32_mask8", &d).unwrap();
        assert_eq!(verdict(&obs1), Verdict::ConditionalProven);

        // 3. offscreen_premultiplied must reject non-premultiplied RT0 blend.
        p1.render_targets[0] =
            serde_json::from_value(json!({"slot":0,"format":"RGBA8_UNORM","width":4,"height":4,
                "blend":{"enabled":true,"src_color":"src_alpha","premultiplied_alpha":false}}))
            .unwrap();
        p1.composition = Some(CompositionSpec {
            transparent_root: true,
            presentation_path: "offscreen_premultiplied".into(),
            require_offscreen_unpremultiply_for_transparent_root: false,
        });
        let obs2 = run_pipeline_state_checks(None, &p1, None, "premul_mismatch", &d).unwrap();
        assert!(obs2
            .iter()
            .any(|o| o.check_id == "pass1.pso.transparent_composition"
                && o.verdict() == Verdict::Violation));

        // 4. Explicit false on a custom format in capabilities.v1 must be VIOLATION, not UNKNOWN.
        let caps: CapabilityContract = serde_json::from_value(json!({
            "schema_version": "capabilities.v1",
            "profile_id": "custom",
            "formats": { "VENDOR_CUSTOM_FMT": { "renderable": false } }
        }))
        .unwrap();
        let req = ShaderCapabilityRequirements {
            required_formats: vec![("VENDOR_CUSTOM_FMT".into(), "render_target".into())],
            ..Default::default()
        };
        let obs3 = run_capability_checks(Some(&req), &caps, None, "vendor_false", &d).unwrap();
        assert!(
            obs3.iter()
                .any(|o| o.check_id == "pass1.cap.format_support"
                    && o.verdict() == Verdict::Violation)
        );
    }
}
