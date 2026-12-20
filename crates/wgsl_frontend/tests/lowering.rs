use std::path::Path;
use sv_ir::{IrOp, ShaderStage};
use sv_spirv_frontend::{SpirvLowerOptions, SpirvModuleView};
use sv_wgsl_frontend::*;

const MULTI: &str = r#"
@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }
@fragment fn ps() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }
@compute @workgroup_size(2) fn cs() {}
"#;

#[test]
fn selects_exactly_one_entry_for_every_stage() {
    let path = Path::new("multi.wgsl");
    assert!(matches!(
        compile_wgsl(MULTI, path, None),
        Err(Error::Entry(_))
    ));
    assert!(matches!(
        compile_wgsl(MULTI, path, Some("absent")),
        Err(Error::Entry(_))
    ));
    let eps = entry_points(MULTI, path).unwrap();
    assert_eq!(eps.len(), 3);
    for (name, stage) in eps {
        let ir = lower_wgsl_to_core_ir(
            MULTI,
            path,
            &SpirvLowerOptions {
                unit_id: "m".into(),
                entry_name: Some(name.clone()),
                fp_mode_override: None,
            },
        )
        .unwrap();
        assert_eq!(ir.execution_model.stage, stage);
        assert_eq!(stage.as_str(), name);
        assert!(matches!(
            stage,
            ShaderStage::Cs | ShaderStage::Ps | ShaderStage::Vs
        ));
    }
}

#[test]
fn errors_keep_diagnostics_and_source_identity() {
    for src in ["\n@fragment fn bad(!", "@compute @workgroup_size(1) fn f(){ let x:u32 = false; }",
        "@group(0) @binding(0) var<uniform> a:f32;\n@group(0) @binding(0) var<uniform> b:f32;\n@fragment fn f()->@location(0) f32 {return a+b;}"] {
        let err=compile_wgsl(src,Path::new("broken.wgsl"),None).unwrap_err();
        assert!(matches!(err, Error::Invalid{..}),"{err}");
        assert!(err.to_string().contains("Pass 1"));
    }
}

#[test]
fn unguarded_write_preserves_the_index_and_has_no_extra_barrier() {
    let ir = lower_wgsl_to_core_ir(
        include_str!("../../../examples/wgsl/oob.wgsl"),
        Path::new("uncut.wgsl"),
        &SpirvLowerOptions {
            unit_id: "oob".into(),
            entry_name: None,
            fp_mode_override: None,
        },
    )
    .unwrap();
    let insts: Vec<_> = ir
        .entry_function()
        .unwrap()
        .blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .collect();
    assert_eq!(
        insts
            .iter()
            .filter(|i| matches!(i.op, IrOp::ControlBarrier { .. }))
            .count(),
        1
    );
    let store = insts
        .iter()
        .find(|i| matches!(i.op, IrOp::StoreShared { .. }))
        .unwrap();
    let loc = ir
        .provenance_by_id(store.provenance_id.as_ref().unwrap())
        .unwrap();
    assert_eq!((loc.file.as_str(), loc.line), ("uncut.wgsl", 6));
    assert!(!format!("{insts:?}").to_lowercase().contains("clamp"));
}

#[test]
fn godot_marker_preserves_line_and_spirv_word_offsets() {
    let bytes = compile_godot_compute(
        include_str!("../../../examples/godot/oob.glsl"),
        Path::new("tile.glsl"),
    )
    .unwrap();
    assert_eq!(&bytes[..4], &0x07230203u32.to_le_bytes());
    let view = SpirvModuleView::from_bytes(&bytes).unwrap();
    assert!(view
        .inst_oplines
        .iter()
        .any(|(id, (path, line, _))| path == "tile.glsl"
            && *line == 8
            && view.inst_word_offsets.contains_key(id)));
}
