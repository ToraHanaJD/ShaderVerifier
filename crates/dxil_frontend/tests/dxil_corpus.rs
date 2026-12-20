mod support;
use support::Fixture;
use sv_dxil_frontend::*;
use sv_ir::validate_core_ir;

#[test]
fn compiles_parses_lowers_and_validates_sdk_corpus() {
    for (source, entry, model) in [
        ("ViewCS.hlsl", "MainCS", "cs_6_0"),
        ("ViewCS.hlsl", "MainCS", "cs_6_6"),
        ("BasePassPS.hlsl", "MainPS", "ps_6_0"),
        ("MeshVS.hlsl", "MainVS", "vs_6_0"),
    ] {
        let artifact = Fixture::compile(source, entry, model, &[]);
        let path = &artifact.0;
        let module = DxilModule::from_file(path).unwrap();
        assert_eq!(module.shader_model, model);
        assert!(module.container.is_retail_signed);
        let func = module.entry_function().unwrap();
        assert!(!func.blocks.is_empty());
        assert!(func
            .blocks
            .iter()
            .flat_map(|b| &b.instructions)
            .any(|i| matches!(
                i.op,
                DxilOp::Call {
                    dx_op_id: Some(_),
                    ..
                }
            )));
        if model.starts_with("cs") {
            for class in ["CBV", "SRV", "UAV"] {
                assert!(
                    module.resources.iter().any(|r| r.resource_class == class),
                    "{model}: {class}"
                );
            }
        }
        let ir = lower_dxil_to_core_ir(
            &module,
            &DxilLowerOptions {
                unit_id: model.into(),
                ..Default::default()
            },
        )
        .unwrap();
        validate_core_ir(&ir).unwrap();
        let val =
            validate_with_external_dxil_dll(path, module.container.is_retail_signed, None).unwrap();
        assert!(val.pinned_sha256_matches, "{val:?}");
        assert_eq!(val.validator_status, "valid", "{val:?}");
    }
}

#[test]
fn external_validator_rejects_damaged_bytecode_even_with_signed_hint() {
    let path = std::env::temp_dir().join(format!("invalid_dxil_{}.dxil", std::process::id()));
    std::fs::write(&path, b"invalid DXIL container").unwrap();
    let result = validate_with_external_dxil_dll(&path, true, None);
    std::fs::remove_file(path).unwrap();
    let validation = result.unwrap();
    assert_eq!(validation.validator_status, "invalid");
    assert!(validation.pinned_sha256_matches);
    assert!(!validation.validator_version.is_empty());
    assert!(!validation.diagnostics.is_empty());
}
