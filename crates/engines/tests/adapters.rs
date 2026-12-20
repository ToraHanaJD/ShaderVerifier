mod support;
use std::path::Path;
use support::Tree;
use sv_engines::*;
use sv_ir::ShaderStage;

fn scan(tree: &Tree, engine: EngineKind, dir: &str) -> DumpScanResult {
    EngineRegistry::new()
        .get(engine)
        .unwrap()
        .discover_dumps(&tree.dir(dir), &Default::default())
        .unwrap()
}

#[test]
fn registry_and_contracts() {
    let registry = EngineRegistry::new();
    assert_eq!(registry.iter().count(), 5);
    for (value, kind) in [
        ("UE5", EngineKind::Unreal),
        ("unreal", EngineKind::Unreal),
        ("Unity3D", EngineKind::Unity),
        ("godot4", EngineKind::Godot),
        ("three.js", EngineKind::ThreeJs),
        ("raw", EngineKind::Generic),
    ] {
        assert_eq!(value.parse::<EngineKind>().unwrap(), kind);
        assert_eq!(registry.get(kind).unwrap().info().kind, kind);
    }
    assert!("other".parse::<EngineKind>().is_err());
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let adapter = registry.get(EngineKind::Unreal).unwrap();
    let contract = adapter.default_domain_contract_paths(&root).remove(0);
    let dc = sv_ir::parse_and_validate_domain_contract(&std::fs::read_to_string(contract).unwrap())
        .unwrap();
    assert!(dc.evaluate_canonical_witness("test").unwrap());
    assert!(!dc.all_host_verified("test"));
    let mut broken = dc;
    broken.vacuity_guard.canonical_witness.insert(
        "View_ViewSizeAndInvSize".into(),
        serde_json::json!([0, 1, 1, 1]),
    );
    assert!(!broken.evaluate_canonical_witness("test").unwrap());
}

#[test]
fn ue_dxc_companion_virtual_includes_and_real_spirv_offsets() {
    let t = Tree::new();
    let dir = "v1/Saved/ShaderDebugInfo/PCD3D_SM6/M_Rock_00000000000000aa/BasePass";
    let prelude = t.put("local/build.hlsli", "#include \"macros.hlsli\"");
    t.put("local/macros.hlsli", "#define LOCAL_PRELUDE_LOADED 1");
    t.put("generated/UniformBuffers/View.ush", "#define LOCAL_VIEW 1");
    t.put(
        "install/Engine/Shaders/Private/Inputs.ush",
        "#define BLUE 0.5",
    );
    t.put(
        &format!("{dir}/BasePassPixelShader.usf"),
        r#"#include "/Engine/Private/Inputs.ush"
#include "/Engine/Generated/UniformBuffers/View.ush"
#if !PIXELSHADER || COMPUTESHADER || !MATERIAL || !defined(LOCAL_PRELUDE_LOADED) || !LOCAL_VIEW
#error wrong macros
#endif
#line 123 "/Engine/Private/Common.ush"
float color(float uv) {return uv*BLUE;}
#line 18 "/Game/Material.ush"
float4 Draw(float2 uv:TEXCOORD0):SV_Target0 {return float4(color(uv.x),uv.y,BLUE,1.0);}"#,
    );
    t.put(
        &format!("{dir}/CompileDXC.bat"),
        r#""dxc.exe" -E Draw ^
 -T ps_6_0 -D "MATERIAL=1" "BasePassPixelShader.usf""#,
    );
    let result = scan(&t, EngineKind::Unreal, "v1");
    assert_eq!(result.entries.len(), 1);
    let e = &result.entries[0];
    assert_eq!(e.platform, "PCD3D_SM6");
    assert_eq!(e.logical_name, "M_Rock/BasePass/BasePassPixelShader");
    assert_eq!(e.entry_point, "Draw");
    assert_eq!(e.stage, ShaderStage::Ps);
    assert_eq!(e.variant_tags, ["MATERIAL=1"]);
    assert_eq!(e.source_map[0].pp_line, 7);
    assert_eq!(e.source_map[1].line, 18);
    let adapter = ue::UnrealAdapter;
    for spirv in [false, true] {
        let ctx = CompileContext {
            ue: ue::CompileOptions {
                prelude: Some(prelude.clone()),
                virtual_mounts: [("/Engine/Generated/".to_owned(), t.dir("generated"))].into(),
                ..Default::default()
            },
            workspace_root: Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."),
            engine_root: Some(t.dir("install")),
            tools: sv_ir::ResolvedToolchain::resolve(None, &Default::default()),
            out_dir: t.dir(if spirv { "spv" } else { "dxil" }),
            spirv,
        };
        let product = adapter.compile_if_needed(e, &ctx).unwrap();
        let map = product.sourcemap.unwrap();
        assert!(map.is_file());
        assert!(!ctx.out_dir.join("translation.hlsl").exists());
        if spirv {
            let module = sv_spirv_frontend::SpirvModuleView::from_file(&product.path).unwrap();
            let resolved =
                sv_spirv_frontend::SourceMapResolver::from_files(Some(&map), None, &module.sha256)
                    .unwrap();
            assert!(!resolved.mapping_broken);
            assert!(resolved
                .by_word_offset
                .values()
                .flatten()
                .any(|v| v["file"] == "/Game/Material.ush" && v["line"] == 18));
        } else {
            let module = sv_dxil_frontend::DxilModule::from_file(&product.path).unwrap();
            assert_eq!(module.entry_name, "Draw");
        }
    }
}

#[test]
fn ue_normalized_material_and_stage_pairing_does_not_drop_unmatched_entries() {
    let tree = Tree::new();
    for (v, hash) in [("v1", "deadbeef01234567"), ("v2", "0123456789ABCDEF")] {
        for stage in ["PS", "CS", "VS"] {
            tree.put(
                &format!("{v}/Saved/ShaderDebugInfo/PCD3D_SM6/M_Wood_{hash}/Type/Pass{stage}.usf"),
                &format!("void Main{stage}(){{}}"),
            );
        }
    }
    tree.put("v1/Saved/ShaderDebugInfo/PCD3D_SM6/OldPS.dxil", "");
    tree.put("v2/Saved/ShaderDebugInfo/PCD3D_SM6/NewPS.dxil", "");
    let old = scan(&tree, EngineKind::Unreal, "v1");
    let new = scan(
        &tree,
        EngineKind::Unreal,
        "v2/Saved/ShaderDebugInfo/PCD3D_SM6",
    );
    let pairs = ue::UnrealAdapter.pair_dumps(&old, &new);
    assert_eq!(pairs.len(), 5);
    let mut stages = vec![];
    for pair in &pairs {
        if let DumpComparisonPair::Matched { old, new } = pair {
            assert_eq!(old.entry_point, new.entry_point);
            stages.push(old.stage.as_str());
        }
    }
    stages.sort();
    assert_eq!(stages, ["cs", "ps", "vs"]);
    assert!(pairs
        .iter()
        .any(|p| matches!(p, DumpComparisonPair::OnlyInOld { .. })));
    assert!(pairs
        .iter()
        .any(|p| matches!(p, DumpComparisonPair::OnlyInNew { .. })));
}
#[test]
fn precompiled_and_future_engine_exports() {
    let tree = Tree::new();
    for (platform, ext) in [
        ("PCD3D_SM6", "dxil"),
        ("PCD3D_SM5", "dxbc"),
        ("SF_VULKAN_SM5", "spv"),
        ("SF_VULKAN_SM6", "spv"),
        ("SF_METAL_MAC", "metal"),
        ("GLSL_ES3_1_ANDROID", "glsl"),
    ] {
        tree.put(&format!("raw/{platform}/MainCS.{ext}"), "");
    }
    assert_eq!(scan(&tree, EngineKind::Generic, "raw").entries.len(), 6);
    assert_eq!(scan(&tree, EngineKind::Unity, "raw").entries.len(), 6);
    tree.put("raw/PCD3D_SM6/MainCS.usf", "void MainCS(){}");
    let entries = scan(&tree, EngineKind::Unreal, "raw").entries;
    assert_eq!(entries.len(), 6);
    assert!(entries.iter().all(|e| !e.platform.is_empty()));
    assert!(entries
        .iter()
        .any(|e| e.binary_path.is_some() && e.source_path.is_some()));
    tree.put(
        "unity/Temp/Compiled-Mat.shader",
        "#line 1 \"Packages/com.unity.test/Pass.hlsl\"\n#line 2 \"Assets/Test.shader\"",
    );
    let unity = scan(&tree, EngineKind::Unity, "unity");
    assert_eq!(unity.entries[0].source_map[1].file, "Assets/Test.shader");
    tree.put(
        "godot/g.gdshader",
        "#line 99 \"res://effects/water.gdshader\"",
    );
    tree.put("godot/a.spv", "");
    tree.put("godot/b.glsl", "layout(local_size_x=1) in;");
    let godot = scan(&tree, EngineKind::Godot, "godot");
    assert_eq!(godot.entries.len(), 3);
    assert!(godot
        .entries
        .iter()
        .any(|e| e.source_map.iter().any(|m| m.file.starts_with("res://"))));
    tree.put(
        "web/main.frag",
        "#line 9 \"ShaderChunk/lights_fragment_begin\"",
    );
    tree.put("web/main.vert", "void main(){}");
    tree.put("web/unused.wgsl", "");
    tree.put("web/manifest.json",r#"{"engine":"threejs","entries":[{"path":"main.frag","logical_name":"hero"},{"path":"main.vert","logical_name":"hero"}]}"#);
    let web = scan(&tree, EngineKind::ThreeJs, "web");
    assert_eq!(web.entries.len(), 2);
    assert_eq!(
        web.entries[0].source_map[0].file,
        "ShaderChunk/lights_fragment_begin"
    );
    assert_eq!(web.entries[1].stage, ShaderStage::Vs);
    tree.put(
        "web/manifest.json",
        r#"{"entries":[{"path":"../godot/a.spv"}]}"#,
    );
    assert!(threejs::ThreeJsAdapter
        .discover_dumps(&tree.dir("web"), &Default::default())
        .is_err());
}

#[test]
fn reads_metal_function_names_and_manifest_selection() {
    let t = Tree::new();
    t.put("metal/program.metal","#include <metal_stdlib>\nusing namespace metal;\nkernel void main0(device uint* o [[buffer(0)]]) { o[0] = 1u; }\n");
    let result = scan(&t, EngineKind::Generic, "metal");
    assert_eq!(result.entries[0].entry_point, "main0");
    assert_eq!(result.entries[0].stage, ShaderStage::Cs);
    t.put(
        "metal/manifest.json",
        r#"{"entries":[{"path":"program.metal","entry_point":"missing"}]}"#,
    );
    assert!(generic::GenericAdapter
        .discover_dumps(&t.dir("metal"), &Default::default())
        .is_err());
}

#[test]
fn full_adapters_have_satisfiable_finite_default_domains() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    for adapter in EngineRegistry::default().iter() {
        let info = adapter.info();
        if info.kind != EngineKind::Unity {
            assert_eq!(info.support, SupportLevel::Full);
        }
        if info.kind == EngineKind::Generic {
            continue;
        }
        let profile = root.join(info.default_profile.unwrap());
        sv_ir::load_engine_profile(profile.to_str().unwrap()).unwrap();
        let path = adapter.default_domain_contract_paths(&root).remove(0);
        let mut dc =
            sv_ir::parse_and_validate_domain_contract(&std::fs::read_to_string(path).unwrap())
                .unwrap();
        assert!(dc.evaluate_canonical_witness("test").unwrap());
        for symbol in &dc.symbols {
            assert!(dc
                .contracts
                .iter()
                .any(|c| c.expression.contains(&format!("isfinite({})", symbol.name))));
        }
        if info.kind == EngineKind::Unreal {
            for invalid in [
                serde_json::json!([65537, 1, 1, 1]),
                serde_json::json!([1, 1, 0.000001, 1]),
                serde_json::json!([1, 1, 1, 1.1]),
            ] {
                dc.vacuity_guard
                    .canonical_witness
                    .insert("View_BufferSizeAndInvSize".into(), invalid);
                assert!(!dc.evaluate_canonical_witness("test").unwrap());
            }
        }
    }
}
#[test]
fn wgsl_entries_expand_and_manifest_selects_one() {
    let t = Tree::new();
    t.put("web/m.wgsl","@compute @workgroup_size(1) fn update() {}\n@fragment fn shade()->@location(0) f32 {return 1.0;}");
    let entries = scan(&t, EngineKind::ThreeJs, "web").entries;
    assert_eq!(entries.len(), 2);
    assert_ne!(entries[0].entry_id, entries[1].entry_id);
    assert!(entries
        .iter()
        .all(|e| e.artifact_kind == ShaderArtifactKind::Wgsl));
    t.put("web/manifest.json",r#"{"schema_version":"shader_dump.v1","engine":"threejs","entries":[{"path":"m.wgsl","entry_point":"shade"}]}"#);
    let entries = scan(&t, EngineKind::ThreeJs, "web").entries;
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].stage, ShaderStage::Ps);
    assert_eq!(entries[0].entry_point, "shade");
}
#[test]
fn godot_shader_metadata_companions_and_compatibility() {
    let t = Tree::new();
    for ty in ["spatial", "canvas_item", "particles", "sky", "fog"] {
        t.put(&format!("godot/{ty}.gdshader"),&format!("/*shader_type fog;*/\nshader_type {ty};\nrender_mode unshaded, cull_disabled;\n#line 7 \"res://a.gdshader\"\n"));
        t.put(&format!("godot/{ty}.spv"), "");
    }
    t.put("godot/standalone.gdshader", "shader_type fog;");
    t.put(
        "godot/compat.glsl",
        "#version 300 es\nprecision mediump float;\nvoid main(){}",
    );
    let entries = scan(&t, EngineKind::Godot, "godot").entries;
    assert_eq!(entries.len(), 7);
    for e in entries {
        match e.artifact_kind {
            ShaderArtifactKind::Spirv => {
                assert!(e
                    .source_path
                    .unwrap()
                    .ends_with(format!("{}.gdshader", e.logical_name)));
                assert_eq!(
                    e.variant_tags,
                    [
                        format!("shader_type={}", e.logical_name),
                        "render_mode=unshaded".into(),
                        "render_mode=cull_disabled".into()
                    ]
                );
                assert_eq!(e.source_map[0].file, "res://a.gdshader");
            }
            ShaderArtifactKind::GlslSource => assert_eq!(e.logical_name, "standalone"),
            ShaderArtifactKind::Gles => assert_eq!(e.stage, ShaderStage::Ps),
            _ => panic!("unexpected format"),
        }
    }
}
#[test]
fn substrate_source_and_companion_survive_real_dxc() {
    let t = Tree::new();
    t.put(
        "install/Engine/Shaders/Private/Substrate/Test.ush",
        "#if !SUBSTRATE_ENABLED\n#error lost source macro\n#endif\n#define TEST_COLOR 1.0\n",
    );
    t.put(
        "dump/SF_WEBGPU/M/Screen.wgsl",
        "@compute @workgroup_size(1) fn update(){}",
    );
    t.put(
        "dump/WEBGPU/M/Other.wgsl",
        "@fragment fn shade()->@location(0) f32{return 1.0;}",
    );
    t.put("dump/PCD3D_SM6/X/OnePS.usf","#define SUBSTRATE_ENABLED 1\n#include \"/Engine/Private/Substrate/Test.ush\"\nfloat4 MainPS():SV_Target{return TEST_COLOR;}");
    t.put("dump/PCD3D_SM6/Y/TwoPS.usf","# include </Engine/Private/Substrate/Test.ush>\nfloat4 MainPS():SV_Target{return TEST_COLOR;}");
    t.put(
        "dump/PCD3D_SM6/Y/args.rsp",
        "-T ps_6_0 -E MainPS -DSUBSTRATE_ENABLED=1 TwoPS.usf",
    );
    let entries = scan(&t, EngineKind::Unreal, "dump").entries;
    assert_eq!(entries.len(), 4);
    for e in entries {
        let ctx = CompileContext {
            ue: Default::default(),
            workspace_root: Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."),
            engine_root: Some(t.dir("install")),
            tools: sv_ir::ResolvedToolchain::resolve(None, &Default::default()),
            out_dir: t.dir("artifacts").join(&e.entry_id),
            spirv: false,
        };
        let product = ue::UnrealAdapter.compile_if_needed(&e, &ctx).unwrap();
        if e.artifact_kind == ShaderArtifactKind::Wgsl {
            assert!(matches!(e.platform.as_str(), "SF_WEBGPU" | "WEBGPU"));
            assert_eq!(product.kind, ShaderArtifactKind::Spirv);
            assert!(e.logical_name.starts_with("M/"));
        } else {
            assert_eq!(e.variant_tags, ["SUBSTRATE_ENABLED=1"]);
            assert_eq!(product.kind, ShaderArtifactKind::Dxil);
        }
    }
}
#[test]
fn unity_keyword_pairs_and_unsupported_assembly() {
    let t = Tree::new();
    let src = include_str!("../../../examples/unity/CompiledShaders/Compiled-Water.shader");
    t.put("v1/Temp/Compiled-M.shader", src);
    t.put(
        "v2/Temp/Compiled-M.shader",
        &src.replace("FOG_ON WATER", "WATER FOG_ON"),
    );
    let a = scan(&t, EngineKind::Unity, "v1");
    let b = scan(&t, EngineKind::Unity, "v2");
    assert_eq!(a.entries.len(), 4);
    assert!(unity::UnityAdapter
        .pair_dumps(&a, &b)
        .iter()
        .all(|p| matches!(p, DumpComparisonPair::Matched { .. })));
    assert!(a
        .entries
        .iter()
        .any(|e| e.entry_point == "waterPS" && e.artifact_kind == ShaderArtifactKind::Msl));
    t.put("asm/Temp/Compiled-A.shader","SubShader {\nPass {\nKeywords: FOG\n#ifdef SHADER_API_D3D11\nps_5_0\ndcl_output o0.xyzw\n#endif\n}\n}");
    assert_eq!(
        scan(&t, EngineKind::Unity, "asm").entries[0].artifact_kind,
        ShaderArtifactKind::UnsupportedSource
    );
}
