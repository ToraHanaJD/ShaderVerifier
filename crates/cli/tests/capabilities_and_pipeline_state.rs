//! Exercise real shader inputs, receipt aggregation and portable query exports.
#[path = "../../engines/tests/support/mod.rs"]
mod support;

use serde_json::{json, Value};
use std::{fs, path::PathBuf, process::Command};
use support::Tree;
use sv_ir::{ResolvedToolchain, ToolOverrides};
use sv_smt::validate_portable_smt2;

fn dxc(t: &Tree, model: &str, src: &str, flags: &[&str]) -> Value {
    let tool = ResolvedToolchain::resolve(None, &ToolOverrides::default())
        .dxc_bin
        .unwrap();
    t.put("input.hlsl", src);
    let out = Command::new(tool)
        .current_dir(&t.0)
        .args([
            "-T",
            model,
            "-E",
            "main",
            "-O3",
            "-Fo",
            "input.dxil",
            "input.hlsl",
        ])
        .args(flags)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let result = cli(t)
        .args(["contract-template", "--dxil", "input.dxil"])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    serde_json::from_slice(&result.stdout).unwrap()
}
fn cli(t: &Tree) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_shader-verifier"));
    cmd.current_dir(&t.0);
    cmd
}
fn queries(t: &Tree) -> PathBuf {
    if let Some(dir) = std::env::var_os("SV_PIPELINE_EXPORT_DIR") {
        return PathBuf::from(dir).join(std::thread::current().name().unwrap_or("cli"));
    }
    t.dir("queries")
}
fn run(t: &Tree, args: &[&str], code: i32) -> Value {
    let out = cli(t)
        .args(args)
        .args([
            "--receipt-out",
            "receipt.json",
            "--deterministic",
            "--export-smt-dir",
        ])
        .arg(queries(t))
        .output()
        .unwrap();
    assert_eq!(
        out.status.code(),
        Some(code),
        "{args:?} {} {} {:?}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
        fs::read_to_string(t.dir("receipt.json"))
    );
    if code == 3 {
        return Value::Null;
    }
    let doc: Value = serde_json::from_slice(&fs::read(t.dir("receipt.json")).unwrap()).unwrap();
    assert_eq!(doc["schema_version"], "evidence_receipt.v1");
    assert_eq!(doc["inputs"]["vacuity_checked"], true);
    assert_eq!(doc["engine"]["name"], "shader-verifier");
    assert!(doc["smt_queries_dispatched"].as_u64().unwrap() > 0);
    doc
}
fn ob<'a>(doc: &'a Value, id: &str) -> &'a Value {
    doc["obligations"]
        .as_array()
        .unwrap()
        .iter()
        .find(|o| o["check_id"] == id)
        .unwrap()
}
fn pipeline(t: &Tree, rt: Value) {
    t.put("p.json",&json!({"schema_version":"pipeline_state.v1","pipeline_id":"fragment","render_targets":[rt]}).to_string());
}
fn caps(t: &Tree, extra: Value) {
    let mut profile = json!({"schema_version":"capabilities.v1","profile_id":"test"});
    profile
        .as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    t.put("c.json", &profile.to_string());
}
const CAP: &[&str] = &["verify-pipeline", "--capabilities", "c.json"];
const DXIL: &[&str] = &[
    "verify-pipeline",
    "--capabilities",
    "c.json",
    "--dxil",
    "input.dxil",
];

#[test]
fn dxc_reflection_and_device_limits() {
    let t = Tree::new();
    let doc = dxc(
        &t,
        "cs_6_6",
        r#"
        RWByteAddressBuffer dst:register(u0);
        [WaveSize(32)] [numthreads(32,2,1)]
        void main(uint t:SV_GroupIndex) {dst.Store(t*4,WaveActiveSum(t));}
    "#,
        &[],
    );
    assert_eq!(doc["schema_version"], "host_requirements.v1");
    assert_eq!(doc["stage"], "cs");
    assert_eq!(doc["wave_size"], 32);
    assert_eq!(doc["required_features"], json!(["wave_ops"]));
    let mut module = sv_dxil_frontend::DxilModule::from_file(&t.dir("input.dxil")).unwrap();
    use sv_dxil_frontend::LlvmType;
    module.types.extend([
        LlvmType::Half,
        LlvmType::Int(16),
        LlvmType::Int(64),
        LlvmType::Double,
    ]);
    assert_eq!(
        module.host_requirements(None)["required_features"],
        json!(["wave_ops"])
    );
    caps(
        &t,
        json!({"max_shader_model":"6.6","supported_stages":["cs"],"wave_sizes":[32],"max_workgroup_invocations":64,"features":{"wave_ops":true}}),
    );
    assert_eq!(run(&t, DXIL, 0)["verdict"], "PROVEN");
    caps(
        &t,
        json!({"max_shader_model":"6.5","supported_stages":["ps"],"wave_sizes":[64],"max_workgroup_invocations":63,"features":{"wave_ops":false}}),
    );
    let bad = run(&t, DXIL, 1);
    for check in [
        "stage",
        "shader_model",
        "wave_size",
        "workgroup_limits",
        "features",
    ] {
        assert_eq!(
            ob(&bad, &format!("pass1.cap.{check}"))["verdict"],
            "VIOLATION"
        );
    }
    for (closed, exit, verdict) in [(false, 2, "UNKNOWN"), (true, 1, "VIOLATION")] {
        caps(&t, json!({"wave_sizes":[32],"closed_feature_set":closed}));
        assert_eq!(
            ob(&run(&t, DXIL, exit), "pass1.cap.features")["verdict"],
            verdict
        );
    }
    let half = dxc(
        &t,
        "ps_6_2",
        "float4 main(float x:TEXCOORD):SV_Target {float16_t a=(float16_t)x; return a*a;}",
        &["-enable-16bit-types"],
    );
    assert_eq!(half["required_features"], json!(["native_16bit_types"]));
    let wide=dxc(&t,"ps_6_6","float4 main(float x:TEXCOORD):SV_Target {return (float)((double)x*(double)x + (double)((uint64_t)x*(uint64_t)x));}",&[]);
    assert_eq!(wide["required_features"], json!(["float64", "int64"]));
    let bindless = dxc(
        &t,
        "ps_6_6",
        r#"
        float4 main(float2 uv:TEXCOORD):SV_Target2 {
            Texture2D<float4> tex=ResourceDescriptorHeap[NonUniformResourceIndex((uint)uv.x)];
            SamplerState s=SamplerDescriptorHeap[0];
            return tex.SampleLevel(s,uv,0);
        }"#,
        &[],
    );
    assert_eq!(
        bindless["required_features"],
        json!([
            "bindless_resource_heap",
            "bindless_sampler_heap",
            "non_uniform_resource_index"
        ])
    );
    assert_eq!(
        bindless["output_signatures"][0],
        json!({"semantic_name":"SV_Target","semantic_index":2,"mask":15,"component_type":3,"channel_count":4})
    );
    assert_eq!(bindless["heap_sites"].as_array().unwrap().len(), 2);
}

#[test]
fn storage_access_survives_wgsl_lowering() {
    let t = Tree::new();
    t.put(
        "storage.wgsl",
        r#"
        @group(0) @binding(0) var image: texture_storage_2d<rgba8unorm, write>;
        @compute @workgroup_size(8) fn main() {
            textureStore(image, vec2<i32>(0), vec4<f32>(0.0));
        }"#,
    );
    caps(
        &t,
        json!({"formats":{"RGBA8_UNORM":{"storage_read":true,"storage_write":false}}}),
    );
    let r = run(
        &t,
        &[
            "verify-pipeline",
            "--capabilities",
            "c.json",
            "--wgsl",
            "storage.wgsl",
        ],
        1,
    );
    assert_eq!(
        ob(&r, "pass1.cap.format_support")["counterexample"]["unsupported"],
        json!([{"format":"RGBA8_UNORM","usage":"storage_write"}])
    );
}

#[test]
fn finite_policy_both_directions_and_empty_universe() {
    let t = Tree::new();
    run(&t, &["verify-pipeline"], 3);
    t.put(
        "c.json",
        r#"{"schema_version":"capabilities.v1","profile_id":"x","formats":{"a":{},"A":{}}}"#,
    );
    run(&t, CAP, 3);
    for (declared, accepted, code) in [
        (true, false, 1),
        (false, true, 1),
        (true, true, 0),
        (false, false, 0),
    ] {
        let allowed = if accepted {
            vec!["r11g11b10_float"]
        } else {
            vec![]
        };
        caps(
            &t,
            json!({"formats":{"R11G11B10_FLOAT":{"renderable":declared}},"creation_whitelist":{"render_target_formats":allowed,"features":[]}}),
        );
        let result = run(&t, CAP, code);
        let item = ob(&result, "pass1.cap.whitelist_equivalence");
        assert_eq!(item["query_sha256"].as_str().unwrap().len(), 64);
        if code == 1 {
            let cx = &item["counterexample"];
            assert_eq!(cx["category"], "render_target_formats");
            assert_eq!(
                cx["declared_but_rejected"],
                if declared {
                    json!(["R11G11B10_FLOAT"])
                } else {
                    json!([])
                }
            );
            assert_eq!(
                cx["accepted_but_undeclared"],
                if declared {
                    json!([])
                } else {
                    json!(["R11G11B10_FLOAT"])
                }
            );
        } else {
            assert_eq!(item["verdict"], "PROVEN");
        }
    }
    let mut count = 0;
    for file in fs::read_dir(queries(&t)).unwrap() {
        let path = file.unwrap().path();
        if path.extension().is_none_or(|s| s != "smt2") {
            continue;
        }
        let text = fs::read_to_string(path).unwrap();
        assert!(validate_portable_smt2(&text).is_empty());
        assert!(text.contains("(set-logic QF_BV)"));
        if text.contains("pass1.cap.whitelist_equivalence") {
            assert!(text.contains("(assert (not (= #b"));
            count += 1;
        }
    }
    assert!(count >= 5);
}

#[test]
fn shader_format_and_write_mask_all_frontends() {
    let t = Tree::new();
    for n in [3, 4] {
        let src = format!(
            "@fragment fn main() -> @location(2) vec{n}<f32> {{ return vec{n}<f32>(1.0); }}"
        );
        let path = t.put("input.wgsl", &src);
        fs::write(
            t.dir("input.spv"),
            sv_wgsl_frontend::compile_wgsl(&src, &path, Some("main")).unwrap(),
        )
        .unwrap();
        let doc = dxc(
            &t,
            "ps_6_6",
            &format!("float{n} main():SV_Target2 {{return 1;}}"),
            &[],
        );
        assert_eq!(doc["output_signatures"][0]["channel_count"], n);
        assert_eq!(doc["required_features"], json!([]));
        for (flag, path) in [
            ("--wgsl", "input.wgsl"),
            ("--spv", "input.spv"),
            ("--dxil", "input.dxil"),
        ] {
            let args = [
                "verify-pipeline",
                flag,
                path,
                "--entry",
                "main",
                "--pipeline-state",
                "p.json",
                "--sarif-out",
                "f.sarif",
                "--md-out",
                "f.md",
            ];
            pipeline(
                &t,
                json!({"slot":2,"format":"RGBA8_UNORM","width":5,"height":5}),
            );
            let r = run(&t, &args, if n == 3 { 1 } else { 0 });
            let sig = ob(&r, "pass1.pso.output_signature");
            if n == 3 {
                assert_eq!(sig["counterexample"]["missing_mask"], 8);
                pipeline(
                    &t,
                    json!({"slot":2,"format":"RGBA8_UNORM","width":5,"height":5,"write_mask":7}),
                );
                run(&t, &args, 0);
            } else {
                assert_eq!(sig["verdict"], "CONDITIONAL_PROVEN");
                pipeline(
                    &t,
                    json!({"slot":2,"format":"R32_UINT","color_space":"srgb","blend":{"enabled":true},"width":5,"height":5}),
                );
                let bad = run(&t, &args, 1);
                let cx = &ob(&bad, "pass1.pso.output_signature")["counterexample"];
                assert_eq!(cx["slot"], 2);
                assert_eq!(cx["shader_kind"], "float");
                assert_eq!(cx["expected_kind"], "uint");
                for check in ["color_space_mismatch", "blend_format_compat"] {
                    assert_eq!(
                        ob(&bad, &format!("pass1.pso.{check}"))["verdict"],
                        "VIOLATION"
                    );
                }
                let sarif: Value =
                    serde_json::from_slice(&fs::read(t.dir("f.sarif")).unwrap()).unwrap();
                assert_eq!(sarif["version"], "2.1.0");
                assert_eq!(sarif["runs"][0]["results"].as_array().unwrap().len(), 3);
                assert!(fs::read_to_string(t.dir("f.md"))
                    .unwrap()
                    .contains("pass1.pso.output_signature"));
            }
        }
    }
    caps(
        &t,
        json!({"formats":{"R32_UINT":{"renderable":true,"blendable":false}}}),
    );
    for (cmd, flag, path) in [
        ("verify-wgsl", "--wgsl", "input.wgsl"),
        ("verify-spirv", "--spv", "input.spv"),
        ("verify-ir", "--ir", "fragment.json"),
        ("verify-dxil", "--dxil", "input.dxil"),
    ] {
        let mut args = vec![
            cmd,
            flag,
            path,
            "--passes",
            "pass1",
            "--capabilities",
            "c.json",
            "--pipeline-state",
            "p.json",
        ];
        if flag == "--wgsl" {
            args.extend(["--dump-ir-out", "fragment.json"]);
        }
        let receipt = run(&t, &args, 1);
        for key in ["capabilities_sha256", "pipeline_state_sha256"] {
            assert_eq!(
                receipt["inputs"]["extra_artifacts"][key]
                    .as_str()
                    .unwrap()
                    .len(),
                64
            );
        }
        assert_eq!(
            ob(&receipt, "pass1.pso.output_signature")["verdict"],
            "VIOLATION"
        );
        assert_eq!(
            ob(&receipt, "pass1.cap.format_support")["verdict"],
            "VIOLATION"
        );
    }
}

#[test]
fn numeric_families_mrt_and_builtin_depth() {
    let t = Tree::new();
    t.put(
        "input.wgsl",
        r#"
        struct Targets {
            @location(0) color: vec4<f32>,
            @location(3) id: u32,
            @location(5) code: i32,
            @builtin(frag_depth) depth: f32,
        }
        @fragment fn main() -> Targets {
            return Targets(vec4<f32>(1.0), 1u, -1, 0.5);
        }
    "#,
    );
    let mut state = json!({"schema_version":"pipeline_state.v1","pipeline_id":"mrt","host_verified":true,
        "render_targets":[
            {"slot":0,"format":"BGRA8_UNORM_SRGB","color_space":"srgb","width":16,"height":16},
            {"slot":3,"format":"R32_UINT","width":16,"height":16},
            {"slot":5,"format":"R32_SINT","width":16,"height":16}
        ],"depth_stencil":{"format":"D32_FLOAT","width":16,"height":16,"depth_write":true,"depth_test":true},
        "scissor":{"x":0,"y":0,"width":0,"height":0,"skip_draw_on_empty_intersection":true}
    });
    let args = [
        "verify-pipeline",
        "--wgsl",
        "input.wgsl",
        "--pipeline-state",
        "p.json",
    ];
    t.put("p.json", &state.to_string());
    assert_eq!(run(&t, &args, 0)["verdict"], "PROVEN");
    state["render_targets"][2]["format"] = json!("R32_UINT");
    t.put("p.json", &state.to_string());
    let r = run(&t, &args, 1);
    assert!(r["obligations"]
        .as_array()
        .unwrap()
        .iter()
        .any(|o| o["counterexample"]["slot"] == 5 && o["counterexample"]["shader_kind"] == "sint"));
}
#[test]
fn signed_domains_vacuity_and_empty_guard() {
    let t = Tree::new();
    let check = |rect: Value, key: &str, exit| {
        let mut p = json!({"schema_version":"pipeline_state.v1","pipeline_id":"rect",
            "render_targets":[{"slot":0,"format":"BGRA8UNORM","width":10,"height":8}]});
        p[key] = rect;
        t.put("state.json", &p.to_string());
        run(
            &t,
            &["verify-pipeline", "--pipeline-state", "state.json"],
            exit,
        )
    };
    for key in ["viewport", "scissor"] {
        let id = format!("pass1.pso.{key}_bounds");
        let r = check(
            json!({"x":{"min":1,"max":5},"y":0,"width":5,"height":8}),
            key,
            0,
        );
        assert_eq!(ob(&r, &id)["verdict"], "CONDITIONAL_PROVEN");
        let r = check(
            json!({"x":{"min":1,"max":6},"y":0,"width":5,"height":8}),
            key,
            1,
        );
        assert_eq!(
            ob(&r, &id)["counterexample"],
            json!({"x":6,"y":0,"w":5,"h":8})
        );
        let r = check(
            json!({"x":i64::MAX,"y":0,"width":i64::MAX,"height":8}),
            key,
            1,
        );
        assert_eq!(ob(&r, &id)["counterexample"]["w"], i64::MAX);
        let r = check(json!({"x":-1,"y":0,"width":2,"height":8}), key, 1);
        assert_eq!(ob(&r, &id)["counterexample"]["x"], -1);
        let r = check(
            json!({"x":{"min":i64::MAX,"max":i64::MIN},"y":0,"width":1,"height":1}),
            key,
            2,
        );
        assert_eq!(r["verdict"], "UNKNOWN");
        assert_eq!(r["inputs"]["vacuity_sat"], false);
        assert_eq!(ob(&r, &format!("{id}.vacuity"))["verdict"], "UNKNOWN");
        let r = check(json!({"dynamic":true,"x":0,"y":0,"width":1}), key, 2);
        assert_eq!(ob(&r, &id)["verdict"], "UNKNOWN");
    }
    let id = "pass1.pso.scissor_empty_intersection_skip";
    for (guard, exit, verdict) in [
        (None, 2, "UNKNOWN"),
        (Some(false), 1, "VIOLATION"),
        (Some(true), 0, "CONDITIONAL_PROVEN"),
    ] {
        let mut rect = json!({"x":0,"y":0,"width":{"min":0,"max":8},"height":1});
        if let Some(skip) = guard {
            rect["skip_draw_on_empty_intersection"] = json!(skip);
        }
        let r = check(rect, "scissor", exit);
        let empty = ob(&r, id);
        assert_eq!(empty["verdict"], verdict);
        if exit == 1 {
            assert_eq!(empty["counterexample"]["w"], 0);
        }
    }
    check(
        json!({"x":i64::MIN,"y":0,"width":i64::MAX,"height":2,"skip_draw_on_empty_intersection":true}),
        "scissor",
        0,
    );
    check(
        json!({"x":-2,"y":0,"width":3,"height":1,"skip_draw_on_empty_intersection":true}),
        "scissor",
        1,
    );
    check(json!({"x":0,"y":0,"width":0,"height":1}), "viewport", 1);
}
