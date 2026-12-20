#[path = "../../engines/tests/support/mod.rs"]
mod support;
use serde_json::Value;
use std::{fs, path::Path, process::Command};
use support::Tree;

const SAFE: &str = include_str!("../../../examples/wgsl/safe.wgsl");
const FRAGMENT: &str = include_str!("../../../examples/wgsl/fragment.wgsl");
const OOB: &str = include_str!("../../../examples/wgsl/oob.wgsl");

fn run(t: &Tree, args: &[&str], code: i32) {
    let out = Command::new(env!("CARGO_BIN_EXE_shader-verifier"))
        .current_dir(&t.0)
        .args(args)
        .output()
        .unwrap();
    assert_eq!(
        out.status.code(),
        Some(code),
        "{args:?}\n{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}
fn read(path: impl AsRef<Path>) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

#[test]
fn native_wgsl_cli_options_and_pass1_diagnostics() {
    let t = Tree::new();
    t.put("source.wgsl", &format!("{FRAGMENT}\n{SAFE}"));
    run(&t, &["verify-wgsl", "--wgsl", "source.wgsl"], 3);
    run(
        &t,
        &[
            "verify-wgsl",
            "--wgsl",
            "source.wgsl",
            "--entry",
            "exchange",
            "--dump-ir-out",
            "ir.json",
            "--enable-symmetry",
            "--enable-sep-heap",
            "--passes",
            "pass1,pass2,pass3",
        ],
        0,
    );
    let r = read(t.dir("receipt.json"));
    assert_eq!(r["verdict"], "PROVEN");
    assert_eq!(r["engine_flags"]["enable_symmetry"], true);
    assert_eq!(
        read(t.dir("ir.json"))["execution_model"]["entry_point"],
        "exchange"
    );
    t.put(
        "bad.wgsl",
        "@compute @workgroup_size(1) fn broken(){\n  let x:u32 = false;\n}",
    );
    run(
        &t,
        &[
            "verify-wgsl",
            "--wgsl",
            "bad.wgsl",
            "--receipt-out",
            "invalid.json",
        ],
        1,
    );
    let invalid = read(t.dir("invalid.json"));
    assert_eq!(
        invalid["obligations"][0]["check_id"],
        "pass1.wgsl.validation"
    );
    assert_eq!(invalid["obligations"][0]["provenance"][0]["line"], 2);
}

#[test]
fn wgsl_compare_full_vector_and_compute() {
    let t = Tree::new();
    t.put("left.wgsl", FRAGMENT);
    t.put("right.wgsl", FRAGMENT);
    let args = [
        "verify-wgsl",
        "--wgsl",
        "left.wgsl",
        "--compare-wgsl",
        "right.wgsl",
        "--cbv-mode",
        "equal-input",
        "--nan-rule",
        "canonical_equal",
        "--inf-rule",
        "exact_sign",
        "--receipt-out",
        "pair.json",
    ];
    run(&t, &args, 0);
    assert_eq!(read(t.dir("pair.json"))["verdict"], "PROVEN");
    t.put("right.wgsl", &FRAGMENT.replace("0.25", "0.5"));
    run(&t, &args, 1);
    let doc = read(t.dir("pair.json"));
    let ob = &doc["obligations"].as_array().unwrap().last().unwrap();
    assert_eq!(ob["provenance"][0]["line"], 3);
    assert_eq!(ob["provenance"][0]["file"], "right.wgsl");
    assert_eq!(ob["counterexample"]["old_value"], 0.25);
    assert_eq!(ob["counterexample"]["new_value"], 0.5);
    t.put("left.wgsl", SAFE);
    t.put("right.wgsl", SAFE);
    run(&t, &args, 0);
    assert_eq!(read(t.dir("pair.json"))["verdict"], "PROVEN");
}

#[test]
fn threejs_reports_reference_chunk_and_both_witnesses() {
    let t = Tree::new();
    t.put("web/part.frag","#version 300 es\nprecision highp float;\nout vec4 c;\nuniform float x;\n#line 21 \"ShaderChunk/lighting.frag\"\nvoid main(){\n c=vec4(1.0/x);\n}");
    t.put(
        "web/tsl.wgsl",
        include_str!("../../../examples/wgsl/race.wgsl"),
    );
    t.put("web/manifest.json",r#"{"schema_version":"shader_dump.v1","engine":"threejs","entries":[{"path":"part.frag","stage":"ps"},{"path":"tsl.wgsl","entry_point":"exchange"}]}"#);
    run(
        &t,
        &[
            "verify-engine",
            "--engine",
            "threejs",
            "--dump-dir",
            "web",
            "--sarif-out",
            "ci/out.sarif",
            "--md-out",
            "ci/out.md",
            "--jobs",
            "2",
        ],
        1,
    );
    let log = read(t.dir("ci/out.sarif"));
    let r = &log["runs"][0];
    assert_eq!(log["version"], "2.1.0");
    assert_eq!(r["tool"]["driver"]["version"], env!("CARGO_PKG_VERSION"));
    let results = r["results"].as_array().unwrap();
    assert_eq!(results.len(), 2);
    for result in results {
        assert_eq!(result["level"], "error");
        let i = result["ruleIndex"].as_u64().unwrap() as usize;
        assert_eq!(r["tool"]["driver"]["rules"][i]["id"], result["ruleId"]);
        assert!(result["message"]["text"]
            .as_str()
            .unwrap()
            .contains("Counterexample"));
    }
    let p = &results[0]["locations"][0]["physicalLocation"];
    assert_eq!(p["artifactLocation"]["uri"], "ShaderChunk/lighting.frag");
    assert_eq!(p["region"]["startLine"], 22);
    assert_eq!(
        results[1]["relatedLocations"][0]["physicalLocation"]["region"]["startLine"],
        7
    );
    let md = fs::read_to_string(t.dir("ci/out.md")).unwrap();
    assert!(md.contains("ShaderChunk/lighting.frag:22") && md.contains("tid_x_a"));
}

#[test]
fn shader_defaults_bind_actual_wgsl_vector_components() {
    let t = Tree::new();
    t.put("web/size.wgsl","@group(1) @binding(3) var<uniform> resolution:vec2<f32>;\n@fragment fn f()->@location(0) f32{return 1.0 / resolution.y;}");
    run(
        &t,
        &[
            "verify-engine",
            "--engine",
            "threejs",
            "--dump-dir",
            "web",
            "--md-out",
            "all.md",
            "--sarif-out",
            "all.sarif",
        ],
        0,
    );
    let doc = read(t.dir("sv-results/summary.json"));
    assert_eq!(
        doc["jobs"][0]["artifact"]["uniform_bindings"]["resolution.y"],
        "ubo_s1_b3_0_c1"
    );
    assert_eq!(doc["jobs"][0]["verdict"], "CONDITIONAL_PROVEN");
    assert_eq!(
        read(t.dir("all.sarif"))["runs"][0]["results"],
        serde_json::json!([])
    );
    assert!(fs::read_to_string(t.dir("all.md"))
        .unwrap()
        .contains("No findings."));
    run(&t, &["verify-wgsl", "--wgsl", "web/size.wgsl"], 1);
}
#[test]
fn godot_compute_maps_res_and_sorts_warnings_after_violations() {
    let t = Tree::new();
    t.put("dump/a.gdshader", "shader_type spatial;");
    t.put(
        "dump/tile.glsl",
        &include_str!("../../../examples/godot/oob.glsl").replace(
            "    tile[i + 1u]",
            "#line 37 \"res://tiles.glsl\"\n    tile[i + 1u]",
        ),
    );
    run(
        &t,
        &[
            "verify-engine",
            "--engine",
            "godot",
            "--dump-dir",
            "dump",
            "--sarif-out",
            "g.sarif",
            "--md-out",
            "g.md",
        ],
        2,
    );
    let log = read(t.dir("g.sarif"));
    let results = &log["runs"][0]["results"];
    assert_eq!(
        results[0]["locations"][0]["physicalLocation"]["artifactLocation"]["uri"],
        "res://tiles.glsl"
    );
    assert_eq!(
        results[0]["locations"][0]["physicalLocation"]["region"]["startLine"],
        37
    );
    assert_eq!(results[1]["level"], "warning");
    let md = fs::read_to_string(t.dir("g.md")).unwrap();
    assert!(md.find("**VIOLATION**").unwrap() < md.find("**TOOL_ERROR**").unwrap());
    assert!(md.contains("exported .spv or GLES3"));
}

#[test]
fn unity_runs_compiled_gles_metal_hlsl_and_rejects_asm() {
    let t = Tree::new();
    t.put(
        "unity/Temp/Compiled-Water.shader",
        include_str!("../../../examples/unity/CompiledShaders/Compiled-Water.shader"),
    );
    t.put("unity/Temp/Compiled-Fog.shader","SubShader {\nPass {\nKeywords: HDR\n#ifdef SHADER_API_D3D11\n#pragma fragment Pixel\nfloat4 Pixel():SV_Target\n{\nreturn 1.0;\n}\n#endif\n}\n}");
    t.put("unity/Temp/Compiled-Compute.shader", &format!("SubShader {{\nPass {{\nKeywords: SIMPLE\n#if defined(SHADER_API_VULKAN) && defined(COMPUTE)\n{}\n#endif\n}}\n}}\n",include_str!("../../../examples/godot/safe.glsl").replace("#[compute]","")));
    let args = ["verify-engine", "--engine", "unity", "--dump-dir", "unity"];
    run(&t, &args, 0);
    let d = read(t.dir("sv-results/summary.json"));
    assert_eq!(d["total_jobs"], 6);
    for j in d["jobs"].as_array().unwrap() {
        assert!(Path::new(j["artifact"]["path"].as_str().unwrap()).is_file());
        assert!(Path::new(j["receipt"].as_str().unwrap()).is_file());
    }
    t.put(
        "unity/Temp/Compiled-ASM.shader",
        "Pass {\nps_5_0\ndcl_output o0.xyzw\n}",
    );
    run(&t, &args, 2);
    assert!(read(t.dir("sv-results/summary.json"))["jobs"][0]["error"]
        .as_str()
        .unwrap()
        .contains("disassembly"));
}
#[test]
fn ue_webgpu_and_comparison_aliases_have_ci_outputs() {
    let t = Tree::new();
    t.put("left/SF_WEBGPU/Screen.wgsl", FRAGMENT);
    t.put(
        "right/WEBGPU/Screen.wgsl",
        &FRAGMENT.replace("0.25", "0.75"),
    );
    t.put("mix/SF_WEBGPU/main.wgsl", OOB);
    t.put(
        "mix/PCD3D_SM6/MainPS.usf",
        "float4 MainPS():SV_Target{return 1.0;}",
    );
    run(
        &t,
        &[
            "verify-ue-dump",
            "--dump-dir",
            "mix",
            "--sarif-out",
            "mix.sarif",
            "--md-out",
            "mix.md",
        ],
        1,
    );
    assert_eq!(read(t.dir("sv-results/summary.json"))["total_jobs"], 2);
    for cmd in ["compare-ue-dumps", "compare-engine"] {
        run(
            &t,
            &[
                cmd,
                "--engine",
                "ue",
                "--old-dump",
                "left",
                "--new-dump",
                "right",
                "--sarif-out",
                "a.sarif",
                "--md-out",
                "a.md",
            ],
            1,
        );
        let log = read(t.dir("a.sarif"));
        let location = &log["runs"][0]["results"][0]["locations"][0]["physicalLocation"];
        assert!(location["artifactLocation"]["uri"]
            .as_str()
            .unwrap()
            .ends_with("right/WEBGPU/Screen.wgsl"));
        assert_eq!(location["region"]["startLine"], 3);
        assert!(fs::read_to_string(t.dir("a.md"))
            .unwrap()
            .contains("new_value=0.75"));
    }
}
#[test]
fn reports_cannot_overwrite_input_or_each_other() {
    let t = Tree::new();
    let src = t.put("dump/m.wgsl", SAFE);
    for path in ["dump/m.wgsl", "same.md", "sv-results/summary.json"] {
        run(
            &t,
            &[
                "verify-engine",
                "--engine",
                "threejs",
                "--dump-dir",
                "dump",
                "--sarif-out",
                path,
                "--md-out",
                "same.md",
            ],
            3,
        );
    }
    assert_eq!(fs::read_to_string(src).unwrap(), SAFE);
}

#[test]
fn malformed_wgsl_in_a_dump_is_a_pass1_finding() {
    let t = Tree::new();
    t.put(
        "web/invalid.wgsl",
        "@fragment fn f()->@location(0) f32 {\n    return false;\n}",
    );
    run(
        &t,
        &[
            "verify-engine",
            "--engine",
            "threejs",
            "--dump-dir",
            "web",
            "--sarif-out",
            "ci.sarif",
        ],
        1,
    );
    let result = &read(t.dir("ci.sarif"))["runs"][0]["results"][0];
    assert_eq!(result["ruleId"], "pass1.wgsl.validation");
    assert_eq!(result["level"], "error");
}
