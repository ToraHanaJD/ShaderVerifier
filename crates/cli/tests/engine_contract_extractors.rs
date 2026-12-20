#![forbid(unsafe_code)]
//! Run the production collectors and the verifier together on isolated fixtures.
#[path = "../../engines/tests/support/mod.rs"]
mod support;

use serde_json::{json, Value};
use std::{fs, path::Path, process::Command};
use support::Tree;

fn doc(path: impl AsRef<Path>) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn cli(t: &Tree) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_shader-verifier"));
    command.current_dir(&t.0);
    command
}

fn run(command: &mut Command, code: i32) {
    let result = command.output().unwrap();
    assert_eq!(
        result.status.code(),
        Some(code),
        "{command:?}\n{}\n{}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
}

#[test]
fn deep_ue_dxc_validation_and_virtual_lines() {
    let t = Tree::new();
    let long = "ExpandedMaterialPermutation0123456789/".repeat(7);
    let dir = format!("dump/ShaderDebugInfo/PCD3D_SM6/{long}");
    let source = t.put(
        &format!("{dir}ColorPS.usf"),
        r#"#line 71 "/Game/Materials/Color.ush"
cbuffer View : register(b3) { float4 Other; };
float4 MainPS() : SV_Target { return float4(1.0/Other.x,0,0,1); }"#,
    );
    t.put(
        &format!("{dir}CompileDXC.bat"),
        "dxc -T ps_6_0 -E MainPS ColorPS.usf",
    );
    let scratch = t.dir("scratch");
    fs::create_dir(&scratch).unwrap();
    let length = source.to_string_lossy().encode_utf16().count();
    assert!(length > 270);
    for (args, out) in [
        (&["verify-ue-dump"][..], t.dir("out")),
        (
            &["verify-engine", "--engine", "ue"][..],
            t.dir(&format!("output/{long}results")),
        ),
    ] {
        run(
            cli(&t)
                .env("TMP", &scratch)
                .env("TEMP", &scratch)
                .env("TMPDIR", &scratch)
                .args(args)
                .args(["--dxc-only", "--dump-dir", "dump", "--out-dir"])
                .arg(&out),
            1,
        );
        let summary = doc(out.join("summary.json"));
        assert_eq!(summary["total_jobs"], 1);
        let job = &summary["jobs"][0];
        assert_eq!(job["entry"]["logical_name"], format!("{long}ColorPS"));
        assert_eq!(
            Path::new(job["entry"]["source_path"].as_str().unwrap()),
            source
        );
        let receipt = doc(job["receipt"].as_str().unwrap());
        let extra = &receipt["inputs"]["extra_artifacts"];
        assert_eq!(extra["dxil_validator_status"], "valid");
        assert_eq!(extra["dxil_dll_sha256"].as_str().unwrap().len(), 64);
        let binary = Path::new(job["artifact"]["path"].as_str().unwrap());
        assert_eq!(binary.file_name().unwrap(), "shader.dxil");
        assert_eq!(
            extra["validated_input_sha256"],
            sv_ir::sha256_file(binary).unwrap()
        );
        assert_eq!(extra["dxil_sha256"], extra["validated_input_sha256"]);
        assert_eq!(
            extra["engine_source_sha256"],
            sv_ir::sha256_file(&source).unwrap()
        );
        let map = doc(extra["engine_sourcemap"].as_str().unwrap());
        assert_eq!(map["final_module_sha256"], extra["dxil_sha256"]);
        assert_eq!(
            map["entries"],
            json!([{"file":"/Game/Materials/Color.ush","line":71,"pp_line":2}])
        );
        assert!(!map["dxil_locations"].as_object().unwrap().is_empty());
        assert_eq!(receipt["verdict"], "VIOLATION");
        let finding = obligation(&receipt, "pass3.domain.fdiv");
        assert_eq!(finding["verdict"], "VIOLATION");
        assert_eq!(
            finding["provenance"][0]["file"],
            "/Game/Materials/Color.ush"
        );
        assert_eq!(finding["provenance"][0]["line"], 72);
        assert_eq!(fs::read_dir(&scratch).unwrap().count(), 0);
        eprintln!(
            "{}: source {length}, output {}, validated SHA-256 {}, scratch empty",
            args[0],
            binary.to_string_lossy().encode_utf16().count(),
            extra["validated_input_sha256"]
        );
    }
}

fn obligation<'a>(receipt: &'a Value, id: &str) -> &'a Value {
    receipt["obligations"]
        .as_array()
        .unwrap()
        .iter()
        .find(|o| o["check_id"] == id)
        .unwrap()
}

#[test]
fn deep_wrapper_and_compiler_failure_leave_no_scratch_files() {
    let t = Tree::new();
    let long = "IncludePermutation0123456789/".repeat(9);
    // The source itself is short. Only the output and wrapper force staging.
    let dir = "input/PCD3D_SM6/";
    let path = t.put(
        &format!("{dir}SamplePS.usf"),
        &format!("#include \"{long}Local.ush\"\nfloat4 MainPS():SV_Target {{ return COLOR; }}"),
    );
    let header = t.put(&format!("{dir}{long}Local.ush"), "#define COLOR 1.0");
    let scratch = t.dir("scratch");
    fs::create_dir(&scratch).unwrap();
    for (out, code) in [("ok", 0), ("error", 2)] {
        let dest = t.dir(&format!("{out}/{long}results"));
        run(
            cli(&t)
                .env("TMP", &scratch)
                .env("TEMP", &scratch)
                .env("TMPDIR", &scratch)
                .args([
                    "verify-ue-dump",
                    "--passes",
                    "pass1",
                    "--dump-dir",
                    "input",
                    "--out-dir",
                ])
                .arg(&dest),
            code,
        );
        let summary = doc(dest.join("summary.json"));
        assert_eq!(summary["total_jobs"], 1);
        assert_eq!(summary["jobs"][0]["entry"]["preprocessed"], false);
        if code == 0 {
            let receipt = doc(summary["jobs"][0]["receipt"].as_str().unwrap());
            assert_eq!(
                receipt["inputs"]["extra_artifacts"]["dxil_validator_status"],
                "valid"
            );
        }
        assert_eq!(fs::read_dir(&scratch).unwrap().count(), 0);
        assert!(path.is_file());
        fs::write(&header, "#error intentional compile failure").unwrap();
    }
}

fn tool(name: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../engines")
        .join(name)
}

fn extract(t: &Tree, script: &str, args: &[&str]) {
    run(
        Command::new("python")
            .current_dir(&t.0)
            .arg("-B")
            .arg(tool(script))
            .args(args),
        0,
    );
}

fn verify(t: &Tree, args: &[&str], code: i32, verdict: &str) -> Value {
    let receipt = t.dir("receipt.json");
    if receipt.exists() {
        fs::remove_file(&receipt).unwrap();
    }
    run(
        cli(t)
            .args(args)
            .args(["--deterministic", "--receipt-out"])
            .arg(&receipt),
        code,
    );
    let result = doc(receipt);
    assert_eq!(result["verdict"], verdict, "{result}");
    assert_eq!(result["inputs"]["vacuity_checked"], true);
    result
}

// Each fixture contains one known assignment. Enlarge the intended space by
// one value without changing the inventory, and require a coverage witness.
fn variants(t: &Tree, manifest: &str, values: &[(&str, &str)]) {
    let mut axes: Vec<_> = values
        .iter()
        .map(|(k, v)| json!({"name":k, "values":[v]}))
        .collect();
    let args = [
        "verify-variants",
        "--space",
        "space.json",
        "--manifest",
        manifest,
    ];
    for (code, verdict) in [(0, "CONDITIONAL_PROVEN"), (1, "VIOLATION")] {
        if code == 1 {
            axes[0]["values"]
                .as_array_mut()
                .unwrap()
                .push(json!("uncaptured"));
        }
        t.put(
            "space.json",
            &json!({"schema_version":"variant_space.v1",
            "space_id":"collector", "axes":axes})
            .to_string(),
        );
        let result = verify(t, &args, code, verdict);
        assert_eq!(
            obligation(&result, "pass1.variants.reachability_coverage")["verdict"],
            verdict
        );
    }
}

#[test]
fn deep_spirv_and_precompiled_dxil_remain_discoverable() {
    let t = Tree::new();
    let deep = "NestedPermutation0123456789/".repeat(10);
    let path = format!("dump/PCD3D_SM6/{deep}Surface.usf");
    t.put(&path, "#line 30 \"/Game/Surface.ush\"\ncbuffer Data : register(b0) {float4 V;};\nfloat4 MainPS():SV_Target {return 1.0 / V.x;}");
    t.put(
        &format!("dump/PCD3D_SM6/{deep}CompileDXC.bat"),
        "dxc -T ps_6_6 -E MainPS Surface.usf",
    );
    let scratch = t.dir("scratch");
    fs::create_dir(&scratch).unwrap();
    for name in ["spirv", "dxil", "binary"] {
        let mut cmd = cli(&t);
        cmd.env("TEMP", &scratch)
            .env("TMP", &scratch)
            .env("TMPDIR", &scratch)
            .args([
                "verify-engine",
                "--engine",
                "ue",
                "--dump-dir",
                "dump",
                "--out-dir",
                name,
            ]);
        if name == "spirv" {
            cmd.arg("--spirv");
        }
        if name == "binary" {
            cmd.args(["--passes", "pass1"]);
        }
        run(&mut cmd, if name == "binary" { 0 } else { 1 });
        let summary = doc(t.dir(name).join("summary.json"));
        let job = &summary["jobs"][0];
        let binary = Path::new(job["artifact"]["path"].as_str().unwrap());
        let receipt = doc(job["receipt"].as_str().unwrap());
        if name == "spirv" {
            assert_eq!(binary.file_name().unwrap(), "shader.spv");
            let finding = obligation(&receipt, "pass3.domain.fdiv");
            assert_eq!(finding["provenance"][0]["file"], "/Game/Surface.ush");
            assert_eq!(finding["provenance"][0]["line"], 31);
        } else {
            let extra = &receipt["inputs"]["extra_artifacts"];
            assert_eq!(extra["dxil_validator_status"], "valid");
            assert_eq!(
                extra["validated_input_sha256"],
                sv_ir::sha256_file(binary).unwrap()
            );
            if name == "dxil" {
                fs::copy(binary, t.dir(&path).with_extension("dxil")).unwrap();
            } else {
                assert_eq!(binary.file_name().unwrap(), "Surface.dxil");
            }
        }
        assert_eq!(fs::read_dir(&scratch).unwrap().count(), 0);
    }
}

#[test]
fn threejs_webgpu_formats_scissor_and_variant_tags() {
    let t = Tree::new();
    run(Command::new("node").current_dir(&t.0).args(["--input-type=module", "--eval", r#"
        import { pathToFileURL } from 'node:url';
        const { createShaderDumpCollector } = await import(pathToFileURL(process.argv[1]));
        for (const dir of ['ok', 'unsupported', 'dynamic']) {
          const c = createShaderDumpCollector();
          c.captureWGSL('@fragment fn main() -> @location(0) vec4f { return vec4f(1.0); }',
            { stage: 'ps', variantTags: ['QUALITY=high'] });
          c.captureCapabilities({features: new Set(dir === 'unsupported' ? [] : ['rg11b10ufloat-renderable'])});
          c.capturePipelineState({renderTarget: {format:'rg11b10ufloat',width:64,height:64},
            viewport:[0,0,64,64], scissorTest:true,
            scissor:dir === 'dynamic' ? {dynamic:true} : [0,0,64,64],
            transparentRoot:true, presentationPath:'offscreen_unpremultiply'});
          c.exportVariantManifest();
          await c.writeTo(dir);
        }
    "#]).arg(tool("threejs/tools/threejs_capture_hook.mjs")), 0);
    for (dir, code, verdict, check) in [
        (
            "ok",
            0,
            "CONDITIONAL_PROVEN",
            "pass1.pso.transparent_composition",
        ),
        ("unsupported", 1, "VIOLATION", "pass1.cap.format_support"),
        ("dynamic", 2, "UNKNOWN", "pass1.pso.scissor_bounds"),
    ] {
        let receipt = verify(
            &t,
            &[
                "verify-pipeline",
                "--capabilities",
                &format!("{dir}/capabilities.json"),
                "--pipeline-state",
                &format!("{dir}/pipeline_state.json"),
                "--wgsl",
                &format!("{dir}/shaders/00000.wgsl"),
            ],
            code,
            verdict,
        );
        assert_eq!(obligation(&receipt, check)["verdict"], verdict);
    }
    variants(&t, "ok/variant_manifest.json", &[("QUALITY", "high")]);
}

#[test]
fn godot_project_presentation_and_real_compute_stage() {
    let t = Tree::new();
    let glsl = include_str!("../../../examples/godot/safe.glsl");
    let source = t.put("project/reduce.glsl", glsl);
    let bytes = sv_wgsl_frontend::compile_godot_compute(glsl, &source).unwrap();
    fs::write(t.dir("reduce.spv"), bytes).unwrap();
    for (renderer, presentation, code, verdict) in [
        (
            "forward_plus",
            "offscreen_unpremultiply",
            0,
            "CONDITIONAL_PROVEN",
        ),
        ("mobile", "direct_present", 1, "VIOLATION"),
        ("gl_compatibility", "unknown", 2, "UNKNOWN"),
    ] {
        t.put("project/project.godot", &format!(
            "[display]\nwindow/size/viewport_width=320\nwindow/size/viewport_height=240\n\
             [rendering]\nrenderer/rendering_method=\"{renderer}\"\nviewport/transparent_background=true\n"));
        extract(
            &t,
            "godot/tools/godot_extract.py",
            &[
                "--project-root",
                "project",
                "--capabilities-out",
                "caps.json",
                "--variants-out",
                "variants.json",
                "--pipeline-state-out",
                "state.json",
                "--presentation-path",
                presentation,
            ],
        );
        let receipt = verify(
            &t,
            &[
                "verify-pipeline",
                "--capabilities",
                "caps.json",
                "--pipeline-state",
                "state.json",
            ],
            code,
            verdict,
        );
        assert_eq!(
            obligation(&receipt, "pass1.pso.transparent_composition")["verdict"],
            verdict
        );
        let (stage_code, stage_verdict) = if renderer == "gl_compatibility" {
            (1, "VIOLATION")
        } else {
            (0, "PROVEN")
        };
        let compute = verify(
            &t,
            &[
                "verify-pipeline",
                "--capabilities",
                "caps.json",
                "--spv",
                "reduce.spv",
            ],
            stage_code,
            stage_verdict,
        );
        assert_eq!(
            obligation(&compute, "pass1.cap.stage")["verdict"],
            stage_verdict
        );
    }
    variants(
        &t,
        "variants.json",
        &[
            ("renderer", "gl_compatibility"),
            ("stage", "cs"),
            ("logical_name", "reduce"),
        ],
    );
}

#[test]
fn ue_indexed_variants_and_explicit_or_missing_device_feature() {
    let t = Tree::new();
    t.put(
        "dump/PCD3D_SM6/Surface.usf",
        "float4 MainPS(float x:TEXCOORD):SV_Target {float16_t a=(float16_t)x; return a*a;}",
    );
    t.put(
        "dump/PCD3D_SM6/CompileDXC.bat",
        "dxc -T ps_6_2 -E MainPS -enable-16bit-types -DMODE=lit Surface.usf",
    );
    let script = "ue/tools/ue_dump_extract.py";
    extract(
        &t,
        script,
        &[
            "--dump-dir",
            "dump",
            "--out-dir",
            "indexed",
            "--emit-variants",
            "variants.json",
            "--axes",
            "stage",
            "shader_model",
            "MODE",
            "platform",
        ],
    );
    variants(
        &t,
        "variants.json",
        &[
            ("MODE", "lit"),
            ("stage", "ps"),
            ("shader_model", "ps_6_2"),
            ("platform", "PCD3D_SM6"),
        ],
    );
    run(
        cli(&t).args([
            "verify-ue-dump",
            "--dump-dir",
            "indexed",
            "--out-dir",
            "compiled",
            "--passes",
            "pass1",
        ]),
        0,
    );
    let summary = doc(t.dir("compiled/summary.json"));
    let binary = summary["jobs"][0]["artifact"]["path"].as_str().unwrap();
    for (setting, code, verdict) in [
        ("Enable16BitTypes=true", 0, "PROVEN"),
        ("Enable16BitTypes=false", 1, "VIOLATION"),
        ("", 2, "UNKNOWN"),
    ] {
        t.put(
            "DefaultEngine.ini",
            &format!("[ConsoleVariables]\n{setting}\n"),
        );
        extract(
            &t,
            script,
            &[
                "--engine-ini",
                "DefaultEngine.ini",
                "--platform",
                "PCD3D_SM6",
                "--emit-capabilities",
                "caps.json",
            ],
        );
        let receipt = verify(
            &t,
            &[
                "verify-pipeline",
                "--dxil",
                binary,
                "--capabilities",
                "caps.json",
            ],
            code,
            verdict,
        );
        assert_eq!(
            obligation(&receipt, "pass1.cap.features")["verdict"],
            verdict
        );
    }
}
