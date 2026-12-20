#[path = "../../engines/tests/support/mod.rs"]
mod support;

use serde_json::{json, Value};
use std::{fs, path::Path, process::Command};
use support::Tree;

fn cli(t: &Tree) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_shader-verifier"));
    c.current_dir(&t.0);
    c
}
fn run(c: &mut Command, expected: i32) {
    let o = c.output().unwrap();
    assert_eq!(
        o.status.code(),
        Some(expected),
        "{c:?}\n{}\n{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );
}
fn read(p: impl AsRef<Path>) -> Value {
    serde_json::from_slice(&fs::read(p).unwrap()).unwrap()
}
fn summary(t: &Tree) -> Value {
    read(t.dir("sv-results/summary.json"))
}
fn verify(t: &Tree) -> Command {
    let mut c = cli(t);
    c.args(["verify-ue-dump", "--dump-dir", "in"]);
    c
}

#[test]
fn two_stage_dedup_retains_aliases_and_checks_stale_output_hashes() {
    let t = Tree::new();
    let shader = "float4 MainPS():SV_Target{return 1.0;}";
    for (name, s) in [
        ("a", shader.into()),
        ("b", shader.into()),
        ("c", format!("// comment\n{shader}")),
        ("d", shader.replace("1.0", "2.0")),
    ] {
        t.put(&format!("in/{name}/ColorPS.usf"), &s);
        t.put(&format!("in/{name}/OutputHash.txt"), "DEADBEEF00112233\n");
    }
    for mode in ["auto", "hash", "bytecode", "off"] {
        run(
            verify(&t).args([
                "--dedup",
                mode,
                "--jobs",
                "3",
                "--passes",
                "pass1",
                "--job-timeout-ms",
                "15000",
                "--md-out",
                "report.md",
            ]),
            0,
        );
        let d = summary(&t);
        assert_eq!(d["total_entries"], 4);
        let n = if mode == "off" { 0 } else { 2 };
        assert_eq!(d["unique_verified"], 4 - n);
        assert_eq!(d["deduplicated"], n);
        let jobs = d["jobs"].as_array().unwrap();
        assert_ne!(jobs[0]["fingerprint"], jobs[3]["fingerprint"]);
        for j in jobs {
            assert_eq!(
                read(j["receipt"].as_str().unwrap())["verdict"],
                j["verdict"]
            );
        }
        if n > 0 {
            assert_eq!(jobs[1]["compile_reused"], mode != "bytecode");
            for j in &jobs[1..3] {
                assert_eq!(j["dedup_of"], jobs[0]["entry"]["entry_id"]);
                assert_eq!(j["receipt"], jobs[0]["receipt"]);
            }
        }
        assert!(fs::read_to_string(t.dir("report.md"))
            .unwrap()
            .contains("total_entries | unique_verified | deduplicated"));
    }
}

#[test]
fn select_logical_or_relative_before_limit_and_keep_distinct_entries() {
    let t = Tree::new();
    t.put(
        "in/A.usf",
        "float4 MainPS():SV_Target{return 1;} float4 Other():SV_Target{return 1;}",
    );
    t.put("in/N/B.usf", "float4 MainPS():SV_Target{return 1;}");
    t.put(
        "in/manifest.json",
        &json!({"schema_version":"shader_dump.v1","engine":"ue","entries":[
            {"path":"A.usf","logical_name":"omit","entry_point":"MainPS"},
            {"path":"N/B.usf","logical_name":"first","output_hash":"BEEF"},
            {"path":"A.usf","logical_name":"Rock/Color","entry_point":"Other"},
            {"path":"A.usf","logical_name":"Rock/Last","entry_point":"MainPS"}
        ]})
        .to_string(),
    );
    run(
        verify(&t).args([
            "--filter",
            "N/?.usf",
            "--filter",
            "Rock/*",
            "--max-jobs",
            "2",
            "--passes",
            "pass1",
        ]),
        0,
    );
    let d = summary(&t);
    assert_eq!(d["total_jobs"], 2);
    assert_eq!(d["unique_verified"], 2);
    assert_eq!(d["jobs"][0]["entry"]["logical_name"], "first");
    assert_eq!(d["jobs"][0]["entry"]["output_hash"], "BEEF");
    assert_eq!(d["jobs"][1]["entry"]["entry_point"], "Other");
    run(verify(&t).args(["--filter", "absent"]), 2);
    assert_eq!(summary(&t)["total_entries"], 0);
    for args in [
        ["--job-timeout-ms", "0"],
        ["--max-jobs", "0"],
        ["--dedup", "invalid"],
    ] {
        run(verify(&t).args(args), 3)
    }
}

#[test]
fn mount_nested_project_plugin_shared_defines_and_profile() {
    let t = Tree::new();
    t.put("local/build.hlsli", "#define LOCAL_PRELUDE_LOADED 1");
    t.put(
        "in/S.usf",
        r#"#include "/Project/Config.ush"
#include <More.ush>
#include "/Engine/Shared/Shared.ush"
#if !defined(LOCAL_PRELUDE_LOADED) || !GLOBAL || CANARY != 12
#error missing flags
#endif
float4 MainPS():SV_Target{return SHARED+PLUGIN+MORE;}"#,
    );
    t.put("project/Config.ush", "#include \"/Plugin/R/Color.ush\"");
    t.put("plugin/Color.ush", "#define PLUGIN 1");
    t.put("include/More.ush", "#define MORE 1");
    t.put(
        "install/Engine/Shaders/Shared/Shared.ush",
        "#define SHARED 1",
    );
    t.put("settings.json",r#"{"profile_name":"fork","extra_defines":["CANARY=12"],"virtual_mounts":{"/Project/":"project"},"extra_includes":["include"]}"#);
    run(
        verify(&t).args([
            "--ue-prelude",
            "local/build.hlsli",
            "--engine-root",
            "install",
            "--profile",
            "settings.json",
            "--virtual-mount",
            "/Plugin/R/=plugin",
            "--extra-define",
            "GLOBAL",
            "--passes",
            "pass1",
        ]),
        0,
    );
    run(
        verify(&t).args([
            "--ue-prelude",
            "local/build.hlsli",
            "--engine-root",
            "install",
            "--virtual-mount",
            "/Project/=project",
            "--virtual-mount",
            "/Plugin/R/=plugin",
            "--extra-include",
            "include",
            "--extra-define",
            "CANARY=12",
            "--extra-define",
            "GLOBAL",
            "--passes",
            "pass1",
        ]),
        0,
    );
    t.put("project/Config.ush", "#include \"/Plugin/R/../Color.ush\"");
    run(
        verify(&t).args([
            "--ue-prelude",
            "local/build.hlsli",
            "--engine-root",
            "install",
            "--profile",
            "settings.json",
            "--virtual-mount",
            "/Plugin/R/=plugin",
            "--job-timeout-ms",
            "15000",
        ]),
        3,
    );
}

#[test]
fn generated_ue_headers_must_come_from_explicit_local_mounts() {
    let t = Tree::new();
    t.put(
        "in/ReadPS.usf",
        r#"#include "/Engine/Generated/Local.ush"
#if !defined(LOCAL_VALUE) || LOCAL_VALUE != 23
#error unexpected input
#endif
float4 MainPS():SV_Target{return LOCAL_VALUE;}"#,
    );
    t.put("headers/Local.ush", "#define LOCAL_VALUE 23");
    // An ordinary include path must not substitute for a virtual mount.
    run(
        verify(&t).args(["--extra-include", "headers", "--passes", "pass1"]),
        2,
    );
    let failed = summary(&t);
    assert_eq!(failed["jobs"][0]["verdict"], "TOOL_ERROR");
    assert!(failed.to_string().contains("--virtual-mount"));
    run(
        verify(&t).args([
            "--virtual-mount",
            "/Engine/Generated/=headers",
            "--passes",
            "pass1",
        ]),
        0,
    );
    assert_ne!(summary(&t)["jobs"][0]["verdict"], "TOOL_ERROR");
    // A successful compile must not supply a stale header to a subsequent job.
    t.put("headers/Local.ush", "#define LOCAL_VALUE 42");
    run(
        verify(&t).args([
            "--virtual-mount",
            "/Engine/Generated/=headers",
            "--passes",
            "pass1",
        ]),
        2,
    );
    assert_eq!(summary(&t)["jobs"][0]["verdict"], "TOOL_ERROR");
}

#[test]
fn reject_bad_prefixes_definitions_and_profile() {
    let t = Tree::new();
    t.put("in/A.usf", "float4 MainPS():SV_Target{return 0;}");
    t.put(
        "bad.json",
        r#"{"profile_name":"fork","extra_defines":["X=1\nBAD"]}"#,
    );
    for pair in [
        ["--virtual-mount", "/../=in"],
        ["--virtual-mount", "/X//Y/=in"],
        ["--virtual-mount", "No/=in"],
        ["--virtual-mount", "/X/=missing"],
        ["--extra-define", "0Macro"],
        ["--extra-define", "FOO=-Fo bad"],
        ["--extra-define", "X=1\r\nEXTRA"],
        ["--extra-include", "missing"],
        ["--ue-prelude", "missing"],
        ["--ue-prelude", "in"],
        ["--profile", "bad.json"],
    ] {
        run(verify(&t).args(pair), 3);
    }
    t.put(
        "in/A.usf",
        "#include \"/Project/../bad.ush\"\nfloat4 MainPS():SV_Target{return 0;}",
    );
    run(verify(&t).args(["--virtual-mount", "/Project/=in"]), 3);
}

#[test]
fn full_ue_command_targets_exact_filename_and_does_not_execute() {
    let t = Tree::new();
    t.put("in/Demo.usf", "not shader");
    t.put(
        "in/OptDemo.usf",
        r#"#line 1 "DumpShaderDefinesAsCommentedCode"
#ifdef LOCAL_PRELUDE_LOADED
#error already expanded
#endif
#if VALUE != 5 || __HLSL_VERSION != 2021
#error options lost
#endif
float4 Custom():SV_Target{return VALUE;}"#,
    );
    t.put("in/CompileDXC.bat","@echo off\necho bad>sentinel\n%DXC% -HV 2021 -Zpr -O3 -auto-binding-space 0 -Wno-parentheses-equality ^\n -disable-lifetime-markers -enable-16bit-types -DVALUE=5 -T ps_6_6 -E Custom -Fo sentinel -Fc unexpected OptDemo.usf");
    t.put("local/build.hlsli", "#define LOCAL_PRELUDE_LOADED 1");
    run(
        verify(&t).args([
            "--dxc-only",
            "--passes",
            "pass1",
            "--ue-prelude",
            "local/build.hlsli",
        ]),
        0,
    );
    let d = summary(&t);
    assert_eq!(d["total_entries"], 1);
    assert_eq!(d["jobs"][0]["entry"]["preprocessed"], true);
    assert_eq!(
        d["jobs"][0]["entry"]["dxc_flags"].as_array().unwrap().len(),
        9
    );
    assert!(!t.dir("sentinel").exists() && !t.dir("unexpected").exists());
}

#[test]
fn joint_contract_sat_witness_and_binding_alias_contradiction() {
    let t = Tree::new();
    t.put("in/DivPS.usf","cbuffer Project : register(b2){float Gain;float Scale;};\nfloat4 MainPS():SV_Target{return 1.0/Gain+1.0/Scale;}");
    for (name, value, binding) in [
        ("Gain", 1, None),
        ("Scale", 1, None),
        ("Other", 0, Some("ubo_s0_b2_0_f0")),
    ] {
        let dc = json!({"schema_version":"domain_contract.v1","contract_set_id":name,"symbols":[{"name":name,"ty":"fp32","binding_source":binding}],
            "contracts":[{"contract_id":name,"expression":format!("isfinite({name}) && {name} == {value}.0")}],
            "vacuity_guard":{"canonical_witness":{(name):value}}});
        t.put(&format!("{name}.json"), &dc.to_string());
    }
    run(
        verify(&t).args(["--contract", "Gain.json", "--contract", "Scale.json"]),
        0,
    );
    let good = summary(&t);
    let job = &good["jobs"][0];
    assert_eq!(job["verdict"], "CONDITIONAL_PROVEN");
    let receipt = read(job["receipt"].as_str().unwrap());
    assert_eq!(receipt["inputs"]["vacuity_sat"], true);
    assert_eq!(
        job["artifact"]["uniform_bindings"]["Scale"],
        "ubo_s0_b2_0_f1"
    );
    run(
        verify(&t).args(["--contract", "Gain.json", "--contract", "Gain.json"]),
        3,
    );
    run(
        verify(&t).args([
            "--contract",
            "Gain.json",
            "--contract",
            "Other.json",
            "--passes",
            "pass1",
            "--job-timeout-ms",
            "15000",
        ]),
        1,
    );
    let doc = summary(&t);
    let fail = read(doc["jobs"][0]["receipt"].as_str().unwrap());
    assert_eq!(fail["inputs"]["vacuity_sat"], false);
    assert!(fail["obligations"][0]["detail"]
        .as_str()
        .unwrap()
        .contains("UNSAT"));
}

#[test]
fn hard_timeout_for_each_job_and_comparison_has_a_receipt() {
    let t = Tree::new();
    for tree in ["in", "new"] {
        for tag in ["A", "B"] {
            t.put(
                &format!("{tree}/{tag}PS.usf"),
                "float4 MainPS():SV_Target{return 1;}",
            );
        }
    }
    for args in [
        &["verify-engine", "--engine", "ue", "--dump-dir", "in"][..],
        &["compare-ue-dumps", "--old-dump", "in", "--new-dump", "new"],
    ] {
        run(
            cli(&t)
                .args(args)
                .args(["--job-timeout-ms", "1", "--dedup", "off", "--jobs", "2"]),
            2,
        );
        let doc = summary(&t);
        assert_eq!(doc["job_timeout_ms"], 1);
        assert_eq!(doc["total_entries"], 2);
        for job in doc["jobs"].as_array().unwrap() {
            assert_eq!(job["verdict"], "TIMEOUT");
            assert_eq!(read(job["receipt"].as_str().unwrap())["verdict"], "TIMEOUT");
        }
    }
}

#[test]
fn precompiled_debug_bytecode_maps_virtual_lines_without_source_compilation() {
    for spv in [false, true] {
        let t = Tree::new();
        let tools = sv_ir::ResolvedToolchain::resolve(None, &Default::default());
        let dxc = if spv {
            sv_ir::profile::cached_tool("dxc/bin/x64/dxc.exe").or(tools.dxc_bin)
        } else {
            tools.dxc_bin
        }
        .unwrap();
        let shader="#line 64 \"/Plugin/R/Project.ush\"\ncbuffer Params : register(b0) {float4 In;};\nfloat4 MainPS():SV_Target { return 1.0 / In.x; }";
        let source = t.put("in/expanded.hlsl", shader);
        let name = if spv { "P.spv" } else { "P.dxil" };
        let mut cmd = Command::new(dxc);
        cmd.args(["-T", "ps_6_6", "-E", "MainPS"]);
        if spv {
            cmd.args(["-spirv", "-fspv-debug=line", "-fspv-debug=file"]);
        } else {
            cmd.args(["-Zi", "-Qembed_debug"]);
        }
        run(
            cmd.arg("-Fo")
                .arg(t.dir(&format!("in/{name}")))
                .arg(&source),
            0,
        );
        t.put("in/manifest.json",&json!({"schema_version":"shader_dump.v1","engine":"ue","entries":[{"path":name,"source_path":"expanded.hlsl","entry_point":"MainPS","stage":"ps"}]}).to_string());
        run(
            verify(&t)
                .env("SV_DXC_BIN", t.dir("missing.exe"))
                .env("SV_SPIRV_DXC_BIN", t.dir("missing.exe"))
                .args(["--md-out", "findings.md", "--sarif-out", "issues.sarif"]),
            1,
        );
        let d = summary(&t);
        assert!(d["jobs"][0]["artifact"]["path"]
            .as_str()
            .unwrap()
            .ends_with(name));
        let md = fs::read_to_string(t.dir("findings.md")).unwrap();
        assert!(md.contains("/Plugin/R/Project.ush:65"), "{name} {md}");
        assert_eq!(
            read(t.dir("issues.sarif"))["runs"][0]["results"][0]["locations"][0]
                ["physicalLocation"]["region"]["startLine"],
            65
        );
    }
}
