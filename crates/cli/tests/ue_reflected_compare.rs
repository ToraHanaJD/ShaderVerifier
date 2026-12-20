#[path = "../../engines/tests/support/mod.rs"]
mod support;

use serde_json::Value;
use std::{fs, path::Path, process::Command};
use support::Tree;

fn read(p: impl AsRef<Path>) -> Value {
    serde_json::from_slice(&fs::read(p).unwrap()).unwrap()
}

#[test]
fn reflected_only_unifies_compatible_named_words() {
    let t = Tree::new();
    t.put("old_engine/Engine/Shaders/placeholder", "");
    t.put("new_engine/Engine/Shaders/placeholder", "");
    t.put("old/ColorPS.usf","cbuffer View:register(b1){float Gain;};float4 MainPS():SV_Target{return float4(Gain,0,0,1);}");
    for (case, field, expr, matched, same) in [
        ("moved", "float Gain", "Gain", true, true),
        ("changed", "float Gain", "Gain+1", true, false),
        ("renamed", "float Factor", "Factor", false, false),
        ("dimension", "float2 Gain", "Gain.x", false, false),
        ("type", "uint Gain", "asfloat(Gain)", false, false),
        ("unreflected", "float Gain[1]", "Gain[0]", false, false),
    ] {
        t.put("new/ColorPS.usf",&format!("cbuffer View:register(b2,space3){{float4 pad; {field};}};float4 MainPS():SV_Target{{return float4({expr},0,0,1);}}"));
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_shader-verifier"));
        cmd.current_dir(&t.0).args([
            "compare-ue-dumps",
            "--old-dump",
            "old",
            "--new-dump",
            "new",
            "--engine-root",
            "old_engine",
            "--new-engine-root",
            "new_engine",
            "--cbv-mode",
            "reflected",
            "--nan-rule",
            "canonical_equal",
            "--inf-rule",
            "exact_sign",
            "--job-timeout-ms",
            "15000",
        ]);
        if case == "moved" {
            cmd.args(["--old-engine-root", "old_engine"]);
        }
        if let Some(base) = std::env::var_os("SV_DX_EXPORT_DIR") {
            cmd.arg("--export-smt-dir").arg(Path::new(&base).join(case));
        }
        let out = cmd.output().unwrap();
        assert_eq!(
            out.status.code(),
            Some(i32::from(!same)),
            "{case} {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let s = read(t.dir("sv-results/summary.json"));
        assert_eq!(s["engine_root"], "old_engine");
        assert_eq!(s["compare_engine_root"], "new_engine");
        let receipt = read(s["jobs"][0]["receipt"].as_str().unwrap());
        let meta = &receipt["inputs"]["extra_artifacts"];
        let equations: Value =
            serde_json::from_str(meta["symbolic_equations"].as_str().unwrap()).unwrap();
        assert_eq!(
            equations.as_object().unwrap().len(),
            usize::from(matched),
            "{case}"
        );
        if matched {
            assert_eq!(
                equations["View.Gain"],
                "(= ubo_s0_b1_0_f0 rhs_ubo_s3_b2_1_f0)"
            );
        }
        if same {
            assert_eq!(receipt["verdict"], "CONDITIONAL_PROVEN");
        } else {
            assert_eq!(receipt["verdict"], "VIOLATION");
            assert!(receipt["obligations"]
                .as_array()
                .unwrap()
                .iter()
                .any(|o| o["verdict"] == "VIOLATION" && o["counterexample"].is_object()));
        }
    }
}
