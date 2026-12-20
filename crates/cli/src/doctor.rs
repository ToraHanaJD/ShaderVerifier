//! Bounded, read-only probes. Never invoke a build, dispatch a shader or run a model.
use serde::Serialize;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    process::Command,
    time::Duration,
};
use sv_ir::{subprocess::run_bounded, ResolvedToolchain, ToolOverrides};

const FRONTENDS: [&str; 6] = [
    "DXIL SM 6.0-6.9 (AS/MS, DXR, Bindless)",
    "DXBC SM 4/5",
    "SPIR-V",
    "MSL",
    "GLES 3",
    "WGSL / Godot (naga)",
];

#[derive(Serialize)]
struct Tool {
    path: Option<PathBuf>,
    version: Option<String>,
    ready: bool,
    mode: &'static str,
    hint: Option<&'static str>,
}

impl Tool {
    fn new(
        path: Option<&Path>,
        version: Option<String>,
        mode: &'static str,
        hint: &'static str,
    ) -> Self {
        let ready = version.is_some();
        Self {
            path: path.map(Path::to_owned),
            version,
            ready,
            mode,
            hint: (!ready).then_some(hint),
        }
    }
}

fn probe(cmd: &mut Command, input: &[u8]) -> Option<String> {
    let out = run_bounded(cmd, input.to_vec(), Duration::from_secs(5), 256 * 1024).ok()??;
    if !out.status.success() {
        return None;
    }
    let text = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    Some(text.trim().to_owned()).filter(|s| !s.is_empty())
}

fn output(path: Option<&Path>, args: &[&str]) -> Option<String> {
    probe(Command::new(path.filter(|p| p.is_file())?).args(args), b"")
}

fn version(path: Option<&Path>, args: &[&str]) -> Option<String> {
    output(path, args)?
        .lines()
        .next()
        .map(|s| s.chars().take(256).collect())
}

fn z3_version(path: Option<&Path>) -> Option<String> {
    let ver = version(path, &["-version"])?;
    if !ver.starts_with("Z3 version ") {
        return None;
    }
    let answer = probe(
        Command::new(path?).args(["-in", "-smt2"]),
        b"(set-logic QF_BV)\n(assert false)\n(check-sat)\n(exit)\n",
    )?;
    (answer == "unsat").then_some(ver)
}

fn optional_solver(
    bin: Option<&Path>,
    python: Option<&Path>,
    script: &str,
    hint: &'static str,
) -> Tool {
    if bin.is_some() {
        Tool::new(bin, version(bin, &["--version"]), "native", hint)
    } else {
        Tool::new(
            python,
            version(python, &["-I", "-B", "-c", script]),
            "python",
            hint,
        )
    }
}

fn tlc_version(java: Option<&Path>, jar: Option<&Path>) -> Option<String> {
    let jar = jar.filter(|p| p.is_file())?;
    // TLC also exits 1 for a successful help request. Require its actual
    // version banner rather than treating an arbitrary process exit as ready.
    let out = run_bounded(
        Command::new(java?)
            .args(["-XX:-UsePerfData", "-cp"])
            .arg(jar)
            .args(["tlc2.TLC", "-help"]),
        vec![],
        Duration::from_secs(5),
        256 * 1024,
    )
    .ok()??;
    if !matches!(out.status.code(), Some(0 | 1)) {
        return None;
    }
    String::from_utf8_lossy(&out.stdout).lines().find_map(|l| {
        l.trim()
            .strip_prefix("TLC - ")?
            .split_once(" - Version ")
            .map(|(_, v)| v.trim().to_owned())
            .filter(|v| !v.is_empty())
    })
}

#[derive(Serialize)]
struct Report {
    schema_version: &'static str,
    version: &'static str,
    ready: bool,
    frontends: [&'static str; 6],
    engines: Vec<String>,
    tools: BTreeMap<&'static str, Tool>,
    gpu: Option<sv_readback::GpuAdapterInfo>,
    #[serde(skip_serializing_if = "Option::is_none")]
    vulkan_gpu: Option<sv_readback::GpuAdapterInfo>,
    video_controllers: Vec<String>,
    profile_error: Option<String>,
}

// A display driver alone is not evidence that the native readback path works.
// Keep inventory separate when there is no prebuilt helper to probe.
fn video_controllers() -> Vec<String> {
    let Some(root) = std::env::var_os("SystemRoot").filter(|_| cfg!(windows)) else {
        return vec![];
    };
    let shell = PathBuf::from(root).join("System32/WindowsPowerShell/v1.0/powershell.exe");
    output(Some(&shell), &["-NoProfile", "-NonInteractive", "-Command",
        "[Console]::OutputEncoding=[Text.Encoding]::UTF8; Get-CimInstance Win32_VideoController -ErrorAction Stop | ForEach-Object { $_.Name + ' ' + $_.DriverVersion }"])
        .unwrap_or_default().lines().map(String::from).collect()
}

fn inspect() -> Report {
    let profile = std::env::var("SV_PROFILE")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(|s| sv_ir::load_engine_profile(&s))
        .transpose();
    let tc = ResolvedToolchain::resolve(
        profile.as_ref().ok().and_then(|p| p.as_ref()).map(|p| &p.0),
        &ToolOverrides::default(),
    );
    let mut tools = BTreeMap::new();
    let z3 = tc.z3_bin.as_deref();
    tools.insert(
        "z3",
        Tool::new(
            z3,
            z3_version(z3),
            "native",
            "Install Z3 and set SV_Z3_BIN to its executable or add it to PATH.",
        ),
    );
    let py = tc.python_bin.as_deref();
    tools.insert("bitwuzla",optional_solver(tc.bitwuzla_bin.as_deref(),py,
        "import bitwuzla as b; s=b.Bitwuzla(b.TermManager()); assert str(s.check_sat())=='sat'; print(b.version())",
        "Set SV_BITWUZLA_BIN or install bitwuzla in SV_PYTHON_BIN."));
    tools.insert("cvc5",optional_solver(tc.cvc5_bin.as_deref(),py,
        "import cvc5; s=cvc5.Solver(cvc5.TermManager()); assert str(s.checkSat())=='sat'; v=s.getVersion(); print(v.decode() if isinstance(v,bytes) else v)",
        "Set SV_CVC5_BIN or install cvc5 in SV_PYTHON_BIN."));
    let dxc = tc.dxc_bin.as_deref();
    tools.insert(
        "dxc",
        Tool::new(
            dxc,
            version(dxc, &["--version"]),
            "native",
            "Install DXC or set SV_DXC_BIN.",
        ),
    );
    tools.insert(
        "dxil_dll",
        Tool::new(
            tc.dxil_dll.as_deref(),
            sv_dxil_frontend::validator::probe_validator_version(&tc),
            "external COM",
            "Check SV_DXIL_DLL, SV_DXCOMPILER_DLL and SV_PYTHON_BIN.",
        ),
    );
    let spv = sv_engines::ue::spirv_dxc(&tc);
    let spv = spv.as_deref();
    let spv_version = version(spv, &["--version"]).filter(|_| {
        output(spv, &["-help"]).is_some_and(|s| {
            s.lines()
                .any(|l| l.split_whitespace().next() == Some("-spirv"))
        })
    });
    tools.insert(
        "spirv_dxc",
        Tool::new(
            spv,
            spv_version,
            "native",
            "Set SV_SPIRV_DXC_BIN to a DXC with -spirv support.",
        ),
    );
    let (java, jar) = sv_protocol::discover_tlc_paths(&Default::default());
    let java = java.as_deref();
    tools.insert(
        "java",
        Tool::new(
            java,
            version(java, &["-XX:-UsePerfData", "-version"]),
            "native",
            "Set SV_JAVA_BIN to java.",
        ),
    );
    tools.insert(
        "tla2tools_jar",
        Tool::new(
            jar.as_deref(),
            tlc_version(java, jar.as_deref()),
            "java",
            "Set SV_TLA_JAR to tla2tools.jar and check Java.",
        ),
    );
    let helper = sv_readback::builder::existing_gpu_helper(&tc);
    let gpu = helper
        .as_deref()
        .filter(|p| p.is_file())
        .and_then(|p| sv_readback::probe_gpu_adapter(p, false).ok());
    tools.insert(
        "d3d12",
        Tool::new(
            helper.as_deref(),
            gpu.as_ref()
                .filter(|g| g.d3d12_available)
                .map(|g| g.driver_version.clone()),
            "hardware probe",
            "Set SV_GPU_HELPER_BIN to a built helper and check the D3D12 driver. No WARP fallback.",
        ),
    );
    let vk_helper = sv_readback::existing_vulkan_helper(&tc);
    let vulkan_gpu = vk_helper
        .as_deref()
        .filter(|p| p.is_file())
        .and_then(|p| sv_readback::probe_gpu_adapter(p, false).ok())
        .filter(|g| g.vulkan_available && g.device_kind == "HW_GPU");
    tools.insert(
        "vulkan",
        Tool::new(
            vk_helper.as_deref(),
            vulkan_gpu.as_ref().map(|g| g.driver_version.clone()),
            "hardware probe",
            "Set SV_VK_HELPER_BIN or run readback --mode vulkan-compute once to build the Vulkan helper.",
        ),
    );
    let gpu = gpu.or_else(|| vulkan_gpu.clone());
    #[cfg(windows)]
    let vc = sv_readback::builder::discover_vcvars64();
    #[cfg(not(windows))]
    let vc: Option<PathBuf> = None;
    let vc_version = vc.as_ref().and_then(|p| {
        std::fs::read_to_string(p.parent()?.join("Microsoft.VCToolsVersion.default.txt"))
            .ok()
            .map(|v| v.trim().to_owned())
    });
    tools.insert(
        "msvc",
        Tool::new(
            vc.as_deref(),
            vc_version,
            "readback build tools",
            "Install Visual Studio C++ x64 build tools and a Windows SDK.",
        ),
    );
    Report {
        schema_version: "doctor.v1",
        version: env!("CARGO_PKG_VERSION"),
        ready: tools["z3"].ready && profile.is_ok(),
        frontends: FRONTENDS,
        engines: sv_engines::EngineRegistry::new()
            .iter()
            .map(|a| a.info().kind.to_string())
            .collect(),
        tools,
        video_controllers: if gpu.is_some() {
            vec![]
        } else {
            video_controllers()
        },
        gpu,
        vulkan_gpu,
        profile_error: profile.err().map(|e| e.to_string()),
    }
}

pub(super) fn run(json: bool) -> i32 {
    let report = inspect();
    if json {
        match serde_json::to_string(&report) {
            Ok(data) => println!("{data}"),
            Err(e) => {
                eprintln!("doctor serialization failed {e}");
                return 3;
            }
        }
    } else {
        println!(
            "shader-verifier {}  doctor.v1\n{}\nEngines  {}",
            report.version,
            FRONTENDS.join(" | "),
            report.engines.join(", ")
        );
        for (name, tool) in &report.tools {
            let status = if tool.ready { "ready" } else { "unavailable" };
            println!(
                "{name:15} {status:12} {}  {}  {}",
                tool.mode,
                tool.version.as_deref().unwrap_or("-"),
                tool.path.as_deref().unwrap_or(Path::new("-")).display()
            );
            if let Some(hint) = tool.hint {
                println!("  {hint}");
            }
        }
        if let Some(gpu) = &report.gpu {
            println!("GPU  {}", gpu.adapter_name);
        }
        for name in &report.video_controllers {
            println!("Display driver  {name} (D3D12 unconfirmed)");
        }
        if let Some(e) = &report.profile_error {
            println!("Check SV_PROFILE  {e}");
        }
    }
    if report.ready {
        0
    } else {
        3
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn missing_tool_has_a_remedy_and_no_invented_version() {
        let item = Tool::new(None, z3_version(None), "native", "set SV_Z3_BIN");
        assert!(!item.ready);
        assert_eq!(item.hint, Some("set SV_Z3_BIN"));
        assert!(item.version.is_none());
        assert!(tlc_version(None, None).is_none());
    }
}
