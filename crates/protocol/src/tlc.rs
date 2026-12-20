use crate::error::ProtocolError;
use crate::tlc_graph::{check_graph, GraphCheck};
use crate::ProtocolIr;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use sv_ir::canonical_json::sha256_file;
use sv_ir::profile::find_on_path;
use sv_ir::subprocess::run_bounded;
static RUN_ID: AtomicU64 = AtomicU64::new(0);

struct RunDir(PathBuf);
impl Drop for RunDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn isolated_dir(root: &Path, tag: &str) -> Result<RunDir, ProtocolError> {
    std::fs::create_dir_all(root)?;
    let root = std::path::absolute(root)?;
    loop {
        let id = RUN_ID.fetch_add(1, Ordering::Relaxed);
        let dir = root.join(format!("{tag}_{}_{id}", std::process::id()));
        match std::fs::create_dir(&dir) {
            Ok(()) => return Ok(RunDir(dir)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    }
}

#[derive(Debug, Clone)]
pub struct TlcToolchain {
    pub java_bin: PathBuf,
    pub java_version: String,
    pub tla_jar: PathBuf,
    pub tla_jar_sha256: String,
}

#[derive(Debug, Clone, Default)]
pub struct TlcOverrides {
    pub java_bin: Option<PathBuf>,
    pub tla_jar: Option<PathBuf>,
    pub work_root: Option<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct TlcRunResult {
    pub exit_code: i32,
    pub states_generated: Option<u64>,
    pub distinct_states: Option<u64>,
    pub depth: Option<u64>,
    pub no_error_found: bool,
    pub safety_violated: bool,
    pub temporal_checked: bool,
    pub temporal_violated: bool,
    pub elapsed_ms: u64,
    pub stdout: String,
    pub stderr: String,
    pub graph: Option<GraphCheck>,
}

fn candidate_workspace_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        let mut cur = Some(cwd.as_path());
        for _ in 0..4 {
            if let Some(p) = cur {
                roots.push(p.to_path_buf());
                cur = p.parent();
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..5 {
            if let Some(p) = cur {
                roots.push(p.to_path_buf());
                cur = p.parent();
            }
        }
    }
    roots
}

fn find_java_in_cache(cache_dir: &Path) -> Option<PathBuf> {
    let exe_name = if cfg!(windows) { "java.exe" } else { "java" };
    for sub in ["jre", "jdk"] {
        let base = cache_dir.join(sub);
        if !base.is_dir() {
            continue;
        }
        let direct = base.join("bin").join(exe_name);
        if direct.is_file() {
            return Some(direct);
        }
        if let Ok(entries) = std::fs::read_dir(&base) {
            let mut dirs: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_dir())
                .collect();
            dirs.sort();
            for d in dirs {
                let cand = d.join("bin").join(exe_name);
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
    }
    None
}

fn bounded_output(
    command: &mut Command,
    timeout: Duration,
    bytes: usize,
) -> Result<std::process::Output, ProtocolError> {
    run_bounded(command, Vec::new(), timeout, bytes)?.ok_or_else(|| {
        ProtocolError::Tlc(format!(
            "Java exceeded {:.3} second deadline",
            timeout.as_secs_f64()
        ))
    })
}
fn probe_java_version(java_bin: &Path) -> Option<String> {
    let out = bounded_output(
        Command::new(java_bin).arg("-version"),
        Duration::from_secs(5),
        64 * 1024,
    )
    .ok()?;
    if !out.status.success() {
        return None;
    }
    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    combined
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .map(str::to_owned)
}

pub fn discover_tlc_paths(overrides: &TlcOverrides) -> (Option<PathBuf>, Option<PathBuf>) {
    let exe_name = if cfg!(windows) { "java.exe" } else { "java" };
    let roots = candidate_workspace_roots();

    let java_bin = overrides
        .java_bin
        .clone()
        .or_else(|| std::env::var_os("SV_JAVA_BIN").map(PathBuf::from))
        .or_else(|| {
            std::env::var_os("JAVA_HOME")
                .map(|h| PathBuf::from(h).join("bin").join(exe_name))
                .filter(|p| p.is_file())
        })
        .or_else(|| {
            roots
                .iter()
                .find_map(|r| find_java_in_cache(&r.join(".cache")))
        })
        .or_else(|| find_on_path(exe_name));

    let tla_jar = overrides
        .tla_jar
        .clone()
        .or_else(|| std::env::var_os("SV_TLA_JAR").map(PathBuf::from))
        .or_else(|| std::env::var_os("TLA_JAR").map(PathBuf::from))
        .or_else(|| {
            roots
                .iter()
                .map(|r| r.join(".cache").join("tla2tools.jar"))
                .find(|p| p.is_file())
        })
        .or_else(|| sv_ir::profile::cached_tool("tla2tools.jar"));

    (java_bin, tla_jar)
}

pub fn discover_tlc_toolchain(
    overrides: &TlcOverrides,
) -> Result<Option<TlcToolchain>, ProtocolError> {
    let (Some(java_bin), Some(tla_jar)) = discover_tlc_paths(overrides) else {
        return Ok(None);
    };
    if !java_bin.is_file() || !tla_jar.is_file() {
        return Ok(None);
    }
    let Some(java_version) = probe_java_version(&java_bin) else {
        return Ok(None);
    };
    let tla_jar_sha256 = sha256_file(&tla_jar)?;
    Ok(Some(TlcToolchain {
        java_bin,
        java_version,
        tla_jar,
        tla_jar_sha256,
    }))
}

pub fn default_tlc_work_root(overrides: &TlcOverrides) -> PathBuf {
    if let Some(w) = &overrides.work_root {
        return w.clone();
    }
    for root in candidate_workspace_roots() {
        if root.join("Cargo.toml").is_file() && root.join("crates").join("protocol").is_dir() {
            return root.join("target").join("tlc_runs");
        }
    }
    std::env::temp_dir().join("shader_verifier_tlc_runs")
}

/// Runs native Java TLC in an isolated copy directory with `-metadir` and `-Djava.io.tmpdir`
/// so read-only source directories (e.g. `protocols/tla/`) are NEVER mutated.
pub fn run_tlc_isolated(
    tc: &TlcToolchain,
    tla_src: &Path,
    cfg_src: &Path,
    run_tag: &str,
    work_root: &Path,
    disable_deadlock: bool,
    workers: usize,
) -> Result<TlcRunResult, ProtocolError> {
    run_isolated(
        tc,
        tla_src,
        cfg_src,
        run_tag,
        work_root,
        disable_deadlock,
        workers,
        None,
        None,
    )
}

pub fn run_tlc_checked(
    tc: &TlcToolchain,
    tla_src: &Path,
    cfg_src: &Path,
    ir: &ProtocolIr,
    work_root: &Path,
    disable_deadlock: bool,
) -> Result<TlcRunResult, ProtocolError> {
    run_tlc_configured(tc, tla_src, cfg_src, ir, work_root, disable_deadlock, None)
}

pub(crate) fn run_tlc_configured(
    tc: &TlcToolchain,
    tla_src: &Path,
    cfg_src: &Path,
    ir: &ProtocolIr,
    work_root: &Path,
    disable_deadlock: bool,
    effective_cfg: Option<&str>,
) -> Result<TlcRunResult, ProtocolError> {
    run_isolated(
        tc,
        tla_src,
        cfg_src,
        "graph",
        work_root,
        disable_deadlock,
        1,
        Some(ir),
        effective_cfg,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_isolated(
    tc: &TlcToolchain,
    tla_src: &Path,
    cfg_src: &Path,
    run_tag: &str,
    work_root: &Path,
    disable_deadlock: bool,
    workers: usize,
    ir: Option<&ProtocolIr>,
    effective_cfg: Option<&str>,
) -> Result<TlcRunResult, ProtocolError> {
    let tla_name = tla_src
        .file_name()
        .ok_or_else(|| ProtocolError::Tlc("invalid tla_src path".into()))?;
    let cfg_name = cfg_src
        .file_name()
        .ok_or_else(|| ProtocolError::Tlc("invalid cfg_src path".into()))?;

    let safe_tag: String = run_tag
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let ancestor = work_root
        .ancestors()
        .find(|p| p.is_dir())
        .unwrap_or(Path::new("."))
        .canonicalize()?;
    for source in [tla_src, cfg_src] {
        if source
            .canonicalize()?
            .parent()
            .is_some_and(|p| ancestor.starts_with(p))
        {
            return Err(ProtocolError::Tlc(
                "TLC work directory overlaps its read-only inputs".into(),
            ));
        }
    }
    let owned = isolated_dir(work_root, &safe_tag)?;
    let run_dir = &owned.0;
    let meta_dir = run_dir.join("meta");
    let jvm_tmp = run_dir.join("jvm_tmp");
    std::fs::create_dir_all(&meta_dir)?;
    std::fs::create_dir_all(&jvm_tmp)?;

    let tla_dst = run_dir.join(tla_name);
    let cfg_dst = run_dir.join(cfg_name);
    std::fs::copy(tla_src, &tla_dst)?;
    if let Some(text) = effective_cfg {
        std::fs::write(&cfg_dst, text)?;
    } else {
        std::fs::copy(cfg_src, &cfg_dst)?;
    }

    let mut cmd = Command::new(std::path::absolute(&tc.java_bin)?);
    cmd.current_dir(run_dir)
        .arg(format!("-Djava.io.tmpdir={}", jvm_tmp.display()))
        .arg("-XX:+UseParallelGC")
        .arg("-cp")
        .arg(std::path::absolute(&tc.tla_jar)?)
        .arg("tlc2.TLC")
        .arg("-workers")
        .arg(workers.max(1).to_string())
        .arg("-cleanup")
        .arg("-metadir")
        .arg(&meta_dir);
    if disable_deadlock {
        cmd.arg("-deadlock");
    }
    if ir.is_some() {
        cmd.args([
            "-lncheck",
            "final",
            "-dump",
            "dot,actionlabels",
            "graph.dot",
        ]);
    }
    cmd.arg("-config").arg(cfg_name).arg(tla_name);

    let t0 = Instant::now();
    let output = bounded_output(&mut cmd, Duration::from_secs(180), 4 << 20)?;
    let elapsed_ms = t0.elapsed().as_millis() as u64;
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    let exit_code = output.status.code().unwrap_or(-1);

    let mut parsed = parse_tlc_output(&stdout, &stderr, exit_code, elapsed_ms);
    if let Some(ir) = ir {
        if parsed.no_error_found || parsed.temporal_violated {
            parsed.graph = Some(check_graph(ir, &run_dir.join("graph.dot"))?);
        }
    }
    Ok(parsed)
}

fn parse_first_u64_token(s: &str) -> Option<u64> {
    let cleaned: String = s.chars().filter(|c| c.is_ascii_digit()).collect();
    if cleaned.is_empty() {
        None
    } else {
        cleaned.parse::<u64>().ok()
    }
}

pub fn parse_tlc_output(
    stdout: &str,
    stderr: &str,
    exit_code: i32,
    elapsed_ms: u64,
) -> TlcRunResult {
    let mut states_generated = None;
    let mut distinct_states = None;
    let mut depth = None;

    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.contains("states generated,") && trimmed.contains("distinct states found") {
            let parts: Vec<&str> = trimmed.split(',').collect();
            if parts.len() >= 2 {
                let left = parts[0].trim();
                // Skip Progress(...) prefix if present; final summary line has no "Progress(" prefix.
                let gen_part = if let Some(idx) = left.rfind(':') {
                    left[idx + 1..].trim()
                } else {
                    left
                };
                if let Some(tok) = gen_part.split_whitespace().next() {
                    if let Some(v) = parse_first_u64_token(tok) {
                        states_generated = Some(v);
                    }
                }
                if let Some(tok) = parts[1].split_whitespace().next() {
                    if let Some(v) = parse_first_u64_token(tok) {
                        distinct_states = Some(v);
                    }
                }
            }
        }
        if let Some(rest) = trimmed.strip_prefix("The depth of the complete state graph search is ")
        {
            if let Some(v) = parse_first_u64_token(rest.trim_end_matches('.')) {
                depth = Some(v);
            }
        }
    }

    let combined = format!("{stdout}\n{stderr}");
    let no_error_found =
        exit_code == 0 && combined.contains("Model checking completed. No error has been found.");
    let safety_violated =
        combined.contains("Error: Invariant ") && combined.contains(" is violated.");
    let temporal_violated = combined.contains("Temporal properties were violated")
        || (combined.contains("Temporal property ") && combined.contains(" was violated"));
    let temporal_checked = combined.contains("Checking temporal properties")
        || combined.contains("of temporal properties")
        || combined.contains("Finished checking temporal properties")
        || temporal_violated;

    TlcRunResult {
        exit_code,
        states_generated,
        distinct_states,
        depth,
        no_error_found,
        safety_violated,
        temporal_checked,
        temporal_violated,
        elapsed_ms,
        stdout: stdout.to_string(),
        stderr: stderr.to_string(),
        graph: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn java_runner_bounds_time_output_and_concurrent_work_directories() {
        let python = std::env::var_os("SV_PYTHON_BIN").unwrap_or_else(|| "python".into());
        let t = Instant::now();
        let timeout = bounded_output(
            Command::new(&python).args(["-I", "-B", "-c", "import time;time.sleep(8)"]),
            Duration::from_millis(200),
            4096,
        );
        assert!(timeout.is_err() && t.elapsed() < Duration::from_secs(4));
        let overflow = bounded_output(
            Command::new(&python).args(["-I", "-B", "-c", "print('x'*16384)"]),
            Duration::from_secs(5),
            1024,
        );
        assert!(overflow.is_err());
        let root = std::env::temp_dir();
        let a = isolated_dir(&root, "audit_tlc").unwrap();
        let b = isolated_dir(&root, "audit_tlc").unwrap();
        assert_ne!(a.0, b.0);
        drop(b);
        assert!(a.0.is_dir());
    }
}
