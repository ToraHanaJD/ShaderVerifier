use crate::error::SmtError;
use crate::smt2::{parse_smt_model_sexpr, parse_smt_term, SmtModelValue, SmtQuerySpec};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use sv_ir::subprocess::{
    split_first_newline, split_sentinel_line, PersistentWorker, WorkerFailure,
};
use sv_ir::{ResolvedToolchain, ToolOverrides};

const SOLVER_OUTPUT_LIMIT_BYTES: usize = 32 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SolverKind {
    Z3,
    Bitwuzla,
    Cvc5,
}

impl SolverKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            SolverKind::Z3 => "z3",
            SolverKind::Bitwuzla => "bitwuzla",
            SolverKind::Cvc5 => "cvc5",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SolverChoice {
    #[default]
    Auto,
    Z3,
    Bitwuzla,
    Cvc5,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SolverStatus {
    Sat,
    Unsat,
    Unknown,
    Timeout,
    Error,
}

std::thread_local! {
    static THREAD_JOB_DEADLINE: std::cell::Cell<Option<Instant>> = const { std::cell::Cell::new(None) };
}

#[must_use]
pub struct JobDeadlineGuard {
    prev: Option<Instant>,
    // Drop must restore the same thread-local slot that was installed.
    thread: std::marker::PhantomData<std::rc::Rc<()>>,
}

impl Drop for JobDeadlineGuard {
    fn drop(&mut self) {
        THREAD_JOB_DEADLINE.with(|c| c.set(self.prev));
    }
}

/// Set a cooperative per-job wall-clock deadline on the current thread (cleared automatically on drop).
pub fn enter_job_deadline(timeout: Option<Duration>) -> JobDeadlineGuard {
    enter_absolute_job_deadline(timeout.and_then(|d| Instant::now().checked_add(d)))
}

/// Install the originating job's absolute deadline on a worker for this scope.
pub fn enter_absolute_job_deadline(deadline: Option<Instant>) -> JobDeadlineGuard {
    let prev = THREAD_JOB_DEADLINE.with(|c| c.replace(deadline));
    JobDeadlineGuard {
        prev,
        thread: std::marker::PhantomData,
    }
}

fn solver_wait_deadline(timeout_ms: u64, grace_ms: u64) -> Instant {
    let now = Instant::now();
    let deadline = now + Duration::from_millis(timeout_ms.saturating_add(grace_ms));
    current_job_deadline().map_or(deadline, |job| job.min(deadline))
}

pub fn current_job_deadline() -> Option<Instant> {
    THREAD_JOB_DEADLINE.with(|c| c.get())
}

pub fn job_deadline_expired() -> bool {
    THREAD_JOB_DEADLINE.with(|c| c.get().is_some_and(|dl| Instant::now() >= dl))
}

#[derive(Debug, Clone)]
pub struct SolverCapability {
    pub kind: SolverKind,
    pub available: bool,
    pub version: String,
    pub execution_mode: String, // "native_cli" | "venv_smt2_bridge" | "unavailable"
    pub binary_path: Option<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct SolverConfig {
    pub choice: SolverChoice,
    pub timeout_ms: u64,
    pub memory_limit_mb: u32,
    pub cvc5_rlimit: u64,
    pub z3_bin: Option<PathBuf>,
    pub bitwuzla_bin: Option<PathBuf>,
    pub cvc5_bin: Option<PathBuf>,
    pub python_bin: Option<PathBuf>,
    pub smt_out_dir: Option<PathBuf>,
    pub deterministic_timing: bool,
}

impl Default for SolverConfig {
    fn default() -> Self {
        Self {
            choice: SolverChoice::Auto,
            timeout_ms: 15_000,
            memory_limit_mb: 2_048,
            cvc5_rlimit: 10_000_000,
            z3_bin: None,
            bitwuzla_bin: None,
            cvc5_bin: None,
            python_bin: None,
            smt_out_dir: None,
            deterministic_timing: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SolverOutcome {
    pub status: SolverStatus,
    pub solver: SolverKind,
    pub solver_version: String,
    pub execution_mode: String,
    pub logic: String,
    pub query_sha256: String,
    pub elapsed_ms: u64,
    pub model: BTreeMap<String, SmtModelValue>,
    pub raw_model: BTreeMap<String, String>,
    pub error_message: Option<String>,
    pub exported_smt2_path: Option<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct SolverDispatcher {
    pub config: SolverConfig,
    pub z3: SolverCapability,
    pub bitwuzla: SolverCapability,
    pub cvc5: SolverCapability,
    python_bridge_exe: Option<PathBuf>,
    solve_calls: Arc<AtomicU64>,
}

const PERSISTENT_BITWUZLA_BRIDGE_PY: &str = r#"
import json, os, sys, time
import bitwuzla as bz

def _ver():
    v = bz.version() if callable(getattr(bz, "version", None)) else getattr(bz, "__version__", "unknown")
    return v.decode("utf-8", errors="replace") if isinstance(v, bytes) else str(v)

VER = _ver()
print(json.dumps({"ready": True, "version": VER, "pid": os.getpid()}), flush=True)

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    seq = 0
    res_str = "unknown"
    raw_model = {}
    err_msg = None
    try:
        payload = json.loads(line)
        seq = int(payload.get("seq", 0))
        smt2 = payload["smt2"]
        timeout_ms = int(payload.get("timeout_ms", 15000))
        mem_mb = int(payload.get("memory_limit_mb", 2048))
        opts = bz.Options()
        opts.set(bz.Option.SEED, 1)
        opts.set(bz.Option.MEMORY_LIMIT, mem_mb)
        opts.set(bz.Option.PRODUCE_MODELS, True)
        if hasattr(bz.Option, "TIME_LIMIT_PER"):
            opts.set(bz.Option.TIME_LIMIT_PER, timeout_ms)
        if hasattr(bz.Option, "NTHREADS"):
            opts.set(bz.Option.NTHREADS, 1)
        tm = bz.TermManager()
        parser = bz.Parser(tm, opts)
        t0 = time.perf_counter()
        parser.parse(smt2, parse_only=True, parse_file=False)
        s = parser.bitwuzla()
        r = s.check_sat()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if r == bz.Result.SAT:
            res_str = "sat"
            for t in parser.get_declared_funs():
                sym = t.symbol()
                if sym is None:
                    continue
                try:
                    val = s.get_value(t)
                    raw_model[sym] = val.str()
                except Exception as exc:
                    raise RuntimeError(f"failed reading model term {sym}: {exc}") from exc
        elif r == bz.Result.UNSAT:
            res_str = "unsat"
        else:
            res_str = "timeout" if dt_ms >= timeout_ms * 0.85 else "unknown"
    except Exception as exc:
        res_str = "error"
        err_msg = str(exc)
    print(json.dumps({"seq": seq, "status": res_str, "version": VER, "raw_model": raw_model, "error": err_msg}), flush=True)
"#;

const PERSISTENT_CVC5_BRIDGE_PY: &str = r#"
import json, os, sys
import cvc5

def _ver():
    s = cvc5.Solver(cvc5.TermManager())
    v = s.getVersion() if hasattr(s, "getVersion") else getattr(cvc5, "__version__", "unknown")
    return v.decode("utf-8", errors="replace") if isinstance(v, bytes) else str(v)

VER = _ver()
print(json.dumps({"ready": True, "version": VER, "pid": os.getpid()}), flush=True)

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    seq = 0
    status = "unknown"
    raw_model = {}
    err_msg = None
    try:
        payload = json.loads(line)
        seq = int(payload.get("seq", 0))
        smt2 = payload["smt2"]
        timeout_ms = int(payload.get("timeout_ms", 15000))
        rlimit = int(payload.get("cvc5_rlimit", 10000000))
        use_fp16 = bool(payload.get("uses_fp16", False))
        tm = cvc5.TermManager()
        solver = cvc5.Solver(tm)
        solver.setOption("produce-models", "true")
        solver.setOption("seed", "1")
        solver.setOption("tlimit-per", str(timeout_ms))
        solver.setOption("rlimit-per", str(rlimit))
        if use_fp16:
            solver.setOption("fp-exp", "true")
        parser = cvc5.InputParser(solver)
        parser.setStringInput(cvc5.InputLanguage.SMT_LIB_2_6, smt2, "query.smt2")
        sm = parser.getSymbolManager()
        while True:
            cmd = parser.nextCommand()
            if cmd.isNull():
                break
            cmd_str = str(cmd).strip()
            if cmd_str == "(check-sat)":
                r = solver.checkSat()
                if r.isSat():
                    status = "sat"
                    for term in sm.getDeclaredTerms():
                        name = str(term)
                        try:
                            val = solver.getValue(term)
                            raw_model[name] = str(val)
                        except Exception as exc:
                            raise RuntimeError(f"failed reading model term {name}: {exc}") from exc
                elif r.isUnsat():
                    status = "unsat"
                else:
                    reason = str(r.getUnknownExplanation()) if hasattr(r, "getUnknownExplanation") else ""
                    status = "timeout" if "TIMEOUT" in reason.upper() else "unknown"
            else:
                cmd.invoke(solver, sm)
    except Exception as exc:
        status = "error"
        err_msg = str(exc)
    print(json.dumps({"seq": seq, "status": status, "version": VER, "raw_model": raw_model, "error": err_msg}), flush=True)
"#;

struct Z3WorkerEntry {
    bin: PathBuf,
    memory_limit_mb: u32,
    version: String,
    seq: u64,
    worker: PersistentWorker,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum BridgeWorkerKey {
    PythonBridge {
        py: PathBuf,
        kind: SolverKind,
    },
    NativeInteractive {
        bin: PathBuf,
        kind: SolverKind,
        rlimit: u64,
    },
}

struct BridgeWorkerEntry {
    key: BridgeWorkerKey,
    version: String,
    seq: u64,
    worker: PersistentWorker,
}

thread_local! {
    static Z3_SLOT: RefCell<Option<Z3WorkerEntry>> = const { RefCell::new(None) };
    static BITWUZLA_SLOT: RefCell<Option<BridgeWorkerEntry>> = const { RefCell::new(None) };
    static CVC5_SLOT: RefCell<Option<BridgeWorkerEntry>> = const { RefCell::new(None) };
    static VERSION_CACHE: RefCell<BTreeMap<(SolverKind, PathBuf), (String, bool)>> = const { RefCell::new(BTreeMap::new()) };
}

/// Diagnostic helper returning the live persistent worker OS PID on the current thread (if active).
pub fn current_thread_worker_pid(kind: SolverKind) -> Option<u32> {
    match kind {
        SolverKind::Z3 => Z3_SLOT.with(|s| s.borrow().as_ref().map(|e| e.worker.pid())),
        SolverKind::Bitwuzla => BITWUZLA_SLOT.with(|s| s.borrow().as_ref().map(|e| e.worker.pid())),
        SolverKind::Cvc5 => CVC5_SLOT.with(|s| s.borrow().as_ref().map(|e| e.worker.pid())),
    }
}

/// Kill and clear all persistent solver workers on the current thread (used by isolation tests).
pub fn reset_current_thread_workers() {
    Z3_SLOT.with(|s| {
        if let Some(mut e) = s.borrow_mut().take() {
            e.worker.kill_tree();
        }
    });
    BITWUZLA_SLOT.with(|s| {
        if let Some(mut e) = s.borrow_mut().take() {
            e.worker.kill_tree();
        }
    });
    CVC5_SLOT.with(|s| {
        if let Some(mut e) = s.borrow_mut().take() {
            e.worker.kill_tree();
        }
    });
}

fn extract_semver_token(txt: &str) -> Option<String> {
    for tok in txt.split_whitespace() {
        let clean = tok.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '.');
        let dots = clean.chars().filter(|&c| c == '.').count();
        if dots >= 1 && clean.bytes().next().is_some_and(|b| b.is_ascii_digit()) {
            return Some(clean.to_string());
        }
    }
    None
}

fn probe_native_version(exe: &Path, args: &[&str]) -> Option<String> {
    let args: Vec<_> = args.iter().map(|a| a.to_string()).collect();
    let (output, err, timed_out, success) =
        run_subprocess_with_timeout(exe, &args, &[], &[], 5_000).ok()?;
    if timed_out || !success {
        return None;
    }
    extract_semver_token(&format!("{output}\n{err}"))
}

fn spawn_z3_worker(bin: &Path, memory_limit_mb: u32) -> Result<Z3WorkerEntry, SmtError> {
    let mut cmd = Command::new(bin);
    cmd.args([
        "-smt2".to_string(),
        "-in".to_string(),
        format!("-memory:{memory_limit_mb}"),
    ]);
    let mut worker = PersistentWorker::spawn(&mut cmd)
        .map_err(|e| SmtError::SolverExec(format!("spawn z3 interactive worker: {e}")))?;
    let sentinel = "__SV_Z3_READY__";
    let probe =
        format!("(set-option :print-success false)\n(get-info :version)\n(echo \"{sentinel}\")\n");
    let resp = worker
        .transact(
            probe.as_bytes(),
            Instant::now() + Duration::from_secs(5),
            1024 * 1024,
            |buf| split_sentinel_line(buf, sentinel),
        )
        .map_err(|e| SmtError::SolverExec(format!("z3 startup handshake failed: {e}")))?;
    let txt = String::from_utf8_lossy(&resp.stdout);
    let version = extract_semver_token(&txt).unwrap_or_else(|| "unknown".into());
    Ok(Z3WorkerEntry {
        bin: bin.to_path_buf(),
        memory_limit_mb,
        version,
        seq: 0,
        worker,
    })
}

fn spawn_python_bridge_worker(
    py: &Path,
    kind: SolverKind,
    script: &str,
) -> Result<BridgeWorkerEntry, SmtError> {
    let mut cmd = Command::new(py);
    cmd.env("PYTHONDONTWRITEBYTECODE", "1")
        .args(["-I", "-B", "-u", "-c", script]);
    let mut worker = PersistentWorker::spawn(&mut cmd)
        .map_err(|e| SmtError::SolverExec(format!("spawn {} python bridge: {e}", kind.as_str())))?;
    let ready = worker
        .recv_until(
            Instant::now() + Duration::from_secs(10),
            1024 * 1024,
            split_first_newline,
        )
        .map_err(|e| {
            SmtError::SolverExec(format!(
                "{} bridge ready handshake failed: {e}",
                kind.as_str()
            ))
        })?;
    let line = String::from_utf8_lossy(&ready.stdout);
    let parsed: Value = serde_json::from_str(line.trim()).map_err(|e| {
        SmtError::SolverExec(format!(
            "{} bridge ready JSON parse error ({e}): {line}",
            kind.as_str()
        ))
    })?;
    let version = parsed
        .get("version")
        .and_then(Value::as_str)
        .unwrap_or("unknown")
        .to_string();
    Ok(BridgeWorkerEntry {
        key: BridgeWorkerKey::PythonBridge {
            py: py.to_path_buf(),
            kind,
        },
        version,
        seq: 0,
        worker,
    })
}

fn spawn_native_interactive_worker(
    bin: &Path,
    kind: SolverKind,
    rlimit: u64,
) -> Result<BridgeWorkerEntry, SmtError> {
    let mut cmd = Command::new(bin);
    match kind {
        SolverKind::Cvc5 => {
            cmd.args([
                "--lang=smt2".to_string(),
                "--interactive".to_string(),
                "--produce-models".to_string(),
                "--seed=1".to_string(),
                format!("--rlimit-per={rlimit}"),
            ]);
        }
        SolverKind::Bitwuzla => {
            cmd.args([
                "--smt2".to_string(),
                "--produce-models".to_string(),
                "--seed=1".to_string(),
            ]);
        }
        SolverKind::Z3 => {
            return Err(SmtError::SolverExec(
                "Z3 uses dedicated interactive worker".into(),
            ));
        }
    }
    let mut worker = PersistentWorker::spawn(&mut cmd).map_err(|e| {
        SmtError::SolverExec(format!("spawn native {} interactive: {e}", kind.as_str()))
    })?;
    let sentinel = "__SV_NATIVE_READY__";
    let probe = format!("(reset)\n(set-option :print-success false)\n(echo \"{sentinel}\")\n");
    let resp = worker
        .transact(
            probe.as_bytes(),
            Instant::now() + Duration::from_secs(4),
            1024 * 1024,
            |buf| split_sentinel_line(buf, sentinel),
        )
        .map_err(|e| {
            SmtError::SolverExec(format!(
                "native {} interactive handshake failed: {e}",
                kind.as_str()
            ))
        })?;
    let txt = String::from_utf8_lossy(&resp.stdout);
    if txt.contains("(error ") {
        worker.kill_tree();
        return Err(SmtError::SolverExec(format!(
            "native {} rejected interactive reset/echo: {txt}",
            kind.as_str()
        )));
    }
    let version = probe_native_version(bin, &["--version"]).unwrap_or_else(|| "unknown".into());
    Ok(BridgeWorkerEntry {
        key: BridgeWorkerKey::NativeInteractive {
            bin: bin.to_path_buf(),
            kind,
            rlimit,
        },
        version,
        seq: 0,
        worker,
    })
}

/// Fast zero-spawn check for a Python package (`bitwuzla` / `cvc5`) inside a venv's `site-packages`.
/// Returns:
/// - `Some(Some(ver))` if found (with version parsed from `*.dist-info` when available, else `"lazy"`)
/// - `Some(None)` if `site-packages` exists and does NOT contain the package
/// - `None` if no `site-packages` directory could be located next to `py` (fall back to live probe)
fn probe_venv_package_on_disk(py: &Path, pkg: &str) -> Option<Option<String>> {
    let mut sp_dirs = Vec::new();
    if let Some(scripts_dir) = py.parent() {
        sp_dirs.push(scripts_dir.join("Lib").join("site-packages"));
        if let Some(venv_root) = scripts_dir.parent() {
            sp_dirs.push(venv_root.join("Lib").join("site-packages"));
        }
    }
    let sp = sp_dirs.into_iter().find(|d| d.is_dir())?;
    let Ok(entries) = std::fs::read_dir(&sp) else {
        return None;
    };
    let pkg_lc = pkg.to_ascii_lowercase();
    let dist_prefix = format!("{pkg_lc}-");
    let mut found_any = false;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        let lower = name_str.to_ascii_lowercase();
        if let Some(rest) = lower.strip_prefix(&dist_prefix) {
            if let Some(ver) = rest.strip_suffix(".dist-info") {
                if !ver.is_empty() {
                    return Some(Some(ver.to_string()));
                }
            }
        }
        if lower == pkg_lc
            || lower.starts_with(&format!("{pkg_lc}."))
            || lower.starts_with(&format!("{pkg_lc}_"))
        {
            found_any = true;
        }
    }
    if found_any {
        Some(Some("lazy".to_string()))
    } else {
        Some(None)
    }
}

fn ensure_python_bridge_ready(
    py: &Path,
    kind: SolverKind,
    script: &str,
) -> Result<String, SmtError> {
    let slot_ref = match kind {
        SolverKind::Bitwuzla => &BITWUZLA_SLOT,
        SolverKind::Cvc5 => &CVC5_SLOT,
        SolverKind::Z3 => return Err(SmtError::SolverExec("Z3 does not use python bridge".into())),
    };
    let target_key = BridgeWorkerKey::PythonBridge {
        py: py.to_path_buf(),
        kind,
    };
    slot_ref.with(|cell| {
        let mut slot = cell.borrow_mut();
        let reuse = slot
            .as_mut()
            .is_some_and(|e| e.key == target_key && e.worker.is_alive());
        if !reuse {
            if let Some(mut old) = slot.take() {
                old.worker.kill_tree();
            }
            let entry = spawn_python_bridge_worker(py, kind, script)?;
            let ver = entry.version.clone();
            *slot = Some(entry);
            Ok(ver)
        } else {
            Ok(slot
                .as_ref()
                .map_or_else(|| "unknown".into(), |e| e.version.clone()))
        }
    })
}

impl SolverDispatcher {
    pub fn discover(config: SolverConfig) -> Self {
        let probe_z3 = matches!(config.choice, SolverChoice::Auto | SolverChoice::Z3);
        let probe_bw = matches!(config.choice, SolverChoice::Auto | SolverChoice::Bitwuzla);
        let probe_cvc5 = matches!(config.choice, SolverChoice::Auto | SolverChoice::Cvc5);

        let resolved = ResolvedToolchain::resolve_solver_tools(
            None,
            &ToolOverrides {
                z3_bin: config.z3_bin.clone(),
                bitwuzla_bin: config.bitwuzla_bin.clone(),
                cvc5_bin: config.cvc5_bin.clone(),
                python_bin: config.python_bin.clone(),
                ..Default::default()
            },
            probe_z3,
            probe_bw,
            probe_cvc5,
        );
        let python_bridge_exe = resolved.python_bin;

        let unavailable = |kind: SolverKind| SolverCapability {
            kind,
            available: false,
            version: "unavailable".to_string(),
            execution_mode: "unavailable".to_string(),
            binary_path: None,
        };

        let z3 = if !probe_z3 {
            unavailable(SolverKind::Z3)
        } else if let Some(p) = resolved.z3_bin.filter(|p| p.is_file()) {
            // Zero-spawn lazy discovery: worker spawns on the thread that first runs a query
            // and populates exact handshake version (`entry.version`) in every `SolverOutcome`.
            let ver = Z3_SLOT
                .with(|cell| {
                    cell.borrow()
                        .as_ref()
                        .filter(|e| e.bin == p)
                        .map(|e| e.version.clone())
                })
                .unwrap_or_else(|| "lazy".to_string());
            SolverCapability {
                kind: SolverKind::Z3,
                available: true,
                version: ver,
                execution_mode: "native_cli".to_string(),
                binary_path: Some(p),
            }
        } else {
            unavailable(SolverKind::Z3)
        };

        let bitwuzla = if !probe_bw {
            unavailable(SolverKind::Bitwuzla)
        } else if let Some(p) = resolved.bitwuzla_bin.filter(|p| p.is_file()) {
            SolverCapability {
                kind: SolverKind::Bitwuzla,
                available: true,
                version: "lazy".to_string(),
                execution_mode: "native_cli".to_string(),
                binary_path: Some(p),
            }
        } else if let Some(py) = &python_bridge_exe {
            let cached = VERSION_CACHE
                .with(|c| c.borrow().get(&(SolverKind::Bitwuzla, py.clone())).cloned());
            let ver = if let Some((v, ok)) = cached {
                ok.then_some(v)
            } else if let Some(disk_hit) = probe_venv_package_on_disk(py, "bitwuzla") {
                match disk_hit {
                    Some(v) => {
                        VERSION_CACHE.with(|c| {
                            c.borrow_mut()
                                .insert((SolverKind::Bitwuzla, py.clone()), (v.clone(), true));
                        });
                        Some(v)
                    }
                    None => {
                        VERSION_CACHE.with(|c| {
                            c.borrow_mut()
                                .insert((SolverKind::Bitwuzla, py.clone()), (String::new(), false));
                        });
                        None
                    }
                }
            } else {
                match ensure_python_bridge_ready(
                    py,
                    SolverKind::Bitwuzla,
                    PERSISTENT_BITWUZLA_BRIDGE_PY,
                ) {
                    Ok(v) => {
                        VERSION_CACHE.with(|c| {
                            c.borrow_mut()
                                .insert((SolverKind::Bitwuzla, py.clone()), (v.clone(), true));
                        });
                        Some(v)
                    }
                    Err(_) => {
                        VERSION_CACHE.with(|c| {
                            c.borrow_mut()
                                .insert((SolverKind::Bitwuzla, py.clone()), (String::new(), false));
                        });
                        None
                    }
                }
            };
            if let Some(v) = ver {
                SolverCapability {
                    kind: SolverKind::Bitwuzla,
                    available: true,
                    version: v,
                    execution_mode: "venv_smt2_bridge".to_string(),
                    binary_path: Some(py.clone()),
                }
            } else {
                unavailable(SolverKind::Bitwuzla)
            }
        } else {
            unavailable(SolverKind::Bitwuzla)
        };

        let cvc5 = if !probe_cvc5 {
            unavailable(SolverKind::Cvc5)
        } else if let Some(p) = resolved.cvc5_bin.filter(|p| p.is_file()) {
            SolverCapability {
                kind: SolverKind::Cvc5,
                available: true,
                version: "lazy".to_string(),
                execution_mode: "native_cli".to_string(),
                binary_path: Some(p),
            }
        } else if let Some(py) = &python_bridge_exe {
            let cached =
                VERSION_CACHE.with(|c| c.borrow().get(&(SolverKind::Cvc5, py.clone())).cloned());
            let ver = if let Some((v, ok)) = cached {
                ok.then_some(v)
            } else if let Some(disk_hit) = probe_venv_package_on_disk(py, "cvc5") {
                match disk_hit {
                    Some(v) => {
                        VERSION_CACHE.with(|c| {
                            c.borrow_mut()
                                .insert((SolverKind::Cvc5, py.clone()), (v.clone(), true));
                        });
                        Some(v)
                    }
                    None => {
                        VERSION_CACHE.with(|c| {
                            c.borrow_mut()
                                .insert((SolverKind::Cvc5, py.clone()), (String::new(), false));
                        });
                        None
                    }
                }
            } else {
                match ensure_python_bridge_ready(py, SolverKind::Cvc5, PERSISTENT_CVC5_BRIDGE_PY) {
                    Ok(v) => {
                        VERSION_CACHE.with(|c| {
                            c.borrow_mut()
                                .insert((SolverKind::Cvc5, py.clone()), (v.clone(), true));
                        });
                        Some(v)
                    }
                    Err(_) => {
                        VERSION_CACHE.with(|c| {
                            c.borrow_mut()
                                .insert((SolverKind::Cvc5, py.clone()), (String::new(), false));
                        });
                        None
                    }
                }
            };
            if let Some(v) = ver {
                SolverCapability {
                    kind: SolverKind::Cvc5,
                    available: true,
                    version: v,
                    execution_mode: "venv_smt2_bridge".to_string(),
                    binary_path: Some(py.clone()),
                }
            } else {
                unavailable(SolverKind::Cvc5)
            }
        } else {
            unavailable(SolverKind::Cvc5)
        };

        Self {
            config,
            z3,
            bitwuzla,
            cvc5,
            python_bridge_exe,
            solve_calls: Arc::new(AtomicU64::new(0)),
        }
    }

    pub fn solve_calls(&self) -> u64 {
        self.solve_calls.load(Ordering::Relaxed)
    }

    pub fn reset_solve_calls(&self) {
        self.solve_calls.store(0, Ordering::Relaxed);
    }

    pub fn capability(&self, kind: SolverKind) -> &SolverCapability {
        match kind {
            SolverKind::Z3 => &self.z3,
            SolverKind::Bitwuzla => &self.bitwuzla,
            SolverKind::Cvc5 => &self.cvc5,
        }
    }

    /// Select solver for a query based on `SolverChoice` and query logic.
    pub fn pick_solver(&self, spec: &SmtQuerySpec) -> Result<SolverKind, SmtError> {
        match self.config.choice {
            SolverChoice::Z3 => {
                if self.z3.available {
                    Ok(SolverKind::Z3)
                } else {
                    Err(SmtError::SolverUnavailable("z3 is not available".into()))
                }
            }
            SolverChoice::Bitwuzla => {
                if self.bitwuzla.available {
                    Ok(SolverKind::Bitwuzla)
                } else {
                    Err(SmtError::SolverUnavailable(
                        "bitwuzla is not available".into(),
                    ))
                }
            }
            SolverChoice::Cvc5 => {
                if self.cvc5.available {
                    Ok(SolverKind::Cvc5)
                } else {
                    Err(SmtError::SolverUnavailable("cvc5 is not available".into()))
                }
            }
            SolverChoice::Auto => {
                let uses_fp = spec.logic.contains("FP");
                let large_fp = uses_fp && (spec.declarations.len() + spec.assertions.len() > 45);
                if large_fp && self.bitwuzla.available {
                    Ok(SolverKind::Bitwuzla)
                } else if self.z3.available {
                    Ok(SolverKind::Z3)
                } else if self.bitwuzla.available {
                    Ok(SolverKind::Bitwuzla)
                } else if self.cvc5.available {
                    Ok(SolverKind::Cvc5)
                } else {
                    Err(SmtError::SolverUnavailable(
                        "no SMT solver (z3/bitwuzla/cvc5) is available".into(),
                    ))
                }
            }
        }
    }

    /// Solve a single query deterministically (validates portability & exports `.smt2` only if configured).
    pub fn solve(&self, spec: &SmtQuerySpec) -> Result<SolverOutcome, SmtError> {
        self.solve_with_timeout(spec, self.config.timeout_ms)
    }

    pub fn solve_with_timeout(
        &self,
        spec: &SmtQuerySpec,
        timeout_ms: u64,
    ) -> Result<SolverOutcome, SmtError> {
        let primary = if job_deadline_expired() {
            self.pick_solver(spec).unwrap_or(SolverKind::Z3)
        } else {
            self.pick_solver(spec)?
        };
        let out = self.solve_on(spec, primary, timeout_ms)?;
        // In Auto mode, if Z3 times out or returns unknown on an FP query, try Bitwuzla!
        if self.config.choice == SolverChoice::Auto
            && primary == SolverKind::Z3
            && spec.logic.contains("FP")
            && matches!(out.status, SolverStatus::Timeout | SolverStatus::Unknown)
            && self.bitwuzla.available
            && !job_deadline_expired()
        {
            return self.solve_on(spec, SolverKind::Bitwuzla, timeout_ms);
        }
        Ok(out)
    }

    /// Solve a batch of independent queries in parallel via `rayon` while preserving exact order.
    pub fn solve_batch(&self, specs: &[SmtQuerySpec]) -> Vec<Result<SolverOutcome, SmtError>> {
        let deadline = current_job_deadline();
        specs
            .par_iter()
            .map(|s| {
                let _guard = enter_absolute_job_deadline(deadline);
                self.solve(s)
            })
            .collect()
    }

    pub fn solve_on(
        &self,
        spec: &SmtQuerySpec,
        kind: SolverKind,
        timeout_ms: u64,
    ) -> Result<SolverOutcome, SmtError> {
        let timeout_ms = if let Some(deadline) = current_job_deadline() {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Ok(SolverOutcome {
                    status: SolverStatus::Timeout,
                    solver: kind,
                    solver_version: "deadline".into(),
                    execution_mode: "deadline_guard".into(),
                    logic: spec.logic.clone(),
                    query_sha256: sv_ir::sha256_hex(spec.core_script().as_bytes()),
                    elapsed_ms: 0,
                    model: Default::default(),
                    raw_model: Default::default(),
                    error_message: Some("job_deadline_expired".into()),
                    exported_smt2_path: None,
                });
            }
            let ms = u64::try_from(remaining.as_millis())
                .unwrap_or(u64::MAX)
                .max(1);
            if timeout_ms == 0 {
                ms
            } else {
                timeout_ms.min(ms)
            }
        } else {
            timeout_ms
        };
        self.solve_calls.fetch_add(1, Ordering::Relaxed);
        let core = spec.core_script();
        let qhash = sv_ir::sha256_hex(core.as_bytes());
        let portable_doc = spec.portable_document(&core, &qhash)?;
        let exported = if let Some(dir) = &self.config.smt_out_dir {
            std::fs::create_dir_all(dir)?;
            let safe_id: String = spec
                .query_id
                .chars()
                .take(36)
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                        c
                    } else {
                        '_'
                    }
                })
                .collect();
            // Bind both the original obligation identity and the complete query body.
            let identity = sv_ir::sha256_hex(portable_doc.as_bytes());
            let fname = format!("{safe_id}_{identity}_{}.smt2", &qhash[..12]);
            let p = dir.join(fname);
            std::fs::write(&p, portable_doc.as_bytes())?;
            Some(p)
        } else {
            None
        };

        let cap = self.capability(kind);
        if !cap.available {
            return Err(SmtError::SolverUnavailable(format!(
                "{} is unavailable",
                kind.as_str()
            )));
        }

        let t0 = Instant::now();
        let outcome = match (kind, cap.execution_mode.as_str()) {
            (SolverKind::Z3, "native_cli") => {
                self.run_z3_persistent(&spec.logic, &core, cap, timeout_ms, qhash, exported, t0)?
            }
            (SolverKind::Bitwuzla, "native_cli") => {
                self.run_native_smt2_cli(spec, cap, timeout_ms, qhash, exported, t0)?
            }
            (SolverKind::Cvc5, "native_cli") => {
                self.run_native_smt2_cli(spec, cap, timeout_ms, qhash, exported, t0)?
            }
            (SolverKind::Bitwuzla, "venv_smt2_bridge") => self.run_python_bridge_persistent(
                spec,
                &portable_doc,
                cap,
                PERSISTENT_BITWUZLA_BRIDGE_PY,
                timeout_ms,
                qhash,
                exported,
                t0,
            )?,
            (SolverKind::Cvc5, "venv_smt2_bridge") => self.run_python_bridge_persistent(
                spec,
                &portable_doc,
                cap,
                PERSISTENT_CVC5_BRIDGE_PY,
                timeout_ms,
                qhash,
                exported,
                t0,
            )?,
            _ => {
                return Err(SmtError::SolverExec(format!(
                    "unsupported solver mode {} / {}",
                    kind.as_str(),
                    cap.execution_mode
                )))
            }
        };
        if let Some(path) = &outcome.exported_smt2_path {
            let record = serde_json::json!({
                "query_sha256": outcome.query_sha256,
                "solver": outcome.solver,
                "solver_version": outcome.solver_version,
                "execution_mode": outcome.execution_mode,
                "status": outcome.status,
                "timeout_ms": timeout_ms,
                "resource_limit": if outcome.solver == SolverKind::Cvc5 {
                    format!("{} cvc5 resource units", self.config.cvc5_rlimit)
                } else {
                    format!("{} MB", self.config.memory_limit_mb)
                }
            });
            std::fs::write(path.with_extension("result.json"), record.to_string())?;
            let ledger = std::env::var_os("SV_SMT_DISPATCH_LOG")
                .map(PathBuf::from)
                .or_else(|| {
                    std::env::var_os("SV_CONTROL_LEDGER")
                        .and_then(|_| path.parent().map(|dir| dir.join("control.dispatch")))
                });
            if let Some(log) = ledger {
                use std::io::Write;
                let event = serde_json::json!({ "file": path.file_name().and_then(|s| s.to_str()),
                    "result": record });
                std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(log)?
                    .write_all(format!("{event}\n").as_bytes())?;
            }
        }
        Ok(outcome)
    }

    fn elapsed_or_zero(&self, t0: Instant) -> u64 {
        if self.config.deterministic_timing {
            0
        } else {
            t0.elapsed().as_millis() as u64
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn make_outcome(
        &self,
        status: SolverStatus,
        cap: &SolverCapability,
        logic: &str,
        query_sha256: String,
        exported: Option<PathBuf>,
        t0: Instant,
        model: BTreeMap<String, SmtModelValue>,
        raw_model: BTreeMap<String, String>,
        error_message: Option<String>,
    ) -> SolverOutcome {
        SolverOutcome {
            status,
            solver: cap.kind,
            solver_version: cap.version.clone(),
            execution_mode: cap.execution_mode.clone(),
            logic: logic.to_string(),
            query_sha256,
            elapsed_ms: self.elapsed_or_zero(t0),
            model,
            raw_model,
            error_message,
            exported_smt2_path: exported,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_z3_persistent(
        &self,
        logic: &str,
        core_script: &str,
        cap: &SolverCapability,
        timeout_ms: u64,
        query_sha256: String,
        exported: Option<PathBuf>,
        t0: Instant,
    ) -> Result<SolverOutcome, SmtError> {
        let bin = cap
            .binary_path
            .as_ref()
            .ok_or_else(|| SmtError::SolverUnavailable("missing z3 path".into()))?;
        let hard_deadline = solver_wait_deadline(timeout_ms, 2_000);

        Z3_SLOT.with(|cell| {
            let mut slot = cell.borrow_mut();
            let reuse = slot.as_mut().is_some_and(|e| {
                e.bin == *bin
                    && e.memory_limit_mb == self.config.memory_limit_mb
                    && e.worker.is_alive()
            });
            if !reuse {
                if let Some(mut old) = slot.take() {
                    old.worker.kill_tree();
                }
                match spawn_z3_worker(bin, self.config.memory_limit_mb) {
                    Ok(entry) => *slot = Some(entry),
                    Err(e) => {
                        return Ok(self.make_outcome(
                            SolverStatus::Error,
                            cap,
                            logic,
                            query_sha256,
                            exported,
                            t0,
                            BTreeMap::new(),
                            BTreeMap::new(),
                            Some(e.to_string()),
                        ));
                    }
                }
            }

            let Some(entry) = slot.as_mut() else {
                return Err(SmtError::SolverExec("z3 worker slot missing".into()));
            };
            let worker_ver = entry.version.clone();
            entry.seq = entry.seq.saturating_add(1);
            let seq = entry.seq;
            let sync_sentinel = format!("__SV_SYNC_{seq}__");
            let payload = format!(
                "(reset)\n\
                 (set-option :print-success false)\n\
                 (set-option :produce-models true)\n\
                 (set-option :smt.random_seed 1)\n\
                 (set-option :smt.threads 1)\n\
                 (set-option :timeout {timeout_ms})\n\
                 {core_script}\
                 (get-info :reason-unknown)\n\
                 (echo \"{sync_sentinel}\")\n"
            );

            let resp = match entry.worker.transact(
                payload.as_bytes(),
                hard_deadline,
                SOLVER_OUTPUT_LIMIT_BYTES,
                |buf| split_sentinel_line(buf, &sync_sentinel),
            ) {
                Ok(r) => r,
                Err(WorkerFailure::Timeout) => {
                    if let Some(mut dead) = slot.take() {
                        dead.worker.kill_tree();
                    }
                    let mut out = self.make_outcome(
                        SolverStatus::Timeout,
                        cap,
                        logic,
                        query_sha256,
                        exported,
                        t0,
                        BTreeMap::new(),
                        BTreeMap::new(),
                        Some("z3 persistent worker watchdog timeout".into()),
                    );
                    out.solver_version = worker_ver;
                    return Ok(out);
                }
                Err(fail) => {
                    if let Some(mut dead) = slot.take() {
                        dead.worker.kill_tree();
                    }
                    let mut out = self.make_outcome(
                        SolverStatus::Error,
                        cap,
                        logic,
                        query_sha256,
                        exported,
                        t0,
                        BTreeMap::new(),
                        BTreeMap::new(),
                        Some(format!("z3 persistent worker failure: {fail}")),
                    );
                    out.solver_version = worker_ver;
                    return Ok(out);
                }
            };

            let stdout = String::from_utf8_lossy(&resp.stdout);
            let stderr = String::from_utf8_lossy(&resp.stderr);
            let first_line = stdout
                .lines()
                .map(str::trim)
                .find(|l| !l.is_empty() && l.trim_matches('"') != sync_sentinel)
                .unwrap_or("");

            let status = if stdout.contains("(error ")
                || stdout
                    .lines()
                    .filter(|l| matches!(l.trim(), "sat" | "unsat" | "unknown" | "timeout"))
                    .count()
                    != 1
            {
                SolverStatus::Error
            } else {
                match first_line {
                    "sat" => SolverStatus::Sat,
                    "unsat" => SolverStatus::Unsat,
                    "unknown" if stdout.to_ascii_lowercase().contains("timeout") => {
                        SolverStatus::Timeout
                    }
                    "unknown" => SolverStatus::Unknown,
                    "timeout" => SolverStatus::Timeout,
                    _ => {
                        if stdout.to_ascii_lowercase().contains("timeout")
                            || stderr.to_ascii_lowercase().contains("timeout")
                        {
                            SolverStatus::Timeout
                        } else {
                            SolverStatus::Error
                        }
                    }
                }
            };

            // Strict isolation: on any timeout or protocol error, kill Job Object tree and force fresh worker rebuild.
            if matches!(status, SolverStatus::Timeout | SolverStatus::Error) {
                if let Some(mut dead) = slot.take() {
                    dead.worker.kill_tree();
                }
                let err_msg = if status == SolverStatus::Error {
                    Some(format!(
                        "z3 output: {first_line} | stderr: {}",
                        stderr.trim()
                    ))
                } else {
                    Some("z3 query timeout".into())
                };
                let mut out = self.make_outcome(
                    status,
                    cap,
                    logic,
                    query_sha256,
                    exported,
                    t0,
                    BTreeMap::new(),
                    BTreeMap::new(),
                    err_msg,
                );
                out.solver_version = worker_ver;
                return Ok(out);
            }

            // On SAT, extract the model directly from the live Z3 session without re-solving!
            let (model, raw_model) = if status == SolverStatus::Sat {
                let model_sentinel = format!("__SV_MODEL_{seq}__");
                let model_req = format!("(get-model)\n(echo \"{model_sentinel}\")\n");
                let response = entry.worker.transact(
                    model_req.as_bytes(),
                    hard_deadline,
                    SOLVER_OUTPUT_LIMIT_BYTES,
                    |buf| split_sentinel_line(buf, &model_sentinel),
                );
                match response.and_then(|r| framed_model(&r.stdout, &model_sentinel)) {
                    Ok(model) => model,
                    Err(failure) => {
                        slot.take();
                        let failed = if failure == WorkerFailure::Timeout {
                            SolverStatus::Timeout
                        } else {
                            SolverStatus::Error
                        };
                        return Ok(self.make_outcome(
                            failed,
                            cap,
                            logic,
                            query_sha256,
                            exported,
                            t0,
                            BTreeMap::new(),
                            BTreeMap::new(),
                            Some(failure.to_string()),
                        ));
                    }
                }
            } else {
                (BTreeMap::new(), BTreeMap::new())
            };

            let mut out = self.make_outcome(
                status,
                cap,
                logic,
                query_sha256,
                exported,
                t0,
                model,
                raw_model,
                None,
            );
            out.solver_version = worker_ver;
            Ok(out)
        })
    }

    fn run_native_smt2_cli(
        &self,
        spec: &SmtQuerySpec,
        cap: &SolverCapability,
        timeout_ms: u64,
        query_sha256: String,
        exported: Option<PathBuf>,
        t0: Instant,
    ) -> Result<SolverOutcome, SmtError> {
        let bin = cap
            .binary_path
            .as_ref()
            .ok_or_else(|| SmtError::SolverUnavailable("missing native solver binary".into()))?;
        let slot_ref = match cap.kind {
            SolverKind::Bitwuzla => &BITWUZLA_SLOT,
            SolverKind::Cvc5 => &CVC5_SLOT,
            SolverKind::Z3 => {
                return Err(SmtError::SolverExec(
                    "Z3 requires its persistent Z3 adapter".into(),
                ))
            }
        };
        let target_key = BridgeWorkerKey::NativeInteractive {
            bin: bin.clone(),
            kind: cap.kind,
            rlimit: self.config.cvc5_rlimit,
        };
        let core_script = spec.core_script();
        let hard_deadline = solver_wait_deadline(timeout_ms, 2_000);

        // Attempt persistent interactive mode first; fall back to one-shot CLI if binary lacks interactive reset/echo.
        let interactive_attempt: Option<Result<SolverOutcome, SmtError>> = slot_ref.with(|cell| {
            let mut slot = cell.borrow_mut();
            let reuse = slot
                .as_mut()
                .is_some_and(|e| e.key == target_key && e.worker.is_alive());
            if !reuse {
                if let Some(mut old) = slot.take() {
                    old.worker.kill_tree();
                }
                match spawn_native_interactive_worker(bin, cap.kind, self.config.cvc5_rlimit) {
                    Ok(entry) => *slot = Some(entry),
                    Err(_) => return None,
                }
            }
            let entry = slot.as_mut()?;
            entry.seq = entry.seq.saturating_add(1);
            let seq = entry.seq;
            let sync_sentinel = format!("__SV_NATIVE_{seq}__");
            let mut preamble = String::from(
                "(reset)\n(set-option :print-success false)\n(set-option :produce-models true)\n",
            );
            if cap.kind == SolverKind::Cvc5 {
                preamble.push_str(&format!("(set-option :tlimit-per {timeout_ms})\n"));
                if spec.uses_fp16() {
                    preamble.push_str("(set-option :fp-exp true)\n");
                }
            }
            let payload = format!("{preamble}{core_script}(echo \"{sync_sentinel}\")\n");
            let resp = match entry.worker.transact(
                payload.as_bytes(),
                hard_deadline,
                SOLVER_OUTPUT_LIMIT_BYTES,
                |buf| split_sentinel_line(buf, &sync_sentinel),
            ) {
                Ok(r) => r,
                Err(WorkerFailure::Timeout) => {
                    if let Some(mut dead) = slot.take() {
                        dead.worker.kill_tree();
                    }
                    return Some(Ok(self.make_outcome(
                        SolverStatus::Timeout,
                        cap,
                        &spec.logic,
                        query_sha256.clone(),
                        exported.clone(),
                        t0,
                        BTreeMap::new(),
                        BTreeMap::new(),
                        Some("native interactive solver timeout".into()),
                    )));
                }
                Err(fail) => {
                    if let Some(mut dead) = slot.take() {
                        dead.worker.kill_tree();
                    }
                    return Some(Ok(self.make_outcome(
                        SolverStatus::Error,
                        cap,
                        &spec.logic,
                        query_sha256.clone(),
                        exported.clone(),
                        t0,
                        BTreeMap::new(),
                        BTreeMap::new(),
                        Some(format!("native interactive solver failure: {fail}")),
                    )));
                }
            };
            let stdout = String::from_utf8_lossy(&resp.stdout);
            let first_line = stdout
                .lines()
                .map(str::trim)
                .find(|l| !l.is_empty() && l.trim_matches('"') != sync_sentinel)
                .unwrap_or("");
            let status = if stdout.contains("(error ")
                || stdout
                    .lines()
                    .filter(|l| matches!(l.trim(), "sat" | "unsat" | "unknown" | "timeout"))
                    .count()
                    != 1
            {
                SolverStatus::Error
            } else {
                match first_line {
                    "sat" => SolverStatus::Sat,
                    "unsat" => SolverStatus::Unsat,
                    "unknown" => SolverStatus::Unknown,
                    "timeout" => SolverStatus::Timeout,
                    _ => SolverStatus::Error,
                }
            };
            if matches!(status, SolverStatus::Timeout | SolverStatus::Error) {
                if let Some(mut dead) = slot.take() {
                    dead.worker.kill_tree();
                }
                return Some(Ok(self.make_outcome(
                    status,
                    cap,
                    &spec.logic,
                    query_sha256.clone(),
                    exported.clone(),
                    t0,
                    BTreeMap::new(),
                    BTreeMap::new(),
                    Some(format!("native interactive status: {first_line}")),
                )));
            }
            let (model, raw_model) = if status == SolverStatus::Sat {
                let model_sentinel = format!("__SV_NATIVE_MODEL_{seq}__");
                let mreq = format!("(get-model)\n(echo \"{model_sentinel}\")\n");
                let response = entry.worker.transact(
                    mreq.as_bytes(),
                    hard_deadline,
                    SOLVER_OUTPUT_LIMIT_BYTES,
                    |buf| split_sentinel_line(buf, &model_sentinel),
                );
                match response.and_then(|r| framed_model(&r.stdout, &model_sentinel)) {
                    Ok(model) => model,
                    Err(failure) => {
                        slot.take();
                        let failed = if failure == WorkerFailure::Timeout {
                            SolverStatus::Timeout
                        } else {
                            SolverStatus::Error
                        };
                        return Some(Ok(self.make_outcome(
                            failed,
                            cap,
                            &spec.logic,
                            query_sha256.clone(),
                            exported.clone(),
                            t0,
                            BTreeMap::new(),
                            BTreeMap::new(),
                            Some(failure.to_string()),
                        )));
                    }
                }
            } else {
                (BTreeMap::new(), BTreeMap::new())
            };
            Some(Ok(self.make_outcome(
                status,
                cap,
                &spec.logic,
                query_sha256.clone(),
                exported.clone(),
                t0,
                model,
                raw_model,
                None,
            )))
        });

        if let Some(res) = interactive_attempt {
            return res;
        }

        let remaining_ms = || {
            solver_wait_deadline(timeout_ms, 2_000)
                .saturating_duration_since(Instant::now())
                .as_millis() as u64
        };
        // Fallback batch one-shot native CLI
        let stdin_doc = spec.to_portable_smt2()?;
        let args: Vec<String> = match cap.kind {
            SolverKind::Bitwuzla => vec![
                "--smt2".into(),
                "--seed=1".into(),
                "--produce-models".into(),
                format!("--time-limit={timeout_ms}"),
            ],
            SolverKind::Cvc5 => {
                let mut a = vec![
                    "--lang=smt2".into(),
                    "--seed=1".into(),
                    "--produce-models".into(),
                    format!("--tlimit-per={timeout_ms}"),
                    format!("--rlimit-per={}", self.config.cvc5_rlimit),
                ];
                if spec.uses_fp16() {
                    a.push("--fp-exp".into());
                }
                a
            }
            SolverKind::Z3 => {
                return Err(SmtError::SolverExec(
                    "Z3 requires its native Z3 adapter".into(),
                ))
            }
        };
        let (mut stdout, mut stderr, mut timed_out, mut success) =
            run_subprocess_with_timeout(bin, &args, &[], stdin_doc.as_bytes(), remaining_ms())?;
        if success && !timed_out && stdout.trim() == "sat" {
            (stdout, stderr, timed_out, success) = run_subprocess_with_timeout(
                bin,
                &args,
                &[],
                spec.to_solver_stdin_with_model()?.as_bytes(),
                remaining_ms(),
            )?;
        }
        if timed_out {
            return Ok(self.make_outcome(
                SolverStatus::Timeout,
                cap,
                &spec.logic,
                query_sha256,
                exported,
                t0,
                BTreeMap::new(),
                BTreeMap::new(),
                Some("native solver timeout".into()),
            ));
        }
        let first_line = stdout
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty())
            .unwrap_or("");
        let status = match first_line {
            _ if !success || stdout.contains("(error ") => SolverStatus::Error,
            "sat"
                if stdout.trim().split_once('\n').is_some_and(|(_, model)| {
                    model.trim().starts_with('(') && crate::smt2::single_expression(model.trim())
                }) =>
            {
                SolverStatus::Sat
            }
            "unsat" if stdout.trim() == "unsat" => SolverStatus::Unsat,
            "unknown" => SolverStatus::Unknown,
            _ => SolverStatus::Error,
        };
        let (model, raw_model) = if status == SolverStatus::Sat {
            parse_smt_model_sexpr(&stdout)
        } else {
            (BTreeMap::new(), BTreeMap::new())
        };
        Ok(self.make_outcome(
            status,
            cap,
            &spec.logic,
            query_sha256,
            exported,
            t0,
            model,
            raw_model,
            if status == SolverStatus::Error {
                Some(format!("{first_line} | {}", stderr.trim()))
            } else {
                None
            },
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_python_bridge_persistent(
        &self,
        spec: &SmtQuerySpec,
        portable_doc: &str,
        cap: &SolverCapability,
        bridge_script: &str,
        timeout_ms: u64,
        query_sha256: String,
        exported: Option<PathBuf>,
        t0: Instant,
    ) -> Result<SolverOutcome, SmtError> {
        let py = self
            .python_bridge_exe
            .as_ref()
            .ok_or_else(|| SmtError::SolverUnavailable("missing python venv bridge".into()))?;
        let slot_ref = match cap.kind {
            SolverKind::Bitwuzla => &BITWUZLA_SLOT,
            SolverKind::Cvc5 => &CVC5_SLOT,
            SolverKind::Z3 => {
                return Err(SmtError::SolverExec("Z3 does not use python bridge".into()))
            }
        };
        let target_key = BridgeWorkerKey::PythonBridge {
            py: py.clone(),
            kind: cap.kind,
        };
        let hard_deadline = solver_wait_deadline(timeout_ms, 4_000);

        slot_ref.with(|cell| {
            let mut slot = cell.borrow_mut();
            let reuse = slot
                .as_mut()
                .is_some_and(|e| e.key == target_key && e.worker.is_alive());
            if !reuse {
                if let Some(mut old) = slot.take() {
                    old.worker.kill_tree();
                }
                match spawn_python_bridge_worker(py, cap.kind, bridge_script) {
                    Ok(entry) => *slot = Some(entry),
                    Err(e) => {
                        return Ok(self.make_outcome(
                            SolverStatus::Error,
                            cap,
                            &spec.logic,
                            query_sha256,
                            exported,
                            t0,
                            BTreeMap::new(),
                            BTreeMap::new(),
                            Some(e.to_string()),
                        ));
                    }
                }
            }
            let Some(entry) = slot.as_mut() else {
                return Err(SmtError::SolverExec("bridge worker slot missing".into()));
            };
            let worker_ver = entry.version.clone();
            entry.seq = entry.seq.saturating_add(1);
            let seq = entry.seq;
            let payload = serde_json::json!({
                "seq": seq,
                "smt2": portable_doc,
                "timeout_ms": timeout_ms,
                "memory_limit_mb": self.config.memory_limit_mb,
                "cvc5_rlimit": self.config.cvc5_rlimit,
                "uses_fp16": spec.uses_fp16(),
            });
            let mut line_bytes = serde_json::to_vec(&payload)
                .map_err(|e| SmtError::SolverExec(format!("serialize bridge payload: {e}")))?;
            line_bytes.push(b'\n');

            let resp = match entry.worker.transact(
                &line_bytes,
                hard_deadline,
                SOLVER_OUTPUT_LIMIT_BYTES,
                split_first_newline,
            ) {
                Ok(r) => r,
                Err(WorkerFailure::Timeout) => {
                    if let Some(mut dead) = slot.take() {
                        dead.worker.kill_tree();
                    }
                    return Ok(self.make_outcome(
                        SolverStatus::Timeout,
                        cap,
                        &spec.logic,
                        query_sha256,
                        exported,
                        t0,
                        BTreeMap::new(),
                        BTreeMap::new(),
                        Some("persistent bridge watchdog timeout".into()),
                    ));
                }
                Err(fail) => {
                    if let Some(mut dead) = slot.take() {
                        dead.worker.kill_tree();
                    }
                    return Ok(self.make_outcome(
                        SolverStatus::Error,
                        cap,
                        &spec.logic,
                        query_sha256,
                        exported,
                        t0,
                        BTreeMap::new(),
                        BTreeMap::new(),
                        Some(format!("persistent bridge failure: {fail}")),
                    ));
                }
            };

            let stdout = String::from_utf8_lossy(&resp.stdout);
            let stderr = String::from_utf8_lossy(&resp.stderr);
            let line = stdout
                .lines()
                .rev()
                .map(str::trim)
                .find(|l| l.starts_with('{'))
                .unwrap_or("");
            let parsed: Value = match serde_json::from_str(line) {
                Ok(v) => v,
                Err(e) => {
                    if let Some(mut dead) = slot.take() {
                        dead.worker.kill_tree();
                    }
                    return Ok(self.make_outcome(
                        SolverStatus::Error,
                        cap,
                        &spec.logic,
                        query_sha256,
                        exported,
                        t0,
                        BTreeMap::new(),
                        BTreeMap::new(),
                        Some(format!(
                            "bridge JSON parse error ({e}): stdout='{stdout}' stderr='{stderr}'"
                        )),
                    ));
                }
            };
            let resp_seq = parsed.get("seq").and_then(Value::as_u64).unwrap_or(0);
            if resp_seq != seq {
                if let Some(mut dead) = slot.take() {
                    dead.worker.kill_tree();
                }
                return Ok(self.make_outcome(
                    SolverStatus::Error,
                    cap,
                    &spec.logic,
                    query_sha256,
                    exported,
                    t0,
                    BTreeMap::new(),
                    BTreeMap::new(),
                    Some(format!(
                        "bridge sequence mismatch: expected {seq}, got {resp_seq}"
                    )),
                ));
            }
            let mut status = match parsed
                .get("status")
                .and_then(Value::as_str)
                .unwrap_or("error")
            {
                "sat" => SolverStatus::Sat,
                "unsat" => SolverStatus::Unsat,
                "unknown" => SolverStatus::Unknown,
                "timeout" => SolverStatus::Timeout,
                _ => SolverStatus::Error,
            };
            if status == SolverStatus::Sat
                && !parsed.get("raw_model").is_some_and(|m| {
                    m.as_object()
                        .is_some_and(|o| o.values().all(Value::is_string))
                })
            {
                status = SolverStatus::Error;
            }
            // Strict isolation: kill & rebuild worker on any timeout or error
            if matches!(status, SolverStatus::Timeout | SolverStatus::Error) {
                if let Some(mut dead) = slot.take() {
                    dead.worker.kill_tree();
                }
            }
            let mut model = BTreeMap::new();
            let mut raw_model = BTreeMap::new();
            if let Some(rm) = parsed.get("raw_model").and_then(Value::as_object) {
                for (k, v) in rm {
                    if let Some(s) = v.as_str() {
                        raw_model.insert(k.clone(), s.to_string());
                        model.insert(k.clone(), parse_smt_term(s));
                    }
                }
            }
            let version = parsed
                .get("version")
                .and_then(Value::as_str)
                .map(String::from)
                .unwrap_or(worker_ver);
            let error_message = parsed
                .get("error")
                .and_then(Value::as_str)
                .map(String::from);
            Ok(SolverOutcome {
                status,
                solver: cap.kind,
                solver_version: version,
                execution_mode: cap.execution_mode.clone(),
                logic: spec.logic.clone(),
                query_sha256,
                elapsed_ms: self.elapsed_or_zero(t0),
                model,
                raw_model,
                error_message,
                exported_smt2_path: exported,
            })
        })
    }
}

type ParsedModel = (BTreeMap<String, SmtModelValue>, BTreeMap<String, String>);

fn framed_model(stdout: &[u8], marker: &str) -> Result<ParsedModel, WorkerFailure> {
    let invalid = || WorkerFailure::BrokenPipeOrExit("incomplete SMT model response".into());
    let text = std::str::from_utf8(stdout)
        .map_err(|_| invalid())?
        .trim_end();
    let (body, end) = text.rsplit_once('\n').ok_or_else(invalid)?;
    let body = body.trim();
    if end.trim().trim_matches('"') != marker
        || !body.starts_with('(')
        || body.contains("(error ")
        || !crate::smt2::single_expression(body)
    {
        return Err(invalid());
    }
    Ok(parse_smt_model_sexpr(body))
}

fn run_subprocess_with_timeout(
    exe: &Path,
    args: &[String],
    envs: &[(&str, &str)],
    stdin_bytes: &[u8],
    hard_timeout_ms: u64,
) -> Result<(String, String, bool, bool), SmtError> {
    let mut command = Command::new(exe);
    command.args(args).envs(envs.iter().copied());
    let output = sv_ir::subprocess::run_bounded(
        &mut command,
        stdin_bytes.to_vec(),
        Duration::from_millis(hard_timeout_ms),
        SOLVER_OUTPUT_LIMIT_BYTES,
    )?;
    match output {
        None => Ok((String::new(), String::new(), true, false)),
        Some(out) => Ok((
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
            false,
            out.status.success(),
        )),
    }
}

#[cfg(test)]
mod watchdog_tests {
    use super::*;

    #[test]
    fn blocked_stdin_is_interrupted_and_nonzero_exit_is_rejected() {
        let exe = ResolvedToolchain::resolve(None, &ToolOverrides::default())
            .python_bin
            .expect("python binary");
        let args = |script: &str| vec!["-I".into(), "-B".into(), "-c".into(), script.into()];
        let started = Instant::now();
        let (_, _, timed_out, success) = run_subprocess_with_timeout(
            &exe,
            &args("import time; time.sleep(8)"),
            &[("PYTHONDONTWRITEBYTECODE", "1")],
            &vec![0u8; 2 * 1024 * 1024],
            150,
        )
        .unwrap();
        assert!(timed_out && !success && started.elapsed() < Duration::from_secs(4));
        let (out, _, timed_out, success) = run_subprocess_with_timeout(
            &exe,
            &args("print('unsat'); raise SystemExit(7)"),
            &[],
            &[],
            4000,
        )
        .unwrap();
        assert_eq!(out.trim(), "unsat");
        assert!(!timed_out && !success);
    }
}
