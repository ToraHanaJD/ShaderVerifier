use crate::error::DxilError;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};
use sv_ir::subprocess::{split_first_newline, PersistentWorker, WorkerFailure};
use sv_ir::{sha256_file, ResolvedToolchain, ToolOverrides};

pub const PINNED_WIN_KITS_DXIL_SHA256: &str =
    "530c200f4d2e626eb0f35bd37561aa41360a1fe7ef4e18326d98d0fd3c45abd6";
// Windows SDK 10.0.26100.0 x64, Microsoft Windows signed validator 1.9.2602.17.
const SDK_DXIL_1_9_SHA256: &str =
    "db108ffef7bcecb984bdccf2b4725719d65b2ce7f1ebc40019dbe6c5a7016e09";
const VALIDATOR_OUTPUT_LIMIT_BYTES: usize = 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DxilValidationReceipt {
    pub dll_path: String,
    pub dll_sha256: String,
    pub pinned_sha256_matches: bool,
    pub validator_version: String,
    pub validator_status: String, // "valid" | "invalid" | "timeout" | "skipped_unavailable"
    #[serde(default)]
    pub validated_input_sha256: Option<String>,
    pub is_retail_signed: bool,
    pub diagnostics: Vec<String>,
}

const PERSISTENT_DXIL_COM_PY: &str = r#"
import ctypes, hashlib, json, os, sys, uuid

class GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]
    @classmethod
    def from_str(cls, s):
        u = uuid.UUID(s)
        return cls(u.time_low, u.time_mid, u.time_hi_version, (ctypes.c_ubyte * 8)(*u.bytes[8:]))

CLSID_VALIDATOR = GUID.from_str("8CA3E215-F728-4CF3-8CDD-88AF917587A1")
IID_VALIDATOR   = GUID.from_str("A6E82BD2-1FD7-4826-9811-2857E797F49A")
IID_VERSION     = GUID.from_str("B04F5B50-2059-4F12-A8FF-A1E0CDE1CC7E")
CLSID_LIBRARY   = GUID.from_str("6245D6AF-66E0-48FD-80B4-4D271796748C")
IID_LIBRARY     = GUID.from_str("E5204DC7-D18C-4C3C-BDFB-851673980FE7")

def vfn(obj, slot, restype, *argtypes):
    vt = ctypes.cast(obj, ctypes.POINTER(ctypes.c_void_p)).contents.value
    fn = ctypes.cast(vt + slot * ctypes.sizeof(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)).contents.value
    return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(fn)

def release(obj):
    if obj and obj.value:
        try: vfn(obj, 2, ctypes.c_uint32)(obj)
        except Exception: pass

def read_blob(b):
    if not b or not b.value: return b""
    p = vfn(b, 3, ctypes.c_void_p)(b)
    n = int(vfn(b, 4, ctypes.c_size_t)(b))
    return ctypes.string_at(p, n) if p and n > 0 else b""

CACHE = {}

def get_ctx(dll_path, comp_path):
    key = (dll_path, comp_path)
    if key in CACHE:
        return CACHE[key]
    val_dll = ctypes.WinDLL(dll_path)
    comp_dll = ctypes.WinDLL(comp_path)
    cv = val_dll.DxcCreateInstance
    cv.argtypes = [ctypes.POINTER(GUID), ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p)]
    cv.restype = ctypes.c_long
    cc = comp_dll.DxcCreateInstance
    cc.argtypes = [ctypes.POINTER(GUID), ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p)]
    cc.restype = ctypes.c_long
    val_ptr = ctypes.c_void_p(0)
    ver_ptr = ctypes.c_void_p(0)
    lib_ptr = ctypes.c_void_p(0)
    hr = cv(ctypes.byref(CLSID_VALIDATOR), ctypes.byref(IID_VALIDATOR), ctypes.byref(val_ptr))
    if hr < 0 or not val_ptr.value:
        raise RuntimeError(f"DxcCreateInstance(IDxcValidator) failed: 0x{hr & 0xffffffff:08x}")
    ver = ""
    is_internal = False
    qi = vfn(val_ptr, 0, ctypes.c_long, ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p))
    if qi(val_ptr, ctypes.byref(IID_VERSION), ctypes.byref(ver_ptr)) >= 0 and ver_ptr.value:
        maj, mino, flags = ctypes.c_uint32(0), ctypes.c_uint32(0), ctypes.c_uint32(0)
        if vfn(ver_ptr, 3, ctypes.c_long, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32))(ver_ptr, ctypes.byref(maj), ctypes.byref(mino)) >= 0:
            ver = f"{maj.value}.{mino.value}"
        if vfn(ver_ptr, 4, ctypes.c_long, ctypes.POINTER(ctypes.c_uint32))(ver_ptr, ctypes.byref(flags)) >= 0:
            is_internal = bool(flags.value & 2)
        release(ver_ptr)
    hr = cc(ctypes.byref(CLSID_LIBRARY), ctypes.byref(IID_LIBRARY), ctypes.byref(lib_ptr))
    if hr < 0 or not lib_ptr.value:
        release(val_ptr)
        raise RuntimeError(f"DxcCreateInstance(IDxcLibrary) failed: 0x{hr & 0xffffffff:08x}")
    ctx = (val_dll, comp_dll, val_ptr, lib_ptr, ver, is_internal)
    CACHE[key] = ctx
    return ctx

if len(sys.argv) == 3:
    _, _, validator, library, version, internal = get_ctx(*sys.argv[1:])
    release(library)
    release(validator)
    if not version or internal:
        sys.exit(1)
    print(version)
    sys.exit(0)

print(json.dumps({"ready": True, "pid": os.getpid()}), flush=True)

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    seq = 0
    status = "invalid"
    digest = None
    ver = ""
    diags = []
    blob_ptr, res_ptr, err_ptr = ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0)
    try:
        req = json.loads(line)
        seq = int(req.get("seq", 0))
        with open(req["dxil_path"], "rb") as f:
            data = f.read()
        digest = hashlib.sha256(data).hexdigest()
        _, _, val_ptr, lib_ptr, ver, is_internal = get_ctx(req["dll_path"], req["comp_path"])
        if is_internal:
            raise RuntimeError("dxil.dll reported internal validator flag")
        buf = ctypes.create_string_buffer(data, len(data))
        hr = vfn(lib_ptr, 7, ctypes.c_long, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p))(
            lib_ptr, ctypes.cast(buf, ctypes.c_void_p), len(data), 0, ctypes.byref(blob_ptr))
        if hr < 0 or not blob_ptr.value:
            raise RuntimeError(f"CreateBlob failed: 0x{hr & 0xffffffff:08x}")
        hr = vfn(val_ptr, 3, ctypes.c_long, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p))(
            val_ptr, blob_ptr, 0, ctypes.byref(res_ptr))
        if hr < 0 or not res_ptr.value:
            raise RuntimeError(f"IDxcValidator::Validate call failed: 0x{hr & 0xffffffff:08x}")
        vstatus = ctypes.c_long(-1)
        query_hr = vfn(res_ptr, 3, ctypes.c_long, ctypes.POINTER(ctypes.c_long))(res_ptr, ctypes.byref(vstatus))
        if query_hr < 0:
            raise RuntimeError(f"GetStatus failed: 0x{query_hr & 0xffffffff:08x}")
        if vstatus.value >= 0:
            status = "valid"
        else:
            vfn(res_ptr, 5, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(res_ptr, ctypes.byref(err_ptr))
            txt = read_blob(err_ptr).decode("utf-8", errors="replace").strip()
            if txt:
                diags.append(txt)
    except Exception as exc:
        diags.append(str(exc))
    finally:
        for p in (err_ptr, res_ptr, blob_ptr):
            release(p)
    print(json.dumps({"seq": seq, "status": status, "version": ver, "input_sha256": digest, "diagnostics": diags}), flush=True)
"#;

struct ValidatorWorkerEntry {
    py: PathBuf,
    dll_path: PathBuf,
    comp_path: PathBuf,
    seq: u64,
    worker: PersistentWorker,
}

thread_local! {
    static DXIL_VALIDATOR_SLOT: RefCell<Option<ValidatorWorkerEntry>> = const { RefCell::new(None) };
}

pub fn current_thread_validator_pid() -> Option<u32> {
    DXIL_VALIDATOR_SLOT.with(|s| s.borrow().as_ref().map(|e| e.worker.pid()))
}

/// Instantiate the same external validator and library as Pass 1, without
/// opening a shader, creating a receipt, or starting a persistent worker.
pub fn probe_validator_version(tools: &ResolvedToolchain) -> Option<String> {
    let dll = tools.dxil_dll.as_ref().filter(|p| p.is_file())?;
    if let Some(hash) = &tools.expected_dxil_sha256 {
        if !sha256_file(dll).ok()?.eq_ignore_ascii_case(hash) {
            return None;
        }
    }
    let mut cmd = Command::new(tools.python_bin.as_ref()?);
    cmd.args(["-I", "-B", "-c", PERSISTENT_DXIL_COM_PY])
        .arg(dll)
        .arg(tools.dxcompiler_dll.as_ref().filter(|p| p.is_file())?);
    let result =
        sv_ir::subprocess::run_bounded(&mut cmd, vec![], Duration::from_secs(5), 65536).ok()??;
    result
        .status
        .success()
        .then(|| String::from_utf8_lossy(&result.stdout).trim().to_owned())
        .filter(|v| !v.is_empty())
}

pub fn reset_current_thread_validator_worker() {
    DXIL_VALIDATOR_SLOT.with(|s| {
        if let Some(mut e) = s.borrow_mut().take() {
            e.worker.kill_tree();
        }
    });
}

fn spawn_validator_worker(
    py: &Path,
    dll_path: &Path,
    comp_path: &Path,
    deadline: Instant,
) -> Result<Result<ValidatorWorkerEntry, WorkerFailure>, DxilError> {
    let mut command = Command::new(py);
    command.env("PYTHONDONTWRITEBYTECODE", "1").args([
        "-I",
        "-B",
        "-u",
        "-c",
        PERSISTENT_DXIL_COM_PY,
    ]);
    let mut worker = PersistentWorker::spawn(&mut command)?;
    match worker.recv_until(deadline, VALIDATOR_OUTPUT_LIMIT_BYTES, split_first_newline) {
        Ok(resp) => {
            let line = String::from_utf8_lossy(&resp.stdout);
            let parsed: Value = serde_json::from_str(line.trim()).unwrap_or(Value::Null);
            if parsed.get("ready").and_then(Value::as_bool) != Some(true) {
                worker.kill_tree();
                return Ok(Err(WorkerFailure::BrokenPipeOrExit(format!(
                    "unexpected validator startup output: {line}"
                ))));
            }
            Ok(Ok(ValidatorWorkerEntry {
                py: py.to_path_buf(),
                dll_path: dll_path.to_path_buf(),
                comp_path: comp_path.to_path_buf(),
                seq: 0,
                worker,
            }))
        }
        Err(fail) => {
            worker.kill_tree();
            Ok(Err(fail))
        }
    }
}

/// Validate a `.dxil` file against external Windows Kits `dxil.dll` via a reusable per-thread
/// persistent COM bridge process (preserving 15s timeout, 1 MiB limit, and Job Object tree kill).
pub fn validate_with_external_dxil_dll(
    dxil_path: &Path,
    is_retail_signed: bool,
    explicit_dll: Option<&Path>,
) -> Result<DxilValidationReceipt, DxilError> {
    let resolved = ResolvedToolchain::resolve(
        None,
        &ToolOverrides {
            dxil_dll: explicit_dll.map(PathBuf::from),
            ..Default::default()
        },
    );
    validate_with_toolchain(dxil_path, is_retail_signed, &resolved, None)
}

pub fn validate_with_toolchain(
    dxil_path: &Path,
    is_retail_signed: bool,
    resolved: &ResolvedToolchain,
    profile_timeout_ms: Option<u64>,
) -> Result<DxilValidationReceipt, DxilError> {
    let Some(dll_path) = resolved.dxil_dll.as_ref() else {
        return Ok(DxilValidationReceipt {
            dll_path: String::new(),
            dll_sha256: String::new(),
            pinned_sha256_matches: false,
            validator_version: "unavailable".to_string(),
            validator_status: "skipped_unavailable".to_string(),
            validated_input_sha256: None,
            is_retail_signed,
            diagnostics: vec!["external dxil.dll not found".to_string()],
        });
    };
    if !dll_path.is_file() {
        return Ok(DxilValidationReceipt {
            dll_path: dll_path.display().to_string(),
            dll_sha256: String::new(),
            pinned_sha256_matches: false,
            validator_version: "unavailable".to_string(),
            validator_status: "skipped_unavailable".to_string(),
            validated_input_sha256: None,
            is_retail_signed,
            diagnostics: vec!["external dxil.dll not found".to_string()],
        });
    }
    let dll_sha256 = sha256_file(dll_path)?;
    let pinned_matches = [PINNED_WIN_KITS_DXIL_SHA256, SDK_DXIL_1_9_SHA256]
        .iter()
        .any(|hash| dll_sha256.eq_ignore_ascii_case(hash));
    if resolved
        .expected_dxil_sha256
        .as_ref()
        .is_some_and(|h| !h.eq_ignore_ascii_case(&dll_sha256))
    {
        return Err(DxilError::Validator(
            "profile dxil.dll digest mismatch".into(),
        ));
    }

    let (Some(py), Some(comp_path)) = (
        resolved.python_bin.as_ref().filter(|p| p.is_file()),
        resolved.dxcompiler_dll.as_ref().filter(|p| p.is_file()),
    ) else {
        return Ok(DxilValidationReceipt {
            dll_path: dll_path.display().to_string(),
            dll_sha256,
            pinned_sha256_matches: pinned_matches,
            validator_version: "sha256_only".to_string(),
            validator_status: "skipped_unavailable".to_string(),
            validated_input_sha256: None,
            is_retail_signed,
            diagnostics: vec![],
        });
    };

    let timeout = match std::env::var("SV_DXIL_VALIDATOR_TIMEOUT_MS") {
        Ok(value) => value
            .parse::<u64>()
            .ok()
            .filter(|&ms| ms > 0)
            .ok_or_else(|| DxilError::Validator("invalid SV_DXIL_VALIDATOR_TIMEOUT_MS".into()))?,
        Err(std::env::VarError::NotPresent) => profile_timeout_ms.unwrap_or(15_000),
        Err(e) => return Err(DxilError::Validator(e.to_string())),
    };
    let deadline = Instant::now()
        .checked_add(Duration::from_millis(timeout))
        .ok_or_else(|| DxilError::Validator("validator timeout exceeds clock range".into()))?;

    DXIL_VALIDATOR_SLOT.with(|cell| {
        let mut slot = cell.borrow_mut();
        let reuse = slot.as_mut().is_some_and(|e| {
            e.py == *py
                && e.dll_path == *dll_path
                && e.comp_path == *comp_path
                && e.worker.is_alive()
        });
        if !reuse {
            if let Some(mut old) = slot.take() {
                old.worker.kill_tree();
            }
            match spawn_validator_worker(py, dll_path, comp_path, deadline)? {
                Ok(entry) => *slot = Some(entry),
                Err(WorkerFailure::Timeout) => {
                    return Ok(DxilValidationReceipt {
                        dll_path: dll_path.display().to_string(),
                        dll_sha256,
                        pinned_sha256_matches: pinned_matches,
                        validator_version: "unknown".into(),
                        validator_status: "timeout".into(),
                        validated_input_sha256: None,
                        is_retail_signed,
                        diagnostics: vec![format!("external DXIL validator exceeded {timeout} ms")],
                    });
                }
                Err(fail) => {
                    return Err(DxilError::Validator(format!(
                        "validator bridge startup: {fail}"
                    )));
                }
            }
        }

        let Some(entry) = slot.as_mut() else {
            return Err(DxilError::Validator("validator worker slot missing".into()));
        };
        entry.seq = entry.seq.saturating_add(1);
        let seq = entry.seq;
        let req = serde_json::json!({
            "seq": seq,
            "dxil_path": dxil_path.display().to_string(),
            "dll_path": dll_path.display().to_string(),
            "comp_path": comp_path.display().to_string(),
        });
        let mut req_bytes = serde_json::to_vec(&req)
            .map_err(|e| DxilError::Validator(format!("serialize validator request: {e}")))?;
        req_bytes.push(b'\n');

        let resp = match entry.worker.transact(
            &req_bytes,
            deadline,
            VALIDATOR_OUTPUT_LIMIT_BYTES,
            split_first_newline,
        ) {
            Ok(r) => r,
            Err(WorkerFailure::Timeout) => {
                if let Some(mut dead) = slot.take() {
                    dead.worker.kill_tree();
                }
                return Ok(DxilValidationReceipt {
                    dll_path: dll_path.display().to_string(),
                    dll_sha256,
                    pinned_sha256_matches: pinned_matches,
                    validator_version: "unknown".into(),
                    validator_status: "timeout".into(),
                    validated_input_sha256: None,
                    is_retail_signed,
                    diagnostics: vec![format!("external DXIL validator exceeded {timeout} ms")],
                });
            }
            Err(fail) => {
                if let Some(mut dead) = slot.take() {
                    dead.worker.kill_tree();
                }
                return Err(DxilError::Validator(format!("validator bridge: {fail}")));
            }
        };

        let stdout = String::from_utf8_lossy(&resp.stdout);
        let line = stdout
            .lines()
            .rev()
            .find(|l| l.trim().starts_with('{'))
            .unwrap_or("");
        let parsed: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(e) => {
                if let Some(mut dead) = slot.take() {
                    dead.worker.kill_tree();
                }
                return Err(DxilError::Validator(format!(
                    "validator bridge JSON parse error: {e}"
                )));
            }
        };
        if parsed.get("seq").and_then(Value::as_u64) != Some(seq) {
            if let Some(mut dead) = slot.take() {
                dead.worker.kill_tree();
            }
            return Err(DxilError::Validator(
                "validator bridge sequence mismatch".into(),
            ));
        }

        let status = parsed
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or("invalid")
            .to_string();
        if !matches!(status.as_str(), "valid" | "invalid") {
            if let Some(mut dead) = slot.take() {
                dead.worker.kill_tree();
            }
            return Err(DxilError::Validator(
                "invalid validator response status".into(),
            ));
        }
        let version = parsed
            .get("version")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string();
        let diagnostics = parsed
            .get("diagnostics")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(String::from)
                    .collect()
            })
            .unwrap_or_default();

        Ok(DxilValidationReceipt {
            dll_path: dll_path.display().to_string(),
            dll_sha256,
            pinned_sha256_matches: pinned_matches,
            validator_version: version,
            validator_status: status,
            validated_input_sha256: parsed
                .get("input_sha256")
                .and_then(Value::as_str)
                .map(str::to_owned),
            is_retail_signed,
            diagnostics,
        })
    })
}

#[cfg(test)]
fn run_bridge(
    command: &mut Command,
    input: Vec<u8>,
    timeout_ms: u64,
) -> Result<Option<std::process::Output>, DxilError> {
    Ok(sv_ir::subprocess::run_bounded(
        command,
        input,
        Duration::from_millis(timeout_ms),
        VALIDATOR_OUTPUT_LIMIT_BYTES,
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validator_bridge_deadline_and_output_limit() {
        let py = ResolvedToolchain::resolve(None, &ToolOverrides::default())
            .python_bin
            .expect("python binary");
        let command = |source: &str| {
            let mut cmd = Command::new(&py);
            cmd.env("PYTHONDONTWRITEBYTECODE", "1")
                .args(["-I", "-B", "-c", source]);
            cmd
        };
        let started = std::time::Instant::now();
        assert!(
            run_bridge(&mut command("import time; time.sleep(8)"), vec![], 150)
                .unwrap()
                .is_none()
        );
        assert!(started.elapsed() < Duration::from_secs(3));
        assert!(run_bridge(&mut command("print('x' * (1024 * 1024 + 1))"), vec![], 4000).is_err());
    }

    #[test]
    fn persistent_validator_reuses_same_worker_pid() {
        let fixture =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../passes/tests/fixtures/raw_paths.dxil");
        reset_current_thread_validator_worker();
        let r1 = validate_with_external_dxil_dll(&fixture, false, None).unwrap();
        let pid1 = current_thread_validator_pid().expect("validator worker should stay alive");
        let r2 = validate_with_external_dxil_dll(&fixture, false, None).unwrap();
        let pid2 = current_thread_validator_pid().expect("validator worker should be reused");
        assert_eq!(pid1, pid2);
        assert_eq!(r1.validator_status, r2.validator_status);
        assert_eq!(r1.validator_status, "valid");
    }
}
