"""Standalone External Python IR Plugin Demo & Positive/Negative Control Suite.

STRICT ISOLATION:
  - Imports ONLY Python standard library modules (no verifier package required).
  - Communicates with the verifier strictly via JSON + CLI `verify-ir`.
  - Verifies the positive and negative controls + schema error exit code 3.
"""
import hashlib
import os
import json
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXE = ROOT / "shader-verifier.exe"
if (ROOT / "Cargo.toml").is_file():
    DEFAULT_EXE = ROOT / "target/release/shader-verifier.exe"
PROVER_EXE = Path(os.environ.get("SV_PLUGIN_PROVER", DEFAULT_EXE))
OUT_DIR = Path(os.environ.get("SV_PLUGIN_OUT_DIR", ROOT / "target" / "py_plugin_demo_out"))
FRONTEND_SHA = hashlib.sha256(b"py_plugin_demo:0.1.0").hexdigest()


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def write_canonical_json(path: Path, obj: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    path.write_bytes(text.encode("utf-8"))
    return path


def make_producer(tag: str) -> dict:
    return {
        "artifact_sha256": sha256_str(tag),
        "frontend_sha256": FRONTEND_SHA,
        "name": "py_plugin_demo",
        "version": "0.1.0",
    }


def make_compute_shared_ir(unit_id: str, local_x: int, shared_len: int, line: int) -> dict:
    return {
        "schema_version": "core_ssa_ir.v1",
        "producer": make_producer(f"{unit_id}:{local_x}:{shared_len}"),
        "unit_id": unit_id,
        "execution_model": {
            "stage": "cs",
            "entry_point": "CSMain",
            "local_size": [local_x, 1, 1],
            "wave_size": 32,
            "fp_model": {
                "mode": "StrictIEEE",
                "fp16_denorm": "preserve",
                "fp32_denorm": "preserve",
                "allow_contraction": False,
                "min_precision_as_fp16": False,
                "native_fp16": False,
            },
        },
        "resources": [],
        "shared_memory": [
            {
                "id": "sh_buf",
                "name": "gsWork",
                "elem_type": {"kind": "float", "width": 32},
                "element_count": shared_len,
                "byte_size": shared_len * 4,
                "alignment": 4,
                "provenance_id": "p_decl",
            }
        ],
        "provenance_table": [
            {
                "id": "p_decl",
                "file": "demo_kernel.dsl",
                "line": 5,
                "col": 1,
                "role": "declaration",
                "symbol": "gsWork",
            },
            {
                "id": "p_store",
                "file": "demo_kernel.dsl",
                "line": line,
                "col": 9,
                "role": "primary",
                "symbol": "gsWork[tid]",
            },
        ],
        "functions": [
            {
                "id": "fn_main",
                "name": "CSMain",
                "is_entry": True,
                "params": [],
                "return_type": {"kind": "void"},
                "blocks": [
                    {
                        "id": "bb_entry",
                        "phis": [],
                        "structured_control": None,
                        "instructions": [
                            {
                                "result": "tid",
                                "ty": {"kind": "int", "width": 32, "signed": False},
                                "op": {
                                    "op": "read_builtin",
                                    "builtin": "local_invocation_id",
                                    "component": 0,
                                },
                                "provenance_id": "p_store",
                            },
                            {
                                "result": None,
                                "ty": None,
                                "op": {
                                    "op": "store_shared",
                                    "shared_id": "sh_buf",
                                    "index": {"kind": "ssa", "id": "tid"},
                                    "member_indices": [],
                                    "value": {
                                        "kind": "const_float",
                                        "bits": 0x3F800000,
                                        "width": 32,
                                    },
                                },
                                "provenance_id": "p_store",
                            },
                        ],
                        "terminator": {"kind": "return", "value": None},
                    }
                ],
            }
        ],
    }


def make_fp_ps_ir(unit_id: str, mode: str, line: int) -> dict:
    """mode: 'identity_old' (x + 0.0), 'identity_new' (x * 1.0), 'mutated_new' (x + 1.0), 'opaque'."""
    insts = [
        {
            "result": "x",
            "ty": {"kind": "float", "width": 32},
            "op": {
                "op": "load_input",
                "sig_id": 0,
                "semantic": "TEXCOORD",
                "semantic_index": 0,
                "row": 0,
                "col": 0,
            },
            "provenance_id": "p_expr",
        }
    ]
    if mode == "identity_old":
        insts.append(
            {
                "result": "y",
                "ty": {"kind": "float", "width": 32},
                "op": {
                    "op": "f_add",
                    "lhs": {"kind": "ssa", "id": "x"},
                    "rhs": {"kind": "ssa", "id": "x"},
                },
                "provenance_id": "p_expr",
            }
        )
    elif mode == "identity_new":
        insts.append(
            {
                "result": "y",
                "ty": {"kind": "float", "width": 32},
                "op": {
                    "op": "f_mul",
                    "lhs": {"kind": "ssa", "id": "x"},
                    "rhs": {"kind": "const_float", "bits": 0x40000000, "width": 32},
                },
                "provenance_id": "p_expr",
            }
        )
    elif mode == "mutated_new":
        insts.append(
            {
                "result": "y",
                "ty": {"kind": "float", "width": 32},
                "op": {
                    "op": "f_add",
                    "lhs": {"kind": "ssa", "id": "x"},
                    "rhs": {"kind": "const_float", "bits": 0x3F800000, "width": 32},
                },
                "provenance_id": "p_expr",
            }
        )
    elif mode == "opaque":
        insts.append(
            {
                "result": "y",
                "ty": {"kind": "float", "width": 32},
                "op": {
                    "op": "opaque",
                    "op_name": "vendor.custom_tex_lut",
                    "reason": "unmodeled_external_dsl_intrinsic",
                    "operands": [{"kind": "ssa", "id": "x"}],
                    "has_side_effects": False,
                },
                "provenance_id": "p_expr",
            }
        )
    insts.append(
        {
            "result": None,
            "ty": None,
            "op": {
                "op": "store_output",
                "sig_id": 0,
                "semantic": "SV_TARGET",
                "semantic_index": 0,
                "row": 0,
                "col": 0,
                "value": {"kind": "ssa", "id": "y"},
            },
            "provenance_id": "p_expr",
        }
    )
    return {
        "schema_version": "core_ssa_ir.v1",
        "producer": make_producer(f"{unit_id}:{mode}"),
        "unit_id": unit_id,
        "execution_model": {
            "stage": "ps",
            "entry_point": "PSMain",
            "local_size": None,
            "wave_size": 32,
            "fp_model": {
                "mode": "StrictIEEE",
                "fp16_denorm": "preserve",
                "fp32_denorm": "preserve",
                "allow_contraction": False,
                "min_precision_as_fp16": False,
                "native_fp16": False,
            },
        },
        "resources": [],
        "shared_memory": [],
        "provenance_table": [
            {
                "id": "p_expr",
                "file": "demo_equiv.dsl",
                "line": line,
                "col": 5,
                "role": "primary",
                "symbol": "out_color",
            }
        ],
        "functions": [
            {
                "id": "fn_ps",
                "name": "PSMain",
                "is_entry": True,
                "params": [],
                "return_type": {"kind": "void"},
                "blocks": [
                    {
                        "id": "bb0",
                        "phis": [],
                        "structured_control": None,
                        "instructions": insts,
                        "terminator": {"kind": "return", "value": None},
                    }
                ],
            }
        ],
    }


def make_contract(contract_id: str, expr: str, host_verified: bool, witness_val: float) -> dict:
    return {
        "schema_version": "domain_contract.v1",
        "contract_set_id": contract_id,
        "symbols": [
            {
                "name": "x",
                "ty": "fp32",
                "binding_source": "in_sig0_r0_c0",
                "host_verified": host_verified,
            }
        ],
        "contracts": [
            {
                "contract_id": f"{contract_id}_c0",
                "expression": expr,
                "smt2_expr": None,
                "host_verified": host_verified,
                "applicable_variants": ["*"],
            }
        ],
        "vacuity_guard": {
            "required": True,
            "canonical_witness": {"x": witness_val},
            "require_finite_inputs": True,
            "reject_unsat_premises": True,
        },
        "comparison_spec": {
            "mode": "bit_exact",
            "signed_zero_rule": "distinguish",
            "nan_rule": "disallow_nan",
            "inf_rule": "disallow_inf",
        },
    }


def invoke_verify_ir(
    ir_path: Path,
    receipt_path: Path,
    *,
    compare_ir: Path | None = None,
    contracts: Path | None = None,
    passes: str | None = None,
    solver: str = "z3",
    smt_out_dir: Path | None = None,
) -> tuple[int, dict | None, str]:
    cmd = [
        str(PROVER_EXE),
        "verify-ir",
        "--deterministic",
        "--ir",
        str(ir_path),
        "--solver",
        solver,
        "--receipt-out",
        str(receipt_path),
    ]
    if compare_ir is not None:
        cmd.extend(["--compare-ir", str(compare_ir)])
    if contracts is not None:
        cmd.extend(["--contracts", str(contracts)])
    if passes is not None:
        cmd.extend(["--passes", passes])
    if smt_out_dir is not None:
        cmd.extend(["--smt-out-dir", str(smt_out_dir)])
    extra_args = os.environ.get("SV_PLUGIN_EXTRA_ARGS", "").split()
    if extra_args:
        cmd.extend(extra_args)
    receipt_path.unlink(missing_ok=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=45)
    receipt = None
    if receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    return proc.returncode, receipt, proc.stderr


def main() -> int:
    if not PROVER_EXE.is_file():
        print(f"ERROR: missing prover binary {PROVER_EXE}", file=sys.stderr)
        return 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    smt_dir = Path(os.environ.get("SV_PLUGIN_SMT_DIR", OUT_DIR / "smt_queries"))
    smt_dir.mkdir(parents=True, exist_ok=True)
    results = {}

    # Control (a1): PROVEN (valid shared memory bounds, host_verified=true, vacuity SAT + witness)
    ir_a1 = write_canonical_json(
        OUT_DIR / "a1_safe_cs.core_ir.json",
        make_compute_shared_ir("demo_a1_safe_cs", local_x=64, shared_len=64, line=20),
    )
    c_a1 = write_canonical_json(
        OUT_DIR / "a1_verified.contract.json",
        make_contract("a1_verified", "isfinite(x) && x >= 0.0 && x <= 1.0", True, 0.5),
    )
    rc, rec, err = invoke_verify_ir(
        ir_a1, OUT_DIR / "a1_receipt.json", contracts=c_a1, passes="pass1,pass2,pass3", smt_out_dir=smt_dir
    )
    assert rc == 0, f"a1 expected exit 0, got {rc} ({err})"
    assert rec["verdict"] == "PROVEN", f"a1 expected PROVEN, got {rec['verdict']}"
    assert rec["inputs"]["vacuity_checked"] is True and rec["inputs"]["vacuity_sat"] is True
    results["a1_proven"] = {"exit_code": rc, "verdict": rec["verdict"]}

    # Control (a2): CONDITIONAL_PROVEN (Pass 4 x+x == x*2 under host_verified=false contract + witness)
    ir_a2_old = write_canonical_json(
        OUT_DIR / "a2_old.core_ir.json", make_fp_ps_ir("demo_a2_equiv", "identity_old", 30)
    )
    ir_a2_new = write_canonical_json(
        OUT_DIR / "a2_new.core_ir.json", make_fp_ps_ir("demo_a2_equiv", "identity_new", 30)
    )
    c_a2 = write_canonical_json(
        OUT_DIR / "a2_unverified.contract.json",
        make_contract("a2_unverified", "isfinite(x) && x >= 0.0 && x <= 10.0", False, 1.5),
    )
    rc, rec, err = invoke_verify_ir(
        ir_a2_old,
        OUT_DIR / "a2_receipt.json",
        compare_ir=ir_a2_new,
        contracts=c_a2,
        passes="pass1,pass4",
        smt_out_dir=smt_dir,
    )
    assert rc == 0, f"a2 expected exit 0, got {rc} ({err})"
    assert rec["verdict"] == "CONDITIONAL_PROVEN", f"a2 expected CONDITIONAL_PROVEN, got {rec['verdict']}"
    assert rec["inputs"]["vacuity_checked"] is True and rec["inputs"]["vacuity_sat"] is True
    results["a2_conditional_proven"] = {"exit_code": rc, "verdict": rec["verdict"]}

    # Control (b1): OOB VIOLATION with counterexample (tid=63, max_valid=62) + provenance (demo_kernel.dsl:42)
    ir_b1 = write_canonical_json(
        OUT_DIR / "b1_oob_cs.core_ir.json",
        make_compute_shared_ir("demo_b1_oob_cs", local_x=64, shared_len=63, line=42),
    )
    rc, rec, err = invoke_verify_ir(
        ir_b1, OUT_DIR / "b1_receipt.json", passes="pass1,pass3", smt_out_dir=smt_dir
    )
    assert rc == 1, f"b1 expected exit 1, got {rc} ({err})"
    assert rec["verdict"] == "VIOLATION", f"b1 expected VIOLATION, got {rec['verdict']}"
    oob_obs = [o for o in rec["obligations"] if o["check_id"] == "pass3.oob.workgroup" and o["verdict"] == "VIOLATION"]
    assert oob_obs, "b1 missing pass3.oob.workgroup VIOLATION"
    cx = oob_obs[0]["counterexample"]
    assert cx.get("tid") == 63 and cx.get("max_valid") == 62, f"unexpected OOB counterexample: {cx}"
    provs = oob_obs[0]["provenance"]
    assert any(p["file"] == "demo_kernel.dsl" and p["line"] == 42 for p in provs), f"missing provenance: {provs}"
    results["b1_oob_violation"] = {"exit_code": rc, "verdict": rec["verdict"], "tid": cx["tid"], "line": 42}

    # Control (b2): Pass 4 Non-Equivalence VIOLATION with counterexample + provenance (demo_equiv.dsl:88)
    ir_b2_new = write_canonical_json(
        OUT_DIR / "b2_mutated.core_ir.json", make_fp_ps_ir("demo_b2_nonequiv", "mutated_new", 88)
    )
    rc, rec, err = invoke_verify_ir(
        ir_a2_old,
        OUT_DIR / "b2_receipt.json",
        compare_ir=ir_b2_new,
        contracts=c_a2,
        passes="pass4",
        smt_out_dir=smt_dir,
    )
    assert rc == 1, f"b2 expected exit 1, got {rc} ({err})"
    assert rec["verdict"] == "VIOLATION"
    v_obs = [o for o in rec["obligations"] if o["verdict"] == "VIOLATION"]
    assert v_obs and v_obs[0]["counterexample"] is not None
    assert any(p["file"] == "demo_equiv.dsl" and p["line"] == 88 for p in v_obs[0]["provenance"])
    results["b2_equiv_violation"] = {"exit_code": rc, "verdict": rec["verdict"], "line": 88}

    # Control (c): Opaque instruction fail-closed -> UNKNOWN (exit code 2)
    ir_c = write_canonical_json(
        OUT_DIR / "c_opaque.core_ir.json", make_fp_ps_ir("demo_c_opaque", "opaque", 55)
    )
    rc, rec, err = invoke_verify_ir(
        ir_a2_old,
        OUT_DIR / "c_receipt.json",
        compare_ir=ir_c,
        contracts=c_a2,
        passes="pass4",
        smt_out_dir=smt_dir,
    )
    assert rc == 2, f"c expected exit 2, got {rc} ({err})"
    assert rec["verdict"] == "UNKNOWN", f"c expected UNKNOWN, got {rec['verdict']}"
    results["c_opaque_unknown"] = {"exit_code": rc, "verdict": rec["verdict"]}

    # Control (d): Contradictory contract rejected (never vacuous PROVEN!)
    c_d = write_canonical_json(
        OUT_DIR / "d_contradictory.contract.json",
        make_contract("d_contradictory", "isfinite(x) && x >= 10.0 && x <= 5.0", True, 7.0),
    )
    rc, rec, err = invoke_verify_ir(
        ir_a2_old,
        OUT_DIR / "d_receipt.json",
        compare_ir=ir_a2_new,
        contracts=c_d,
        passes="pass4",
        smt_out_dir=smt_dir,
    )
    assert rc == 1, f"d contradictory contract MUST NOT exit 0 (got {rc})"
    assert rec["verdict"] == "VIOLATION", f"vacuous proof leaked: {rec}"
    assert rec["inputs"]["vacuity_checked"] is True and rec["inputs"]["vacuity_sat"] is False
    results["d_contradictory_rejected"] = {
        "exit_code": rc,
        "verdict": rec["verdict"],
        "vacuity_sat": rec["inputs"]["vacuity_sat"],
    }

    # Control (e): Schema validation error (timestamp inside IR body -> exit code 3)
    bad_ir = make_compute_shared_ir("demo_bad_ts", 64, 64, 10)
    bad_ir["timestamp_utc"] = "2026-12-07T00:00:00Z"
    ir_e = write_canonical_json(OUT_DIR / "e_bad_ts.core_ir.json", bad_ir)
    rc, _, _ = invoke_verify_ir(ir_e, OUT_DIR / "e_receipt.json", passes="pass1")
    assert rc == 3, f"e expected exit 3 for schema error, got {rc}"
    results["e_schema_error_exit3"] = {"exit_code": rc}

    rejected = {}
    for name in ("malformed_json", "missing_field", "invalid_comparison"):
        valid = make_compute_shared_ir("schema_boundary", 8, 8, 10)
        path = OUT_DIR / f"{name}.json"
        contract_path = None
        if name == "malformed_json":
            path.write_text("{", encoding="utf-8")
        else:
            if name == "missing_field":
                del valid["producer"]
            write_canonical_json(path, valid)
            if name == "invalid_comparison":
                dc = make_contract("invalid", "x >= 0", True, 1)
                dc["comparison_spec"]["mode"] = "unrecognized"
                contract_path = write_canonical_json(OUT_DIR / "invalid_mode.contract.json", dc)
        code, receipt, _ = invoke_verify_ir(path, OUT_DIR / f"{name}.receipt.json", contracts=contract_path, passes="pass1")
        assert code == 3 and receipt is None
        rejected[name] = code
    results["schema_boundaries"] = rejected

    original = json.loads((OUT_DIR / "a1_receipt.json").read_bytes())
    def fingerprint(receipt):
        covered = {k: v for k, v in receipt.items() if k != "timestamp_utc"}
        return hashlib.sha256(json.dumps(covered, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    rc, reference, err = invoke_verify_ir(ir_a1, OUT_DIR / "a1_reference_receipt.json",
                                          contracts=c_a1, passes="pass1,pass2,pass3",
                                          smt_out_dir=smt_dir if os.environ.get("SV_PLUGIN_EXPORT_REFERENCE") else None)
    assert rc == 0 and reference, err
    trusted = fingerprint(reference)
    assert fingerprint(original) == trusted
    records = {r["query_sha256"]: r for p in smt_dir.glob("*.result.json")
               for r in [json.loads(p.read_bytes())]}
    for ob in original["obligations"]:
        execution = records[ob["query_sha256"]]
        assert execution["status"] == "unsat"
        assert all(ob[k] == execution[k] for k in ("solver", "solver_version", "execution_mode"))

    for section, field in [("inputs","ir_sha256"),("obligations","query_sha256"),("obligations","verdict")]:
        changed = json.loads(json.dumps(original))
        record = changed[section][0] if section == "obligations" else changed[section]
        record[field] = "changed"
        assert fingerprint(changed) != trusted
    results["receipt_field_changes"] = {"detected": 3}

    summary_path = OUT_DIR / "py_plugin_demo_summary.json"
    write_canonical_json(summary_path, {"status": "PASS", "controls": results})
    print(json.dumps({"status": "PASS", "controls": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
