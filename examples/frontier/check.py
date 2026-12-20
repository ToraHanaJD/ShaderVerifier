"""Build real DXIL, require external validation on both sides and check each receipt."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROOF = "CONDITIONAL_PROVEN"
BAD = "VIOLATION"
GAP = "UNKNOWN"
SOURCE = {"ms": "mesh/mesh.hlsl", "as": "mesh/amplify.hlsl",
          "lib": "raytracing/pipeline.hlsl"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")


def cases():
    for prefix, start, verdict, rule in [
        ("as", 5, "PROVEN", "pass3.mesh.payload_init"),
        ("ms", 5, PROOF, "pass3.mesh.write_coverage"),
        ("lib", 3, PROOF, "pass3.rt.payload_init")
    ]:
        for minor in range(start, 10):
            if minor != 6:
                profile = f"{prefix}_6_{minor}"
                yield profile, profile, "", rule, verdict
    for name, flags, verdict in [
        ("partial_paq", "PARTIAL", BAD), ("paq_valid", "PAQ", PROOF),
        ("paq_resume", "PAQ PAQ_RESUME", BAD), ("paq_uninit", "PAQ PAQ_UNINIT", BAD),
        ("paq_unreadable", "PAQ PAQ_NO_READ", BAD), ("paq_no_send", "PAQ PAQ_NO_SEND", BAD),
        ("paq_any", "PAQ PAQ_ANY FLAGS=2", PROOF),
    ]:
        yield "rt_" + name, "lib_6_7", flags, "pass3.rt.payload_init", verdict
    yield "rt_paq_preserve", "lib_6_7", "PARTIAL PAQ_PRESERVE", "pass4.rt.outputs", PROOF, "PARTIAL PAQ_PRESERVE EDIT"
    yield "rt_paq_any_edit", "lib_6_7", "PAQ PAQ_ANY FLAGS=2", "pass4.rt.outputs", BAD, "PAQ FLAGS=2"
    yield "ms_line", "ms", "LINE", "pass4.mesh.outputs", PROOF, "LINE CAP=7"
    yield "as_profile", "as", "TWO_GROUPS", "pass3.mesh.dispatch_bounds", BAD
    yield "as_safe", "as", "", "pass3.mesh.payload_init", "PROVEN"
    yield "ms_cb", "ms", "CB", "pass3.mesh.emit_index_bounds", PROOF
    yield "ms_cb_bad", "ms", "CB_BAD", "pass3.mesh.emit_index_bounds", BAD
    yield "ms_cb_heap", "ms", "CB_HEAP", "pass3.mesh.coverage", GAP
    for name, flags, rule, verdict in [
        ("valid", "", "heap_access", PROOF), ("slot", "SLOT_BAD", "heap_access", BAD),
        ("address", "ADDR_BAD", "heap_access", BAD), ("unsynced", "", "coverage", GAP),
        ("wrap", "", "heap_access", BAD), ("alias", "ALIAS_SLOTS", "emit_index_bounds", PROOF),
        ("separate", "ALIAS_SLOTS", "emit_index_bounds", BAD),
        ("unmarked", "", "coverage", GAP),
    ]:
        macro = "CB_HEAP" if name == "unmarked" else ("SNAPSHOT " + flags).strip()
        yield "ms_srv_" + name, "ms", macro, "pass3.mesh." + rule, verdict
    yield "ms_safe", "ms", "", "pass3.mesh.write_coverage", PROOF
    for stage, controls in [
        ("as", [("OMIT", "payload_init"), ("TWICE", "dispatch_once"),
                ("BRANCH", "dispatch_uniform"), ("LARGE", "dispatch_bounds"),
                ("AXIS", "dispatch_bounds"), ("DIVERGE", "dispatch_bounds")]),
        ("ms", [("LATE","counts_before_output"), ("TWICE", "set_counts_once"), ("BRANCH", "set_counts_uniform"),
                ("DIVERGE", "set_counts_uniform"), ("LARGE", "counts_bounds"),
                ("INDEX", "emit_index_bounds"), ("OOB", "vertex_index_bounds"),
                ("PRIM_OOB", "primitive_index_bounds"), ("DUP", "duplicate_write"),
                ("SAME_LANE", "duplicate_write"), ("HOLE", "write_coverage")])
    ]:
        for flag, suffix in controls:
            rule = ("pass2" if suffix.endswith("uniform") else "pass3") + ".mesh." + suffix
            yield stage + "_" + flag.lower(), stage, flag, rule, BAD
    for name, macro in [("self", ""), ("reserve", "CAP=7"), ("vertex", "EDIT"),
                        ("primitive", "EDIT_PRIM"), ("cull", "CULL"),
                        ("indices", "ORDER"), ("count", "COUNT")]:
        rule = "counts" if name == "count" else "outputs"
        yield "ms_" + name, "ms", "", "pass4.mesh." + rule, PROOF if name in ("self", "reserve") else BAD, macro
    for label, bits in [("negzero", "80000000"), ("subnormal", "00000001")]:
        yield "rt_" + label, "lib", f"TMIN=asfloat(0x{bits})", "pass3.rt.ray_range", PROOF
    yield "rt_exact_last", "lib", "", "pass3.rt.record_address", PROOF
    yield "rt_race", "lib", "RACE", "pass3.rt.uav_conflict", BAD
    yield "rt_uav_edit", "lib", "", "pass4.rt.outputs", BAD, "EDIT_UAV"
    yield "rt_depth_gap", "lib", "INDIRECT", "pass3.rt.coverage", GAP
    yield "rt_order", "lib", "", "pass3.rt.payload_init", PROOF
    yield "rt_mask", "lib", "MASK=0", "pass4.rt.outputs", PROOF, "MASK=0 EDIT"
    yield "rt_ignore", "lib", "FLAGS=2 IGNORE", "pass4.rt.outputs", PROOF, "FLAGS=2 IGNORE EDIT"
    yield "rt_system", "lib", "SYSTEM_VALUES", "pass4.rt.outputs", PROOF, "SYSTEM_VALUES"
    yield "rt_guard", "lib", "GUARDED", "pass3.rt.recursion_depth", PROOF
    yield "rt_dynamic_index", "lib", "CALL=DispatchRaysIndex().x", "pass3.rt.table_index", BAD
    yield "rt_safe", "lib", "", "pass3.rt.payload_init", PROOF
    yield "rt_self", "lib", "", "pass4.rt.outputs", PROOF, ""
    yield "rt_export", "lib", "", "pass4.rt.outputs", PROOF, "", "Closest"
    yield "rt_hit", "lib", "", "pass4.rt.outputs", BAD, "EDIT"
    yield "rt_miss", "lib", "", "pass4.rt.outputs", BAD, "EDIT_MISS"
    yield "rt_export_edit", "lib", "", "pass4.rt.outputs", BAD, "EDIT", "Closest"
    for name, flag, suffix in [
        ("missing_hit", "OMIT_HIT", "payload_init"), ("missing_miss", "OMIT_MISS", "payload_init"),
        ("miss_index", "MISS=1", "table_index"), ("hit_index", "HIT=1", "table_index"),
        ("multiplier", "MULT=2", "table_index"), ("call_index", "CALL=1", "table_index"),
        ("recursive", "RECURSE", "recursion_depth"), ("indirect", "INDIRECT", "recursion_depth"),
        ("inverted", "TMIN=20.0", "ray_range"), ("negative", "TMIN=-1.0", "ray_range"),
        ("nan", "TMAX=asfloat(0x7fc00000)", "ray_range"),
        ("snan", "TMAX=asfloat(0x7f800001)", "ray_range"),
        ("neg_inf", "TMIN=asfloat(0xff800000)", "ray_range"),
        ("neg_subnormal", "TMIN=asfloat(0x80000001)", "ray_range"),
        ("zero_length", "", "record_address"), ("empty_miss", "", "table_index"),
        ("infinite", "TMAX=asfloat(0x7f800000)", "ray_range"),
        ("report", "BAD_REPORT", "report_hit_range"), ("attribute", "OMIT_ATTR", "report_hit_range"),
        ("wrap", "", "record_address"), ("short", "", "record_address"),
        ("offset", "", "table_index"), ("uav", "", "uav_address")
    ]:
        yield "rt_" + name, "lib", flag, "pass3.rt." + suffix, BAD
    for name in ("wrong_stage", "missing_export", "small_payload", "small_attr", "bad_root"):
        yield "rt_" + name, "lib", "", "pass1.rt.abi", BAD
    for name in ("no_as", "no_table", "no_contract", "candidates", "dynamic"):
        yield "rt_" + name, "lib", "", "pass3.rt.coverage", GAP, None, "Unknown" if name == "dynamic" else None


def contract(name):
    data = json.loads((HERE / "raytracing/domain.json").read_bytes())
    rt = data["raytracing"]
    t = rt["shader_table"]
    if name == "rt_depth_gap":
        rt["max_recursion_depth"] = 12
    if name == "rt_no_as":
        del rt["acceleration_structure"]
    if name == "rt_no_table":
        del rt["shader_table"]
    if name in ("rt_order", "rt_paq_any", "rt_candidates"):
        rt["acceleration_structure"]["max_candidates"] = 3 if name == "rt_candidates" else 2
    if name == "rt_exact_last":
        t["hit_groups"].update(base_address=2**64 - 64, stride_bytes=64, byte_length=64)
    if name == "rt_zero_length":
        t["miss_records"]["byte_length"] = 0
    if name == "rt_empty_miss":
        t["miss_records"]["records"] = []
    if name == "rt_wrap":
        t["hit_groups"].update(base_address=2**64 - 64, stride_bytes=96, byte_length=96)
    if name == "rt_short":
        t["miss_records"]["byte_length"] = 31
    if name == "rt_offset":
        rt["acceleration_structure"]["instance_contribution"] = 2
    if name == "rt_uav":
        rt["uavs"][0]["byte_length"] = 252
    if name == "rt_wrong_stage":
        t["miss_records"]["records"][0]["export"] = "Closest"
    if name == "rt_missing_export":
        t["callable_records"]["records"][0]["export"] = "Absent"
    if name == "rt_bad_root":
        t["raygen"]["records"][0]["local_root"][0]["binding"]["register"] = 2
    if name == "rt_small_payload":
        rt["max_payload_bytes"] = 4
    if name == "rt_small_attr":
        rt["max_attribute_bytes"] = 0
    return data


def run(opts, name, stage, flag, rule, expected, compare=None, export=None):
    dest = opts.out / name
    dest.mkdir(parents=True, exist_ok=True)
    commands = []
    model = stage if "_" in stage else stage + "_6_6"
    stage = stage.split("_")[0]
    src = HERE / SOURCE[stage]

    def invoke(*args):
        commands.append(list(map(str, args)))
        save(dest / "commands.json", commands)
        with (dest / "run.log").open("ab") as log:
            return subprocess.run(commands[-1], stdout=log, stderr=subprocess.STDOUT).returncode

    def build(side, macro):
        dxil = dest / (side + ".dxil")
        args = [opts.dxc, "-nologo", "-O3", "-T", model,
                "-Fo", dxil, "-Fc", dxil.with_suffix(".ll"), src]
        for definition in macro.split():
            args += ["-D", definition]
        if invoke(*args):
            raise AssertionError(f"DXC failed for {side}")
        return dxil

    original = build("old", flag)
    receipt = dest / "receipt.json"
    args = [opts.exe, "verify-dxil", "--dxil", original, "--dxil-dll", opts.dxc.with_name("dxil.dll"),
            "--solver", "z3", "--timeout-ms", "15000", "--export-smt-dir", dest / "queries",
            "--receipt-out", receipt, "--dump-ir-out", dest / "core.json"]
    if name == "as_profile":
        save(dest / "profile.json", dict(profile_name="one_group", max_mesh_dispatch_groups=1))
        args += ["--profile", dest / "profile.json"]
    if export:
        args += ["--export", export]
    if stage == "lib" and name != "rt_no_contract":
        save(dest / "contract.json", contract(name))
        args += ["--contracts", dest / "contract.json"]
    if name.startswith("ms_srv_"):
        dc = json.loads((HERE.parent / "sm66/heap2.json").read_bytes())
        heap = dc["resource_heap"]
        if name == "ms_srv_unsynced":
            heap["synchronized"] = False
        if name == "ms_srv_wrap":
            heap["slots"][0].update(base_offset_bytes=2**64-16, byte_length=2**64-1)
        if name == "ms_srv_alias":
            heap["slots"][1]["allocation_id"] = "A"
        save(dest / "contract.json", dc)
        args += ["--contracts", dest / "contract.json"]
    hashes = {"": sha(original)}
    if compare is not None:
        other = build("new", compare)
        hashes["compare_"] = sha(other)
        args += ["--compare-dxil", other]
    code = invoke(*args)
    result = json.loads(receipt.read_bytes())
    meta = result["inputs"]["extra_artifacts"]
    for side, digest in hashes.items():
        if (meta.get(side + "dxil_validator_status") != "valid"
                or meta[side + "dxil_sha256"] != digest
                or meta[side + "dxil_dll_sha256"] != opts.dll_hash):
            raise AssertionError("external validator or artifact mismatch")
    if "paq" in name:
        listing = original.with_suffix(".ll").read_text()
        assert "!dx.dxrPayloadAnnotations" in listing and "call void @dx.op.traceRay" in listing
    if name.startswith("ms_cb"):
        listing = original.with_suffix(".ll").read_text()
        for intrinsic in ("createHandleFromBinding", "annotateHandle", "cbufferLoadLegacy",
                          "createHandleFromHeap" if name == "ms_cb_heap" else "waveGetLaneCount"):
            if "@dx.op." + intrinsic not in listing:
                raise AssertionError(f"missing {intrinsic}")
        if name == "ms_cb_heap" and "missing ResourceHeap" not in str(result["obligations"]):
            raise AssertionError("expected missing snapshot after CBV read")
    if name.startswith("ms_srv_"):
        listing = original.with_suffix(".ll").read_text()
        if not all("@dx.op." + op in listing for op in ("createHandleFromHeap", "rawBufferLoad.i32")):
            raise AssertionError("missing mesh SRV read")
        if "ALIAS_SLOTS" in flag and listing.count("call %dx.types.ResRet.i32 @dx.op.rawBufferLoad.i32") != 2:
            raise AssertionError("missing independent loads for alias control")
    rows = result["obligations"]
    found = [o for o in rows if o["check_id"] == rule and o["verdict"] == expected]
    print(name, result["verdict"], [r["check_id"] for r in rows if r["verdict"] in (BAD, GAP)], flush=True)
    if (not found or result["verdict"] != expected or code != {BAD: 1, GAP: 2}.get(expected, 0)
            or any(r["verdict"] not in {"PROVEN", PROOF, expected}
                   and not (rule == "pass3.mesh.heap_access" and expected == BAD
                            and r["check_id"] == "pass3.mesh.coverage" and r["verdict"] == GAP)
                   for r in rows)
            or (expected == BAD and not found[0]["counterexample"])):
        raise AssertionError(f"expected {expected} at {rule}")
    return dict(name=name, profile=model, rule=rule, verdict=expected, dxil=hashes, source=sha(src), receipt=sha(receipt),
                validated=True, exit=code, counterexample=found[0]["counterexample"])


def report(opts, rows, failures):
    rules = sorted({r["rule"] for r in rows})
    lines = ["# Frontier DXIL controls", "", "| Case | Verdict | Obligation |", "|---|---|---|"]
    results = []
    for r in rows:
        lines.append(f"| [{r['name']}]({r['name']}/receipt.json) | {r['verdict']} | {r['rule']} |")
        results.append(dict(ruleId=r["rule"], ruleIndex=rules.index(r["rule"]),
                            level={BAD: "error", GAP: "warning"}.get(r["verdict"], "none"),
                            message={"text": r["name"] + " " + r["verdict"]},
                            properties=r))
    (opts.out / "findings.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    version = subprocess.check_output([opts.exe, "--version"], text=True).strip().split()[-1]
    driver = dict(name="shader-verifier", version=version, rules=[{"id": r} for r in rules])
    save(opts.out / "findings.sarif", {"version": "2.1.0", "runs": [{"tool": {"driver": driver}, "results": results}]})
    save(opts.out / "controls.json", dict(cases=rows, failures=failures, exe=sha(opts.exe),
                                          dxc=sha(opts.dxc), dxil_dll=opts.dll_hash))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dxc", type=Path, required=True)
    root = Path(__file__).resolve().parents[2]
    exe = root / "shader-verifier.exe"
    if (root / "Cargo.toml").is_file():
        exe = root / "target/release" / exe.name
    parser.add_argument("--exe", type=Path, default=exe)
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()
    opts.dll_hash = sha(opts.dxc.with_name("dxil.dll"))
    rows, failures = [], []
    for case in cases():
        try:
            rows.append(run(opts, *case))
        except (AssertionError, OSError, ValueError, KeyError) as err:
            failures.append(case[0])
            print("FAIL", case[0], err, flush=True)
    report(opts, rows, failures)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
