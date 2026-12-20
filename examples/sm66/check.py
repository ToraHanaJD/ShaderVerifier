"""Compile SM 6.6 controls and verify their DXIL, receipts and solver results."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
PASS = {"PROVEN", "CONDITIONAL_PROVEN"}


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def read(file):
    return json.loads(file.read_bytes())


def save(file, data):
    file.write_text(json.dumps(data, indent=2), encoding="utf8")


def cases():
    two = read(HERE / "heap2.json")
    four = read(HERE / "heap4.json")
    for variant, rule, expected in [
        ("safe", "oob.buffer", "CONDITIONAL_PROVEN"),
        ("same", "race.uav", "CONDITIONAL_PROVEN"),
        ("bytes", "oob.buffer", "CONDITIONAL_PROVEN"),
        ("bytes_oob", "oob.buffer", "VIOLATION"),
        ("atomic", "coverage", "UNKNOWN"),
        ("oob", "oob.buffer", "VIOLATION"), ("div", "domain.udiv", "VIOLATION"),
        ("raw", "coverage", "UNKNOWN"), ("post", "domain.udiv", "UNKNOWN"),
        ("race", "race.uav", "VIOLATION"), ("wrap", "coverage", "UNKNOWN"),
        ("fixed", "coverage", "UNKNOWN"), ("alias", "coverage", "UNKNOWN"),
        ("unbound", "coverage", "UNKNOWN"),
    ]:
        dc = copy.deepcopy(two)
        dst, src = dc["resource_heap"]["slots"]
        # Static registers have no implicit correspondence to heap indices.
        dst.update(view_kind="UAV", writable=True, static_resource_id="dx_uav_s0_r1_id0",
                   byte_length=4 * (32 * 255 - int(variant == "oob")))
        src.update(static_resource_id="dx_srv_s0_r3_id0", byte_length=4 * 255)
        if variant.startswith("bytes"):
            dst.update(static_resource_id="dx_uav_s0_r0_id0", format="raw", element_stride=1,
                       byte_length=4 * 32 * 255 - int(variant == "bytes_oob"))
        if variant == "alias":
            src["allocation_id"] = dst["allocation_id"]
        if variant == "unbound":
            del dst["static_resource_id"]
        macro = "SAFE" if variant in ("alias", "unbound") else variant.upper()
        yield "uav_" + variant, "cooperation", "UAV_" + macro, dc, "pass3." + rule, {expected}
    yield "coop_split_taint", "cooperation", "SPLIT_TAINT", None, "pass3.domain.udiv", {"UNKNOWN"}
    for flag in ("GAP", "GAP_SUFFIX", "GAP_BAD"):
        bad = flag == "GAP_BAD"
        yield ("coop_" + flag.lower(), "cooperation", flag, None,
               "pass3.domain.udiv" if bad else "pass3.coverage",
               {"VIOLATION" if bad else "UNKNOWN"})
    for macro, rule in [("HEAP", "pass3.bindless.address"), ("LOCAL", "pass3.oob.buffer"),
                        ("FULL", "pass3.domain.udiv"), ("VOTE", "pass3.domain.udiv"),
                        ("PREFIX", "pass3.domain.udiv"), ("REDUCE", "pass3.domain.udiv"),
                        ("SIGNED", "pass3.domain.udiv"), ("SPLIT", "pass3.domain.udiv")]:
        for bad in (False, True):
            variant = macro + ("_BAD" if bad else "")
            dc = two if macro == "HEAP" else None
            expected = {"VIOLATION"} if bad else ({"CONDITIONAL_PROVEN"} if dc else PASS)
            yield "coop_" + variant.lower(), "cooperation", variant, dc, rule, expected
    yield "skin", "induction", "SKIN", None, "pass3.domain.udiv", PASS
    yield "packed", "induction", "", None, "pass3.domain.udiv", PASS
    for n in (1022, 1023):
        tab = copy.deepcopy(two)
        tab["resource_heap"]["slots"][0]["byte_length"] = n * 4
        expected = {"CONDITIONAL_PROVEN" if n == 1023 else "VIOLATION"}
        yield "table" + str(n), "induction", "HEAP_LOOP", tab, "pass3.bindless.address", expected
    for key, rule in [("LAST", "udiv"), ("EXIT_USE", "udiv"), ("MATH", "sqrt"),
                      ("LOG", "log2"), ("RSQRT", "rsqrt"), ("ACOS", "acos")]:
        yield key.lower(), "induction", key, None, "pass3.domain." + rule, {"VIOLATION"}
    for key in ["INTERFERENCE", "WRAP"]:
        yield key.lower(), "induction", key, None, "pass3.coverage", {"UNKNOWN"}
    for key in ["", "JOIN", "PIXEL", "VALID", "INVALID", "DIVERGENT", "OUTSIDE", "RACE"]:
        bad = key in ("INVALID", "DIVERGENT", "OUTSIDE", "RACE")
        check = "pass3.domain.udiv" if key in ("", "JOIN", "PIXEL") else (
            "race" if key == "RACE" else "pass3.wave.read_lane_at")
        yield "wave_" + (key.lower() or "mask"), "wave", key, None, check, {"VIOLATION"} if bad else PASS
    for flag in ("SMALL", "LARGE"):
        yield "wave_" + flag.lower(), "wave", flag, None, "pass3.domain.udiv", {"VIOLATION"}
    for name, flag, dc, rule in [
        ("two", "", two, "address"), ("four", "FOUR", four, "address"),
        ("oob", "OOB", four, "index"), ("marked", "MARKED", two, "address"),
        ("unmarked", "UNMARKED", two, "uniform_index"),
        ("overflow", "OVERFLOW", two, "address"), ("missing", "", None, "coverage"),
        ("uninitialized", "", two, "initialized"), ("alias", "ALIAS", two, "udiv"),
        ("changed", "ALIAS", two, "udiv"), ("wrong_view", "", two, "view"),
        ("async", "", two, "coverage"), ("unsynced", "", two, "coverage"),
        ("disabled", "", two, "coverage"), ("write", "WRITE", two, "coverage"),
        ("sample", "SAMPLE", two, "dxil.coverage"), ("end", "", two, "address"),
        ("base_wrap", "", two, "address"), ("high_end", "", two, "address"),
        ("exact_end", "", two, "address"), ("mapped", "OLD", four, "pass4"),
        ("mapped_base", "OLD", four, "pass4.dynamic.coverage"),
        ("mapped_length", "OLD", four, "pass4.dynamic.coverage"),
        ("mapped_stride", "OLD", four, "pass4.dynamic.coverage"),
        ("mapped_format", "OLD", four, "pass4.dynamic.coverage"),
        ("unmapped", "OLD", four, "pass4"), ("conflict", "OLD", four, "pass4")
    ]:
        dc = copy.deepcopy(dc)
        if dc:
            h = dc["resource_heap"]
            a, b = h["slots"][:2]
            if name == "uninitialized":
                b["initialized"] = False
            if flag == "ALIAS":
                b.update(format="raw", element_stride=1, allocation_id="A",
                         base_offset_bytes=4 if name == "alias" else 5)
            if name == "wrong_view":
                a.update(format="texture2d")
            if name == "end":
                b["byte_length"] = 15
            if name in ("base_wrap", "high_end", "exact_end"):
                remaining = {"base_wrap": 15, "high_end": 19, "exact_end": 16}[name]
                b.update(base_offset_bytes=2**64-1-remaining, byte_length=2**64-1)
            if name.startswith("mapped_"):
                a["byte_length"] = 32
                h["slots"][2].update(byte_length=32)
                h["slots"][2].update({
                    "mapped_base": {"base_offset_bytes": 4},
                    "mapped_length": {"byte_length": 20},
                    "mapped_stride": {"element_stride": 8},
                    "mapped_format": {"format": "structuredbuffer"},
                }[name])
            if name == "async":
                h["async_replacement"] = True
            if name == "unsynced":
                h["synchronized"] = False
            if name == "disabled":
                h["direct_indexing_enabled"] = False
            if name == "write":
                b.update(view_kind="UAV", format="raw", element_stride=1, writable=True)
            if name == "sample":
                a.update(format="texture2d")
                dc["sampler_heap"] = dict(h, slots=[dict(a, view_kind="Sampler", format="sampler", byte_length=0)])
            if name == "unmapped":
                del dc["heap_mapping"]
            if name == "conflict":
                h["slots"][2]["allocation_id"] = "different"
        expected = "CONDITIONAL_PROVEN" if name in ("two", "four", "marked", "alias", "mapped", "high_end", "exact_end") else (
            "UNKNOWN" if "coverage" in rule or name in ("unmapped", "conflict") else "VIOLATION")
        yield name, "bindless", flag, dc, rule, {expected}


def run(opts, case):
    name, kind, flag, contract, rule, expected = case
    folder = opts.out / name
    folder.mkdir(parents=True, exist_ok=True)
    commands = []
    profile = "ps_6_6" if flag in ("SAMPLE", "PIXEL") else "cs_6_6"
    src = HERE / (kind + ".hlsl")

    def invoke(argv):
        commands.append(list(map(str, argv)))
        save(folder / "commands.json", commands)
        with (folder / "run.log").open("ab") as log:
            return subprocess.run(commands[-1], stdout=log, stderr=subprocess.STDOUT).returncode

    def compile_dxil(stem, macro):
        binary = folder / (stem + ".dxil")
        args = [opts.dxc, "-nologo", "-T", profile, "-E", "main", "-O3",
                "-Fo", binary, "-Fc", binary.with_suffix(".ll"), src]
        assert invoke(args + (["-D", macro + "=1"] if macro else [])) == 0, name
        return binary

    lhs = compile_dxil("old", flag)
    receipt = folder / "receipt.json"
    args = [opts.exe, "verify-dxil", "--dxil", lhs, "--solver", "z3", "--timeout-ms", "15000",
            "--export-smt-dir", folder / "queries", "--receipt-out", receipt,
            "--dump-ir-out", folder / "core.json"]
    if contract:
        save(folder / "contract.json", contract)
        args += ["--contracts", folder / "contract.json"]
    rhs = None
    if flag == "OLD":
        rhs = compile_dxil("new", "NEW")
        args += ["--compare-dxil", rhs, "--passes", "pass1,pass2,pass3,pass4"]
    else:
        args += ["--passes", "pass1,pass2,pass3"]
    code = invoke(args)
    result = read(receipt)
    meta = result["inputs"]["extra_artifacts"]
    obs = result["obligations"]
    found = [o for o in obs if rule in o["check_id"] and o["verdict"] in expected]
    verdict = result["verdict"]
    print(name, verdict, meta.get("finite_loop_bounds", ""), [o["check_id"] for o in obs
          if o["verdict"] not in PASS][:6], flush=True)
    assert code in (0, 1, 2) and verdict in expected and found, name
    assert meta["dxil_validator_status"] == "valid" and meta["dxil_sha256"] == sha(lhs)
    if rhs:
        assert meta["compare_dxil_validator_status"] == "valid" and meta["compare_dxil_sha256"] == sha(rhs)
    if verdict == "VIOLATION":
        assert any(o.get("counterexample") for o in found)
    if verdict in PASS:
        assert all(o["verdict"] in PASS for o in obs)
    if name in ("skin", "packed", "last"):
        assert (255 if name == "skin" else 1023) in json.loads(meta["finite_loop_bounds"]).values()
    if kind == "cooperation":
        asm = lhs.with_suffix(".ll").read_text()
        required = {"UAV": ["phi i32", "atomicBinOp" if flag == "UAV_ATOMIC" else "call void @dx.op.rawBufferStore"], "GAP": ["waveReadLaneFirst", "wavePrefixOp(i32 136", "udiv i32"],
                    "SPLIT": ["phi i32", "udiv i32", "rawBufferLoad"],
                    "HEAP": ["waveReadLaneFirst", "createHandleFromHeap", "phi i32"],
                    "FULL": ["phi i32", "udiv i32"], "LOCAL": ["getelementptr"],
                    "VOTE": ["waveAnyTrue", "waveAllTrue"], "PREFIX": ["waveIsFirstLane", "wavePrefix"],
                    "REDUCE": ["waveActiveOp", "i8 2, i8 1", "i8 3, i8 1"],
                    "SIGNED": ["i8 2, i8 0", "i8 3, i8 0"]}
        assert all(op in asm for op in required[flag.split("_")[0]]), name
        if flag.startswith("UAV"):
            if flag == "UAV_ATOMIC":
                assert not meta.get("finite_loop_bounds")
            else:
                assert 255 in json.loads(meta["finite_loop_bounds"]).values()
            if verdict in PASS:
                assert all(any(o["check_id"] == "pass3." + suffix for o in obs)
                           for suffix in ("oob.buffer", "race.uav"))
            if verdict == "VIOLATION":
                model = found[0]["counterexample"]
                iters = [v for k, v in model.items() if k.startswith("arbitrary_iteration_")]
                if flag == "UAV_RACE":
                    assert len(set(iters)) == 2 and model["tid_x_a"] != model["tid_x_b"]
                    assert abs(iters[0] - iters[1]) == abs(model["tid_x_a"] - model["tid_x_b"])
                else:
                    assert len(iters) == 1
                    assert iters[0] + 1 == next(v for k, v in model.items() if k.startswith("trip_count_"))
                    if flag in ("UAV_OOB", "UAV_BYTES_OOB"):
                        assert iters == [254] and model["tid_x"] == 31
            if flag in ("UAV_DIV", "UAV_POST"):
                assert "udiv i32" in asm
            if flag in ("UAV_RAW", "UAV_SAME", "UAV_POST"):
                assert "call %dx.types.ResRet.i32 @dx.op.rawBufferLoad.i32" in asm
        if flag.startswith("GAP"):
            assert any(o["check_id"] == "pass3.coverage" and o["verdict"] == "UNKNOWN" for o in obs)
            if flag == "GAP_SUFFIX":
                ops = [i["op"]["op"] for i in read(folder / "core.json")["functions"][0]["blocks"][0]["instructions"]]
                assert ops.count("u_div") == 2 and ops.index("u_div") < ops.index("wave_op")
                assert ops.index("wave_op") < max(i for i, op in enumerate(ops) if op == "u_div")
            if flag == "GAP_BAD":
                assert found[0]["counterexample"].get("scope") == "read_only_prefix"
            else:
                assert all(o["verdict"] != "VIOLATION" for o in obs)
        if flag.startswith("SPLIT"):
            blocks = {b["id"]: b for b in read(folder / "core.json")["functions"][0]["blocks"]}
            assert any(blocks[c["continue_block"]]["terminator"]["kind"] == "branch"
                       for b in blocks.values() if (c := b["structured_control"])
                       and c["kind"] == "loop_merge")
            assert 2**32 - 1 in json.loads(meta["finite_loop_bounds"]).values()
    if name == "wave_mask":
        asm = lhs.with_suffix(".ll").read_text()
        assert "i32 135, i1 true" in asm and "i32 116, i1 true" in asm
        assert asm.count("udiv i32") >= 2
    if name == "wave_join":
        asm = lhs.with_suffix(".ll").read_text()
        assert "phi i32" in asm and "i32 118," in asm
    if name == "marked":
        assert not any(o["check_id"].endswith("uniform_index") for o in obs)
    return dict(name=name, verdict=verdict, rule=rule, dxil=sha(lhs), source=sha(src),
                executable=sha(opts.exe), receipt=sha(receipt), exit=code, validated=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dxc", type=Path, required=True)
    root = Path(__file__).resolve().parents[2]
    exe = root / "shader-verifier.exe"
    if (root / "Cargo.toml").is_file():
        exe = root / "target/release" / exe.name
    parser.add_argument("--exe", type=Path, default=exe)
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()
    rows, failures = [], []
    for case in cases():
        try:
            rows.append(run(opts, case))
        except (AssertionError, FileNotFoundError, KeyError) as e:
            failures.append(case[0])
            print("FAIL", case[0], repr(e), flush=True)
    save(opts.out / "controls.json", dict(cases=rows, failures=failures))
    if failures:
        raise SystemExit(1)
