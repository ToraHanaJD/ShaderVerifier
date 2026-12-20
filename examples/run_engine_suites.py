"""Exercise positive/negative controls and paired revisions with the release CLI."""
from pathlib import Path
import argparse
from collections import Counter
import json
import os
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
EXE = "shader-verifier.exe" if os.name == "nt" else "shader-verifier"
CLI = ROOT / "target/release" / EXE if (ROOT / "Cargo.toml").is_file() else ROOT / EXE
CASES = {
    "godot": ("compat/tonemap", "compat/tonemap.frag", "sky * 0.5", "sky * 0.75"),
    "threejs": ("ResolveTSL", "resolve-a.wgsl", "0.25", "0.375"),
    "unity": ("*HDRPResolve*", "CompiledShaders/Compiled-HDRPResolve.shader", "uv, 0.25", "uv, 0.375"),
}


def read(path):
    return json.loads(Path(path).read_bytes())


def run(out, name, args, expected):
    args = list(map(str, args))
    result = subprocess.run(args, cwd=ROOT, capture_output=True, timeout=240)
    (out / f"{name}.log").write_bytes(result.stdout + result.stderr)
    (out / f"{name}.json").write_text(json.dumps(dict(
        argv=args, expected=expected, exit_code=result.returncode), indent=2), encoding="utf-8")
    print(name, result.returncode, flush=True)
    if result.returncode != expected:
        raise RuntimeError(f"Expected {expected}, see {out / (name + '.log')}")


def revisions(engine, out):
    source = ROOT / "examples" / engine / "project"
    pattern, file, old, new = CASES[engine]
    right = out / "revision-b"
    if engine == "threejs":
        left = out / "revision-a"
        for rev, folder in [("a", left), ("b", right)]:
            run(out, "capture-" + rev, ["node", source / "capture.mjs", folder, rev], 0)
            manifest = read(folder / "manifest.json")
            assert manifest["schema_version"] == "shader_dump.v1" and len(manifest["entries"]) == 4
        assert read(left / "manifest.json") == read(right / "manifest.json")
    else:
        left = source
        shutil.copytree(source, right)
        target = right / file
        before = target.read_text(encoding="utf-8")
        assert before.count(old) == 1
        target.write_text(before.replace(old, new), encoding="utf-8")
    return left, right, pattern


def screen_checks(out, jobs):
    job = next(j for j in jobs if j["verdict"] == "UNKNOWN")
    assert "FOG_LINEAR" in job["entry"]["variant_tags"]
    contract = Path(job["receipt"]).with_name("bound_contract.json")
    assert "_ScreenParams.x" in {s["name"] for s in read(contract)["symbols"]}
    for name, expected in [("screen-bounded", 0), ("screen-free", 1)]:
        receipt = out / (name + "-receipt.json")
        args = [CLI, "verify-gles", "--gles", job["artifact"]["path"], "--stage", "ps",
                "--precision-contract", "examples/unity/fp32-example.json",
                "--receipt-out", receipt, "--export-smt-dir", out / name / "queries"]
        if expected == 0:
            args.extend(["--contracts", contract])
        run(out, name, args, expected)
        assert read(receipt)["verdict"] == ("CONDITIONAL_PROVEN" if expected == 0 else "VIOLATION")


def suite(engine, base):
    out = base / engine
    out.mkdir(parents=True)
    left, right, pattern = revisions(engine, out)
    rows = {}
    for name, rev, expected in [("verify", None, 2 if engine == "unity" else 1),
                                 ("same", left, 0), ("changed", right, 1)]:
        dst = out / name
        dst.mkdir()
        args = ([CLI, "compare-engine", "--old-dump", left, "--new-dump", rev, "--filter", pattern]
                if rev else [CLI, "verify-engine", "--dump-dir", left])
        if rev and engine == "unity":
            # UV may contain NaN or infinity on both sides. Compare the
            # classifications and infinity signs explicitly.
            args.extend(["--nan-rule", "canonical_equal", "--inf-rule", "exact_sign"])
        if engine == "unity":
            args.extend(["--profile", "profiles/unity-default.json"])
        args.extend(["--engine", engine, "--out-dir", dst, "--summary-out", dst / "summary.json",
                     "--sarif-out", dst / "findings.sarif", "--md-out", dst / "findings.md",
                     "--export-smt-dir", dst / "queries"])
        run(out, name, args, expected)
        summary = read(dst / "summary.json")
        jobs = summary["jobs"]
        rows[name] = Counter(j["verdict"] for j in jobs)
        assert summary["exit_code"] == expected
        results = read(dst / "findings.sarif")["runs"][0]["results"]
        markdown = (dst / "findings.md").read_text(encoding="utf-8")
        if rev:
            assert len(jobs) == 1 and jobs[0]["compare_entry"]
            if name == "changed":
                assert jobs[0]["verdict"] == "VIOLATION" and any(
                    r["ruleId"].startswith("pass4.") for r in results)
            else:
                assert jobs[0]["verdict"] in {"PROVEN", "CONDITIONAL_PROVEN"}
        else:
            assert len(jobs) == {"godot": 5, "threejs": 4, "unity": 5}[engine]
            assert {"PROVEN", "CONDITIONAL_PROVEN", "VIOLATION"} <= rows[name].keys()
            if engine == "godot":
                assert "res://materials/stripe.gdshader:41" in markdown
                assert "pass3.oob.workgroup" in markdown and "pass3.race.workgroup" in markdown
                safe = next(j for j in jobs if j["entry"]["logical_name"] == "compute/reduce")
                assert safe["exit_code"] == 0
            elif engine == "threejs":
                assert "ShaderChunk/fog_fragment.glsl:18" in markdown
                assert {j["entry"]["platform"] for j in jobs} == {"WebGPU", "WebGL2"}
            else:
                assert "Assets/Shaders/ForwardFog.hlsl:78" in markdown
                assert {j["artifact"]["kind"] for j in jobs} == {"gles", "msl", "dxil"}
                screen_checks(out, jobs)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New results directory")
    parser.add_argument("--engine", choices=CASES)
    options = parser.parse_args()
    base = options.output.resolve()
    base.mkdir(parents=True)
    report = {e: suite(e, base) for e in CASES if options.engine in (None, e)}
    (base / "suites.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
