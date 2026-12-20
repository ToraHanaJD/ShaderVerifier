"""Run a matching pipeline and negative controls using the local release."""
import argparse
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BINARY = "shader-verifier.exe" if os.name == "nt" else "shader-verifier"
DEFAULT = ROOT / "target/release" / BINARY if (ROOT / "Cargo.toml").exists() else ROOT / BINARY


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, default=DEFAULT)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "target/pipeline")
    parser.add_argument("--solver", choices=("z3", "bitwuzla", "cvc5"), default="z3")
    args = parser.parse_args()
    out = args.out_dir / args.solver
    base = json.loads((HERE / "pipeline_state.json").read_bytes())

    def check(name, caps, change, expected, rule=None):
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        state = {**base, **change}
        path = folder / "state.json"
        path.write_text(json.dumps(state), encoding="utf-8")
        receipt = folder / "receipt.json"
        command = [args.exe, "verify-pipeline", "--capabilities", caps,
                   "--pipeline-state", path, "--wgsl", HERE.parent / "wgsl/fragment.wgsl",
                   "--entry", "shade", "--solver", args.solver, "--deterministic",
                   "--receipt-out", receipt, "--export-smt-dir", folder / "queries",
                   "--sarif-out", folder / "findings.sarif", "--md-out", folder / "report.md"]
        result = subprocess.run(command, capture_output=True, text=True, timeout=60)
        code = {"CONDITIONAL_PROVEN": 0, "VIOLATION": 1, "UNKNOWN": 2}[expected]
        if result.returncode != code:
            raise RuntimeError((name, result.returncode, result.stdout, result.stderr))
        doc = json.loads(receipt.read_bytes())
        if doc["verdict"] != expected or doc["inputs"]["vacuity_sat"] != (name != "contradiction"):
            raise RuntimeError((name, doc))
        if rule and not any(ob["check_id"] == rule and ob["verdict"] == expected
                            for ob in doc["obligations"]):
            raise RuntimeError((name, rule, doc))
        print(name, doc["verdict"])

    for caps in sorted(HERE.glob("*.capabilities.json")):
        check(caps.name.split(".")[0], caps, {}, "CONDITIONAL_PROVEN")
    caps = HERE / "threejs_webgpu.capabilities.json"
    check("overflow", caps, {"viewport": {**base["viewport"], "x": 2**63 - 1}},
          "VIOLATION", "pass1.pso.viewport_bounds")
    check("no_guard", caps, {"scissor": {**base["scissor"], "skip_draw_on_empty_intersection": False}},
          "VIOLATION", "pass1.pso.scissor_empty_intersection_skip")
    check("contradiction", caps, {"viewport": {**base["viewport"], "x": {"min": 5, "max": 1}}},
          "UNKNOWN", "pass1.pso.viewport_bounds.vacuity")
    check("dynamic", caps, {"scissor": {"dynamic": True}}, "UNKNOWN", "pass1.pso.scissor_bounds")
    check("direct", caps, {"composition": {**base["composition"], "presentation_path": "direct_present"}},
          "VIOLATION", "pass1.pso.transparent_composition")


if __name__ == "__main__":
    main()
