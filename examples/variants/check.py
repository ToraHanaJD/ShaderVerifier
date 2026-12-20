"""Verify the PBR lighting variant matrix, negative controls, and three dump adapters."""
import argparse
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BINARY = "shader-verifier.exe" if os.name == "nt" else "shader-verifier"
DEFAULT = ROOT / "target/release" / BINARY if (ROOT / "Cargo.toml").exists() else ROOT / BINARY


def read(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def assignments(rows):
    return {tuple(sorted(row.items())) for row in rows}


def inventory(name):
    return assignments(row["values"] for row in read(HERE / (name + ".json"))["variants"])


def reference():
    # Independent enumeration of the two shader permutation rules.
    axes = read(HERE / "space.json")["axes"]
    rows = []
    for values in itertools.product(*(axis["values"] for axis in axes)):
        row = dict(zip((a["name"] for a in axes), values, strict=True))
        if row["shading_model"] == "unlit" and row["shadow_mode"] != "none":
            continue
        if (row["shading_model"] == "lit" and row["shadow_mode"] == "cascade"
                and row["skinning"] == "skinned" and row["fog"] == "exp"
                and row["output_space"] == "linear"):
            continue
        rows.append(row)
    return assignments(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, default=DEFAULT)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "target/variants")
    parser.add_argument("--solver", choices=("z3", "bitwuzla", "cvc5"), default="z3")
    parser.add_argument("--replay", action="store_true", help="Also run scripts/replay_smt_queries.py")
    args = parser.parse_args()
    out = args.out_dir / args.solver
    reachable = reference()
    missing = reachable - inventory("incomplete")
    dead = inventory("dead") - reachable
    require(len(reachable) == 31 and reachable == inventory("complete"), "Unexpected complete inventory")
    require(len(missing) == 3 and len(dead) == 1, "Unexpected negative controls")
    checks = []

    def check(name, space_path, source, verdict, levels, *, vacuous=False):
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        receipt, sarif, md = (folder / f for f in ("receipt.json", "report.sarif", "report.md"))
        command = [args.exe, "verify-variants", "--space", space_path, *source, "--solver", args.solver,
                   "--deterministic", "--receipt-out", receipt, "--export-smt-dir", folder / "queries",
                   "--sarif-out", sarif, "--md-out", md]
        result = subprocess.run(command, capture_output=True, text=True, timeout=60)
        code = {"CONDITIONAL_PROVEN": 0, "PROVEN": 0, "VIOLATION": 1, "UNKNOWN": 2}[verdict]
        require(result.returncode == code, (name, result.returncode, result.stdout, result.stderr))
        doc = read(receipt)
        require(doc["verdict"] == verdict and doc["inputs"]["vacuity_sat"] == (not vacuous), (name, doc))
        require(doc["smt_queries_dispatched"] > 0, name)
        summary = json.loads(doc["inputs"]["extra_artifacts"]["variant_summary"])
        report = read(sarif)
        require(report["version"] == "2.1.0" and verdict in md.read_text(encoding="utf-8"), name)
        require([f["level"] for f in report["runs"][0]["results"]] == levels, (name, report))
        require(summary["coverage_complete"] == (name not in {"incomplete", "contradiction", "conflict"}), name)
        checks.append(name)
        print(name, verdict, "missing", len(summary["missing_variants"]), "dead", len(summary["dead_variants"]))
        return summary

    space_path = HERE / "space.json"
    complete = ["--manifest", HERE / "complete.json"]
    passed = "CONDITIONAL_PROVEN"
    full = check("complete", space_path, complete, passed, [])
    require(full["packaged_entries"] == full["unique_valid_packaged"] == 31, full)
    bad = check("incomplete", space_path, ["--manifest", HERE / "incomplete.json"], "VIOLATION", ["error"] * 3)
    require(bad["unique_valid_packaged"] == 28 and not bad["missing_truncated"]
            and assignments(bad["missing_variants"]) == missing, bad)
    for strict in (False, True):
        flags = ["--fail-on-dead-variants"] if strict else []
        result = check("strict" if strict else "advisory", space_path, ["--manifest", HERE / "dead.json", *flags],
                       "VIOLATION" if strict else passed, ["error" if strict else "warning"])
        require(assignments(result["dead_variants"]) == dead and not result["dead_truncated"], result)

    def fixture(name, value):
        path = out / (name + ".json")
        path.write_text(json.dumps(value), encoding="utf-8")
        return path

    verified = {**read(space_path), "host_verified": True}
    check("verified", fixture("verified", verified), complete, "PROVEN", [])
    verified["rules"].append({"rule_id": "never", "expr": {"op": "bool_lit", "value": False}})
    check("contradiction", fixture("empty", verified), complete, "UNKNOWN", ["warning"], vacuous=True)
    outside = read(HERE / "complete.json")
    row = {**outside["variants"][0]["values"], "fog": "unlisted"}
    outside["variants"].append({"values": row})
    result = check("outside", space_path, ["--manifest", fixture("outside", outside)], passed, ["warning"])
    require(len(result["out_of_domain_entries"]) == 1, result)
    for engine in ("ue", "threejs", "godot"):
        folder = HERE / engine
        check(engine + "_manifest", folder / "space.json", ["--manifest", folder / "manifest.json"], passed, [])
        check(engine + "_discovery", folder / "space.json",
              ["--engine", engine, "--dump-dir", folder, "--filter", "Color*"], passed, [])
    dump = read(HERE / "threejs/manifest.json")
    dump["entries"][0]["variant_tags"].append("material=other")
    result = check("conflict", HERE / "threejs/space.json", ["--manifest", fixture("conflict", dump)],
                   "UNKNOWN", ["warning"])
    require(len(result["unmapped_entries"]) == 1, result)
    print(f"{len(checks)} variant controls passed on {args.solver}")
    if args.replay:
        path = out / "replay.json"
        subprocess.run([sys.executable, "-B", ROOT / "scripts/replay_smt_queries.py", out, path], check=True)
        report = read(path)
        require(report["total"] > 0 and not report["failures"] and not report["conflicts"], report)
        print(report["total"], "queries replayed on Z3, Bitwuzla and cvc5")


if __name__ == "__main__":
    main()
