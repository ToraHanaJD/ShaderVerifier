"""Check rendering protocols, TLC parity, concrete negative controls and CI reports."""
import argparse
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BINARY = "shader-verifier.exe" if os.name == "nt" else "shader-verifier"
DEFAULT = ROOT / "target/release" / BINARY if (ROOT / "Cargo.toml").exists() else ROOT / BINARY
TEMPLATES = {
    "async_queue_timeline_semaphore": (35, "MaxTimeline=4"),
    "cross_thread_shared_state": (20, "NumWorkers=3"),
    "parallel_encoding_retirement": (3050, "RetireDelay=2"),
    "render_graph_aliasing_barrier": (225, "MaxEpoch=3"),
    "session_resource_conservation": (19, "MaxPendingRetirements=3"),
    "ue_mesh_draw_commands": (630, "InstanceLimit=2"),
    "ue_pso_precache": (35, "MaxMaterials=5"),
    "ue_rdg_texture_extraction": (23, "MaxGraphs=6"),
    "ue_render_resource_fence": (1726, "MaxFences=2"),
    "ue_texture_readback": (169, "Height=4"),
}
CONTROLS = {
    "UEMeshDrawCommands_StaleUniform": "BoundUniformStillCached",
    "UEMeshDrawCommands_MixedBindings": "IdenticalBindings",
    "UEPSOPrecache_PartialProxy": "ProxyRequiresBothPasses",
    "UEPSOPrecache_StaleCompletion": "IgnoreObsoletePSOs",
    "UERDGTextureExtraction_EarlyPublication": "NoEarlyPooledResult",
    "UERDGTextureExtraction_ReusedHandle": "HandleLocalToGraph",
    "UERenderResourceFence_EarlyFinish": "FreeOnlyAfterRenderFence",
    "UETextureReadback_PrematureLock": "MapOnlyReadyCopies",
    "UETextureReadback_TightStride": "UseReturnedRowPitch",
    "UETextureReadback_EarlyUnlock": "UnlockAfterLastRow",
    "AsyncQueueTimeline_EarlyConsume": "NoEarlyGraphicsConsume",
    "AsyncQueueTimeline_CircularWait": "NoCircularOrUnsubmittedWait",
    "RenderGraphAliasing_MissingBarrier": "AliasingBarrierBeforeReuse",
    "RenderGraphAliasing_PrematureSlotReuse": "NoConcurrentAliasedUse",
    "ParallelEncoding_PrematureDelete": "NoUseAfterFreeDuringEncode",
    "ParallelEncoding_EarlyReclaim": "NoPrematureDeferredReclaim",
    "SessionConservation_RollbackLeak": "ConservationAtClosed",
    "SessionConservation_DuplicateOpenLeak": "ActiveSessionConservation",
    "CrossThreadSharedState_UnsyncRace": "NoConcurrentUnsyncReadWrite",
}


def require(ok, detail):
    if not ok:
        raise RuntimeError(detail)


def read(path):
    return json.loads(path.read_bytes())


def check_trace(receipt, clause, finding, md):
    trace = receipt["counterexample"]
    require(trace["init_validated"] and trace["transitions_validated"], trace)
    require(trace["violated_clause"] == clause and len(trace["steps"]) > 1, trace)
    require(finding["level"] == "error" and finding["properties"]["counterexample"] == trace, finding)
    require(finding["ruleId"] == f"protocol.{receipt['model_id']}.{clause}", finding)
    require("| Step | Action | State |" in md and clause in md, md)
    actions = []
    for index, step in enumerate(trace["steps"]):
        action = step["action"] or "Init"
        require(step["step"] == index and step["state"] and f"| {index} | {action} |" in md, step)
        actions.append(f"step {index}: {action}")
    require(" -> ".join(actions) in finding["message"]["text"], finding)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, default=DEFAULT)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "target/protocols")
    parser.add_argument("--sarif-schema", type=Path, help="Validate every report with JSON Schema Draft 7")
    parser.add_argument("--require-tlc", action="store_true", help="Fail if Java or TLC is unavailable")
    args = parser.parse_args()
    exe = args.exe.resolve(strict=True)
    out = args.out_dir.resolve()
    validator = None
    if args.sarif_schema:
        from jsonschema import Draft7Validator
        schema = read(args.sarif_schema)
        Draft7Validator.check_schema(schema)
        validator = Draft7Validator(schema)
    registry = json.loads(subprocess.check_output([exe, "list-protocol-templates", "--json"], cwd=ROOT))
    require([item["name"] for item in registry] == sorted(TEMPLATES), registry)
    runs = []

    def run(case, source, mode, verdict, clause=None):
        folder = out / case / mode
        receipt, sarif, markdown = (folder / f for f in ("receipt.json", "report.sarif", "report.md"))
        cmd = [exe, "protocol", *source, "--mode", mode, "--deterministic", "--timeout-ms", "60000",
               "--receipt-out", receipt, "--sarif-out", sarif, "--md-out", markdown]
        if mode in ("bmc", "induction", "c3"):
            cmd.extend(["--export-smt-dir", folder / "queries"])
        if mode == "liveness":
            cmd.extend(["--tlc-work-dir", folder / "tlc"])
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240, cwd=ROOT)
        require(receipt.is_file(), (case, mode, proc.returncode, proc.stderr))
        doc = read(receipt)
        if (mode == "liveness" and doc["verdict"] == "TLC_UNAVAILABLE" and not args.require_tlc
                and doc["liveness_report"]["tlc_available"] is False):
            verdict = "TLC_UNAVAILABLE"
        code = {"VIOLATION": 1, "TLC_UNAVAILABLE": 2, "INDUCTION_FAILED": 2}.get(verdict, 0)
        require((proc.returncode, doc["engine_mode"], doc["verdict"]) == (code, mode, verdict),
                (case, mode, proc.returncode, proc.stderr, doc["detail"]))
        report = read(sarif)
        if validator:
            validator.validate(report)
        require(report["version"] == "2.1.0" and len(report["runs"]) == 1, report)
        results = report["runs"][0]["results"]
        require(len(results) == int(code != 0), results)
        md = markdown.read_text(encoding="utf-8")
        require(all(s in md for s in (verdict, doc["model_id"], mode, "SMT queries")), case)
        if code == 1:
            check_trace(doc, clause, results[0], md)
        elif code == 2:
            require(results[0]["level"] == "warning" and doc["counterexample"] is None, results)
            if verdict == "INDUCTION_FAILED":
                require(doc["cti_witness"]["is_reachable_violation"] is False, doc)
        if mode in ("bmc", "induction", "c3"):
            obs = doc["smt_obligations"]
            require(obs and len(obs) == doc["smt_queries_dispatched"] and obs[0]["status"] == "sat", case)
            if code == 0:
                require(all(ob["status"] == ob["expected"] for ob in obs), obs)
        runs.append({"case": case, "mode": mode, "verdict": verdict,
                     "queries": doc["smt_queries_dispatched"], "violated_clause": clause})
        print(case, mode, verdict, clause or "", flush=True)
        return doc

    for item in registry:
        name = item["name"]
        count, param = TEMPLATES[name]
        model = read(ROOT / "protocols/templates" / (item["model_id"] + ".json"))
        require(item["default_constants"] == {k: c["value"] for k, c in model["constants"].items()}, item)
        for key in ("tla_spec_rel", "tla_cfg_rel"):
            require((ROOT / item[key]).is_file(), item)
        source = ["--template", name]
        for case, cli in [(name, source), (name + "-override", [*source, "--const", param])]:
            explicit = run(case, cli, "explicit", "FINITE_MODEL_PROVEN")
            stats = explicit["explicit_stats"]
            require(stats["safety_checked"] and not stats["symmetry_applied"], stats)
            require(stats["distinct_states"] > 1 and stats["states_generated"] > stats["distinct_states"], stats)
            if case == name:
                require(stats["distinct_states"] == count, stats)
            else:
                key, value = param.split("=")
                require(explicit["bounds"][key] == int(value) and stats["distinct_states"] != count, stats)
            bmc = run(case, cli, "bmc", "BOUNDED_PROVEN")
            require(bmc["model_sha256"] == explicit["model_sha256"] and bmc["bmc_bound"] == 10, case)
            live = run(case, cli, "liveness", "FINITE_LIVENESS_PROVEN")
            if live["verdict"] == "TLC_UNAVAILABLE":
                continue
            tlc = live["liveness_report"]
            require(live["model_sha256"] == explicit["model_sha256"], case)
            require(tlc["tlc_temporal_checked"] and tlc["transition_counts_match"] and
                    tlc["symmetry_forced_off"] and tlc["cfg_symmetry_absent"], tlc)
            require(tlc["fairness_actions_checked"] and min(tlc["fairness_actions_checked"].values()) > 0, tlc)
            for key, field in (("distinct_states", "distinct_states"), ("states_generated", "states_generated"),
                               ("depth", "max_depth")):
                require(tlc["tlc_" + key] == tlc["rust_" + key] == stats[field], tlc)
            require(tlc["labelled_edges_checked"] == stats["states_generated"] - 1, tlc)
            print(f"  BFS and TLC agree on {stats['distinct_states']} states and "
                  f"{tlc['labelled_edges_checked']} labelled edges")
        if name == "ue_mesh_draw_commands":
            # Sequences require finite arguments. Never promote the bounded result.
            proc = subprocess.run([exe, "protocol", *source, "--mode", "induction",
                                   "--receipt-out", out / "unsupported.json"],
                                  capture_output=True, text=True, timeout=60, cwd=ROOT)
            require(proc.returncode == 2 and "does not support bounded seq" in proc.stderr
                    and not (out / "unsupported.json").exists(), proc.stderr)
        else:
            run(name, source, "induction", "PROVEN")
        if name == "ue_render_resource_fence":
            proof = run(name, source, "c3", "PROVEN")
            require(not proof["c3_summary"]["failed_obligations"], proof["detail"])

    for name, clause in CONTROLS.items():
        source = ["--model", ROOT / "protocols/controls" / (name + ".json")]
        for mode in ("explicit", "bmc"):
            run(name, source, mode, "VIOLATION", clause)
    (out / "checks.json").write_text(json.dumps(runs, indent=2) + "\n", encoding="utf-8")
    print(f"{len(runs)} receipts and report pairs checked, {sum(row['queries'] for row in runs)} SMT calls")


if __name__ == "__main__":
    main()
