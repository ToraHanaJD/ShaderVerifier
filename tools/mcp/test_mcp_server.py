"""End-to-end stdio tests. Use the release build or set SV_CLI_BIN in the checkout."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SERVER = ROOT / "tools/mcp/shader_verifier_mcp.py"
CLIENT = {"protocolVersion": "2025-11-25", "capabilities": {},
          "clientInfo": {"name": "unittest", "version": "1"}}


class Session:
    def __init__(self, folder, *args):
        self.transcript = folder / "messages.jsonl"
        self.proc = subprocess.Popen([sys.executable, "-I", "-B", str(SERVER),
                                      "--output-root", str(folder), *args],
                                     cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, text=True, encoding="utf-8")
        self.seq = 0

    def record(self, side, data):
        with self.transcript.open("a", encoding="utf-8") as log:
            print(json.dumps({side: data}), file=log)

    def send(self, data, reply=True):
        self.record("client", data)
        print(data if isinstance(data, str) else json.dumps(data), file=self.proc.stdin, flush=True)
        if reply:
            line = self.proc.stdout.readline()
            if not line:
                raise AssertionError(self.proc.stderr.read())
            response = json.loads(line)
            self.record("server", response)
            assert response["jsonrpc"] == "2.0"
            if isinstance(data, dict) and "id" in data:
                assert response["id"] == data["id"]
            return response

    def rpc(self, method, params=None):
        self.seq += 1
        return self.send({"jsonrpc": "2.0", "id": f"q{self.seq}",
                          "method": method, "params": params or {}})

    def initialize(self, client=CLIENT):
        result = self.rpc("initialize", client)["result"]
        self.send({"jsonrpc": "2.0", "method": "notifications/initialized"}, False)
        return result

    def request(self, name, **args):
        return self.rpc("tools/call", {"name": name, "arguments": args})

    def call(self, name, **args):
        response = self.request(name, **args)
        assert "result" in response, response
        result = response["result"]
        assert not result["isError"], result
        text = json.loads(result["content"][0]["text"])
        assert result["structuredContent"] == text
        return text

    def close(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=15)
        with self.proc.stderr, self.proc.stdout:
            assert self.proc.returncode == 0, self.proc.stderr.read()
            assert not self.proc.stdout.read(), "Unexpected stdout after last response"


class StdioTests(unittest.TestCase):
    def setUp(self):
        base = ROOT / "target"
        if dest := os.environ.get("SV_MCP_TEST_OUTPUT"):
            base = Path(dest).resolve()
            self.assertTrue(base.is_relative_to(ROOT / "target"))
            self.out = base / self._testMethodName
            self.out.mkdir(parents=True)
        else:
            tmp = tempfile.TemporaryDirectory(dir=base)
            self.addCleanup(tmp.cleanup)
            self.out = Path(tmp.name)
        self.s = Session(self.out)
        self.addCleanup(self.s.close)

    def test_lifecycle_and_protocol_errors(self):
        self.assertEqual(self.s.send("{")["error"]["code"], -32700)
        self.assertEqual(self.s.send([])["error"]["code"], -32600)
        self.assertEqual(self.s.rpc("tools/list")["error"]["code"], -32002)
        self.assertEqual(self.s.rpc("initialize", {"capabilities": {}})["error"]["code"], -32602)
        init = self.s.initialize(dict(CLIENT, protocolVersion="unknown"))
        self.assertEqual(init["protocolVersion"], "2025-11-25")
        self.assertIn("tools", init["capabilities"])
        self.assertEqual(init["serverInfo"]["version"], "0.1.0")
        self.s.send({"jsonrpc": "2.0", "method": "notifications/cancelled"}, False)
        self.assertEqual(self.s.rpc("ping")["result"], {})
        self.assertEqual(self.s.rpc("no/method")["error"]["code"], -32601)
        self.assertEqual(self.s.request("unknown")["error"]["code"], -32602)
        self.assertIn("error", self.s.rpc("initialize", CLIENT))

    def test_tools_and_release(self):
        self.s.initialize()
        tools = self.s.rpc("tools/list")["result"]["tools"]
        self.assertEqual({tool["name"] for tool in tools}, {
            "shader_verifier_doctor", "list_engines", "verify_wgsl", "verify_engine_dump",
            "compare_engine_dumps", "summarize_sarif", "contract_template", "verify_pipeline",
            "verify_variants", "list_protocol_templates", "verify_protocol", "validate_contract"})
        for tool in tools:
            self.assertFalse(tool["inputSchema"]["additionalProperties"])
        data = self.s.call("list_engines")
        self.assertEqual(data["exit_code"], 0)
        self.assertEqual(set(data["engines"]), {"generic", "ue", "godot", "unity", "threejs"})

    def test_protocol_templates_and_evidence(self):
        self.s.initialize()
        tools = {t["name"]: t for t in self.s.rpc("tools/list")["result"]["tools"]}
        for name in ("list_protocol_templates", "verify_protocol"):
            self.assertTrue(tools[name]["annotations"]["readOnlyHint"])
        before = set(self.out.iterdir())
        data = self.s.call("list_protocol_templates")
        self.assertEqual(data["exit_code"], 0)
        names = [row["name"] for row in data["templates"]]
        self.assertEqual(names, ["async_queue_timeline_semaphore", "cross_thread_shared_state",
                                 "parallel_encoding_retirement", "render_graph_aliasing_barrier",
                                 "session_resource_conservation", "ue_mesh_draw_commands",
                                 "ue_pso_precache", "ue_rdg_texture_extraction",
                                 "ue_render_resource_fence", "ue_texture_readback"])
        schema = tools["verify_protocol"]["inputSchema"]
        self.assertEqual(names, schema["properties"]["template"]["enum"])
        defaults = {row["name"]: row["default_constants"] for row in data["templates"]}
        self.assertEqual(defaults["parallel_encoding_retirement"]["RetireDelay"], 3)
        self.assertEqual(defaults["async_queue_timeline_semaphore"]["MaxTimeline"], 3)
        self.assertEqual(defaults["render_graph_aliasing_barrier"]["NumSlots"], 2)
        self.assertEqual(defaults["ue_render_resource_fence"]["NumResources"], 3)
        self.assertEqual(defaults["ue_mesh_draw_commands"]["InstanceLimit"], 3)
        for template in names:
            if template.startswith("ue_"):
                item = self.s.call("verify_protocol", template=template, mode="explicit")
                self.assertEqual((item["exit_code"], item["verdict"]), (0, "FINITE_MODEL_PROVEN"))
                self.assertEqual(item["receipt"]["model_id"],
                                 next(t["model_id"] for t in data["templates"] if t["name"] == template))
        result = self.s.call("verify_protocol", template="cross_thread_shared_state", const_overrides=["NumWorkers=3"],
                             check_deadlock=True)
        self.assertEqual((result["exit_code"], result["verdict"]), (0, "FINITE_MODEL_PROVEN"))
        self.assertEqual(result["receipt"]["bounds"]["NumWorkers"], 3)
        self.assertTrue(result["receipt"]["explicit_stats"]["check_deadlock"])
        self.assertEqual(before, set(self.out.iterdir()))

        sarif, md = self.out / "protocol.sarif", self.out / "protocol.md"
        bad = self.s.call("verify_protocol", model="protocols/controls/SessionConservation_RollbackLeak.json",
                          mode="bmc", bmc_depth=4, timeout_ms=30000, sarif_out=str(sarif), md_out=str(md))
        self.assertEqual((bad["exit_code"], bad["verdict"]), (1, "VIOLATION"))
        self.assertEqual(bad["receipt"]["bmc_bound"], 4)
        cx = bad["receipt"]["counterexample"]
        self.assertEqual(cx["violated_clause"], "ConservationAtClosed")
        self.assertTrue(cx["init_validated"] and cx["transitions_validated"])
        finding, = json.loads(sarif.read_bytes())["runs"][0]["results"]
        self.assertEqual(finding["level"], "error")
        self.assertEqual(finding["properties"]["counterexample"], cx)
        self.assertIn("RollbackFromDepth", md.read_text(encoding="utf-8"))
        self.assertEqual(self.s.call("summarize_sarif", sarif=str(sarif))["violations"], 1)
        self.assertEqual(self.s.request("verify_protocol", template=names[0],
                                        sarif_out=str(sarif))["error"]["code"], -32602)

    def test_protocol_arguments(self):
        self.s.initialize()
        args = dict(template="parallel_encoding_retirement")
        invalid = [{}, dict(template="unknown"), dict(model="../bad.json"), dict(model="Cargo.toml"),
                   dict(args, model="protocols/templates/UERenderResourceFence.json"), dict(args, mode="other"),
                   dict(args, bmc_depth=0), dict(args, bmc_depth=65), dict(args, bmc_depth=True),
                   dict(args, timeout_ms=0), dict(args, check_deadlock=1), dict(args, md_out="../x.md"),
                   dict(args, solver="auto"), dict(args, const_overrides="RetireDelay=1")]
        for overrides in [[42], ["X=1", "X=2"], ["RetireDelay=2\n"], ["_="], ["2X=0"],
                          ["X=-1"], ["X=+1"], [" X=2"], ["X=2.0"], ["X=٢"], ["X=2 --mode bmc"],
                          ["X=18446744073709551616"]]:
            invalid.append(dict(args, const_overrides=overrides))
        for bad in invalid:
            with self.subTest(bad=bad):
                self.assertEqual(self.s.request("verify_protocol", **bad)["error"]["code"], -32602)
        self.assertEqual(self.s.request("list_protocol_templates", mode="bmc")["error"]["code"], -32602)

    def test_variant_coverage_and_counterexamples(self):
        self.s.initialize()
        tools = self.s.rpc("tools/list")["result"]["tools"]
        tool, = (t for t in tools if t["name"] == "verify_variants")
        self.assertTrue(tool["annotations"]["readOnlyHint"])
        base = "examples/variants/"
        space = base + "space.json"
        before = set(self.out.iterdir())
        ok = self.s.call("verify_variants", space=space, manifest=base + "complete.json")
        self.assertEqual((ok["exit_code"], ok["verdict"]), (0, "CONDITIONAL_PROVEN"))
        summary = json.loads(ok["receipt"]["inputs"]["extra_artifacts"]["variant_summary"])
        self.assertEqual(summary["unique_valid_packaged"], 31)
        self.assertTrue(summary["coverage_complete"])
        self.assertEqual(before, set(self.out.iterdir()))
        sarif, md = self.out / "missing.sarif", self.out / "missing.md"
        bad = self.s.call("verify_variants", space=space, manifest=base + "incomplete.json",
                          max_missing=3, timeout_ms=15000, sarif_out=str(sarif), md_out=str(md))
        self.assertEqual((bad["exit_code"], bad["verdict"]), (1, "VIOLATION"))
        cx, = (ob["counterexample"] for ob in bad["receipt"]["obligations"]
               if ob["check_id"] == "pass1.variants.reachability_coverage")
        self.assertEqual(len(cx["missing_variants"]), 3)
        self.assertFalse(cx["truncated"])
        self.assertEqual(self.s.call("summarize_sarif", sarif=str(sarif))["violations"], 3)
        self.assertIn("skinned", md.read_text(encoding="utf-8"))
        dead = self.s.call("verify_variants", space=space, manifest=base + "dead.json",
                           max_dead=1, fail_on_dead_variants=True)
        self.assertEqual(dead["exit_code"], 1)
        live = self.s.call("verify_variants", space=base + "threejs/space.json",
                           engine="threejs", dump_dir=base + "threejs")
        self.assertEqual(live["verdict"], "CONDITIONAL_PROVEN")

    def test_variant_arguments(self):
        self.s.initialize()
        space = "examples/variants/space.json"
        args = dict(space=space, manifest="examples/variants/complete.json")
        for bad in [{}, dict(space=space), dict(space=space, engine="generic"),
                    dict(space=space, dump_dir="examples"), dict(args, engine="ue"),
                    dict(args, engine="godot", dump_dir="examples"), dict(args, max_missing=0),
                    dict(args, max_dead=65), dict(args, max_dead=True), dict(args, timeout_ms=-1),
                    dict(args, fail_on_dead_variants=1), dict(args, manifest="../m.json"),
                    dict(args, sarif_out="../outside.sarif"), dict(args, solver="auto")]:
            self.assertEqual(self.s.request("verify_variants", **bad)["error"]["code"], -32602)

    def test_pipeline_and_contract_forwarding(self):
        self.s.initialize()
        tools = self.s.rpc("tools/list")["result"]["tools"]
        tool, = (t for t in tools if t["name"] == "verify_pipeline")
        self.assertTrue(tool["annotations"]["readOnlyHint"])
        inputs = dict(capabilities="examples/pipeline/threejs_webgpu.capabilities.json",
                      pipeline_state="examples/pipeline/pipeline_state.json")
        shader = dict(wgsl="examples/wgsl/fragment.wgsl", entry="shade")
        before = set(self.out.iterdir())
        result = self.s.call("verify_pipeline", **inputs, **shader)
        self.assertEqual(result["verdict"], "CONDITIONAL_PROVEN", result)
        self.assertEqual(before, set(self.out.iterdir()))
        artifacts = result["receipt"]["inputs"]["extra_artifacts"]
        other = self.s.call("verify_wgsl", **inputs, **shader)
        receipt = json.loads(Path(other["receipt"]).read_bytes())
        for key in ("capabilities_sha256", "pipeline_state_sha256"):
            self.assertEqual(artifacts[key], receipt["inputs"]["extra_artifacts"][key])
        sarif = self.out / "pipeline.sarif"
        md = sarif.with_suffix(".md")
        result = self.s.call("verify_pipeline", **inputs, sarif_out=str(sarif), md_out=str(md))
        self.assertEqual(json.loads(sarif.read_bytes())["version"], "2.1.0")
        self.assertIn("CONDITIONAL_PROVEN", md.read_text(encoding="utf-8"))
        for bad in [{}, dict(inputs, spv=shader["wgsl"]), dict(inputs, dxil="x", **shader),
                    dict(inputs, sarif_out=str(sarif)), dict(inputs, md_out="../x.md"),
                    dict(inputs, capabilities="../x.json"), dict(inputs, entry="missing")]:
            self.assertEqual(self.s.request("verify_pipeline", **bad)["error"]["code"], -32602)
        folder = self.out / "dump"
        folder.mkdir()
        (folder / "color.wgsl").write_bytes((ROOT / shader["wgsl"]).read_bytes())
        engine = self.s.call("verify_engine_dump", engine="threejs", dump_dir=str(folder), **inputs)
        job, = json.loads(Path(engine["summary"]).read_bytes())["jobs"]
        extra = json.loads(Path(job["receipt"]).read_bytes())["inputs"]["extra_artifacts"]
        self.assertEqual(extra["pipeline_state_sha256"], artifacts["pipeline_state_sha256"])
        self.assertEqual(extra["capabilities_sha256"], artifacts["capabilities_sha256"])
        for key, field in [("capabilities", "profile_id"), ("pipeline_state", "pipeline_id")]:
            changed = self.out / f"{key}.json"
            config = json.loads((ROOT / inputs[key]).read_bytes())
            config[field] += "_other"
            changed.write_text(json.dumps(config), encoding="utf-8")
            updated = self.s.call("verify_engine_dump", engine="threejs", dump_dir=str(folder),
                                  **{**inputs, key: str(changed)})
            other_job, = json.loads(Path(updated["summary"]).read_bytes())["jobs"]
            self.assertNotEqual(other_job["fingerprint"], job["fingerprint"])

    def test_wgsl_single_and_pair(self):
        self.s.initialize()
        for source, right, code in [("safe", None, 0), ("oob", None, 1),
                                    ("fragment", "fragment", 0), ("fragment", "tampered", 1)]:
            args = {"wgsl": f"examples/wgsl/{source}.wgsl"}
            if right:
                args.update(compare_wgsl=f"examples/wgsl/{right}.wgsl", entry="shade")
            result = self.s.call("verify_wgsl", **args)
            self.assertEqual(result["exit_code"], code, result)
            self.assertEqual(result["verdict"], "VIOLATION" if code else "PROVEN")
            self.assertEqual(json.loads(Path(result["receipt"]).read_bytes())["verdict"], result["verdict"])

    def test_doctor_live_and_read_only(self):
        self.s.initialize()
        tools = self.s.rpc("tools/list")["result"]["tools"]
        doctor, = (t for t in tools if t["name"] == "shader_verifier_doctor")
        self.assertTrue(doctor["annotations"]["readOnlyHint"])
        before = set(self.out.iterdir())
        result = self.s.call("shader_verifier_doctor")
        self.assertEqual(result["exit_code"], 0)
        self.assertEqual(result["schema_version"], "doctor.v1")
        self.assertEqual(result["version"], "0.1.0")
        self.assertTrue(result["tools"]["z3"]["ready"])
        self.assertEqual(len(result["frontends"]), 6)
        self.assertEqual(len(result["engines"]), 5)
        self.assertEqual(before, set(self.out.iterdir()))
        self.assertIn("error", self.s.request("shader_verifier_doctor", path="other.exe"))

    def test_ue_roots_alignment_and_export(self):
        self.s.initialize()
        roots = [self.out / side for side in ("old", "new")]
        for root in roots:
            (root / "Engine/Shaders").mkdir(parents=True)
        shader = self.out / "shaders"
        shader.mkdir()
        (shader / "test.usf").write_text("float4 main() : SV_Target { return 1; }")
        bat = shader / "CompileDXC.bat"
        bat.write_text("%DXC% -T ps_6_6 -E main test.usf")
        both = dict(engine="ue", old_dump=str(shader), new_dump=str(shader), dxc_only=True,
                    old_engine_root=str(roots[0]), new_engine_root=str(roots[1]))
        for mode in ("reflected", "raw"):
            result = self.s.call("compare_engine_dumps", **both, cbv_mode=mode)
            doc = json.loads(Path(result["summary"]).read_bytes())
            self.assertEqual(doc["matched"], 1)
            self.assertEqual([Path(doc[k]) for k in ("engine_root", "compare_engine_root")], roots)
            rec = json.loads(Path(doc["jobs"][0]["receipt"]).read_bytes())
            self.assertEqual(rec["inputs"]["extra_artifacts"]["cbv_mode"].lower(), mode)
        (shader / "test.usf").write_text('struct Payload { uint x; }; '
                                         '[shader("miss")] void MissA(inout Payload p) {p.x=1;} '
                                         '[shader("miss")] void MissB(inout Payload p) {p.x=2;}')
        bat.write_text("%DXC% -T lib_6_6 -exports MissA;MissB test.usf")
        for tool, args in [("verify_engine_dump", dict(engine="ue", dump_dir=str(shader), dxc_only=True)),
                           ("compare_engine_dumps", both)]:
            result = self.s.call(tool, **args, export="MissB")
            self.assertEqual(result["verdicts"], {"UNKNOWN": 1})
            job, = json.loads(Path(result["summary"]).read_bytes())["jobs"]
            meta = json.loads(Path(job["receipt"]).read_bytes())["inputs"]["extra_artifacts"]
            self.assertEqual(meta["dxr_export"], "MissB")
            self.assertEqual(meta["dxil_validator_status"], "valid")
            self.assertIn("MissB", json.loads(meta["dxil_frontier"])["selected_export"]["function"])

    def test_contract_template_read_only(self):
        self.s.initialize()
        tools = self.s.rpc("tools/list")["result"]["tools"]
        tpl_tool, = (t for t in tools if t["name"] == "contract_template")
        self.assertTrue(tpl_tool["annotations"]["readOnlyHint"])
        shader = self.out / "tpl_shaders"
        shader.mkdir()
        (shader / "ray.usf").write_text(
            'struct Payload { uint x; }; [shader("miss")] void MissA(inout Payload p) { p.x = 1; }'
        )
        (shader / "CompileDXC.bat").write_text("%DXC% -T lib_6_6 -exports MissA ray.usf")
        res = self.s.call("verify_engine_dump", engine="ue", dump_dir=str(shader), dxc_only=True)
        job, = json.loads(Path(res["summary"]).read_bytes())["jobs"]
        dxil_path = job["artifact"]["path"]
        before = set(self.out.iterdir())
        req = self.s.call("contract_template", dxil=dxil_path)
        self.assertEqual(before, set(self.out.iterdir()))
        self.assertEqual(req["exit_code"], 0)
        self.assertEqual(req["schema_version"], "host_requirements.v1")
        self.assertEqual(req["required_sections"], ["raytracing"])
        self.assertEqual(req["missing_sections"], ["raytracing"])
        self.assertEqual(req["template"]["schema_version"], "domain_contract.v1")
        self.assertIsNone(req["template"]["raytracing"]["max_payload_bytes"])
        # Providing a real raytracing contract clears missing_sections.
        diffed = self.s.call("contract_template", dxil=dxil_path,
                             contract="examples/frontier/raytracing/domain.json")
        self.assertEqual(diffed["missing_sections"], [])
        # Feeding the unfilled template back as a contract must fail closed (exit 3 -> isError).
        unfilled = self.out / "unfilled.json"
        unfilled.write_text(json.dumps(req["template"]), encoding="utf-8")
        bad_call = self.s.request("contract_template", dxil=dxil_path, contract=str(unfilled))["result"]
        self.assertTrue(bad_call["isError"])
        self.assertEqual(bad_call["structuredContent"]["exit_code"], 3)
        # Path traversal and non-dxil suffix rejected with -32602.
        for bad_dxil in ("../a.dxil", "examples/wgsl/safe.wgsl", "missing.dxil"):
            self.assertEqual(self.s.request("contract_template", dxil=bad_dxil)["error"]["code"], -32602)

    def test_validate_contract_layers_and_witness(self):
        self.s.initialize()
        tools = self.s.rpc("tools/list")["result"]["tools"]
        tool, = (t for t in tools if t["name"] == "validate_contract")
        self.assertTrue(tool["annotations"]["readOnlyHint"])
        schema = tool["inputSchema"]
        self.assertEqual(schema["required"], ["contract"])
        self.assertEqual(set(schema["properties"]), {"contract", "dxil", "export", "profile", "timeout_ms"})
        domain = {"schema_version": "domain_contract.v1", "contract_set_id": "extent",
                  "symbols": [{"name": "size_bytes", "ty": "u32"}],
                  "contracts": [{"contract_id": "minimum", "expression": "size_bytes >= 16"}],
                  "vacuity_guard": {"canonical_witness": {"size_bytes": 16}}}
        lower, upper = self.out / "lower.json", self.out / "upper.json"
        lower.write_bytes(json.dumps(domain).encode())
        upper.write_bytes(json.dumps({"schema_version": "domain_contract.v1", "contract_set_id": "limit",
                                      "contracts": [{"contract_id": "limit", "expression": "size_bytes < 16"}]}).encode())
        before = {p: p.read_bytes() for p in (lower, upper)}
        contents = set(self.out.iterdir())
        result = self.s.call("validate_contract", contract=str(lower), profile="profiles/default.json",
                             timeout_ms=15000)
        self.assertEqual((result["schema_version"], result["exit_code"]), ("contract_validation.v1", 0))
        self.assertTrue(result["valid"] and result["vacuity_checked"] and result["vacuity_sat"])
        bad = self.s.request("validate_contract", contract=[str(lower), str(upper)])["result"]
        self.assertTrue(bad["isError"])
        report = bad["structuredContent"]
        self.assertEqual(report, json.loads(bad["content"][0]["text"]))
        self.assertEqual((report["schema_version"], report["exit_code"]), ("contract_validation.v1", 3))
        self.assertIs(report["vacuity_sat"], False)
        self.assertIn("error", report)
        self.assertEqual(contents, set(self.out.iterdir()))
        self.assertEqual(before, {p: p.read_bytes() for p in before})

    def test_validate_contract_live_dxil(self):
        self.s.initialize()
        dxc = self.s.call("shader_verifier_doctor")["tools"]["dxc"]
        self.assertTrue(dxc["ready"])
        source, binary = self.out / "write.hlsl", self.out / "write.dxil"
        source.write_bytes(b"RWStructuredBuffer<uint> counter : register(u2, space1);"
                           b"[numthreads(4,1,1)] void main(uint i:SV_GroupIndex){InterlockedAdd(counter[i],1);}")
        subprocess.run([dxc["path"], "-T", "cs_6_6", "-Fo", binary, source], cwd=self.out, check=True)
        reflection, = self.s.call("contract_template", dxil=str(binary))["static_resources"]
        empty, snapshot = self.out / "empty.json", self.out / "snapshot.json"
        domain = {"schema_version": "domain_contract.v1", "contract_set_id": "base"}
        empty.write_bytes(json.dumps(domain).encode())
        slot = dict(slot=0, resource_name="counter", initialized=True, view_kind="UAV", writable=True,
                    format="structured", element_stride=4, base_offset_bytes=0, byte_length=16, allocation_id="A")
        snapshot.write_bytes(json.dumps(dict(domain, contract_set_id="frame", resource_heap=dict(
            generation=2, valid_length=1, direct_indexing_enabled=False, slots=[slot]))).encode())
        before = set(self.out.iterdir())
        missing = self.s.call("validate_contract", contract=str(empty), dxil=str(binary))
        self.assertEqual((missing["exit_code"], missing["valid"], missing["missing_sections"]),
                         (2, False, ["resource_heap"]))
        result = self.s.call("validate_contract", contract=[str(empty), str(snapshot)], dxil=str(binary))
        self.assertEqual((result["exit_code"], result["valid"], result["dxil_validator_status"]), (0, True, "valid"))
        binding, = result["resolved_bindings"]
        self.assertEqual(binding["static_resource_id"], reflection["static_resource_id"])
        self.assertEqual((binding["resource_name"], binding["byte_length"]), ("counter", 16))
        self.assertEqual(before, set(self.out.iterdir()))

    def test_validate_contract_arguments_and_read_roots(self):
        self.s.initialize()
        path = "examples/frontier/raytracing/domain.json"
        bad_profile = self.out / "override.json"
        bad_profile.write_bytes(b'{"tool_paths":{"z3_bin":"other.exe"}}')
        outside = str(ROOT.parent / "outside.json")
        invalid = [{}, dict(contract=[]), dict(contract=[path] * 33), dict(contract=[path, 1]),
                   dict(contract=outside), dict(contract=[path, "../contract.json"]),
                   dict(contract="README.md"), dict(contract=path, export="Miss"),
                   dict(contract=path, dxil="../module.dxil"), dict(contract=path, dxil=path),
                   dict(contract=path, dxil=str(ROOT.parent / "module.dxil")),
                   dict(contract=path, profile=outside), dict(contract=path, profile=str(bad_profile)),
                   dict(contract=path, out="report.json"), dict(contract=path, solver="z3")]
        invalid.extend(dict(contract=path, timeout_ms=value) for value in [0, 600001, True, "15"])
        for args in invalid:
            with self.subTest(args=args):
                response = self.s.request("validate_contract", **args)
                self.assertEqual(response["error"]["code"], -32602)
                if outside in args.values():
                    self.assertIn("outside allowed roots", response["error"]["message"])
        self.assertEqual(self.s.rpc("ping")["result"], {})

    def test_validate_contract_export_selection(self):
        self.s.initialize()
        source, binary = self.out / "rays.hlsl", self.out / "rays.dxil"
        source.write_bytes(b'struct P {uint n;}; [shader("miss")] void ReadMiss(inout P p){p.n=1;}')
        dxc = self.s.call("shader_verifier_doctor")["tools"]["dxc"]["path"]
        subprocess.run([dxc, "-T", "lib_6_6", "-Fo", binary, source], cwd=self.out, check=True)
        domain = self.out / "rays.json"
        domain.write_bytes(json.dumps(dict(schema_version="domain_contract.v1", contract_set_id="miss",
                                          raytracing=dict(max_payload_bytes=4, max_attribute_bytes=0,
                                                          max_recursion_depth=1, dispatch_dimensions=[1, 1, 1],
                                                          uavs=[]))).encode())
        args = dict(contract=str(domain), dxil=str(binary))
        result = self.s.call("validate_contract", export="ReadMiss", **args)
        self.assertEqual((result["exit_code"], result["valid"]), (0, True))
        bad = self.s.request("validate_contract", export="Missing", **args)["result"]
        self.assertTrue(bad["isError"])
        self.assertEqual(bad["structuredContent"]["exit_code"], 3)
        self.assertIn("Missing", bad["structuredContent"]["error"])
        self.assertEqual(self.s.request("validate_contract", export="../bad", **args)["error"]["code"], -32602)

    def test_contract_and_new_argument_boundaries(self):
        self.s.initialize()
        contract = self.out / "empty.json"
        contract.write_text(json.dumps(dict(schema_version="domain_contract.v1",
                                            contract_set_id="mcp", symbols=[], contracts=[])))
        result = self.s.call("verify_wgsl", wgsl="examples/wgsl/safe.wgsl", contract=str(contract))
        self.assertEqual(result["exit_code"], 0)
        self.assertTrue(json.loads(Path(result["receipt"]).read_bytes())["inputs"]["contract_sha256"])
        for options in [dict(old_engine_root="../"), dict(new_engine_root="examples"),
                        dict(cbv_mode="guess"), dict(export="Foo;Bar"), dict(export="../main"),
                        dict(export="@file"), dict(export="a&b"), dict(contract="../c.json")]:
            res = self.s.request("compare_engine_dumps", engine="ue", old_dump="examples/ue/custom/dump",
                                 new_dump="examples/ue/custom/dump", **options)
            self.assertEqual(res["error"]["code"], -32602)
        for args in [dict(new_engine_root="examples"), dict(cbv_mode="reflected")]:
            self.assertIn("error", self.s.request("compare_engine_dumps", engine="godot",
                                                old_dump="examples", new_dump="examples", **args))
        self.assertIn("error", self.s.request("verify_wgsl", wgsl="examples/wgsl/safe.wgsl",
                                              contract="examples/wgsl/safe.wgsl"))

    def test_reports_and_summary(self):
        self.s.initialize()
        sarif = self.out / "reports" / "controls.sarif"
        md = sarif.with_suffix(".md")
        result = self.s.call("verify_engine_dump", engine="godot", dump_dir="examples/godot/project",
                             dedup="bytecode", filter=["compute/overrun", "compute/race"],
                             max_jobs=2, jobs=2, sarif_out=str(sarif), md_out=str(md))
        self.assertEqual((result["exit_code"], result["total"]), (1, 2))
        self.assertIn("res://", md.read_text(encoding="utf-8"))
        summary = self.s.call("summarize_sarif", sarif=str(sarif), limit=1)
        self.assertTrue(summary["truncated"])
        self.assertIn("pass3.race.workgroup", summary["rules"])
        self.assertGreaterEqual(summary["violations"], 2)
        self.assertEqual(summary["warnings"], 0)
        self.assertIn("error", self.s.request("verify_engine_dump", engine="godot",
                                             dump_dir="examples/godot/project", sarif_out=str(sarif)))
        unity = self.s.call("verify_engine_dump", engine="unity", dump_dir="examples/unity/project",
                            filter="*URPForward*", profile="profiles/unity-default.json")
        self.assertEqual(unity["exit_code"], 2)
        summary = self.s.call("summarize_sarif", sarif=unity["sarif"])
        self.assertEqual((summary["warnings"], summary["violations"]), (1, 1))

    def test_compare_engine_revisions(self):
        self.s.initialize()
        for label in ("a", "b"):
            folder = self.out / label
            folder.mkdir()
            source = ROOT / f"examples/threejs/project/resolve-{label}.wgsl"
            (folder / "resolve.wgsl").write_bytes(source.read_bytes())
        for right, code in [("a", 0), ("b", 1)]:
            report = self.s.call("compare_engine_dumps", engine="threejs", old_dump=str(self.out / "a"),
                                 new_dump=str(self.out / right), dedup="off", max_jobs=1)
            self.assertEqual(report["exit_code"], code)
            self.assertEqual(self.s.call("summarize_sarif", sarif=report["sarif"])["violations"], code)

    def test_ue_local_headers_and_prelude(self):
        self.s.initialize()
        dump = self.out / "dump"
        headers = self.out / "local generated"
        dump.mkdir()
        headers.mkdir()
        (dump / "LocalPS.usf").write_text(
            '#include "/Engine/Generated/Value.ush"\n'
            '#if LOCAL_HEADER != 7 || LOCAL_PREFIX != 3\n#error missing local inputs\n#endif\n'
            'float4 MainPS():SV_Target{return 1;}\n', encoding="utf-8"
        )
        (headers / "Value.ush").write_text("#define LOCAL_HEADER 7\n", encoding="utf-8")
        prelude = self.out / "local.hlsli"
        prelude.write_text("#define LOCAL_PREFIX 3\n", encoding="utf-8")
        options = dict(engine="ue", dump_dir=str(dump), ue_prelude=str(prelude),
                       virtual_mount=["/Engine/Generated/=" + str(headers)])
        report = self.s.call("verify_engine_dump", **options)
        self.assertEqual(report["exit_code"], 0)
        for invalid in ({"engine": "generic"}, {"ue_prelude": "README.md"},
                        {"ue_prelude": "../not-a-header.ush"}):
            result = self.s.request("verify_engine_dump", **{**options, **invalid})
            self.assertEqual(result["error"]["code"], -32602)

    def test_custom_ue_profile_and_cli(self):
        self.s.initialize()
        root = "examples/ue/custom/"
        flags = dict(virtual_mount=["/Project/=" + root + "project", "/Plugin/MyRenderer/=" + root + "renderer"],
                     extra_include=root + "headers", extra_define=["USE_CUSTOM_VIEW", "QUALITY=2"])
        for override, code in [({"profile": root + "profile.json"}, 0), (flags, 0), (flags, 1)]:
            if not code:
                override = dict(override, contract=[root + "RenderWidth.json", root + "ExposureScale.json"])
            r = self.s.call("verify_engine_dump", engine="ue", dump_dir=root + "dump", **override)
            self.assertEqual(r["exit_code"], code)
            self.assertEqual(r["verdicts"], {"VIOLATION" if code else "CONDITIONAL_PROVEN": 1})

    def test_invalid_inputs_and_output_scope(self):
        self.s.initialize()
        profile = self.out / "invalid.json"
        profile.write_text('{"profile_name":"p","tool_paths":{"z3_bin":"other.exe"}}')
        for args in ({"jobs": True}, {"jobs": -2}, {"dedup": "unchecked"}, {"filter": "--help"},
                     {"sarif_out": "README.md"}, {"md_out": str(ROOT / "not-a-report.md")},
                     {"virtual_mount": "/../=examples"}, {"extra_define": "DEBUG=x\nFLAG"},
                     {"profile": str(profile)}, {"extra_include": "../"}, {"job_timeout_ms": 0},
                     {"max_jobs": "2"}, {"unknown": 1}):
            response = self.s.request("verify_engine_dump", engine="ue", dump_dir="examples/ue/custom/dump", **args)
            self.assertEqual(response["error"]["code"], -32602, args)
        for val in ("../sample.wgsl", "README.md", "not-here.wgsl", "--help"):
            self.assertIn("error", self.s.request("verify_wgsl", wgsl=val))
        self.assertEqual(self.s.rpc("ping")["result"], {})

    def test_outer_timeout_keeps_protocol_alive(self):
        # Restrict this short-lived server to one second for a large real batch.
        with tempfile.TemporaryDirectory(dir=self.out) as temp:
            folder = Path(temp)
            dump = folder / "input"
            dump.mkdir()
            source = (ROOT / "examples/wgsl/safe.wgsl").read_bytes()
            for index in range(128):
                (dump / f"tile-{index}.wgsl").write_bytes(source)
            client = Session(folder, "--timeout", "1")
            try:
                client.initialize()
                r = client.request("verify_engine_dump", engine="threejs", dump_dir=str(dump),
                                   dedup="off", jobs=1)["result"]
                self.assertTrue(r["isError"])
                self.assertIn("deadline", r["structuredContent"]["error"])
                self.assertEqual(client.rpc("ping")["result"], {})
            finally:
                client.close()

    def test_invalid_sarif_and_deadline(self):
        self.s.initialize()
        for bad in ("{", '{"version":"2.0.0","runs":[]}', '{"version":"2.1.0","runs":[{}]}'):
            path = self.out / "invalid.json"
            path.write_text(bad)
            # A suffix is necessary but insufficient.
            self.assertIn("error", self.s.request("summarize_sarif", sarif=str(path)))
            with tempfile.TemporaryDirectory(dir=self.out) as d:
                invalid = Path(d) / "bad.sarif"
                invalid.write_text(bad)
                self.assertIn("error", self.s.request("summarize_sarif", sarif=str(invalid)))
        path.unlink()
        r = self.s.call("verify_engine_dump", engine="godot", dump_dir="examples/godot/project",
                        job_timeout_ms=1, filter="compute/reduce")
        self.assertEqual((r["exit_code"], r["verdicts"]), (2, {"TIMEOUT": 1}))


if __name__ == "__main__":
    unittest.main()
