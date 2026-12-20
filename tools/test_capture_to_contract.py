"""Pass capture tests. Live cases require shader-verifier, DXC, DXIL validation and Z3."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as Record
import unittest
from unittest.mock import Mock

if __package__:
    from . import renderdoc_export_pass as exporter
    from .capture_to_contract import capture_to_contract
else:
    import renderdoc_export_pass as exporter
    from capture_to_contract import capture_to_contract

ROOT = Path(__file__).resolve().parents[1]
CONVERTER = ROOT / "tools/capture_to_contract.py"
RENDERDOC = "renderdoc_pass_capture.v1"
PIX = "pix_pass_capture.v1"
HOST = "host_requirements.v1"
MESH = """#ifndef BINDLESS
StructuredBuffer<uint2> items : register(t0);
ByteAddressBuffer data : register(t1);
#endif
struct Vertex { float4 pos : SV_Position; uint value : COLOR; };
[outputtopology("triangle")] [numthreads(1,1,1)]
void main(uint3 g:SV_GroupID, out vertices Vertex v[1], out indices uint3 t[1]) {
    SetMeshOutputCounts(1,1);
    uint i = g.x & 1;
    v[0].pos = float4(0,0,0,1);
#ifdef BINDLESS
    StructuredBuffer<uint> items = ResourceDescriptorHeap[0];
    v[0].value = items[i];
#else
    v[0].value = items[i].y ^ data.Load(i * 4);
#endif
    t[0] = uint3(0,0,0);
}"""
ATOMIC = """RWStructuredBuffer<uint> counter : register(u0);
[numthreads(4,1,1)] void main(uint t:SV_GroupIndex) { InterlockedAdd(counter[t], 1); }"""
MISS = """struct Payload { uint count; };
[shader("miss")] void ReadMiss(inout Payload p) { p.count = 0; }"""


def view(name="items", register=0, stride=8, size=16, kind="SRV", **changes):
    row = dict(view_kind=kind, name=name, register=register, space=0,
               allocation_id=f"alloc_{kind}_{register}", format="structured" if stride else "raw",
               element_stride=stride or 4, base_offset_bytes=0, byte_length=size)
    return {**row, **changes}


def snapshot(rows, fmt=RENDERDOC):
    doc = dict(schema_version=fmt, pass_name="geometry", event_id=19)
    if fmt == RENDERDOC:
        return dict(doc, static_buffers=rows)
    views = []
    for row in rows:
        raw = row["format"] == "raw"
        step = 4 if raw else row["element_stride"]
        base = row["base_offset_bytes"]
        views.append(dict(name=row["name"], space=row["space"], register=row["register"],
                          view_kind=row["view_kind"], resource_id=row["allocation_id"],
                          structure_byte_stride=0 if raw else step, is_raw=raw, first_element=base // step,
                          num_elements=(row["byte_length"] - base) // step, size_in_bytes=row["byte_length"]))
    return dict(doc, pipeline_resources=views)


def requirements(rows):
    resources, bindings = [], []
    for i, row in enumerate(rows):
        raw = row["format"] == "raw"
        binding = {"class": row["view_kind"], "space": row["space"], "register": row["register"],
                   "name": row["name"], "kind": 11 if raw else 12, "stride": None if raw else row["element_stride"]}
        resources.append(dict(binding, static_resource_id=f"binding_{i}"))
        bindings.append(dict(binding, range_size=1))
    return dict(schema_version=HOST, static_resources=resources, bindings=bindings,
                required_sections=["resource_heap"], heap_sites=[])


def heap(sampler=False, index=0):
    slot = dict(slot=index, initialized=True, view_kind="Sampler" if sampler else "SRV",
                format="sampler" if sampler else "structured", element_stride=0 if sampler else 4,
                base_offset_bytes=0, byte_length=0 if sampler else 32, writable=False, allocation_id="table")
    return dict(generation=7, valid_length=4, synchronized=True, async_replacement=False,
                direct_indexing_enabled=True, slots=[slot])


def standalone():
    return dict(max_payload_bytes=4, max_attribute_bytes=0, max_recursion_depth=1,
                dispatch_dimensions=[1, 1, 1], uavs=[])


def full_raytracing():
    return json.loads((ROOT / "examples/frontier/raytracing/domain.json").read_bytes())["raytracing"]


def cli_binary():
    if path := os.environ.get("SV_CLI_BIN"):
        return Path(path).resolve(strict=True)
    name = "shader-verifier.exe" if os.name == "nt" else "shader-verifier"
    for folder in (ROOT, ROOT / "target/release", ROOT / "target/debug"):
        path = folder / name
        if path.is_file() and subprocess.run([path, "validate-contract", "--help"], capture_output=True).returncode == 0:
            return path
    raise RuntimeError("Build shader-verifier with validate-contract or set SV_CLI_BIN")


class CommandTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.env = dict(os.environ, TEMP=temp.name, TMP=temp.name, TMPDIR=temp.name, SV_DISABLE_ENGINE_TOOLS="1")
        self.env.pop("SV_PROFILE", None)

    def run_command(self, *args, code=0):
        result = subprocess.run(args, cwd=self.work, capture_output=True, env=self.env, timeout=90)
        self.assertEqual(result.returncode, code, (args, result.stdout, result.stderr))
        self.assertNotIn(b"Traceback", result.stderr)
        return result

    def convert(self, *args, code=0):
        return self.run_command(sys.executable, "-B", CONVERTER, "--input", "pass.json", *args, code=code)

    def save(self, name, data):
        (self.work / name).write_bytes(json.dumps(data, ensure_ascii=False).encode())


class LiveTests(CommandTests):
    @classmethod
    def setUpClass(cls):
        cls.sv = cli_binary()
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            env = dict(os.environ, TEMP=folder, TMP=folder, TMPDIR=folder, SV_DISABLE_ENGINE_TOOLS="1")
            env.pop("SV_PROFILE", None)
            doctor = subprocess.run([cls.sv, "doctor", "--json"], cwd=folder, capture_output=True,
                                    check=True, timeout=90, env=env)
        dxc = json.loads(doctor.stdout)["tools"]["dxc"]
        if not dxc["ready"]:
            raise RuntimeError(dxc["hint"])
        cls.dxc = dxc["path"]

    def compile_shader(self, stage, text):
        (self.work / "pass.hlsl").write_bytes(text.encode())
        self.run_command(self.dxc, "-T", stage, "-O3", "-Fo", "pass.dxil", "pass.hlsl")
        result = self.run_command(self.sv, "contract-template", "--dxil", "pass.dxil")
        req = json.loads(result.stdout)
        self.assertEqual(req["schema_version"], HOST)
        self.save("requirements.json", req)
        return req

    def verify_capture(self, capture, check_id, *, symbolic=False, violation=False, export=None):
        self.save("pass.json", capture)
        self.convert("--requirements", "requirements.json", "--out", "domain.json",
                     *(["--symbolic-lengths"] if symbolic else []))
        dxil = ["--dxil", "pass.dxil", "--solver", "z3"]
        if export:
            dxil.extend(["--export", export])
        report = self.run_command(self.sv, "validate-contract", "--contract", "domain.json", *dxil)
        validation = json.loads(report.stdout)
        self.assertTrue(validation["valid"])
        self.assertEqual(validation["missing_sections"], [])
        if symbolic:
            self.assertTrue(validation["vacuity_checked"] and validation["vacuity_sat"])
        req = json.loads((self.work / "requirements.json").read_bytes())
        bindings = validation["resolved_bindings"]
        template_slots = req["template"].get("resource_heap", {}).get("slots", [])
        self.assertEqual({row["static_resource_id"] for row in bindings},
                         {row["static_resource_id"] for row in template_slots if "static_resource_id" in row})
        for row in bindings:
            self.assertEqual(row["length_mode"], "symbolic" if symbolic else "concrete")
        receipt = self.work / "receipt.json"
        receipt.unlink(missing_ok=True)
        self.run_command(self.sv, "verify-dxil", *dxil, "--contracts", "domain.json",
                         "--receipt-out", receipt, code=1 if violation else 0)
        doc = json.loads(receipt.read_bytes())
        expected = "VIOLATION" if violation else "CONDITIONAL_PROVEN"
        self.assertEqual(doc["verdict"], expected)
        meta = doc["inputs"]["extra_artifacts"]
        self.assertEqual(meta["dxil_validator_status"], "valid")
        self.assertEqual(validation["validated_input_sha256"], meta["dxil_sha256"])
        checks = [o for o in doc["obligations"] if o["check_id"] == check_id and o["verdict"] == expected]
        self.assertTrue(checks, doc["obligations"])
        if violation:
            self.assertTrue(any(o.get("counterexample") for o in checks))

    def test_mesh_static_concrete_and_symbolic(self):
        self.compile_shader("ms_6_6", MESH)
        for symbolic in (False, True):
            for size in (16, 15):
                with self.subTest(size=size, symbolic=symbolic):
                    capture = snapshot([view(size=size), view("data", 1, 0, 8)])
                    self.verify_capture(capture, "pass3.mesh.heap_access", symbolic=symbolic, violation=size < 16)

    def test_atomic_uav_pix(self):
        self.compile_shader("cs_6_6", ATOMIC)
        for size in (16, 12):
            with self.subTest(size=size):
                capture = snapshot([view("counter", 0, 4, size, "UAV")], PIX)
                self.verify_capture(capture, "pass3.oob.buffer", violation=size < 16)

    def test_standalone_miss(self):
        req = self.compile_shader("lib_6_6", MISS)
        self.assertIs(req["standalone_eligible"], True)
        capture = exporter.build_renderdoc_capture_payload(event_id=8, raytracing=standalone())
        self.verify_capture(capture, "pass3.rt.payload_init", export="ReadMiss")

    def test_full_dxr_pipeline(self):
        shader = ROOT / "examples/frontier/raytracing/pipeline.hlsl"
        req = self.compile_shader("lib_6_6", shader.read_text(encoding="utf-8"))
        self.assertIs(req["standalone_eligible"], False)
        capture = dict(schema_version=PIX, raytracing=full_raytracing())
        self.verify_capture(capture, "pass3.rt.record_address")

    def test_bindless_mesh_extent(self):
        req = self.compile_shader("ms_6_6", "#define BINDLESS\n" + MESH)
        self.assertEqual(req["heap_sites"][0]["literal_slot"], 0)
        capture = dict(descriptor_heaps=dict(resource_heap=heap()))
        self.verify_capture(capture, "pass3.mesh.heap_access", symbolic=True)

    def test_raw_atomic_absolute_extent(self):
        self.compile_shader("cs_6_6", """RWByteAddressBuffer data : register(u0);
[numthreads(1,1,1)] void main() { data.InterlockedAdd(4,1); }""")
        for size in (16, 12):
            capture = snapshot([view("data", 0, 0, size, "UAV", base_offset_bytes=8)], PIX)
            self.verify_capture(capture, "pass3.oob.buffer", symbolic=True, violation=size < 16)
        # Sub-allocated view inside a larger backing buffer must cap at view end (8 + 1*4 = 12), not 64.
        subview = dict(schema_version=PIX, pipeline_resources=[dict(
            name="data", space=0, register=0, view_kind="UAV", resource_id="arena",
            structure_byte_stride=0, is_raw=True, first_element=2, num_elements=1, size_in_bytes=64)])
        self.verify_capture(subview, "pass3.oob.buffer", violation=True)

    def test_anonymous_view_requires_reflection_for_static_resolution(self):
        self.compile_shader("cs_6_6", ATOMIC)
        row = view("counter", 0, 4, 16, "UAV")
        row.pop("name")
        capture = snapshot([row])
        self.save("pass.json", capture)
        self.convert("--out", "unbound.json")
        result = self.run_command(self.sv, "validate-contract", "--contract", "unbound.json",
                                  "--dxil", "pass.dxil", code=2)
        self.assertEqual(json.loads(result.stdout)["missing_sections"], ["resource_heap"])
        self.verify_capture(capture, "pass3.oob.buffer")


class ConversionTests(unittest.TestCase):
    def test_static_mesh_and_atomic_views(self):
        for fmt in (RENDERDOC, PIX):
            for kind in ("SRV", "UAV"):
                with self.subTest(fmt=fmt, kind=kind):
                    rows = [view("records", 4, 8, 40, kind, space=2, base_offset_bytes=8),
                            view("words", 9, 0, 28, kind, base_offset_bytes=12)]
                    req = requirements(rows)
                    req["static_resources"].reverse()
                    result = capture_to_contract(snapshot(rows, fmt), req, disjoint_static_srv_uav=True)
                    self.assertEqual(result["schema_version"], "domain_contract.v1")
                    self.assertTrue(result["disjoint_static_srv_uav"])
                    h = result["resource_heap"]
                    self.assertFalse(h["direct_indexing_enabled"])
                    self.assertEqual(h["valid_length"], 2)
                    for i, (row, slot) in enumerate(zip(rows, h["slots"], strict=True)):
                        self.assertEqual((slot["slot"], slot["resource_name"], slot["static_resource_id"]),
                                         (i, row["name"], f"binding_{i}"))
                        self.assertEqual(slot["writable"], kind == "UAV")
                        for field in ("element_stride", "format", "base_offset_bytes", "byte_length", "allocation_id"):
                            self.assertEqual(slot[field], row[field])

    def test_alias_formats_and_reflected_selectors(self):
        rows = [view(), view("data", 1, 0, 16)]
        req = requirements(rows)
        rows[0].update(format="structuredbuffer")
        rows[0].pop("name")
        rows[1].update(format="byteaddressbuffer", element_stride=1)
        for field in ("space", "register"):
            rows[1].pop(field)
        first, second = capture_to_contract(snapshot(rows), req)["resource_heap"]["slots"]
        self.assertEqual((first["resource_name"], second["static_resource_id"]), ("items", "binding_1"))
        req["static_resources"][0]["name"] = req["bindings"][0]["name"] = ""
        result = capture_to_contract(snapshot(rows), req)
        self.assertNotIn("resource_name", result["resource_heap"]["slots"][0])
        self.assertEqual(result["resource_heap"]["slots"][0]["static_resource_id"], "binding_0")

    def test_reflection_conflicts(self):
        rows = [view(), view("other", 1)]
        for changes in [dict(register=1), dict(register=9), dict(name="other"), dict(view_kind="UAV"),
                        dict(element_stride=16), dict(format="raw", element_stride=4)]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                capture_to_contract(snapshot([{**rows[0], **changes}]), requirements(rows))
        same = [view(), view(register=1)]
        named = view()
        named.pop("space")
        named.pop("register")
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            capture_to_contract(snapshot([named]), requirements(same))
        with self.assertRaisesRegex(ValueError, "together"):
            capture_to_contract(snapshot([dict(named, space=0)]), requirements(rows))
        for key, value in [("name", "different"), ("register", 99), ("range_size", 2), ("stride", 16)]:
            req = requirements(rows)
            req["bindings"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                capture_to_contract(snapshot(rows), req)

    def test_required_template_is_a_subset_of_reflection(self):
        rows = [view(), view("dst", 1, 4, 4, "UAV")]
        req = requirements(rows)
        req["template"] = {"resource_heap": {"slots": [{"static_resource_id": "binding_1"}]}}
        capture_to_contract(snapshot(rows[1:]), req)
        with self.assertRaisesRegex(ValueError, "missing static extents"):
            capture_to_contract(snapshot(rows[:1]), req)

    def test_pix_range_derivation_with_or_without_schema(self):
        rows = [view(base_offset_bytes=8, size=32), view("raw", 1, 0, 20, base_offset_bytes=12)]
        capture = snapshot(rows, PIX)
        capture.pop("schema_version")
        structured, raw = capture["pipeline_resources"]
        for row in (structured, raw):
            row.pop("size_in_bytes")
            row.pop("is_raw")
        result = capture_to_contract(capture)
        a, b = result["resource_heap"]["slots"]
        self.assertEqual((a["base_offset_bytes"], a["byte_length"], a["element_stride"]), (8, 32, 8))
        self.assertEqual((b["base_offset_bytes"], b["byte_length"], b["element_stride"]), (12, 20, 4))
        raw.pop("structure_byte_stride")
        raw.pop("num_elements")
        raw.update(is_raw=True, size_in_bytes=64)
        self.assertEqual(capture_to_contract(capture, format="pix")["resource_heap"]["slots"][1]["byte_length"], 64)
        # When both num_elements and a larger backing size_in_bytes are given, clamp byte_length to view end.
        suballoc = dict(schema_version=PIX, pipeline_resources=[dict(
            name="sub", space=0, register=0, view_kind="SRV", resource_id="arena",
            structure_byte_stride=4, is_raw=False, first_element=2, num_elements=3, size_in_bytes=128)])
        slot, = capture_to_contract(suballoc)["resource_heap"]["slots"]
        self.assertEqual((slot["base_offset_bytes"], slot["byte_length"]), (8, 20))

    def test_pix_range_conflicts_and_overflow(self):
        for changes in (dict(first_element=3), dict(structure_byte_stride=6, first_element=1, num_elements=1),
                        dict(first_element=1 << 63), dict(first_element=(1 << 62) - 1, is_raw=True),
                        dict(size_in_bytes=1 << 64), dict(is_raw=True, first_element=3, num_elements=2),
                        dict(is_raw=1), dict(first_element=-1), dict(num_elements=-1), dict(num_elements=0),
                        dict(resource_id=" ")):
            capture = snapshot([view()], PIX)
            capture["pipeline_resources"][0].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                capture_to_contract(capture)
        for fields in [("size_in_bytes", "num_elements"), ("resource_id",), ("structure_byte_stride",)]:
            capture = snapshot([view()], PIX)
            for key in fields:
                capture["pipeline_resources"][0].pop(key)
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                capture_to_contract(capture)

    def test_bindless_heaps_and_literal_coverage(self):
        req = dict(schema_version=HOST, required_sections=["resource_heap", "sampler_heap"],
                   heap_sites=[dict(heap="resource_heap", literal_slot=2), dict(heap="sampler_heap")])
        heaps = dict(resource_heap=heap(index=2), sampler_heap=heap(True))
        heaps["resource_heap"]["slots"].append(dict(heaps["resource_heap"]["slots"][0], slot=1,
                                                    initialized=False, byte_length=0, allocation_id=""))
        for capture in (dict(schema_version=RENDERDOC, **heaps), dict(schema_version=PIX, descriptor_heaps=heaps),
                        dict(descriptor_heaps=heaps)):
            before = deepcopy(capture)
            result = capture_to_contract(capture, req, symbolic_lengths=True)
            self.assertEqual(capture, before)
            self.assertEqual(result["sampler_heap"], heaps["sampler_heap"])
            self.assertTrue(result["resource_heap"]["direct_indexing_enabled"])
            self.assertEqual(result["resource_heap"]["generation"], 7)
            empty, active = result["resource_heap"]["slots"]
            self.assertNotIn("byte_length_symbol", empty)
            self.assertEqual(active["byte_length_symbol"], "table_bytes")
            self.assertEqual(result["vacuity_guard"]["canonical_witness"], {"table_bytes": 32})
        for bad in [{}, dict(resource_heap=heap(index=2)), dict(sampler_heap=heap(True)),
                    dict(heaps, resource_heap=heap()), dict(heaps, resource_heap=dict(heap(), slots=[]))]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                capture_to_contract(dict(schema_version=RENDERDOC, **bad), req)

    def test_static_binding_in_direct_heap(self):
        capture = dict(snapshot([view(slot=3)]), resource_heap=heap())
        req = requirements([view()])
        req["heap_sites"] = [dict(heap="resource_heap", literal_slot=0)]
        result = capture_to_contract(capture, req)
        self.assertEqual([s["slot"] for s in result["resource_heap"]["slots"]], [0, 3])
        for row in [view(slot=0), view(slot=4), view()]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                capture_to_contract(dict(capture, static_buffers=[row]), req)
        with self.assertRaisesRegex(ValueError, "direct indexing"):
            capture_to_contract(snapshot([view(slot=0)]), req)

    def test_heap_integrity(self):
        for changes in [dict(async_replacement=True), dict(synchronized=False), dict(generation=-1),
                        dict(valid_length=0), dict(direct_indexing_enabled=1), dict(unexpected=False),
                        dict(slots=heap()["slots"] * 2), dict(slots=heap(True)["slots"])]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                capture_to_contract(dict(descriptor_heaps={"resource_heap": dict(heap(), **changes)}))
        for changes in [dict(view_kind="texture"), dict(slot=-1), dict(writable=True), dict(byte_length=0),
                        dict(allocation_id=""), dict(base_offset_bytes=1), dict(initialized=1),
                        dict(byte_length_symbol="n"), dict(extra=True)]:
            bad = heap()
            bad["slots"][0].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                capture_to_contract(dict(schema_version=RENDERDOC, resource_heap=bad))

    def test_dxr_snapshot_modes(self):
        for fmt in (PIX, RENDERDOC):
            req = dict(schema_version=HOST, required_sections=["raytracing"], standalone_eligible=True)
            with self.assertRaisesRegex(ValueError, "raytracing"):
                capture_to_contract(snapshot([], fmt), req)
            for full in (False, True):
                rt = full_raytracing() if full else standalone()
                req["standalone_eligible"] = not full
                doc = dict(schema_version=fmt, raytracing=rt)
                self.assertEqual(capture_to_contract(doc, req)["raytracing"], rt)
                if full:
                    for key in ("acceleration_structure", "shader_table"):
                        bad = deepcopy(doc)
                        bad["raytracing"].pop(key)
                        with self.assertRaisesRegex(ValueError, key):
                            capture_to_contract(bad, req)

    def test_dxr_nested_fields(self):
        for path, value in [("max_payload_bytes", 5), ("max_attribute_bytes", 36), ("max_recursion_depth", 0),
                            ("dispatch_dimensions", [1, 0, 1]), ("acceleration_structure.instance_mask", 256),
                            ("acceleration_structure.base_address", (1 << 64) - 256),
                            ("uavs.0.byte_length", 0), ("shader_table.miss_records.extra", 1),
                            ("shader_table.hit_groups.records.0.extra", "unused"),
                            ("shader_table.raygen.records.0.local_root.0.binding.extra", False),
                            ("shader_table.raygen.records.0.local_root.0.offset_bytes", 16)]:
            rt = full_raytracing()
            obj = rt
            *parts, key = path.split(".")
            for part in parts:
                obj = obj[int(part) if part.isdigit() else part]
            obj[key] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                capture_to_contract(dict(schema_version=PIX, raytracing=rt))

    def test_symbol_names_extents_and_witness(self):
        names = ["items", "and", "cb", "ubo_s0", "cb_count", "0data", "a-b", "a_b", "a_b_2", "顶点"]
        capture = snapshot([view(name, i, size=i + 1) for i, name in enumerate(names)])
        result = capture_to_contract(capture, symbolic_lengths=True)
        self.assertEqual(result, capture_to_contract(capture, symbolic_lengths=True))
        self.assertNotIn("disjoint_static_srv_uav", result)
        slots = result["resource_heap"]["slots"]
        symbols = [s["byte_length_symbol"] for s in slots]
        self.assertEqual(symbols[0], "items_bytes")
        self.assertEqual(len(set(symbols)), len(names))
        self.assertEqual(result["symbols"], [dict(name=s, ty="u32") for s in symbols])
        self.assertEqual(result["vacuity_guard"]["canonical_witness"], {s: i + 1 for i, s in enumerate(symbols)})
        for i, sym in enumerate(symbols):
            self.assertNotIn("byte_length", slots[i])
            self.assertRegex(sym, r"^(?!ubo_|cb_)[A-Za-z_][A-Za-z0-9_]*_bytes$")
            self.assertEqual(result["contracts"][i], dict(contract_id="extent_" + sym,
                                                          expression=f"{sym} >= {i + 1}"))
        capture_to_contract(snapshot([view(size=(1 << 32) - 1)]), symbolic_lengths=True)
        capture_to_contract(snapshot([view(size=1 << 32)]))
        with self.assertRaisesRegex(ValueError, "u32"):
            capture_to_contract(snapshot([view(size=1 << 32)]), symbolic_lengths=True)


class CliTests(CommandTests):
    def test_builder_and_canonical_output(self):
        capture = exporter.build_renderdoc_capture_payload(
            [view(), view("data", 1, 0, 8)], event_id=42, pass_name="顶点")
        exporter.write_capture(self.work / "pass.json", capture)
        args = ["--format", "renderdoc", "--symbolic-lengths", "--disjoint-static-srv-uav"]
        data = self.convert(*args).stdout
        doc = json.loads(data)
        self.assertEqual(doc["contract_set_id"], "顶点_event_42")
        self.assertTrue(doc["disjoint_static_srv_uav"])
        self.assertEqual(data, (json.dumps(doc, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode())
        self.assertEqual(self.convert(*args, "--out", "out.json").stdout, b"")
        self.assertEqual((self.work / "out.json").read_bytes(), data)
        self.assertEqual(json.loads(self.convert("--contract-set-id", "manual").stdout)["contract_set_id"], "manual")
        self.convert("--format", "pix", code=3)
        self.convert("--contract-set-id", "", code=3)

    def test_duplicate_keys_and_invalid_numbers(self):
        for target, duplicate in [
            ("pass.json", '"event_id":1,"event_id":2'),
            ("pass.json", '"static_buffers":[{"register":2,"register":3}]'),
            ("pass.json", '"resource_heap":{"slots":[{"slot":1,"slot":1}]}'),
            ("pass.json", '"raytracing":{"shader_table":{"raygen":{"records":[{"export":"A","export":"B"}]}}}'),
            ("requirements.json", '"bindings":[{"name":"A","name":"A"}]'),
            ("requirements.json", '"template":{"resource_heap":{"slots":[{"slot":1,"slot":1}]}}'),
        ]:
            self.save("pass.json", snapshot([view()]))
            self.save("requirements.json", requirements([view()]))
            schema = RENDERDOC if target == "pass.json" else HOST
            raw = '{"schema_version":"' + schema + '",' + duplicate + '}'
            (self.work / target).write_bytes(raw.encode())
            with self.subTest(duplicate=duplicate):
                result = self.convert("--requirements", "requirements.json", code=3)
                self.assertIn(b"duplicate JSON key", result.stderr)
                self.assertFalse(result.stdout)
        for value in ("NaN", "Infinity", "-Infinity"):
            (self.work / "pass.json").write_bytes(('{"pipeline_resources":' + value + '}').encode())
            self.assertIn(b"invalid JSON number", self.convert(code=3).stderr)

    def test_input_and_requirements_aliases(self):
        self.save("pass.json", snapshot([view()]))
        self.save("req.json", requirements([view()]))
        (self.work / "sub").mkdir()
        for name in ("pass.json", "req.json"):
            source = self.work / name
            original = source.read_bytes()
            hard = self.work / f"hard-{name}"
            hard.hardlink_to(source)
            targets = [source, name, f"sub/../{name}", hard]
            link = self.work / f"link-{name}"
            try:
                link.symlink_to(source)
            except OSError:
                # Some Windows users may create hard links but lack symlink privileges.
                pass
            else:
                targets.append(link)
            for target in targets:
                with self.subTest(target=target):
                    result = self.convert("--requirements", "req.json", "--out", target, code=3)
                    self.assertIn(b"collides", result.stderr)
                    self.assertEqual(source.read_bytes(), original)

    def test_schema_errors_leave_destination_unchanged(self):
        source = snapshot([view()])
        bad = [{}, [], dict(source, extra=1), dict(source, schema_version="unknown"),
               dict(source, event_id=True), dict(source, static_buffers={}), dict(source, pass_name=4),
               dict(schema_version=PIX, descriptor_heaps=dict(extra=3)), dict(source, schema_version=None),
               dict(schema_version=RENDERDOC), dict(pipeline_resources=[{"view_kind": "UAV"}])]
        for change in [dict(register=True), dict(space=-1), dict(element_stride=0), dict(base_offset_bytes=2),
                       dict(byte_length=0), dict(base_offset_bytes=16), dict(byte_length=16.0), dict(extra=1),
                       dict(view_kind="CBV"), dict(format="typed"), dict(allocation_id="")]:
            bad.append(snapshot([{**view(), **change}]))
        for key in ("allocation_id", "register", "space", "format", "element_stride", "byte_length"):
            bad.append(snapshot([{k: v for k, v in view().items() if k != key}]))
        pix = snapshot([view()], PIX)
        pix["pipeline_resources"][0]["extra"] = 0
        bad.append(pix)
        dest = self.work / "domain.json"
        dest.write_bytes(b"unchanged")
        for capture in bad:
            with self.subTest(capture=capture):
                self.save("pass.json", capture)
                self.assertFalse(self.convert("--out", dest, code=3).stdout)
                self.assertEqual(dest.read_bytes(), b"unchanged")
        self.save("pass.json", snapshot([view(size=1 << 32)]))
        self.assertIn(b"u32", self.convert("--symbolic-lengths", code=3).stderr)
        self.convert("--input", "missing.json", code=3)

    def test_requirement_errors(self):
        self.save("pass.json", snapshot([view()]))
        req = requirements([view()])
        for bad in [None, {}, dict(req, schema_version="domain_contract.v1"), dict(req, extra=True),
                    dict(req, static_resources=[dict(req["static_resources"][0], extra=0)]),
                    dict(req, bindings=[dict(req["bindings"][0], extra=0)]),
                    dict(req, heap_sites=[dict(heap="unresolved")]), dict(req, required_sections=["other"]),
                    dict(req, template={"resource_heap": {"slots": [{"unknown": 1}]}})]:
            with self.subTest(bad=bad):
                self.save("req.json", bad)
                self.convert("--requirements", "req.json", code=3)

    def test_renderdoc_module_unavailable(self):
        # Isolated mode with site disabled keeps this control independent of local installations.
        result = self.run_command(sys.executable, "-I", "-S", "-B", exporter.__file__, "--rdc", "frame.rdc",
                                  "--event", "12", "--stage", "cs", "--out", "pass.json", code=3)
        self.assertIn(b"RenderDoc Python shell", result.stderr)
        self.assertFalse((self.work / "pass.json").exists())


class RenderDocTests(unittest.TestCase):
    def setUp(self):
        rd = self.rd = Record(GraphicsAPI=Record(D3D12=1), ShaderStage=Record(Compute=5),
                              DescriptorType=Record(Buffer=1, ReadWriteBuffer=2, AccelerationStructure=3),
                              DescriptorFlags=Record(RawBuffer=1), DescriptorAccess=Record(NoShaderBinding=65535),
                              ResultCode=Record(Succeeded=0), ReplaySupport=Record(Unsupported=0),
                              InitialiseReplay=Mock(), ShutdownReplay=Mock(), OpenCaptureFile=Mock(),
                              ReplayOptions=Mock(), GlobalEnvironment=Mock())
        controller = self.controller = Mock(spec=["GetRootActions", "SetFrameEvent", "GetFatalErrorStatus",
                                                 "GetAPIProperties", "GetPipelineState", "GetResources",
                                                 "GetBuffers", "Shutdown"])
        capture = rd.OpenCaptureFile.return_value
        capture.OpenFile.return_value = 0
        capture.LocalReplaySupport.return_value = 1
        capture.OpenCapture.return_value = (0, controller)
        controller.GetRootActions.return_value = [Record(eventId=2, children=[Record(eventId=42, children=[])])]
        controller.GetFatalErrorStatus.return_value = 0
        controller.GetAPIProperties.return_value = Record(pipelineType=1)
        controller.GetResources.return_value = [Record(resourceId="A", name="debug label"), Record(resourceId="B")]
        controller.GetBuffers.return_value = [Record(resourceId="A", length=64), Record(resourceId="B", length=32)]
        pipe = self.pipe = controller.GetPipelineState.return_value
        common = dict(isTexture=False, fixedBindSetOrSpace=2, bindArraySize=1, variableType=Record(name="uint2"))
        srv = Record(descriptorType=1, name="items", fixedBindNumber=3, **common)
        uav = Record(descriptorType=2, name="counter", fixedBindNumber=0, **common)
        pipe.GetShaderReflection.return_value = Record(readOnlyResources=[Record(isTexture=True), srv],
                                                       readWriteResources=[uav])
        self.read = Record(access=Record(index=1, arrayElement=0),
                           descriptor=Record(resource="A", byteOffset=8, byteSize=32, elementByteSize=8, flags=0))
        write = Record(access=Record(index=0, arrayElement=0),
                       descriptor=Record(resource="B", byteOffset=0, byteSize=32, elementByteSize=4, flags=1))
        pipe.GetReadOnlyResources.return_value = [self.read]
        pipe.GetReadWriteResources.return_value = [write]

    def test_replay_round_trip_and_cleanup(self):
        result = exporter.replay(self.rd, "frame.rdc", 42, "cs")
        self.controller.SetFrameEvent.assert_called_once_with(42, True)
        self.controller.Shutdown.assert_called_once()
        self.rd.OpenCaptureFile.return_value.Shutdown.assert_called_once()
        self.rd.ShutdownReplay.assert_called_once()
        # Sub-allocated view [8, 8+32=40) inside 64-byte backing buffer must emit byte_length=40, not 64.
        rows = [view("items", 3, 8, 40, space=2, allocation_id="A", base_offset_bytes=8),
                view("counter", 0, 0, 32, "UAV", space=2, allocation_id="B")]
        self.assertEqual(result["static_buffers"], rows)
        a, b = capture_to_contract(result, requirements(rows))["resource_heap"]["slots"]
        self.assertEqual((a["resource_name"], a["base_offset_bytes"], a["byte_length"]), ("items", 8, 40))
        self.assertTrue(b["writable"])

    def test_invalid_event_and_descriptor(self):
        with self.assertRaisesRegex(ValueError, "No action"):
            exporter.replay(self.rd, "frame.rdc", 41, "cs")
        self.controller.SetFrameEvent.assert_not_called()
        self.controller.Shutdown.assert_called_once()
        self.rd.ShutdownReplay.assert_called_once()
        self.read.descriptor.byteSize = 60
        with self.assertRaisesRegex(ValueError, "range"):
            exporter.replay(self.rd, "frame.rdc", 42, "cs")
        self.read.access.index = 65535
        with self.assertRaisesRegex(ValueError, "Direct indexing"):
            exporter.replay(self.rd, "frame.rdc", 42, "cs")

    def test_optional_heaps_and_buffer_descriptor(self):
        self.controller.GetBufferDescriptor = lambda resource: Record(length=64 if resource == "A" else 32)
        rows = exporter.event_buffers(self.controller, self.rd, "cs")
        self.assertEqual([r["byte_length"] for r in rows], [40, 32])
        self.controller.GetBuffers.assert_not_called()
        payload = exporter.build_renderdoc_capture_payload(resource_heap=heap(), sampler_heap=heap(True))
        result = capture_to_contract(payload)
        for name in ("resource_heap", "sampler_heap"):
            self.assertEqual(result[name], payload[name])


if __name__ == "__main__":
    unittest.main()
