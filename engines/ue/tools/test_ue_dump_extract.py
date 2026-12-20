"""Offline regression tests. No editor process or external project required."""
from pathlib import Path
import json
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import ue_dump_extract as extract
from ue_package_parser import PACKAGE_FILE_TAG, compute_transitive_game_closure, parse_ue_package


def package(path, dependency):
    """Minimal versioned package with one FObjectImport, using the UE4 legacy header."""
    words = ["CoreUObject", "Package", dependency]
    names = b"".join(struct.pack("<i", len(n) + 1) + n.encode() + b"\0" for n in words)
    imports = struct.pack("<7i", 0, 0, 1, 0, 0, 2, 0)
    header = struct.pack("<I13i", PACKAGE_FILE_TAG, -4, 400, 0, 0, 56, 0, 0,
                         len(words), 56, 0, 0, 1, 56 + len(names))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + names + imports)


class ExtractionTests(unittest.TestCase):
    def setUp(self):
        location = tempfile.TemporaryDirectory()
        self.addCleanup(location.cleanup)
        self.root = Path(location.name).resolve()
        self.dump = self.root / "Saved/ShaderDebugInfo/PCD3D_SM6"
        self.dump.mkdir(parents=True)
        self.out = self.root / "export"
        self.project = self.root / "Original"
        self.engine = self.root / "Installation"
        self.stage = self.root / "work"
        self.content = self.project / "Content"

    def test_platform_capabilities_and_scalar_settings(self):
        ini = self.root / "DefaultEngine.ini"
        ini.write_text("""
[Unrelated]
r.RayTracing=False
[/Script/WindowsTargetPlatform.WindowsTargetSettings]
+D3D12TargetedShaderFormats=PCD3D_SM6
+D3D12TargetedShaderFormats=PCD3D_SM5
BindlessConfiguration=All
[/Script/Engine.RendererSettings]
r.RayTracing=True
r.Nanite=1
[ConsoleVariables]
r.D3D.EnableSM6Real16BitTypes=0 ; deliberately off
""", encoding="utf-16")
        caps = extract.extract_capabilities(ini, "PCD3D_SM6", "fixture")
        self.assertEqual(caps["schema_version"], "capabilities.v1")
        self.assertEqual(caps["profile_id"], "fixture")
        self.assertEqual(caps["backend"], "d3d12")
        self.assertEqual(caps["max_shader_model"], "6.6")
        self.assertIn("ms", caps["supported_stages"])
        self.assertEqual(caps["features"], {
            "raytracing": True, "mesh_shader": True, "native_16bit_types": False,
            "wave_ops": True, "bindless_resource_heap": True, "bindless_sampler_heap": True,
        })
        ini.write_text("[ConsoleVariables]\nEnable16BitTypes=On\nBindlessConfiguration=Disabled")
        flags = extract.extract_capabilities(ini, "PCD3D_SM6")["features"]
        self.assertTrue(flags["native_16bit_types"])
        self.assertFalse(flags["bindless_resource_heap"])
        self.assertFalse(flags["bindless_sampler_heap"])
        # Real UE configs mix True/False in RendererSettings with 1/0 in ConsoleVariables,
        # and override unrelated settings across sections without contradicting capabilities.
        ini.write_text(
            "[/Script/Engine.RendererSettings]\n"
            "r.AllowStaticLighting=False\n"
            "r.RayTracing=True\n"
            "r.D3D.EnableSM6Real16BitTypes=True\n"
            "[/Script/WindowsTargetPlatform.WindowsTargetSettings]\n"
            "BindlessConfiguration=Disabled\n"
            "[ConsoleVariables]\n"
            "r.AllowStaticLighting=1\n"
            "r.RayTracing=1\n"
            "Enable16BitTypes=1\n"
            "rhi.Bindless.Configuration=None\n"
        )
        consistent = extract.extract_capabilities(ini, "PCD3D_SM6")["features"]
        self.assertTrue(consistent["raytracing"])
        self.assertTrue(consistent["native_16bit_types"])
        self.assertFalse(consistent["bindless_resource_heap"])
        self.assertFalse(consistent["bindless_sampler_heap"])

    def test_open_world_missing_settings_and_restricted_heap(self):
        for platform, backend in [("PCD3D_SM5", "d3d12"), ("SF_VULKAN_SM5", "vulkan"),
                                  ("SF_WEBGPU", "webgpu"), ("SF_METAL", "metal")]:
            caps = extract.extract_capabilities(None, platform, None)
            self.assertEqual(caps["backend"], backend)
            self.assertFalse(caps["closed_feature_set"])
            self.assertEqual(caps["features"], {})
            if platform.endswith("SM5"):
                self.assertEqual(caps["max_shader_model"], "5.1")
                self.assertNotIn("ms", caps["supported_stages"])
            else:
                self.assertNotIn("max_shader_model", caps)
        caps = extract.extract_capabilities(None, "PCD3D_SM6")
        self.assertEqual(caps["features"], {"wave_ops": True})
        ini = self.root / "DefaultEngine.ini"
        ini.write_text("[ConsoleVariables]\nBindlessConfiguration=RayTracingOnly\nr.RayTracing=1")
        flags = extract.extract_capabilities(ini, "PCD3D_SM6")["features"]
        self.assertNotIn("bindless_resource_heap", flags)
        self.assertNotIn("bindless_sampler_heap", flags)
        scoped = extract.extract_capabilities(ini, "PCD3D_SM6", raytracing_only=True)
        self.assertEqual(scoped["supported_stages"], ["lib"])
        self.assertTrue(scoped["features"]["bindless_resource_heap"])
        self.assertTrue(scoped["features"]["bindless_sampler_heap"])
        with self.assertRaises(ValueError):
            extract.extract_capabilities(None, "PCD3D_SM6", raytracing_only=True)
        for invalid in ["r.Nanite=maybe", "r.RayTracing=1\nr.RayTracing=0", "Enable16BitTypes=2"]:
            ini.write_text("[ConsoleVariables]\n" + invalid)
            with self.assertRaises(ValueError):
                extract.extract_capabilities(ini, "PCD3D_SM6")
        with self.assertRaises(ValueError):
            extract.extract_capabilities(None, "UNSPECIFIED")

    def test_variants_raw_indexed_quoted_defines_and_projection(self):
        folder = self.dump / "Pass_0123456789abcdef"
        folder.mkdir()
        for name in ["A", "B"]:
            (folder / f"{name}.usf").write_text("float4 MainPS():SV_Target{return 1;}")
        (folder / "CompileDXC.bat").write_text(
            "rem -DIGNORE=1\n"
            "echo unexpected>sentinel\n"
            'dxc -E MainPS -T ps_6_6 -D "QUALITY=low" -DDEBUG ^\n A.usf\n'
            'dxc /Tps_6_6 /DQUALITY=high /DDEBUG=0 "B.usf"\n')
        raw = extract.extract_variant_manifest(self.dump, self.root / "raw.json", None)
        manifest = extract.export_dump(self.dump, self.out)
        indexed = extract.extract_variant_manifest(manifest, self.root / "indexed.json")
        self.assertEqual(raw, indexed)
        self.assertEqual(raw["schema_version"], "variant_manifest.v1")
        self.assertEqual(len(raw["variants"]), 2)
        a = next(v["values"] for v in raw["variants"] if v["values"]["shader_type"] == "A")
        self.assertEqual(a, {"logical_name": "Pass/A", "shader_type": "A", "stage": "ps",
                             "platform": "PCD3D_SM6", "shader_model": "ps_6_6",
                             "QUALITY": "low", "DEBUG": "1"})
        selected = extract.extract_variant_manifest(self.out, self.root / "selected.json",
                                                    ["QUALITY", "missing"])
        self.assertEqual(selected["variants"], [{"values": {"QUALITY": "high"}},
                                                 {"values": {"QUALITY": "low"}}])
        self.assertFalse((folder / "sentinel").exists())

    def test_indexed_tags_and_conflicts_are_not_silently_overwritten(self):
        path = self.root / "index.json"
        out = self.root / "variants.json"
        row = {"logical_name": "Surface", "stage": "ps", "shader_model": "ps_6_6",
               "platform": "PCD3D_SM6", "variant_tags": ["flag", "MODE=A=B"]}
        index = {"schema_version": "shader_dump.v1", "entries": [row]}
        path.write_text(json.dumps(index))
        extract.extract_variant_manifest(path, out, ["MODE", "shader_type"])
        self.assertEqual(json.loads(out.read_text())["variants"][0]["values"],
                         {"MODE": "A=B", "shader_type": "Surface"})
        for bad in [{"variant_tags": ["x=a", "x=b"]}, {"variant_tags": ["x="]},
                    {"stage": "vs"}, {"path": "../unexpected.usf"}, {"variant_tags": ["1bad=v"]}]:
            path.write_text(json.dumps({**index, "entries": [{**row, **bad}]}))
            with self.assertRaises(ValueError):
                extract.extract_variant_manifest(path, out)
        path.write_text(json.dumps(index))
        with self.assertRaises(ValueError):
            extract.extract_variant_manifest(path, out, ["MODE", "MODE"])

    def test_ambiguous_commands_and_input_aliases_fail_closed(self):
        shader = self.dump / "A.usf"
        shader.write_text("float4 MainPS():SV_Target{return 1;}")
        command = self.dump / "CompileDXC.bat"
        command.write_text("dxc -T ps_6_6 -DQUALITY=high A.usf\n"
                           "dxc -T ps_6_6 -DFOG=1 A.usf\n")
        out = self.root / "manifest.json"
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            extract.extract_variant_manifest(self.dump, out)
        self.assertFalse(out.exists())
        command.write_text("dxc -T ps_6_6 -DQUALITY=high A.usf")
        with self.assertRaises(ValueError):
            extract.extract_variant_manifest(self.dump, shader)
        manifest = extract.export_dump(self.dump, self.out)
        original = manifest.read_bytes()
        with self.assertRaises(ValueError):
            extract.extract_variant_manifest(self.out, manifest)
        self.assertEqual(manifest.read_bytes(), original)

    def test_deep_dump_copy_and_contract_cli(self):
        deep = self.dump / ("ExpandedPermutation_0123456789/" * 10)
        physical = extract.io_path(deep)
        physical.mkdir(parents=True)
        source = physical / "ColorPS.usf"
        self.assertGreater(len(str(source)), 265)
        source.write_text('#line 42 "/Game/Color.ush"\nfloat4 MainPS():SV_Target{return 1;}')
        (physical / "CompileDXC.bat").write_text("dxc -Tps_6_6 -E MainPS -DQUALITY=1 ColorPS.usf")
        result = subprocess.run([
            extract.sys.executable, "-B", extract.__file__, "--dump-dir", str(self.dump),
            "--out-dir", str(self.out), "--platform", "PCD3D_SM6", "--profile-id", "deep",
            "--emit-capabilities", str(self.out / "caps.json"), "--emit-variants",
            str(self.out / "variants.json"), "--axes", "stage,QUALITY",
        ], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        row, = json.loads((self.out / "manifest.json").read_text())["entries"]
        self.assertEqual(row["source_map"][0]["line"], 42)
        self.assertEqual(extract.io_path(self.out / row["path"]).read_bytes(), source.read_bytes())
        self.assertEqual(json.loads((self.out / "caps.json").read_text())["profile_id"], "deep")
        self.assertEqual(json.loads((self.out / "variants.json").read_text())["variants"],
                         [{"values": {"stage": "ps", "QUALITY": "1"}}])

    def test_webgpu_platform_preserves_wgsl_and_hash(self):
        import hashlib
        for platform in ("SF_WEBGPU", "WEBGPU"):
            source = self.dump.parent / platform / "Screen.wgsl"
            source.parent.mkdir()
            source.write_text("@compute @workgroup_size(1) fn update() {}", encoding="utf-8")
            path = extract.export_dump(source.parent, self.out / platform)
            row, = json.loads(path.read_text(encoding="utf-8"))["entries"]
            self.assertIn(platform, row["path"])
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), row["sha256"])
            self.assertEqual((path.parent / row["path"]).read_bytes(), source.read_bytes())

    def test_output_hash_and_indexed_source(self):
        (self.dump / "P.usf").write_text("float4 MainPS():SV_Target{return 1;}")
        path = self.dump / "OutputHash.txt"
        path.write_text("ABCD0123456789EF\n", encoding="utf-8-sig")
        row, = json.loads(extract.export_dump(self.dump, self.out).read_text())["entries"]
        self.assertEqual(row["output_hash"], "ABCD0123456789EF")
        path.write_text("not a hash")
        with self.assertRaises(ValueError):
            extract.export_dump(self.dump, self.root / "bad")

    def test_package_saved_hash_header_has_one_header_size(self):
        path = self.content / "Modern.uasset"
        path.parent.mkdir(parents=True)
        # UE5 version 1016 moves TotalHeaderSize ahead of custom versions.
        header = struct.pack("<I5i20s2i", PACKAGE_FILE_TAG, -9, 864, 522, 1017,
                             0, bytes(20), 104, 0)
        path.write_bytes(header + struct.pack("<13i", *([0] * 13)))
        pkg = parse_ue_package(path, self.content)
        self.assertEqual((pkg.file_version_ue5, pkg.names), (1017, []))

    def test_nested_material_and_virtual_lines(self):
        source = self.dump / "BasePassPixelShader.usf"
        source.write_text(
            '#line 123 "/Engine/Private/Common.ush"\n'
            'cbuffer Material : register(b1) { float4 Base; /* } */ };\n'
            '#line 17 "/Game/岩石.ush"\n'
            'void CalcPixelMaterialInputs(inout int v) { if (v) {v++;} // }\n v++; }\n'
            'float4 MainPS():SV_Target{return Base;}', encoding="utf-8-sig")
        path = extract.export_dump(self.dump, self.out)
        row, = json.loads(path.read_text(encoding="utf-8"))["entries"]
        self.assertEqual((self.out / row["path"]).read_bytes(), source.read_bytes())
        self.assertEqual(row["source_map"][1], {"pp_line": 4, "line": 17, "file": "/Game/岩石.ush"})
        maps = json.loads((self.out / row["sourcemap"]).read_text(encoding="utf-8"))
        self.assertEqual(maps["entries"], row["source_map"])
        parts = {k: (self.out / v).read_text() for k, v in row["extracted"].items()}
        self.assertIn("v++; }", parts["CalcPixelMaterialInputs"])
        self.assertNotIn("MainPS", parts["CalcPixelMaterialInputs"])
        self.assertIn("float4 Base", parts["Material"])

    def test_binary_companion_and_metadata_only_commands(self):
        (self.dump / "ViewCS.hlsl").write_text("void MainCS(){}")
        (self.dump / "ViewCS.dxil").write_bytes(b"fixture")
        (self.dump / "Compile.bat").write_text("dxc -E MainCS -T cs_6_0 ViewCS.hlsl")
        path = extract.export_dump(self.dump, self.out)
        row, = json.loads(path.read_text())["entries"]
        self.assertTrue(row["path"].endswith(".dxil"))
        self.assertTrue(row["source_path"].endswith(".hlsl"))
        self.assertFalse(list(self.out.rglob("*.bat")))
        self.assertTrue(list(self.out.rglob("CompileDXC*.txt")))

    def test_empty_partial_and_overlapping_dumps_are_rejected(self):
        with self.assertRaises(ValueError):
            extract.export_dump(self.dump, self.out)
        (self.dump / "Broken.usf").write_text("cbuffer Material {")
        with self.assertRaises(ValueError):
            extract.export_dump(self.dump, self.out)
        self.assertFalse(self.out.exists())
        with self.assertRaises(ValueError):
            extract.export_dump(self.dump, self.dump / "out")
        with self.assertRaises(ValueError):
            extract.cook(self.engine, self.project, ["/Game/A"], self.engine / "work", self.out)

    def test_transitive_cycle_map_and_missing_asset(self):
        material = self.content / "M.uasset"
        level = self.content / "L.umap"
        package(level, "/Game/M")
        package(material, "/Game/L")
        self.assertEqual(parse_ue_package(level, self.content).game_path, "/Game/L")
        files, missing = compute_transitive_game_closure(["/Game/L", "/Game/Absent"], self.content, strict=True)
        self.assertEqual(set(files), {level, material})
        self.assertEqual(missing, ["/Game/Absent"])
        with self.assertRaises(ValueError):
            compute_transitive_game_closure(["/Game/../M"], self.content, strict=True)

    def test_isolated_cook_and_cleanup(self):
        package(self.content / "L.umap", "/Game/M")
        package(self.content / "M.uasset", "/Game/L")
        (self.content / "Other.uasset").write_bytes(b"unused")
        (self.project / "Demo.uproject").write_text("{}")
        config = self.project / "Config/DefaultEngine.ini"
        config.parent.mkdir()
        config.write_text("[Original]\n")
        editor = self.engine / "Engine/Binaries/Win64/UnrealEditor-Cmd.exe"
        editor.parent.mkdir(parents=True)
        editor.write_bytes(b"unused")
        def editor_stub(cmd, *, cwd, env, check):
            self.assertTrue(check)
            self.assertTrue(Path(cmd[0]).is_relative_to(self.stage))
            self.assertTrue(Path(cmd[1]).is_relative_to(self.stage))
            self.assertIn("-run=Cook", cmd)
            self.assertIn("-ddc=SVOffline", cmd)
            self.assertIn("-ForceDPCVars=r.DumpShaderDebugInfo=1,r.DumpShaderDebugShortNames=1,"
                          "r.DumpShaderDebugWorkerCommandLine=1", cmd)
            self.assertIn("-SkipZenStore", cmd)
            ini = (cwd / "Config/DefaultEngine.ini").read_text()
            self.assertIn("[DerivedDataCacheGraphs]", ini)
            self.assertIn("[SVOffline]", ini)
            self.assertIn("Hierarchy=(Type=Hierarchical, Inner=Local)", ini)
            self.assertNotIn("EnginePak", ini)
            self.assertIn('SVOffline=(Local(Path="%GAMEDIR%Saved/DerivedDataCache"', ini)
            self.assertEqual(Path(env["UE-LocalDataCachePath"]), cwd / "Saved/DerivedDataCache")
            self.assertTrue(Path(env["TEMP"]).is_relative_to(self.stage))
            self.assertIn("r.DumpShaderDebugInfo=1", (cwd / "Config/DefaultEngine.ini").read_text())
            self.assertTrue((cwd / "Content/M.uasset").exists())
            self.assertFalse((cwd / "Content/Other.uasset").exists())
            Path(cmd[0]).write_bytes(b"staged")
            dump = cwd / "Saved/ShaderDebugInfo/PCD3D_SM6"
            dump.mkdir(parents=True)
            (dump / "DemoCS.usf").write_text("void MainCS(){}")
        with patch.object(subprocess, "run", side_effect=editor_stub):
            manifest = extract.cook(self.engine, self.project, ["/Game/L"], self.stage, self.out)
        self.assertTrue(manifest.is_file())
        self.assertFalse(list(self.stage.iterdir()))
        self.assertEqual(config.read_text(), "[Original]\n")
        self.assertEqual(editor.read_bytes(), b"unused")
        self.assertFalse((self.project / "Saved").exists())
        cache_pack = self.engine / "Engine/DerivedDataCache/Compressed.ddp"
        cache_pack.parent.mkdir()
        cache_pack.write_bytes(b"pack")

        def redirected_stub(cmd, *, cwd, env, check):
            ini = (cwd / "Config/DefaultEngine.ini").read_text()
            self.assertIn("SVOffline=(EnginePak=InstalledEnginePak, Local(", ini)
            legacy = ini.split("[SVOffline]")[1]
            self.assertIn("Inner=EnginePak, Inner=Local", legacy)
            self.assertIn("EnginePak=(Type=ReadPak, Filename=../../../Engine/"
                          "DerivedDataCache/Compressed.ddp, Compressed=true)", legacy)
            self.assertNotIn("Zen", legacy)
            self.assertIn("-ForceDPCVars=r.DumpShaderDebugInfo=1,r.DumpShaderDebugShortNames=1,"
                          "r.DumpShaderDebugWorkerCommandLine=1", cmd)
            self.assertEqual((cwd.parent / "Engine/DerivedDataCache/Compressed.ddp").read_bytes(), b"pack")
            user = Path(next(arg.split("=", 1)[1] for arg in cmd if arg.startswith("-UserDir=")))
            dump = user / "Saved/ShaderDebugInfo/PCD3D_SM6"
            dump.mkdir(parents=True)
            (dump / "TestPS.usf").write_text("float4 MainPS():SV_Target{return 1;}")
            (dump / "OutputHash.txt").write_text("1234ABCD")

        with patch.object(subprocess, "run", side_effect=redirected_stub):
            manifest = extract.cook(self.engine, self.project, ["/Game/L"], self.stage, self.root / "redirect")
        self.assertEqual(json.loads(manifest.read_text())["entries"][0]["output_hash"], "1234ABCD")
        self.assertFalse(list(self.stage.iterdir()))
        with patch.object(subprocess, "run", side_effect=subprocess.CalledProcessError(1, "cook")):
            with self.assertRaises(subprocess.CalledProcessError):
                extract.cook(self.engine, self.project, ["/Game/L"], self.stage, self.root / "other")
        self.assertFalse(list(self.stage.iterdir()))


if __name__ == "__main__":
    unittest.main()
