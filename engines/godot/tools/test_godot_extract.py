"""Godot contract tests run on physical, disposable projects without an editor."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import godot_extract as extract


class GodotTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.root = self.base / "project"
        self.root.mkdir()
        self.config = self.root / "project.godot"

    def project(self, renderer="forward_plus", more="", size=True):
        display = ("[display]\nwindow/size/viewport_width=640\nwindow/size/viewport_height=360\n"
                   if size else "")
        self.config.write_text(
            '; Generated settings\nconfig_version=5\n' + display +
            f'[rendering]\nrenderer/rendering_method="{renderer}" ; selected\n' +
            'textures/vram_compression/import_s3tc_bptc=true\n'
            'anti_aliasing/quality/msaa_3d=2\n' + more, encoding="utf-8-sig")
        return extract.read_project(self.root)

    def test_forward_plus_settings_are_not_device_evidence(self):
        settings = self.project(more="viewport/transparent_background=true")
        self.assertTrue(settings["rendering/textures/vram_compression/import_s3tc_bptc"])
        self.assertEqual(settings["rendering/anti_aliasing/quality/msaa_3d"], 2)
        caps = extract.extract_capabilities(settings)
        self.assertEqual(caps["backend"], "vulkan")
        self.assertEqual(caps["supported_stages"], ["cs", "ps", "vs"])
        self.assertFalse(caps["closed_feature_set"])
        self.assertEqual(caps["features"], {})
        self.assertNotIn("max_workgroup_invocations", caps)
        pipeline = extract.extract_pipeline_state(settings)
        self.assertFalse(pipeline["host_verified"])
        self.assertEqual(pipeline["render_targets"],
                         [{"slot": 0, "format": "RGBA16_FLOAT", "width": 640, "height": 360}])
        self.assertEqual(pipeline["viewport"], {"x": 0, "y": 0, "width": 640, "height": 360})
        self.assertEqual(pipeline["composition"],
                         {"transparent_root": True, "presentation_path": "unknown"})
        explicit = extract.extract_pipeline_state(settings, "offscreen_unpremultiply")
        self.assertEqual(explicit["composition"]["presentation_path"], "offscreen_unpremultiply")

    def test_mobile_and_compatibility_targets(self):
        for renderer, hdr, fmt in [
                ("mobile", "true", "RGBA16_FLOAT"), ("mobile", "false", "RGB10A2_UNORM"),
                ("gl_compatibility", "false", "RGBA8_UNORM")]:
            with self.subTest(renderer=renderer, hdr=hdr):
                settings = self.project(renderer, f"viewport/hdr_2d={hdr}")
                caps = extract.extract_capabilities(settings)
                self.assertTrue(caps["formats"][fmt]["renderable"])
                self.assertTrue(caps["formats"][fmt]["blendable"])
                self.assertEqual(extract.extract_pipeline_state(settings)["render_targets"][0]["format"], fmt)
                if renderer == "mobile":
                    self.assertIn("cs", caps["supported_stages"])
                else:
                    self.assertEqual(caps["backend"], "gles3")
                    self.assertEqual(caps["supported_stages"], ["ps", "vs"])
                    self.assertNotIn("RGBA16_FLOAT", caps["formats"])

    def test_absent_dimensions_do_not_create_an_attachment(self):
        state = extract.extract_pipeline_state(self.project(size=False))
        self.assertEqual(state["render_targets"], [])
        self.assertNotIn("width", state["viewport"])
        self.assertNotIn("composition", state)

    def test_deterministic_variants_preserve_joint_modes_and_distinct_stages(self):
        settings = self.project("gl_compatibility")
        (self.root / "water.gdshader").write_text("""
            shader_type spatial;
            // render_mode ignored;
            render_mode unshaded, /*comment*/ cull_back;
            /* void light() {} */
            void vertex() {}
            void fragment() {}
        """)
        sub = self.root / "compute"
        sub.mkdir()
        (sub / "update.glsl").write_text("#[compute]\n#version 450\n", encoding="utf-8-sig")
        (sub / "ignored.glsl").write_text("/* #[compute] */")
        (sub / "unresolved.gdshader").write_text("shader_type particles;")
        result = extract.extract_variant_manifest(self.root, settings)
        self.assertEqual(result, extract.extract_variant_manifest(self.root, settings))
        rows = [v["values"] for v in result["variants"]]
        self.assertEqual(len(rows), 4)
        self.assertNotIn("stage", rows[0])
        self.assertEqual(rows[1], {"logical_name": "compute/update", "renderer": "gl_compatibility",
                                   "stage": "cs"})
        self.assertEqual([v["stage"] for v in rows[2:]], ["ps", "vs"])
        self.assertTrue(all(v["render_mode"] == "cull_back,unshaded" for v in rows[2:]))

    def test_malformed_settings_are_rejected(self):
        for renderer, more in [("unknown", ""), ("mobile", "viewport/transparent_background=1"),
                               ("mobile", 'renderer/rendering_method="gl_compatibility"'),
                               ("mobile", "[display]\nwindow/size/viewport_width=-1")]:
            with self.assertRaises(ValueError):
                self.project(renderer, more, size=False)
        with self.assertRaises(ValueError):
            extract.extract_pipeline_state(self.project("gl_compatibility", "viewport/hdr_2d=true"))
        with self.assertRaises(ValueError):
            extract.extract_pipeline_state(self.project(), "assume")

    def test_reject_external_link_before_descending(self):
        settings = self.project()
        outside = self.base / "outside"
        outside.mkdir()
        (outside / "other.glsl").write_text("#[compute]\n")
        link = self.root / "linked"
        if os.name == "nt":
            subprocess.run(["cmd", "/d", "/c", "mklink", "/J", link, outside],
                           capture_output=True, check=True)
        else:
            link.symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "Linked"):
            extract.extract_variant_manifest(self.root, settings)

    def test_cli_outputs_and_collision(self):
        self.project("forward_plus", "viewport/transparent_background=true")
        (self.root / "a.glsl").write_text("#[compute]\n")
        original = self.config.read_bytes()
        flags = ["--project-root", str(self.root), "--presentation-path", "direct_present"]
        for flag, name in [("capabilities", "capabilities"), ("pipeline-state", "pipeline_state"),
                           ("variants", "variant_manifest")]:
            flags.extend([f"--{flag}-out", str(self.base / f"{name}.json")])
        self.assertEqual(extract.main(flags), 0)
        for name in ["capabilities", "pipeline_state", "variant_manifest"]:
            data = json.loads((self.base / f"{name}.json").read_text())
            self.assertEqual(data["schema_version"], f"{name}.v1")
            if name == "pipeline_state":
                self.assertEqual(data["composition"]["presentation_path"], "direct_present")
        result = subprocess.run([sys.executable, "-B", extract.__file__, "--project-root", self.root,
                                 "--capabilities-out", self.config], capture_output=True)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(self.config.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
