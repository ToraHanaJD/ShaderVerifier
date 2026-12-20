"""Portable release contract tests. No compiler, solver or existing release required."""
from collections import Counter
import importlib.util
import json
from pathlib import Path
import re
import tomllib
import unittest

from scripts import package_release as package


def _load_module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ReleaseTests(unittest.TestCase):
    def test_license_and_ue_distribution_boundary(self):
        root = package.ROOT
        cargo = tomllib.loads((root / "Cargo.toml").read_text(encoding="utf-8"))
        workspace = cargo["workspace"]
        self.assertEqual(workspace["package"]["license-file"], "LICENSE")
        self.assertNotIn("license", workspace["package"])
        self.assertIn("LicenseRef-MITNC-1.0", (root / "LICENSE").read_text(encoding="utf-8"))
        for member in workspace["members"]:
            meta = tomllib.loads((root / member / "Cargo.toml").read_text(encoding="utf-8"))
            self.assertEqual(meta["package"]["license-file"], {"workspace": True})
            self.assertNotIn("license", meta["package"])
        paths = set(package.MANIFEST.read_text(encoding="utf-8").splitlines())
        self.assertTrue({"LICENSE", "licenses/Apache-2.0.txt", "licenses/README.md"} <= paths)
        self.assertFalse(any(n.startswith(("engines/ue/shims/", ".ue-local/")) for n in paths))
        self.assertFalse(any(n in paths for n in ("LICENSE-MIT", "LICENSE-APACHE")))

    def test_sample_inventory(self):
        names = package.MANIFEST.read_text(encoding="utf-8").splitlines()
        self.assertEqual(names, sorted(set(names)))
        self.assertEqual(len(names), len(set(map(str.casefold, names))))
        for name in names:
            with self.subTest(name=name):
                self.assertTrue(package.checked(package.ROOT / name).is_file())
                self.assertFalse(set(map(str.lower, Path(name).parts)) & package.SKIP)
        for engine in ("unity", "godot", "threejs"):
            self.assertIn(f"examples/{engine}/project/README.md", names)
        for collector in ("godot/tools/godot_extract.py", "threejs/tools/threejs_capture_hook.mjs",
                          "ue/tools/ue_dump_extract.py", "ue/tools/ue_package_parser.py"):
            self.assertIn(f"engines/{collector}", names)
        self.assertIn("examples/unity/project/CompiledShaders/Compiled-HDRPResolve.shader", names)
        self.assertIn("examples/unity/fp32-example.json", names)
        self.assertIn("examples/run_engine_suites.py", names)
        self.assertIn("examples/sm66/cooperation.hlsl", names)
        self.assertIn("scripts/release_manifest.json", names)

    def test_ue_protocol_inventory(self):
        names = set(package.MANIFEST.read_text(encoding="utf-8").splitlines())
        models = sorted((package.ROOT / "protocols/templates").glob("UE*.json"))
        self.assertEqual(len(models), 5)
        self.assertIn("docs/UE_PROTOCOLS.md", names)
        for path in models:
            model = json.loads(path.read_bytes())
            self.assertEqual(path.stem, model["model_id"])
            self.assertIn(f"protocols/templates/{path.name}", names)
            for field in ("tla_module", "tla_config"):
                self.assertIn("protocols/tla/" + model["liveness"][field], names)
            controls = list((package.ROOT / "protocols/controls").glob(path.stem + "_*.json"))
            self.assertGreaterEqual(len(controls), 2)
            for control in controls:
                self.assertIn("protocols/controls/" + control.name, names)

    def test_one_shot_bv_replay_scope(self):
        from scripts.replay_smt_queries import single_bv_query

        query = "; sample\n(set-logic QF_BV)\n(assert true)\n(check-sat)\n"
        self.assertTrue(single_bv_query(query))
        for logic in ("QF_UFBV", "QF_BVFP", "QF_UFBVFP"):
            self.assertFalse(single_bv_query(query.replace("QF_BV", logic)))
        for extra in ("(push 1)", "(pop 1)", "(reset)", "(check-sat)",
                      "(set-option :incremental true)", "(check-sat-assuming ())"):
            self.assertFalse(single_bv_query(query + extra))

    def test_shared_release_manifest_consistency(self):
        manifest = json.loads((package.ROOT / "scripts/release_manifest.json").read_bytes())
        self.assertEqual(manifest["schema_version"], "release_manifest.v1")
        cargo = tomllib.loads((package.ROOT / "Cargo.toml").read_text(encoding="utf-8"))
        self.assertEqual(manifest["version"], cargo["workspace"]["package"]["version"])
        self.assertEqual(manifest["version"], package.VERSION)
        self.assertEqual(manifest["workspace_crates"], len(cargo["workspace"]["members"]))

        mcp = _load_module(package.ROOT / "tools/mcp/shader_verifier_mcp.py")
        self.assertEqual(mcp.VERSION, manifest["version"])
        self.assertEqual(sorted(t["name"] for t in mcp.TOOLS), manifest["mcp_tools"])
        self.assertEqual(sorted(mcp.ENGINES), manifest["engines"])

        sm66 = _load_module(package.ROOT / manifest["control_suites"]["sm66"]["script"])
        sm66_cases = list(sm66.cases())
        self.assertEqual(len(sm66_cases), manifest["control_suites"]["sm66"]["total_cases"])
        sm66_buckets = Counter(sorted(c[5])[0] if len(c[5]) == 1 else "PASS" for c in sm66_cases)
        self.assertEqual(dict(sm66_buckets), manifest["control_suites"]["sm66"]["expected_buckets"])

        frontier = _load_module(package.ROOT / manifest["control_suites"]["frontier"]["script"])
        frontier_cases = list(frontier.cases())
        self.assertEqual(len(frontier_cases), manifest["control_suites"]["frontier"]["total_cases"])
        frontier_verdicts = Counter(c[4] for c in frontier_cases)
        self.assertEqual(dict(frontier_verdicts), manifest["control_suites"]["frontier"]["expected_verdicts"])

        for rel in manifest["versioned_docs"]:
            text = (package.ROOT / rel).read_text(encoding="utf-8")
            self.assertIn(manifest["version"], text, f"Missing version {manifest['version']} in {rel}")

    def test_relative_links_and_case(self):
        doc = {"docs/index.md": b"[examples](../examples/) [guide](guide.md#demo)"}
        package.check_links({**doc, "examples/a.txt": b"", "docs/guide.md": b"## Demo"})
        with self.assertRaisesRegex(RuntimeError, "guide.md"):
            package.check_links({**doc, "examples/a.txt": b"", "docs/Guide.md": b""})
        with self.assertRaisesRegex(RuntimeError, "Unresolved package link"):
            package.check_links({"README.md": b"[results](missing/report.md)"})

    def test_no_build_paths(self):
        for value in (str(package.ROOT), Path.home().as_posix(), json.dumps(str(package.ROOT))):
            for enc in ("utf-8", "utf-16le", "utf-16be"):
                with self.subTest(encoding=enc), self.assertRaisesRegex(RuntimeError, "Local path"):
                    package.check_payload({"artifact": value.encode(enc)})

    def test_reject_debug_info_and_non_pe(self):
        for raw in (b"RSDS", b"example.PDB", "example.pdb".encode("utf-16le")):
            with self.assertRaisesRegex(RuntimeError, "debug paths"):
                package.check_payload({package.EXE: raw})
        with self.assertRaisesRegex(RuntimeError, "PE executable"):
            package.check_payload({package.EXE: b"empty"})

    def test_contract_header_pairs(self):
        headers = set()
        versions = set()
        for path in (package.ROOT / "engines/ue/contracts").glob("*.json"):
            contract = json.loads(path.read_bytes())
            if "abi_ref" not in contract:
                continue
            header = package.checked((path.parent / contract["abi_ref"]).resolve())
            headers.add(header.name)
            if "abi_version_hex" not in contract:
                continue
            version = contract["abi_version_hex"]
            self.assertRegex(header.read_text(encoding="utf-8"),
                             r"_ABI_VERSION\s+" + re.escape(version) + r"u\b")
            versions.add(bytes.fromhex(version[2:]).decode("ascii"))
        self.assertEqual(versions, {"SVB1", "SVB2", "SVM2", "SVE1"})
        self.assertEqual(len(headers), 5)


if __name__ == "__main__":
    unittest.main()
