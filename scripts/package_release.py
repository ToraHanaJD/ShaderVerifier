"""Build and smoke-test the Windows x64 ZIP using only the Python standard library."""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import posixpath
import re
import stat
import subprocess
import sys
import tempfile
import tomllib
import zipfile

ROOT = Path(__file__).resolve().parents[1]
VERSION = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))["workspace"]["package"]["version"]
EXE = "shader-verifier.exe"
BUNDLE = ROOT / "target/release_bundle" / f"shader-verifier-{VERSION}-windows-x64.zip"
SUMS = "SHA256SUMS.txt"
MANIFEST = ROOT / "scripts/release_files.txt"
PLATFORM = "x86_64-pc-windows-msvc"
SOURCE_LINK = re.compile(r"\[([^\]\n]+)\]\((?:\.\./)*(crates/[^)]+)\)")
SKIP = {"target", "temp", "tmp", "__pycache__", "node_modules", "build", "dist"}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def checked(path):
    for part in (path, *path.parents):
        if part == ROOT:
            break
        info = part.lstat()
        require(not stat.S_ISLNK(info.st_mode) and
                not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT,
                f"Refusing linked input {part}")
    require(path.resolve(strict=True).is_relative_to(ROOT), f"Outside package root {path}")
    return path


def inputs():
    # Only reviewed paths belong in public builds, even in a dirty source tree.
    files = {EXE: checked(ROOT / "target/release" / EXE)}
    names = checked(MANIFEST).read_text(encoding="utf-8").splitlines()
    require(names == sorted(set(names)), "Release inventory must be sorted and unique")
    for name in names:
        parts = PurePosixPath(name).parts
        require(parts and name == "/".join(parts) and not name.startswith("/")
                and not set(name).intersection("\\:")
                and not any(p in {".", ".."} or p.lower() in SKIP for p in parts)
                and name not in {EXE, SUMS}, f"Unexpected package path {name}")
        require(not name.casefold().startswith(("engines/ue/shims/", ".ue-local/")),
                f"Local UE headers cannot be packaged: {name}")
        source = checked(ROOT / name)
        require(source.is_file(), f"Missing file {name}")
        files[name] = source
    for name in ("LICENSE", "licenses/Apache-2.0.txt", "licenses/README.md", "docs/QUICKSTART.md",
                 "docs/ARCHITECTURE.md", "profiles/ue5-default.json",
                 "tools/mcp/shader_verifier_mcp.py", "examples/wgsl/safe.wgsl"):
        require(name in files, f"Missing {name}")
    return files


def notices():
    """Carry the selected target's locked crate notices and the toolchain's library notices."""
    metadata = subprocess.check_output(
        ["cargo", "metadata", "--locked", "--offline", "--format-version", "1",
         "--filter-platform", PLATFORM], cwd=ROOT)
    packages = sorted((p for p in json.loads(metadata)["packages"] if p["source"]),
                      key=lambda p: (p["name"], p["version"]))
    require(packages, "No dependency metadata")
    sections = ["Rust dependencies for " + PLATFORM,
                "Includes build dependencies. Apache-2.0 terms are in licenses/Apache-2.0.txt."]
    for package in packages:
        root = Path(package["manifest_path"]).parent
        heading = "{name} {version} ({license})".format(**package)
        sections.append(heading + "\n" + "-" * len(heading))
        docs = sorted(p for p in root.iterdir() if p.is_file() and
                      p.name.upper().startswith(("LICENSE", "LICENCE", "NOTICE", "COPYRIGHT")))
        require(docs or package["license"] == "Apache-2.0", f"Review license for {heading}")
        for path in docs:
            sections.append(path.name + "\n" + path.read_text(encoding="utf-8").strip())
    sysroot = Path(subprocess.check_output(["rustc", "--print", "sysroot"], text=True).strip())
    library = sysroot / "share/doc/rust/COPYRIGHT-library.html"
    require(library.is_file(), "Install the rust-docs component for standard library notices")
    return {"THIRD_PARTY_NOTICES.txt": ("\n\n".join(sections) + "\n").encode(),
            "licenses/COPYRIGHT-library.html": library.read_bytes()}


def payload(files):
    data = notices()
    for name, path in files.items():
        require(name not in data, f"Conflicting file {name}")
        raw = path.read_bytes()
        if name.endswith(".md"):
            # The portable ZIP omits Rust sources. Retain navigation hints as plain paths.
            raw = SOURCE_LINK.sub(r"\1（源码 `\2`）", raw.decode("utf-8")).encode()
        data[name] = raw
    require(len(set(map(str.casefold, data))) == len(data), "Duplicate package paths")
    return dict(sorted(data.items()))


def check_links(data):
    """Check the relative links used by the portable Markdown guides."""
    for name, raw in data.items():
        if not name.endswith(".md"):
            continue
        for href in re.findall(r"\]\(([^)\n]+)\)", raw.decode("utf-8")):
            if href.startswith(("https://", "http://", "#")):
                continue
            target = posixpath.normpath(posixpath.join(posixpath.dirname(name), href.split("#")[0]))
            require(target in data or any(p.startswith(target + "/") for p in data),
                    f"Unresolved package link in {name}: {href}")


def check_payload(data):
    check_links(data)
    local = {str(p).casefold() for p in (ROOT, Path.home())}
    local.update(path.replace("\\", "/") for path in list(local))
    local.update(path.replace("\\", "\\\\") for path in list(local))
    for name, raw in data.items():
        lower = raw.lower()
        for enc in ("utf-8", "utf-16le", "utf-16be"):
            require(not any(path.encode(enc) in lower for path in local),
                    f"Local path in {name}")
        if name == EXE:
            require(b"RSDS" not in raw and b".pdb" not in lower and
                    ".pdb".encode("utf-16le") not in lower,
                    "Rebuild with scripts/build_release.py to remove debug paths")
            require(len(raw) >= 64 and raw[:2] == b"MZ", "Expected a PE executable")
            pe = int.from_bytes(raw[60:64], "little")
            require(raw[pe:pe + 6] == b"PE\0\0\x64\x86", "Expected a Windows x64 executable")


def temporary_parent():
    # CI may redirect TEMP to a Cargo working directory. The extracted copy
    # must not inherit a parent containing repository assets.
    locations = [Path(tempfile.gettempdir())]
    if os.environ.get("LOCALAPPDATA"):
        locations.append(Path(os.environ["LOCALAPPDATA"]) / "Temp")
    locations.append(Path.home())
    return next(p for p in locations if p.is_dir() and not p.resolve().is_relative_to(ROOT))


def smoke(root):
    env = {key: value for key, value in os.environ.items()
           if key not in {"PYTHONPATH", "VIRTUAL_ENV", "SV_PROFILE", "SV_MCP_TEST_OUTPUT",
                          "SV_FRONTIER_EXPORT_DIR", "CARGO_MANIFEST_DIR", "CARGO_TARGET_DIR"}
           and not (key.startswith("SV_") and Path(value).resolve().is_relative_to(ROOT))}
    env["PATH"] = os.pathsep.join(p for p in env.get("PATH", "").split(os.pathsep)
                                  if p and not Path(p).resolve().is_relative_to(ROOT))
    env.update(TEMP=str(root), TMP=str(root), TMPDIR=str(root), PYTHONDONTWRITEBYTECODE="1")

    def run(*args, expected=0, messages=None):
        argv = ([str(root / EXE)] if messages is None else
                [sys.executable, "-I", "-B", str(root / "tools/mcp/shader_verifier_mcp.py")])
        result = subprocess.run([*argv, *args], cwd=root, env=env, input=messages or "",
                                text=True, encoding="utf-8", capture_output=True, timeout=90)
        print(json.dumps(dict(argv=argv + list(args), code=result.returncode,
                              stdout=result.stdout.strip(), stderr=result.stderr.strip())), flush=True)
        require(result.returncode == expected, f"Unexpected exit for {args}")
        return result.stdout.strip()

    require(run("--version") == f"shader-verifier {VERSION}", "Release version mismatch")
    doctor = json.loads(run("doctor", "--json"))
    require(doctor["schema_version"] == "doctor.v1" and doctor["version"] == VERSION
            and doctor["tools"]["z3"]["ready"], "Z3 probe failed")
    engines = {line.split("\t")[0] for line in run("list-engines").splitlines()}
    require(engines == {"generic", "ue", "unity", "godot", "threejs"}, "Engine list mismatch")
    for name, code, verdict in (("safe", 0, "PROVEN"), ("oob", 1, "VIOLATION")):
        receipt = f"{name}.json"
        run("verify-wgsl", "--wgsl", f"examples/wgsl/{name}.wgsl", "--receipt-out", receipt,
            expected=code)
        doc = json.loads((root / receipt).read_bytes())
        require(doc["verdict"] == verdict and doc["obligations"], f"Wrong verdict for {name}")
        print(name, verdict, digest(root / receipt))
    run("verify-engine", "--engine", "godot", "--dump-dir", "examples/godot/project",
        "--filter", "compute/reduce", "--out-dir", "demo")
    job, = json.loads((root / "demo/summary.json").read_bytes())["jobs"]
    require(job["exit_code"] == 0 and Path(job["receipt"]).resolve().is_relative_to(root),
            "Godot package probe failed")
    run("verify-engine", "--engine", "unity", "--dump-dir", "examples/unity/project",
        "--filter", "*HDRPResolve*", "--out-dir", "unity")
    unity, = json.loads((root / "unity/summary.json").read_bytes())["jobs"]
    require(unity["verdict"] == "CONDITIONAL_PROVEN", "Unity fixture not discovered")
    # Run the packaged executable outside the checkout. Each UE model has
    # an independently loaded negative fixture alongside its embedded form.
    ue_checks = {
        "ue_mesh_draw_commands": ("UEMeshDrawCommands", "StaleUniform", "BoundUniformStillCached"),
        "ue_pso_precache": ("UEPSOPrecache", "PartialProxy", "ProxyRequiresBothPasses"),
        "ue_rdg_texture_extraction": ("UERDGTextureExtraction", "EarlyPublication", "NoEarlyPooledResult"),
        "ue_render_resource_fence": ("UERenderResourceFence", "EarlyFinish", "FreeOnlyAfterRenderFence"),
        "ue_texture_readback": ("UETextureReadback", "TightStride", "UseReturnedRowPitch"),
    }
    registry = json.loads(run("list-protocol-templates", "--json"))
    require({r["name"] for r in registry if r["name"].startswith("ue_")} == set(ue_checks),
            "Missing UE protocol template")
    for key, (model, fault, clause) in ue_checks.items():
        for ext in ("tla", "cfg"):
            require((root / "protocols/tla" / f"{model}.{ext}").is_file(), f"Missing {model}.{ext}")
        run("protocol", "--template", key, "--mode", "explicit", "--receipt-out", "embedded.json")
        run("protocol", "--model", f"protocols/templates/{model}.json", "--mode", "explicit",
            "--receipt-out", "standalone.json")
        embedded, standalone = [json.loads((root / p).read_bytes())
                                for p in ("embedded.json", "standalone.json")]
        require(embedded["model_id"] == model and embedded["model_sha256"] == standalone["model_sha256"]
                and embedded["verdict"] == standalone["verdict"] == "FINITE_MODEL_PROVEN",
                f"UE protocol mismatch for {key}")
        run("protocol", "--model", f"protocols/controls/{model}_{fault}.json",
            "--mode", "explicit", "--receipt-out", "fault.json", expected=1)
        bad = json.loads((root / "fault.json").read_bytes())
        trace = bad["counterexample"]
        require(bad["verdict"] == "VIOLATION" and trace["violated_clause"] == clause
                and trace["init_validated"] and trace["transitions_validated"],
                f"Wrong UE control result for {key}")
    rpc = [{"id": 1, "method": "initialize", "params": {"protocolVersion": "2025-11-25",
            "capabilities": {}, "clientInfo": {"name": "package", "version": VERSION}}},
           {"method": "notifications/initialized"},
           {"id": 2, "method": "tools/call", "params": {"name": "shader_verifier_doctor"}}]
    init, call = [json.loads(line)["result"] for line in run(
        messages="".join(json.dumps(dict(msg, jsonrpc="2.0")) + "\n" for msg in rpc)).splitlines()]
    require(init["serverInfo"]["version"] == VERSION and not call["isError"]
            and call["structuredContent"]["version"] == VERSION, "MCP package probe failed")


def main():
    files = payload(inputs())
    check_payload(files)
    hashes = {name: hashlib.sha256(raw).hexdigest() for name, raw in files.items()}
    manifest = "".join(f"{value}  {name}\n" for name, value in hashes.items())
    checked(ROOT / "target")
    BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    checked(BUNDLE.parent)
    with tempfile.TemporaryDirectory(dir=BUNDLE.parent) as staging:
        archive = Path(staging) / BUNDLE.name
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as bundle:
            for name, raw in [*files.items(), (SUMS, manifest.encode())]:
                # Fixed metadata prevents build times and local attributes leaking.
                info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
                info.create_system = 0
                info.external_attr = 0x20
                bundle.writestr(info, raw, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        with tempfile.TemporaryDirectory(prefix="shader-verifier-", dir=temporary_parent()) as folder:
            root = Path(folder).resolve()
            print("Isolated smoke directory", root, flush=True)
            require(not root.is_relative_to(ROOT), "Smoke directory inside repository")
            with zipfile.ZipFile(archive) as bundle:
                require(bundle.namelist() == [*files, SUMS] and bundle.testzip() is None,
                        "ZIP inventory or CRC mismatch")
                bundle.extractall(root)
            require((root / SUMS).read_bytes() == manifest.encode("utf-8"), "Manifest mismatch")
            require(all(digest(root / name) == h for name, h in hashes.items()), "SHA-256 mismatch")
            smoke(root)
        require(not root.exists(), "Temporary extraction cleanup failed")
        archive.replace(BUNDLE)
    print("Temporary extraction removed. Verified", len(files), "files.")
    print(digest(BUNDLE), BUNDLE)


if __name__ == "__main__":
    main()
