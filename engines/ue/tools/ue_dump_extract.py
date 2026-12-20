"""Stage an isolated Unreal cook or index an existing ShaderDebugInfo dump.

The result is a relocatable manifest.json for verify-engine --engine ue --dump-dir OUT.
Only the Python standard library is required.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile

from ue_package_parser import compute_transitive_game_closure


BINARY = {".dxil", ".dxbc", ".spv"}
SOURCE = {".usf", ".hlsl", ".glsl", ".metal", ".vert", ".frag", ".comp", ".wgsl"}
LINE = re.compile(r'^\s*#\s*(?:line\s+)?(\d+)\s+"([^"]+)"')
TRIVIA = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"', re.S)
BLOCKS = {
    "CalcPixelMaterialInputs": re.compile(
        r"\bvoid\s+CalcPixelMaterialInputs\s*\([^;{}]*\)\s*\{"
    ),
    "Material": re.compile(r"\bcbuffer\s+Material\b[^;{}]*\{"),
}


def extract_blocks(source: str) -> dict[str, str]:
    """Ignore braces in comments/strings while slicing the unchanged HLSL."""
    code = TRIVIA.sub(lambda match: " " * len(match[0]), source)
    result = {}
    for name, pattern in BLOCKS.items():
        match = pattern.search(code)
        if match is None:
            continue
        depth = 1
        for i in range(match.end(), len(code)):
            depth += (code[i] == "{") - (code[i] == "}")
            if not depth:
                end = i + 1
                if code[end:end + 1] == ";":
                    end += 1
                result[name] = source[match.start():end]
                break
        else:
            raise ValueError(f"Unclosed {name} definition")
    return result


def source_map(source: str) -> list[dict]:
    return [
        {"pp_line": index + 1, "line": int(match[1]),
         "file": match[2].replace("\\\\", "/").replace("\\", "/")}
        for index, line in enumerate(source.splitlines(), 1)
        if (match := LINE.match(line))
    ]


def io_path(path: Path) -> Path:
    """Extend the root before walking it. Even a short root can have very deep children."""
    if os.name != "nt":
        return path
    absolute = os.path.abspath(path)
    if absolute.startswith("\\\\?\\"):
        return Path(absolute)
    if absolute.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + absolute[2:])
    return Path("\\\\?\\" + absolute)


def dump_files(root: Path) -> list[Path]:
    # Inspect a directory entry before descending, including junctions on Python 3.11.
    pending = [root]
    files = []
    while pending:
        for item in pending.pop().iterdir():
            info = item.lstat()
            if stat.S_ISLNK(info.st_mode) or (
                    getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                raise ValueError(f"Linked dump entry {item}")
            if stat.S_ISDIR(info.st_mode):
                pending.append(item)
            elif stat.S_ISREG(info.st_mode):
                files.append(item)
    return sorted(files)


def shader_artifacts(files: list[Path]):
    """Use the same binary/source pairing for direct and portable inventories."""
    binaries = {p.with_suffix("") for p in files if p.suffix.lower() in BINARY}
    sources = {p.with_suffix(""): p for p in files if p.suffix.lower() in {".usf", ".hlsl"}}
    for path in files:
        ext, key = path.suffix.lower(), path.with_suffix("")
        if ext in BINARY:
            yield path, sources.get(key)
        elif ext in SOURCE and not (ext in {".usf", ".hlsl"} and key in binaries):
            yield path, path


def write_json(path: Path, obj: object) -> None:
    path = io_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def contract_output(path: Path) -> Path:
    output = io_path(path).resolve()
    if output.suffix.lower() in BINARY | SOURCE | {".hlsli", ".ush", ".inc", ".ini", ".bat", ".cmd", ".rsp"} \
            or output.name.lower().startswith("compiledxc") or output.name.lower() == "outputhash.txt":
        raise ValueError("Contract output conflicts with shader or configuration files")
    return output


def disjoint(a: Path, b: Path) -> None:
    a, b = a.resolve(), b.resolve()
    if a.is_relative_to(b) or b.is_relative_to(a):
        raise ValueError(f"Directories must not overlap: {a} and {b}")


def export_dump(dump: Path, output: Path) -> Path:
    # Retain the original API's ordinary absolute return value for short paths.
    public_manifest = output.absolute() / "manifest.json"
    dump, output = io_path(dump).resolve(), io_path(output).resolve()
    disjoint(dump, output)
    if not dump.is_dir():
        raise ValueError(f"No dump directory at {dump}")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Choose an empty output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".sv-extract-") as temp:
        dest = Path(temp)
        files = dump_files(dump)
        platform = next((p.name for p in (dump, *dump.parents)
                         if p.name.upper().startswith(("PCD3D_", "SF_", "GLSL_", "WEBGPU"))), "")
        base = dest / "dump" / platform
        for p in files:
            ext = p.suffix.lower()
            if ext not in BINARY | SOURCE | {".hlsli", ".ush", ".inc", ".rsp", ".bat", ".cmd"} \
                    and not p.name.lower().startswith("compiledxc"):
                continue
            if not p.resolve().is_relative_to(dump):
                raise ValueError(f"External dump link {p}")
            target = base / p.relative_to(dump)
            target.parent.mkdir(parents=True, exist_ok=True)
            # Treat companion commands as metadata. Never execute them.
            if ext in {".bat", ".cmd"}:
                target = target.with_name(f"CompileDXC-{p.name}.txt")
            shutil.copyfile(p, target)
        entries = []
        for p, source in shader_artifacts(files):
            relative = (base / p.relative_to(dump)).relative_to(dest).as_posix()
            row = {"path": relative, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
            hash_file = p.with_name("OutputHash.txt")
            if hash_file.is_file():
                if not hash_file.resolve().is_relative_to(dump):
                    raise ValueError(f"External dump link {hash_file}")
                digest = hash_file.read_text(encoding="utf-8-sig").strip()
                if not re.fullmatch(r"[0-9a-fA-F]{1,128}", digest):
                    raise ValueError(f"Invalid OutputHash in {hash_file}")
                row["output_hash"] = digest
            if source:
                text = source.read_text(encoding="utf-8-sig")
                row["source_path"] = (base / source.relative_to(dump)).relative_to(dest).as_posix()
                row["source_map"] = source_map(text)
                info = Path("metadata") / f"{len(entries):06d}"
                (dest / info).mkdir(parents=True)
                mapping = info / "sourcemap.json"
                write_json(dest / mapping, {"schema_version": "sourcemap.v1", "entries": row["source_map"]})
                row["sourcemap"] = mapping.as_posix()
                row["extracted"] = {}
                for name, body in extract_blocks(text).items():
                    part = info / f"{name}.hlsli"
                    (dest / part).write_text(body + "\n", encoding="utf-8")
                    row["extracted"][name] = part.as_posix()
            entries.append(row)
        if not entries:
            raise ValueError(f"No supported shader artifacts under {dump}")
        write_json(dest / "manifest.json",
                   {"schema_version": "shader_dump.v1", "engine": "ue", "entries": entries})
        output.mkdir(exist_ok=True)
        for child in sorted(dest.iterdir(), key=lambda p: p.name == "manifest.json"):
            child.rename(output / child.name)
    if os.name == "nt" and len(str(public_manifest)) < 220:
        return public_manifest.resolve()
    return output / "manifest.json"


def copy_tree(src: Path, dst: Path) -> None:
    def ignore(folder, names):
        ignored = []
        for name in names:
            item = Path(folder) / name
            if name in {".git", ".vs", "Saved", "DerivedDataCache"}:
                ignored.append(name)
            elif item.is_symlink() or (hasattr(item, "is_junction") and item.is_junction()):
                raise ValueError(f"Staging requires physical input files: {item}")
        return ignored

    # The installed engine can contain hundreds of thousands of small files.
    # Bound both outstanding work and open files, and propagate every copy error
    # before starting the editor or allowing the temporary tree to be removed.
    with ThreadPoolExecutor(max_workers=12) as pool:
        pending = deque()

        def copy_file(source, target):
            if len(pending) >= 128:
                pending.popleft().result()
            pending.append(pool.submit(shutil.copyfile, source, target))
            return target

        shutil.copytree(src, dst, ignore=ignore, copy_function=copy_file)
        for task in pending:
            task.result()


def cook(engine: Path, project: Path, assets: list[str], stage: Path, output: Path) -> Path:
    """Run the editor from a physical copy. No links back to either source tree."""
    engine, project, stage, output = (p.resolve() for p in (engine, project, stage, output))
    for source in (engine, project):
        disjoint(source, stage)
        disjoint(source, output)
    disjoint(stage, output)
    editor = Path("Engine/Binaries/Win64/UnrealEditor-Cmd.exe")
    if not (engine / editor).is_file():
        raise ValueError(f"Missing {engine / editor}")
    projects = list(project.glob("*.uproject"))
    if len(projects) != 1:
        raise ValueError("Expected exactly one .uproject under --project-root")
    descriptor = json.loads(projects[0].read_text(encoding="utf-8-sig"))
    if descriptor.get("AdditionalPluginDirectories") or descriptor.get("AdditionalRootDirectories"):
        raise ValueError("Stage external plugins and root directories inside the project first")
    if not assets or not all(re.fullmatch(r"/Game/(?:[\w-]+/)*[\w-]+", p) for p in assets):
        raise ValueError("Use /Game/... package names without object suffixes or extensions")
    content = project / "Content"
    packages, missing = compute_transitive_game_closure(assets, content, strict=True)
    if missing:
        raise ValueError(f"Missing packages: {', '.join(missing)}")
    stage.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=stage, prefix="sv-cook-") as temp:
        work = Path(temp)
        cloned = work / "Project"
        cloned.mkdir()
        staged_project = cloned / projects[0].name
        shutil.copyfile(projects[0], staged_project)
        for name in ("Config", "Binaries", "Source", "Plugins", "Shaders", "Build"):
            if (project / name).is_dir():
                copy_tree(project / name, cloned / name)
        for package in packages:
            for path in (package, *(package.with_suffix(s) for s in (".uexp", ".ubulk", ".uptnl"))):
                if path.is_file():
                    if not path.resolve().is_relative_to(content.resolve()):
                        raise ValueError(f"External package link {path}")
                    dst = cloned / path.relative_to(project)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, dst)
        copy_tree(engine / "Engine", work / "Engine")
        # Reuse the installed read-only pack, never a live DDC or a Zen service.
        packed = engine / "Engine/DerivedDataCache/Compressed.ddp"
        pak_node = ""
        if packed.is_file():
            if not packed.resolve().is_relative_to(engine) or packed.is_symlink():
                raise ValueError(f"Invalid engine cache pack {packed}")
            copy = work / "Engine/DerivedDataCache/Compressed.ddp"
            copy.parent.mkdir(exist_ok=True)
            shutil.copyfile(packed, copy)
            pak_node = "EnginePak=InstalledEnginePak, "
        config = cloned / "Config" / "DefaultEngine.ini"
        config.parent.mkdir(exist_ok=True)
        with config.open("a", encoding="utf-8") as stream:
            stream.write("\n[ConsoleVariables]\nr.DumpShaderDebugInfo=1\n")
            # 5.9 selects ZenLocal even for the built-in NoShared graph.
            stream.write("\n[DerivedDataCacheGraphs]\n"
                         f'SVOffline=({pak_node}Local(Path="%GAMEDIR%Saved/DerivedDataCache", '
                         'DeprecationWarning=false))\n')
            # 5.6 resolves -ddc by section name. Only the staged copy may be used.
            inner = "Inner=EnginePak, " if pak_node else ""
            stream.write("\n[SVOffline]\n"
                         "Root=(Type=KeyLength, Length=120, Inner=AsyncPut)\n"
                         "AsyncPut=(Type=AsyncPut, Inner=Hierarchy)\n"
                         f"Hierarchy=(Type=Hierarchical, {inner}Inner=Local)\n"
                         'Local=(Type=FileSystem, ReadOnly=false, Clean=false, '
                         'Path="%GAMEDIR%Saved/DerivedDataCache")\n')
            if pak_node:
                stream.write("EnginePak=(Type=ReadPak, Filename=../../../Engine/"
                             "DerivedDataCache/Compressed.ddp, Compressed=true)\n")
        cache = work / "Cache"
        cache.mkdir()
        env = os.environ.copy()
        env.update({k: str(cache) for k in ("TEMP", "TMP", "HOME", "USERPROFILE",
                                            "LOCALAPPDATA", "APPDATA")})
        env["UE-LocalDataCachePath"] = str(cloned / "Saved/DerivedDataCache")
        env["UE-SharedDataCachePath"] = "None"
        command = [
            str(work / editor), str(staged_project), "-run=Cook", "-TargetPlatform=Windows",
            "-CookAll", "-unattended", "-nop4", "-NoSplash", "-stdout", "-NoLogTimes",
            "-ddc=SVOffline", "-SkipZenStore", "-NoZenAutoLaunch", "-NoSound", f"-UserDir={cache}", f"-abslog={work / 'Cook.log'}",
            "-ini:Engine:[ConsoleVariables]:r.DumpShaderDebugInfo=1",
            "-ForceDPCVars=r.DumpShaderDebugInfo=1,r.DumpShaderDebugShortNames=1,"
            "r.DumpShaderDebugWorkerCommandLine=1",
        ]
        subprocess.run(command, cwd=cloned, env=env, check=True)
        # UE 5.9 resolves ProjectSavedDir through -UserDir. Older builds
        # and offline editor substitutes can still write below the project.
        redirected = cache / "Saved" / "ShaderDebugInfo"
        traditional = cloned / "Saved" / "ShaderDebugInfo"
        dump = redirected if redirected.is_dir() and any(redirected.iterdir()) else traditional
        return export_dump(dump, output)


INI_SECTIONS = {
    "consolevariables", "/script/windowstargetplatform.windowstargetsettings",
    "/script/engine.renderersettings",
}
BOOL_FEATURES = {
    "raytracing": ("r.raytracing",),
    "mesh_shader": ("r.nanite",),
    "native_16bit_types": ("r.d3d.enablesm6real16bittypes", "enable16bittypes"),
}
BINDLESS_KEYS = (
    "bindlessconfiguration", "rhi.bindless.configuration",
    "rhi.bindlessconfiguration", "r.bindlessconfiguration",
)
BOOL_KEY_SET = {k for keys in BOOL_FEATURES.values() for k in keys}
TRACKED_INI_KEYS = BOOL_KEY_SET | set(BINDLESS_KEYS)
AXIS = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*")
MODEL = re.compile(r"(cs|ps|vs|gs|hs|ds|as|ms|lib)_\d+_\d+")


def canonical_ini_value(key: str, raw: str) -> str:
    if key in BOOL_KEY_SET:
        if raw in {"1", "true", "on", "yes"}:
            return "true"
        if raw in {"0", "false", "off", "no"}:
            return "false"
        raise ValueError(f"Invalid boolean for {key}")
    if key in BINDLESS_KEYS:
        if raw in {"disabled", "none"}:
            return "disabled"
        if raw in {"all", "raytracingonly"}:
            return raw
        raise ValueError("Unrecognized BindlessConfiguration")
    return raw


def engine_settings(path: Path | None) -> dict[str, str]:
    settings = {}
    if path is None:
        return settings
    data = io_path(path).read_bytes()
    encoding = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    section = ""
    for raw in data.decode(encoding).splitlines():
        line = raw.partition(";")[0].strip()
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip().lower()
        elif section in INI_SECTIONS and "=" in line and not line.startswith(("#", "//")):
            key, value = line.split("=", 1)
            key, value = key.strip().lower(), value.strip().strip('"').lower()
            if key.startswith(("+", "-", "!", ".")) or key not in TRACKED_INI_KEYS:
                continue  # Ignore array edits and unrelated project settings.
            canonical = canonical_ini_value(key, value)
            if key in settings and settings[key] != canonical:
                raise ValueError(f"Conflicting INI settings for {key}")
            settings[key] = canonical
    return settings


def extract_capabilities(engine_ini: Path | None, platform: str, profile_id: str | None = None,
                         *, raytracing_only: bool = False) -> dict:
    """Describe the selected shader target. No physical device limits are inferred."""
    platform = platform.upper()
    if not re.fullmatch(r"[A-Z0-9_]+", platform):
        raise ValueError("Invalid UE shader platform")
    target = platform.removeprefix("SF_")
    if target in {"PCD3D_SM5", "PCD3D_SM6"}:
        backend = "d3d12"
    elif re.fullmatch(r"VULKAN(?:_[A-Z0-9]+)*|WEBGPU|METAL(?:_[A-Z0-9]+)*", target):
        backend = target.partition("_")[0].lower()
    else:
        raise ValueError(f"Unsupported UE shader platform {platform}")
    if profile_id is None:
        profile_id = "ue_" + platform.lower() + ("_raytracing" if raytracing_only else "")
    if not isinstance(profile_id, str) or not profile_id.strip():
        raise ValueError("Empty capability profile ID")
    features = {}
    stages = ["cs", "ps", "vs"]
    doc = {"schema_version": "capabilities.v1", "profile_id": profile_id, "backend": backend,
           "supported_stages": stages, "closed_feature_set": False, "features": features}
    sm6 = "SM6" in target.split("_")
    if sm6 or "SM5" in target.split("_"):
        doc["max_shader_model"] = "6.6" if sm6 else "5.1"
        if backend == "d3d12":
            stages.extend(["gs", "hs", "ds"])
    if sm6:
        stages.extend(["as", "ms", "lib"])
        features["wave_ops"] = True
    settings = engine_settings(engine_ini)

    def setting(*keys):
        values = {settings[k] for k in keys if k in settings}
        if len(values) > 1:
            raise ValueError(f"Conflicting INI aliases for {keys[0]}")
        return next(iter(values), None)

    for feature, keys in BOOL_FEATURES.items():
        value = setting(*keys)
        if value is None:
            continue
        enabled = value == "true"
        features[feature] = enabled and (feature != "mesh_shader" or sm6)

    bindless = setting(*BINDLESS_KEYS)
    if raytracing_only:
        if not sm6 or features.get("raytracing") is not True:
            raise ValueError("A ray tracing profile requires SM6 and explicit r.RayTracing")
        doc["supported_stages"] = ["lib"]
    # v1 heap flags are unconditional. RayTracingOnly supplies positive
    # evidence only for an explicitly restricted ray tracing profile.
    if bindless is not None and (bindless != "raytracingonly" or raytracing_only):
        heaps = bindless in {"all", "raytracingonly"}
        features["bindless_resource_heap"] = features["bindless_sampler_heap"] = heaps
    return doc


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key}")
        result[key] = value
    return result


def metadata_path(root: Path, name: str) -> Path:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Expected a relative shader path")
    parts = name.replace("\\", "/").split("/")
    if ":" in name or any(p in {"", ".", ".."} for p in parts):
        raise ValueError("Invalid relative shader path")
    path = root.joinpath(*parts)
    if not path.resolve().is_relative_to(root):
        raise ValueError("Shader path escapes dump")
    return path


def dxc_metadata(source: Path) -> dict[str, str]:
    """Tokenize inert metadata, retaining only a matching target and definitions."""
    if not source.parent.is_dir():
        return {}
    matched, fallback = [], []
    for path in sorted(source.parent.iterdir()):
        if not (path.name.lower().startswith("compiledxc") or path.suffix.lower() in {".bat", ".cmd", ".rsp"}):
            continue
        if not path.is_file() or path.resolve().parent != source.parent.resolve():
            raise ValueError("Invalid DXC metadata path")
        command = path.read_text(encoding="utf-8-sig").replace("^\n", " ")
        for line in command.splitlines():
            if line.lstrip("@ \t").lower().startswith(("rem ", "::", "echo ")):
                continue
            tokens = re.findall(r'(?:[^\s"]|"[^"]*")+', line)
            if line.count('"') % 2:
                raise ValueError("Unterminated DXC metadata quote")
            tokens = [t.replace('"', "") for t in tokens]
            inputs = [t.replace("\\", "/").split("/")[-1].lower() for t in tokens
                      if t.lower().endswith((".usf", ".hlsl"))]
            if inputs and source.name.lower() not in inputs:
                continue
            values = {}
            args = iter(tokens)
            for arg in args:
                if not arg.startswith(("-T", "/T", "-D", "/D")):
                    continue
                value = arg[2:].removeprefix("=") if len(arg) > 2 else next(args, "")
                if arg[1] == "T":
                    model = MODEL.fullmatch(value.lower())
                    if not model or "shader_model" in values:
                        raise ValueError("Invalid DXC target")
                    values.update(shader_model=model[0], stage=model[1])
                else:
                    key, sep, val = value.partition("=")
                    if not re.fullmatch(r"[A-Za-z_]\w*", key, re.ASCII) or (sep and not val.strip()):
                        raise ValueError("Invalid DXC definition")
                    if key in values or key in {"stage", "shader_model"}:
                        raise ValueError(f"Duplicate or reserved DXC definition {key}")
                    values[key] = val if sep else "1"
            if values:
                (matched if inputs else fallback).append(values)
    candidates = matched or fallback
    if not candidates:
        return {}
    if any(values != candidates[0] for values in candidates[1:]):
        raise ValueError(f"Ambiguous DXC metadata for {source.name}")
    return candidates[0]


def variant_values(root: Path, entry: dict) -> dict[str, str]:
    if not isinstance(entry, dict):
        raise ValueError("Expected a shader dump entry")
    values = {}

    def assign(key, value):
        if not AXIS.fullmatch(key) or not isinstance(value, str) or not value.strip():
            raise ValueError(f"Invalid variant axis or value for {key}")
        if key in values and values[key] != value:
            raise ValueError(f"Conflicting variant axis {key}")
        values[key] = value

    for key in ("platform", "stage", "shader_model", "shader_type", "logical_name", "entry_point"):
        if entry.get(key) is not None:
            assign(key, entry[key])
    tags = entry.get("variant_tags", [])
    if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
        raise ValueError("Invalid variant tags")
    for tag in tags:
        if "=" in tag:
            assign(*tag.split("=", 1))
    name = entry.get("source_path") or entry.get("path") or entry.get("binary_path")
    if name is not None:
        source = metadata_path(root, name)
        parts = [*source.with_suffix("").relative_to(root).parts]
        for i in reversed(range(len(parts) - 1)):
            if parts[i].upper().startswith(("PCD3D_", "SF_", "GLSL_", "WEBGPU")):
                assign("platform", parts[i].upper())
                parts = parts[i+1:]
                break
        else:
            for folder in (root, *root.parents):
                if folder.name.upper().startswith(("PCD3D_", "SF_", "GLSL_", "WEBGPU")):
                    assign("platform", folder.name.upper())
                    break
        if "logical_name" not in values:
            assign("logical_name", "/".join(re.sub(r"_(?:[\da-fA-F]{16}|[\da-fA-F]{32}|"
                                                  r"[\da-fA-F]{40}|[\da-fA-F]{64})$", "", p)
                                            for p in parts))
        if source.suffix.lower() in {".usf", ".hlsl"}:
            for key, value in dxc_metadata(source).items():
                assign(key, value)
            if "stage" not in values and source.is_file():
                code = TRIVIA.sub(" ", source.read_text(encoding="utf-8-sig"))
                stages = set(re.findall(r"\bMain(CS|PS|VS|MS|AS)\s*\(", code))
                if len(stages) == 1:
                    assign("stage", stages.pop().lower())
    if model := MODEL.fullmatch(values.get("shader_model", "")):
        assign("stage", model[1])
    if "shader_type" not in values and "logical_name" in values:
        assign("shader_type", values["logical_name"].split("/")[-1])
    return values


def extract_variant_manifest(dump_or_manifest: Path, out_path: Path,
                             axes: list[str] | None = None) -> dict:
    path = io_path(dump_or_manifest).resolve()
    if path.is_dir() and (path / "manifest.json").is_file():
        if (path / "manifest.json").resolve().parent != path:
            raise ValueError("External manifest link")
        path = path / "manifest.json"
    if path == contract_output(out_path):
        raise ValueError("Variant output would overwrite the input")
    if path.is_file():
        root = path.parent
        doc = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_object)
        if not isinstance(doc, dict) or doc.get("schema_version") != "shader_dump.v1":
            raise ValueError("Expected shader_dump.v1")
        if doc.get("engine") not in {None, "ue", "unreal"}:
            raise ValueError("Expected a UE dump")
        entries = doc.get("entries")
    else:
        root = path
        entries = [{"path": (source or file).relative_to(root).as_posix()}
                   for file, source in shader_artifacts(dump_files(root))]
    if not isinstance(entries, list) or not entries:
        raise ValueError("No shader entries")
    if axes is not None and (not isinstance(axes, list) or not axes
                             or not all(isinstance(k, str) and AXIS.fullmatch(k) for k in axes)
                             or len(axes) != len(set(axes))):
        raise ValueError("Invalid variant axes")
    variants = []
    for entry in entries:
        values = variant_values(root, entry)
        # A missing requested axis must remain missing for the mapping receipt.
        variants.append({"values": {k: values[k] for k in sorted(values)
                                    if axes is None or k in axes}})
    variants.sort(key=lambda row: tuple(row["values"].items()))
    result = {"schema_version": "variant_manifest.v1", "manifest_id": "ue_variants",
              "variants": variants}
    write_json(out_path, result)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dump-dir", "--manifest", type=Path,
                      help="existing Saved/ShaderDebugInfo, platform folder or shader_dump.v1 index")
    mode.add_argument("--ue-engine-root", type=Path, help="UE installation containing Engine/ (cook mode)")
    parser.add_argument("--project-root", type=Path, help="directory containing one .uproject")
    parser.add_argument("--assets", nargs="+", help="seed /Game/... packages to stage and cook")
    parser.add_argument("--stage-dir", type=Path, help="scratch parent with room for an isolated engine copy")
    parser.add_argument("--out-dir", type=Path, help="empty directory for portable dump and manifest")
    parser.add_argument("--emit-capabilities", type=Path, help="write capabilities.v1")
    parser.add_argument("--engine-ini", type=Path)
    parser.add_argument("--platform", help="selected shader target, e.g. PCD3D_SM6 or SF_VULKAN_SM5")
    parser.add_argument("--profile-id")
    parser.add_argument("--raytracing-only", action="store_true",
                        help="scope the capability profile to SM6 ray tracing libraries")
    parser.add_argument("--emit-variants", type=Path, help="write variant_manifest.v1")
    parser.add_argument("--axes", nargs="+", help="select variant axes, separated by spaces or commas")
    args = parser.parse_args(argv)
    try:
        outputs = [contract_output(p) for p in (args.emit_capabilities, args.emit_variants) if p]
        inputs = [io_path(p).resolve() for p in (args.dump_dir, args.engine_ini) if p]
        if args.out_dir:
            inputs.append(io_path(args.out_dir).resolve() / "manifest.json")
        if args.dump_dir and io_path(args.dump_dir).is_dir():
            inputs.append((io_path(args.dump_dir) / "manifest.json").resolve())
        if len(outputs) != len(set(outputs)) or set(outputs).intersection(inputs):
            parser.error("contract output paths must be distinct from inputs and each other")
        for root in (args.ue_engine_root, args.project_root):
            if root and any(p.is_relative_to(io_path(root).resolve()) for p in outputs):
                parser.error("keep contract outputs outside cook inputs")
        if not (args.out_dir or outputs):
            parser.error("supply --out-dir or a contract output")
        if not args.ue_engine_root and (args.project_root or args.assets or args.stage_dir):
            parser.error("cook parameters require --ue-engine-root")
        if not (args.dump_dir or args.ue_engine_root) and (args.out_dir or args.emit_variants):
            parser.error("dump or cook input required")
        if args.emit_capabilities:
            platform = args.platform or (args.dump_dir.name if args.dump_dir else "")
            capabilities = extract_capabilities(args.engine_ini, platform, args.profile_id,
                                                raytracing_only=args.raytracing_only)
        path = args.dump_dir
        if args.ue_engine_root:
            if not (args.project_root and args.assets and args.stage_dir and args.out_dir):
                parser.error("cook mode requires --project-root, --assets, --stage-dir and --out-dir")
            path = cook(args.ue_engine_root, args.project_root, args.assets, args.stage_dir, args.out_dir)
        elif args.out_dir:
            path = export_dump(args.dump_dir, args.out_dir)
        if args.out_dir:
            print(path)
        if args.emit_variants:
            axes = [k for v in args.axes for k in v.split(",")] if args.axes else None
            extract_variant_manifest(path, args.emit_variants, axes)
            print(args.emit_variants)
        if args.emit_capabilities:
            write_json(args.emit_capabilities, capabilities)
            print(args.emit_capabilities)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(2, f"UE extraction failed: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
