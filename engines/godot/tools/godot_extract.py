"""Read a Godot 4 project without starting the editor. Requires Python 3.11+."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import stat


METHOD = "rendering/renderer/rendering_method"
TRANSPARENT = "rendering/viewport/transparent_background"
HDR = "rendering/viewport/hdr_2d"
SIZE = "display/window/size/viewport_"
PRESENTATIONS = ("unknown", "direct_present", "offscreen_unpremultiply",
                 "offscreen_premultiplied")
TRIVIA = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"', re.S)


def physical(path: Path) -> int:
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or (
            getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError(f"Linked project entry {path.name}")
    return info.st_mode


def read_project(root: Path) -> dict:
    """Read relevant scalar ProjectSettings, preserving import and AA settings as data."""
    config = root / "project.godot"
    if not stat.S_ISREG(physical(config)):
        raise ValueError("Expected a physical project.godot")
    section = ""
    settings = {}
    for line in config.read_text(encoding="utf-8-sig").splitlines():
        line = line.partition(";")[0].strip()
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip() + "/"
            continue
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, raw = line.split("=", 1)
        key = section + name.strip()
        if key not in {METHOD, TRANSPARENT, HDR, SIZE + "width", SIZE + "height"} and not (
                key.startswith(("rendering/textures/vram_compression/", "rendering/anti_aliasing/"))):
            continue
        if key in settings:
            raise ValueError(f"Duplicate project setting {key}")
        value = json.loads(raw.strip())
        if type(value) not in (int, float, str, bool):
            raise ValueError(f"Expected scalar value for {key}")
        settings[key] = value
    if settings.get(METHOD) not in ("forward_plus", "mobile", "gl_compatibility"):
        raise ValueError("Missing or unsupported rendering method")
    for key in (TRANSPARENT, HDR):
        if key in settings and type(settings[key]) is not bool:
            raise ValueError(f"Expected a boolean for {key}")
    for key in (SIZE + "width", SIZE + "height"):
        if key in settings and (type(settings[key]) is not int or not 0 < settings[key] <= 0xffffffff):
            raise ValueError(f"Invalid viewport dimension {key}")
    return settings


def extract_capabilities(settings: dict) -> dict:
    renderer = settings[METHOD]
    rd = renderer != "gl_compatibility"
    color = {"renderable": True, "sampleable": True, "blendable": True}
    formats = {"RGBA8_UNORM": color, "RGBA8_UNORM_SRGB": color,
               "D16_UNORM": {"depth_stencil": True}}
    if rd:
        formats.update(RGBA16_FLOAT=color, RGB10A2_UNORM=color, D32_FLOAT={"depth_stencil": True})
    else:
        formats["D24_UNORM_S8_UINT"] = {"depth_stencil": True}
    # Texture import and anti-aliasing preferences do not attest device support.
    return {"schema_version": "capabilities.v1", "profile_id": "godot_" + renderer,
            "backend": "vulkan" if rd else "gles3",
            "supported_stages": ["cs", "ps", "vs"] if rd else ["ps", "vs"],
            "closed_feature_set": False, "closed_format_set": False, "features": {},
            "formats": formats}


def extract_pipeline_state(settings: dict, presentation_path: str = "unknown") -> dict:
    if presentation_path not in PRESENTATIONS:
        raise ValueError("Invalid presentation path")
    renderer = settings[METHOD]
    if renderer == "gl_compatibility":
        if settings.get(HDR):
            raise ValueError("Compatibility does not support HDR 2D")
        fmt = "RGBA8_UNORM"
    elif renderer == "forward_plus" or settings.get(HDR):
        fmt = "RGBA16_FLOAT"
    else:
        fmt = "RGB10A2_UNORM"
    dimensions = {axis: settings[SIZE + axis] for axis in ("width", "height")
                  if SIZE + axis in settings}
    result = {"schema_version": "pipeline_state.v1", "pipeline_id": "godot_" + renderer,
              "host_verified": False, "stage": "ps", "render_targets": [],
              "viewport": {"x": 0, "y": 0, **dimensions}}
    # The attachment schema requires both dimensions. A partial viewport with
    # no attachment keeps the bounds obligation UNKNOWN.
    if len(dimensions) == 2:
        result["render_targets"].append({"slot": 0, "format": fmt, **dimensions})
    if TRANSPARENT in settings:
        result["composition"] = {"transparent_root": settings[TRANSPARENT],
                                 "presentation_path": presentation_path}
    elif presentation_path != "unknown":
        raise ValueError("Explicit presentation requires viewport/transparent_background")
    return result


def shader_files(root: Path):
    pending = [root]
    while pending:
        folder = pending.pop()
        for item in folder.iterdir():
            mode = physical(item)
            if stat.S_ISDIR(mode):
                pending.append(item)
            elif stat.S_ISREG(mode) and item.suffix.lower() in {".glsl", ".gdshader"}:
                yield item


def extract_variant_manifest(root: Path, settings: dict) -> dict:
    variants = []
    for path in sorted(shader_files(root), key=lambda p: p.relative_to(root).as_posix()):
        text = TRIVIA.sub(" ", path.read_text(encoding="utf-8-sig"))
        name = path.relative_to(root).with_suffix("").as_posix()
        values = {"logical_name": name, "renderer": settings[METHOD]}
        if path.suffix.lower() == ".glsl":
            if not re.search(r"(?m)^[ \t]*#\[compute\][ \t]*$", text):
                continue
            stages = {"cs"}
        else:
            modes = set()
            for group in re.findall(r"\brender_mode\s+([^;]+);", text):
                for item in group.split(","):
                    mode = item.strip()
                    if not re.fullmatch(r"[A-Za-z_]\w*", mode, re.ASCII):
                        raise ValueError(f"Invalid render_mode in {name}")
                    modes.add(mode)
            if modes:
                # Multiple simultaneous modes form a single assignment.
                values["render_mode"] = ",".join(sorted(modes))
            functions = re.findall(r"\bvoid\s+(\w+)\s*\(\s*\)\s*\{", text)
            stage_for = {"vertex": "vs", "fragment": "ps", "light": "ps", "sky": "ps"}
            stages = {stage_for[f] for f in functions if f in stage_for}
        # Keep unknown stages unmapped, including custom shaders without an
        # identifiable entry point. Never manufacture an implicit fragment job.
        for stage in sorted(stages) or [None]:
            row = dict(values)
            if stage is not None:
                row["stage"] = stage
            variants.append({"values": row})
    return {"schema_version": "variant_manifest.v1", "manifest_id": "godot_variants",
            "variants": variants}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", "--project-dir", "--project", type=Path, required=True,
                        help="directory containing project.godot")
    parser.add_argument("--capabilities-out", type=Path)
    parser.add_argument("--pipeline-state-out", type=Path)
    parser.add_argument("--variants-out", type=Path)
    parser.add_argument("--presentation-path", choices=PRESENTATIONS, default="unknown")
    args = parser.parse_args(argv)
    try:
        root = args.project_root.resolve(strict=True)
        settings = read_project(root)
        outputs = []
        if args.capabilities_out:
            outputs.append((args.capabilities_out, extract_capabilities(settings)))
        if args.pipeline_state_out:
            outputs.append((args.pipeline_state_out,
                            extract_pipeline_state(settings, args.presentation_path)))
        if args.variants_out:
            outputs.append((args.variants_out, extract_variant_manifest(root, settings)))
        if not outputs:
            parser.error("select at least one contract output")
        paths = {p.resolve() for p, _ in outputs}
        if len(paths) != len(outputs) or any(p == root / "project.godot" or
                                             p.suffix.lower() in {".glsl", ".gdshader"} for p in paths):
            parser.error("contract outputs must be distinct from inputs and each other")
        for path, doc in outputs:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Godot extraction failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
