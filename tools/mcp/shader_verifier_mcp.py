"""Local Shader Verifier MCP server. UTF-8 JSON-RPC, one message per line."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
VERSION = "0.1.0"
CLI = ROOT / "target/release" / ("shader-verifier.exe" if os.name == "nt" else "shader-verifier")
if not (ROOT / "Cargo.toml").exists():
    CLI = ROOT / CLI.name
elif os.environ.get("SV_CLI_BIN"):
    CLI = Path(os.environ["SV_CLI_BIN"]).resolve()
VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
MAX_LINE = 1 << 20
MAX_REPORT = 64 << 20
PROTOCOL_TEMPLATES = ["async_queue_timeline_semaphore", "cross_thread_shared_state",
                      "parallel_encoding_retirement", "render_graph_aliasing_barrier",
                      "session_resource_conservation", "ue_mesh_draw_commands",
                      "ue_pso_precache", "ue_rdg_texture_extraction",
                      "ue_render_resource_fence", "ue_texture_readback"]
ENGINES = ["ue", "godot", "threejs", "unity", "generic"]


def string(description, choices=None):
    schema = {"type": "string", "minLength": 1, "maxLength": 1024, "description": description}
    if choices:
        schema["enum"] = choices
    return schema


def many(description):
    return {"description": description, "oneOf": [
        string(description),
        {"type": "array", "minItems": 1, "maxItems": 32, "items": string(description)},
    ]}


def number(description, low, high):
    return {"type": "integer", "minimum": low, "maximum": high, "description": description}


def tool(name, description, props, *required):
    return {"name": name, "description": description, "inputSchema": {
        "type": "object", "properties": props, "required": list(required),
        "additionalProperties": False}}


PIPELINE_INPUTS = {
    "capabilities": string("Device capabilities.v1 JSON"),
    "pipeline_state": string("Attachment and draw state pipeline_state.v1 JSON"),
}
ENGINE_OPTIONS = {
    "engine": string("Registered adapter", ENGINES),
    "dedup": string("Deduplication policy", ["auto", "hash", "bytecode", "off"]),
    "filter": many("Logical name or relative path glob. Multiple filters are alternatives."),
    "max_jobs": number("Cap selected entries", 1, 4096),
    "jobs": number("Concurrent workers", 1, 8),
    "job_timeout_ms": number("Hard per-entry deadline in ms", 1, 600000),
    "profile": string("Engine profile JSON without tool path overrides"),
    "contract": many("Domain contract JSON paths"),
    "export": {**string("One DXR library export"), "pattern": "^[A-Za-z_][A-Za-z0-9_]*$"},
    "engine_root": string("UE installation root for shader includes"),
    "ue_prelude": string("Local .hlsli or .ush header for UE sources with includes"),
    "virtual_mount": many("UE virtual /Prefix/=directory mappings"),
    "extra_define": many("UE macro NAME or NAME=value"),
    "extra_include": many("UE include directories"),
    "dxc_only": {"type": "boolean", "description": "Only explicit UE DXC commands"},
    "sarif_out": string("New .sarif path under the configured output root"),
    "md_out": string("New .md path under the configured output root"),
}
TOOLS = [
    {**tool("shader_verifier_doctor", "Probe local tools and return doctor.v1.", {}),
     "annotations": {"readOnlyHint": True}},
    tool("list_engines", "List the adapters and presets in the local release.", {}),
    {**tool("list_protocol_templates", "List embedded protocol templates and default bounds.", {}),
     "annotations": {"readOnlyHint": True}},
    {**tool("verify_protocol", "Verify one rendering template or protocol_ir.v1 JSON model. "
            "Returns the receipt inline. Optional reports require new output paths.", {
                "template": string("Built-in rendering protocol", PROTOCOL_TEMPLATES),
                "model": string("Existing protocol_ir.v1 JSON"),
                "mode": string("Verification mode", ["explicit", "bmc", "induction", "c3", "liveness"]),
                "const_overrides": {"type": "array", "maxItems": 64, "items": {
                    **string("NAME=VALUE"), "pattern": "^[A-Za-z_][A-Za-z0-9_]*=[0-9]+$"}},
                "bmc_depth": number("BMC prefix depth", 1, 64),
                "check_deadlock": {"type": "boolean"},
                "sarif_out": ENGINE_OPTIONS["sarif_out"], "md_out": ENGINE_OPTIONS["md_out"],
                "timeout_ms": number("Solver timeout in ms", 1, 600000),
            }), "annotations": {"readOnlyHint": True}},
    tool("verify_wgsl", "Check WGSL safety or compare the same entry in two files.", {
        **PIPELINE_INPUTS,
        "wgsl": string("Source .wgsl"), "compare_wgsl": string("Candidate .wgsl"),
        "entry": string("WGSL entry point"), "contract": string("Domain contract JSON"),
        "timeout_ms": number("Solver timeout in ms", 1, 600000)
    }, "wgsl"),
    tool("verify_engine_dump", "Verify a dump directory or shader_dump.v1 manifest.",
         {**ENGINE_OPTIONS, **PIPELINE_INPUTS, "dump_dir": string("Directory or manifest JSON")},
         "engine", "dump_dir"),
    {**tool("verify_pipeline", "Check device or pipeline contracts against at most one shader. "
            "Returns the receipt inline. Optional reports require new output paths.", {
                **PIPELINE_INPUTS, "dxil": string("DXIL binary .dxil"),
                "wgsl": string("Source .wgsl"), "spv": string("SPIR-V binary .spv"),
                "entry": string("Shader entry point"), "export": ENGINE_OPTIONS["export"],
                "sarif_out": ENGINE_OPTIONS["sarif_out"], "md_out": ENGINE_OPTIONS["md_out"],
                "timeout_ms": number("Solver timeout in ms", 1, 600000),
            }), "annotations": {"readOnlyHint": True}},
    {**tool("verify_variants", "Check reachable variant coverage from a manifest or engine dump. "
            "Returns the receipt inline. Optional reports require new output paths.", {
                "space": string("Finite variant_space.v1 JSON"),
                "manifest": string("variant_manifest.v1 or shader_dump.v1 JSON"),
                "engine": ENGINE_OPTIONS["engine"], "dump_dir": string("Dump directory"),
                "max_missing": number("Missing assignments to report", 1, 64),
                "max_dead": number("Dead assignments to report", 1, 64),
                "fail_on_dead_variants": {"type": "boolean"},
                "sarif_out": ENGINE_OPTIONS["sarif_out"], "md_out": ENGINE_OPTIONS["md_out"],
                "timeout_ms": number("Solver timeout in ms", 1, 600000),
            }, "space"), "annotations": {"readOnlyHint": True}},
    tool("compare_engine_dumps", "Compare matching shader entries in two revisions.",
         {**ENGINE_OPTIONS, "old_dump": string("Reference dump"), "new_dump": string("Candidate dump"),
          "old_engine_root": string("Old UE installation for shader includes"),
          "new_engine_root": string("New UE installation for shader includes"),
          "cbv_mode": string("CBV alignment policy", ["raw", "reflected"]),
          "nan_rule": string("NaN comparison", ["canonical_equal", "disallow_nan"]),
          "inf_rule": string("Infinity comparison", ["exact_sign", "disallow_inf"])},
         "engine", "old_dump", "new_dump"),
    tool("summarize_sarif", "Group SARIF 2.1.0 findings by level and rule, with locations.",
         {"sarif": string("Existing .sarif file"), "limit": number("Maximum returned details", 1, 100)},
         "sarif"),
    {**tool("contract_template",
            "Reflect a DXIL binary and return a non-authoritative host_requirements.v1 inventory and unfilled contract template.",
            {"dxil": string("Existing .dxil binary"), "contract": string("Optional existing domain contract JSON")},
            "dxil"),
     "annotations": {"readOnlyHint": True}},
    {**tool("validate_contract", "Validate domain layers, witnesses and optional DXIL bindings.", {
        "contract": ENGINE_OPTIONS["contract"], "dxil": string("Optional DXIL binary .dxil"),
        "export": ENGINE_OPTIONS["export"], "profile": ENGINE_OPTIONS["profile"],
        "timeout_ms": number("Solver timeout in ms", 1, 600000),
    }, "contract"), "annotations": {"readOnlyHint": True}},
]
SCHEMAS = {t["name"]: t["inputSchema"] for t in TOOLS}
SCHEMAS["validate_contract"]["dependentRequired"] = {"export": ["dxil"]}
SCHEMAS["verify_protocol"]["oneOf"] = [{"required": ["template"]}, {"required": ["model"]}]
SCHEMAS["verify_variants"]["oneOf"] = [
    {"required": ["manifest"], "not": {"anyOf": [{"required": ["engine"]}, {"required": ["dump_dir"]}]}},
    {"required": ["engine", "dump_dir"], "not": {"required": ["manifest"]}},
]


def validate(name, args):
    schema = SCHEMAS[name]
    props = schema["properties"]
    if not isinstance(args, dict) or set(args) - props.keys() or set(schema["required"]) - args.keys():
        raise ValueError("Missing or unknown tool argument")
    for key, val in args.items():
        spec = props[key]
        if "oneOf" in spec:
            spec, array = spec["oneOf"]
            if isinstance(val, list) and not 1 <= len(val) <= array["maxItems"]:
                raise ValueError(key)
        elif spec["type"] == "array":
            if not isinstance(val, list) or len(val) > spec["maxItems"]:
                raise ValueError(key)
            spec = spec["items"]
        elif isinstance(val, list):
            raise ValueError(key)
        for item in val if isinstance(val, list) else [val]:
            if spec["type"] == "integer":
                ok = type(item) is int and spec["minimum"] <= item <= spec["maximum"]
            elif spec["type"] == "boolean":
                ok = type(item) is bool
            else:
                ok = (isinstance(item, str) and 0 < len(item) <= spec["maxLength"]
                      and item.isprintable() and item == item.strip() and not item.startswith("-")
                      and ("pattern" not in spec or re.fullmatch(spec["pattern"], item))
                      and ("enum" not in spec or item in spec["enum"]))
            if not ok:
                raise ValueError(f"Invalid {key}")


def reject_constant(value):
    raise ValueError(f"Invalid JSON number {value}")


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


def parse(data):
    return json.loads(data.decode("utf-8"), parse_constant=reject_constant, object_pairs_hook=unique_object)


def read_object(path, limit=MAX_REPORT):
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("JSON document exceeds configured limit")
    doc = parse(data)
    if not isinstance(doc, dict):
        raise ValueError("Expected a JSON object")
    return doc


def resolve_path(value, roots):
    if not isinstance(value, str) or not value or not value.isprintable() or value.startswith(("-", "\\", "//")):
        raise ValueError("Invalid path")
    path = Path(value)
    if path.drive and (not path.is_absolute() or len(path.drive) != 2):
        raise ValueError("Invalid drive")
    for part in path.parts:
        if part == path.anchor:
            continue
        if (part in ("..", ".git") or part.endswith((" ", ".")) or re.search(r'[<>:"|?*]', part)
                or re.fullmatch(r"(?i)(con|prn|aux|nul|com\d|lpt\d)(\..*)?", part)):
            raise ValueError("Unsafe path component")
    absolute = ROOT / path
    # Check lexical containment before touching the filesystem and resolve
    # again to reject links, junctions and Windows device/volume aliases.
    if not any(absolute.is_relative_to(r) for r in roots):
        raise ValueError("Path outside allowed roots")
    for parent in [*reversed(absolute.parents), absolute]:
        try:
            info = parent.lstat()
        except FileNotFoundError:
            break
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError("Links and junctions are not allowed")
    resolved = absolute.resolve()
    if not any(resolved.is_relative_to(r) for r in roots) or ".git" in map(str.lower, resolved.parts):
        raise ValueError("Path escapes allowed roots")
    return resolved


def summarize(path, limit):
    doc = read_object(path)
    if doc.get("version") != "2.1.0" or not isinstance(doc.get("runs"), list):
        raise ValueError("Expected SARIF 2.1.0 runs")
    levels = Counter()
    rules = Counter()
    findings = []
    for run in doc["runs"]:
        driver = run["tool"]["driver"]
        if not isinstance(driver.get("name"), str) or not isinstance(run.get("results", []), list):
            raise ValueError("Invalid SARIF run")
        defaults = {r["id"]: r.get("defaultConfiguration", {}).get("level", "warning")
                    for r in driver.get("rules", [])}
        for row in run.get("results", []):
            rule = row.get("ruleId", "(unclassified)")
            level = row.get("level", defaults.get(rule, "warning"))
            message = row["message"]
            text = message.get("text", message.get("markdown", message.get("id")))
            if level not in ("error", "warning", "note", "none") or not isinstance(text, str):
                raise ValueError("Invalid SARIF result")
            if not isinstance(rule, str) or len(rule) > 512:
                raise ValueError("Invalid SARIF rule")
            levels[level] += 1
            rules[rule] += 1
            if len(findings) < limit:
                loc = (row.get("locations") or [{}])[0].get("physicalLocation", {})
                uri = loc.get("artifactLocation", {}).get("uri")
                line = loc.get("region", {}).get("startLine")
                if ((uri is not None and not isinstance(uri, str))
                        or (line is not None and (type(line) is not int or line <= 0))):
                    raise ValueError("Invalid SARIF location")
                findings.append({"rule": rule, "level": level, "message": text[:500],
                                 "uri": uri[:1024] if uri else None, "line": line})
    return {"version": doc["version"], "runs": len(doc["runs"]), "total": levels.total(),
            "violations": levels["error"], "warnings": levels["warning"], "levels": dict(levels),
            "rules": dict(rules.most_common(100)), "findings": findings, "truncated": levels.total() > limit}


def terminate_tree(process):
    if os.name == "nt":
        try:
            subprocess.run([str(Path(os.environ["SystemRoot"]) / "System32/taskkill.exe"),
                            "/PID", str(process.pid), "/T", "/F"], stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5, check=False)
        finally:
            process.kill()
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.wait(timeout=5)


def run_cli(argv, timeout, folder):
    # Use a file so verbose children cannot fill a pipe or corrupt JSON-RPC.
    env = dict(os.environ, TMP=str(folder), TEMP=str(folder), TMPDIR=str(folder),
               SV_DISABLE_ENGINE_TOOLS="1")
    with tempfile.TemporaryFile(dir=folder) as log:
        with subprocess.Popen([str(CLI), *map(str, argv)], shell=False, cwd=ROOT, env=env,
                              stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                              start_new_session=os.name != "nt") as child:
            try:
                code = child.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                terminate_tree(child)
                raise TimeoutError("Release process deadline exceeded") from None
        log.seek(0)
        limit = MAX_LINE if argv[0] in ("doctor", "contract-template") else 8192
        return code, log.read(limit).decode("utf-8", "replace").strip()


class Server:
    def __init__(self, roots, output, timeout):
        self.roots = [ROOT, *roots]
        self.output = output
        self.timeout = timeout
        self.version = None
        self.ready = False

    def source(self, value, kind):
        path = resolve_path(value, self.roots)
        if kind in ("dump", "dir") and path.is_dir():
            return path
        if kind == "dump":
            kind = ".json"
        if not path.is_file() or path.suffix.lower() != kind:
            raise ValueError(f"Expected an existing {kind} input")
        return path

    def destination(self, value, suffix):
        path = resolve_path(value, [self.output])
        if path.suffix.lower() != suffix or path.exists():
            raise ValueError(f"Expected a new {suffix} output")
        return path

    def mount(self, prefix, directory):
        if not re.fullmatch(r"/(?:[A-Za-z_0-9.-]+/)+", prefix) or any(
                part in (".", "..") for part in prefix.split("/")):
            raise ValueError("Invalid virtual mount prefix")
        return f"{prefix}={self.source(directory, 'dir')}"

    @staticmethod
    def define(value):
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z_]\w*(?:=[A-Za-z0-9_.+-]+)?", value, re.ASCII):
            raise ValueError("Invalid macro")
        return value

    def profile(self, value):
        path = self.source(value, ".json")
        config = read_object(path, MAX_LINE)
        if config.get("tool_paths", {}) != {}:
            raise ValueError("Tool paths cannot be set by a caller")
        for prefix, directory in config.get("virtual_mounts", {}).items():
            self.mount(prefix, directory)
        for directory in config.get("extra_includes", []):
            self.source(directory, "dir")
        for value in config.get("extra_defines", []):
            self.define(value)
        return path

    def engine_options(self, args):
        ue_only = {"ue_prelude", "virtual_mount", "extra_define", "extra_include", "engine_root", "dxc_only",
                   "old_engine_root", "new_engine_root"}
        if args["engine"] != "ue" and ue_only.intersection(args):
            raise ValueError("UE-specific options require engine=ue")
        if args.get("cbv_mode") == "reflected" and args["engine"] != "ue":
            raise ValueError("Reflected alignment requires UE")
        if "export" in args and args["engine"] not in ("ue", "generic", "unity"):
            raise ValueError("Export requires a DXIL library")
        argv = ["--engine", args["engine"], "--job-timeout-ms", args.get("job_timeout_ms", 30000)]
        for key in ("dedup", "jobs", "max_jobs", "filter", "contract", "profile", "engine_root",
                    "ue_prelude", "virtual_mount", "extra_define", "extra_include", "nan_rule", "inf_rule",
                    "old_engine_root", "new_engine_root", "cbv_mode", "export"):
            values = args.get(key, [])
            for value in values if isinstance(values, list) else [values]:
                if key == "profile":
                    value = self.profile(value)
                elif key == "contract":
                    value = self.source(value, ".json")
                elif key in ("engine_root", "old_engine_root", "new_engine_root"):
                    value = self.source(value, "dir")
                    self.source(str(value / "Engine/Shaders"), "dir")
                elif key == "ue_prelude":
                    suffix = Path(value).suffix.lower()
                    if suffix not in (".hlsli", ".ush"):
                        raise ValueError("Expected a UE prelude header (.hlsli or .ush)")
                    value = self.source(value, suffix)
                elif key == "extra_include":
                    value = self.source(value, "dir")
                elif key == "virtual_mount":
                    prefix, _, directory = value.partition("=")
                    value = self.mount(prefix, directory)
                elif key == "extra_define":
                    value = self.define(value)
                elif key == "filter" and re.search(r'[;&|<>\x60"$]', value):
                    raise ValueError("Invalid filter")
                argv.extend(["--" + key.replace("_", "-"), value])
        if args.get("dxc_only"):
            argv.append("--dxc-only")
        return argv

    def pipeline_inputs(self, args):
        argv = []
        for key in PIPELINE_INPUTS:
            if key in args:
                argv.extend(["--" + key.replace("_", "-"), self.source(args[key], ".json")])
        return argv

    def validate_contract(self, args):
        cmd = ["validate-contract"]
        layers = args["contract"]
        for layer in layers if isinstance(layers, list) else [layers]:
            cmd.extend(["--contract", self.source(layer, ".json")])
        if "dxil" in args:
            cmd.extend(["--dxil", self.source(args["dxil"], ".dxil")])
        if "export" in args:
            if "dxil" not in args:
                raise ValueError("Export requires DXIL")
            cmd.extend(["--export", args["export"]])
        if "profile" in args:
            cmd.extend(["--profile", self.profile(args["profile"])])
        if "timeout_ms" in args:
            cmd.extend(["--timeout-ms", args["timeout_ms"]])
        # Keep large binding inventories separate from the bounded diagnostic log.
        with tempfile.TemporaryDirectory(dir=self.output) as temp:
            folder = Path(temp)
            report = folder / "validation.json"
            code, out = run_cli([*cmd, "--out", report], self.timeout, folder)
            if not report.is_file():
                return {"exit_code": code, "error": out or "Missing contract validation report"}
            data = read_object(report)
        if data.get("schema_version") != "contract_validation.v1" or code not in (0, 2, 3):
            return {"exit_code": code, "error": "Invalid contract validation report"}
        return {**data, "exit_code": code}

    def verify_pipeline(self, args):
        cmd = ["verify-pipeline", *self.pipeline_inputs(args)]
        shaders = [key for key in ("dxil", "wgsl", "spv") if key in args]
        if len(cmd) == 1 or len(shaders) > 1:
            raise ValueError("Supply at least one pipeline contract and at most one shader")
        for key in shaders:
            cmd.extend(["--" + key, self.source(args[key], "." + key)])
        if "entry" in args and (not shaders or "export" in args
                                or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", args["entry"])):
            raise ValueError("Invalid entry")
        if "export" in args and "dxil" not in args:
            raise ValueError("Export requires DXIL")
        for key in ("entry", "export", "timeout_ms"):
            if key in args:
                cmd.extend(["--" + key.replace("_", "-"), args[key]])
        return self.inline_receipt(cmd, args)

    def verify_variants(self, args):
        cmd = ["verify-variants", "--space", self.source(args["space"], ".json")]
        source = args.keys() & {"manifest", "engine", "dump_dir"}
        if source == {"manifest"}:
            cmd.extend(["--manifest", self.source(args["manifest"], ".json")])
        elif source == {"engine", "dump_dir"}:
            cmd.extend(["--engine", args["engine"], "--dump-dir", self.source(args["dump_dir"], "dir")])
        else:
            raise ValueError("Supply either manifest or both engine and dump_dir")
        for key in ("max_missing", "max_dead", "timeout_ms"):
            if key in args:
                cmd.extend(["--" + key.replace("_", "-"), args[key]])
        if args.get("fail_on_dead_variants"):
            cmd.append("--fail-on-dead-variants")
        return self.inline_receipt(cmd, args)

    def verify_protocol(self, args):
        if ("template" in args) == ("model" in args):
            raise ValueError("Supply exactly one protocol template or model")
        cmd = ["protocol"]
        if "template" in args:
            cmd.extend(["--template", args["template"]])
        else:
            model = self.source(args["model"], ".json")
            cmd.extend(["--model", model])
            if args.get("mode") == "liveness":
                # A model may only select installed companion files by basename.
                live = read_object(model)["liveness"]
                for key, ext in (("tla_module", ".tla"), ("tla_config", ".cfg")):
                    value = live[key]
                    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*" + re.escape(ext), value):
                        raise ValueError("Invalid liveness companion name")
                    self.source("protocols/tla/" + value, ext)
        seen = set()
        for override in args.get("const_overrides", []):
            name, value = override.split("=")
            if name in seen or int(value) >= 1 << 64:
                raise ValueError("Duplicate or out-of-range protocol override")
            seen.add(name)
            cmd.extend(["--const", override])
        for key in ("mode", "bmc_depth", "timeout_ms"):
            if key in args:
                cmd.extend(["--" + key.replace("_", "-"), args[key]])
        if args.get("check_deadlock"):
            cmd.append("--check-deadlock")
        return self.inline_receipt(cmd, args)

    def inline_receipt(self, cmd, args):
        outputs = {}
        for key, ext, label in (("sarif_out", ".sarif", "sarif"), ("md_out", ".md", "markdown")):
            if key in args:
                path = self.destination(args[key], ext)
                cmd.extend(["--" + key.replace("_", "-"), path])
                outputs[label] = str(path)
        with tempfile.TemporaryDirectory(dir=self.output) as temp:
            folder = Path(temp)
            report = folder / "receipt.json"
            if cmd[0] == "protocol" and args.get("mode") == "liveness":
                cmd.extend(["--tlc-work-dir", folder / "tlc"])
            code, output = run_cli([*cmd, "--receipt-out", report], self.timeout, folder)
            if not report.is_file():
                return {"exit_code": code, "error": output or "Missing evidence receipt"}
            doc = read_object(report)
        checks = (Counter(ob["status"] for ob in doc["smt_obligations"]) if cmd[0] == "protocol"
                  else Counter(ob["verdict"] for ob in doc["obligations"]))
        return {"exit_code": code, "verdict": doc["verdict"], "receipt": doc, "checks": checks,
                **{key: path for key, path in outputs.items() if Path(path).is_file()}}

    def execute(self, name, args):
        validate(name, args)
        if name == "list_protocol_templates":
            with tempfile.TemporaryDirectory(dir=self.output) as temp:
                code, output = run_cli(["list-protocol-templates", "--json"], self.timeout, Path(temp))
            if code:
                return {"exit_code": code, "error": output or "Cannot list protocol templates"}
            templates = parse(output.encode("utf-8"))
            if not isinstance(templates, list) or [t["name"] for t in templates] != PROTOCOL_TEMPLATES:
                return {"exit_code": code, "error": "Protocol registry differs from the tool schema"}
            return {"exit_code": code, "templates": templates}
        if name == "verify_protocol":
            return self.verify_protocol(args)
        if name == "verify_pipeline":
            return self.verify_pipeline(args)
        if name == "validate_contract":
            return self.validate_contract(args)
        if name == "verify_variants":
            return self.verify_variants(args)
        if name == "summarize_sarif":
            return summarize(self.source(args["sarif"], ".sarif"), args.get("limit", 20))
        if name == "contract_template":
            cmd = ["contract-template", "--dxil", self.source(args["dxil"], ".dxil")]
            if "contract" in args:
                cmd.extend(["--contracts", self.source(args["contract"], ".json")])
            with tempfile.TemporaryDirectory(dir=self.output) as temp:
                code, out = run_cli(cmd, self.timeout, Path(temp))
            if code != 0:
                return {"error": out or "DXIL reflection failed", "exit_code": code}
            data = parse(out.encode("utf-8"))
            if not isinstance(data, dict) or data.get("schema_version") != "host_requirements.v1":
                return {"error": "Invalid host_requirements report", "exit_code": code}
            return {**data, "exit_code": code}
        if name == "shader_verifier_doctor":
            with tempfile.TemporaryDirectory(dir=self.output) as temp:
                code, out = run_cli(["doctor", "--json"], self.timeout, Path(temp))
            data = parse(out.encode("utf-8"))
            if not isinstance(data, dict) or data.get("schema_version") != "doctor.v1":
                return {"error": "Invalid doctor report", "exit_code": code}
            return {**data, "exit_code": code}
        if name == "list_engines":
            with tempfile.TemporaryDirectory(dir=self.output) as temp:
                code, out = run_cli(["list-engines"], self.timeout, Path(temp))
            return {"exit_code": code, "engines": [line.split("\t")[0] for line in out.splitlines()],
                    "output": out}
        if name == "verify_wgsl":
            cmd = ["verify-wgsl", "--wgsl", self.source(args["wgsl"], ".wgsl"), *self.pipeline_inputs(args)]
            if "compare_wgsl" in args:
                cmd.extend(["--compare-wgsl", self.source(args["compare_wgsl"], ".wgsl")])
            if "contract" in args:
                cmd.extend(["--contracts", self.source(args["contract"], ".json")])
            if "entry" in args:
                if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", args["entry"]):
                    raise ValueError("Invalid entry")
                cmd.extend(["--entry", args["entry"]])
            if "timeout_ms" in args:
                cmd.extend(["--timeout-ms", args["timeout_ms"]])
            folder = Path(tempfile.mkdtemp(prefix="wgsl-", dir=self.output))
            report = folder / "receipt.json"
            cmd.extend(["--receipt-out", report])
            paths = {"receipt": str(report)}
        else:
            if name == "verify_engine_dump":
                cmd = ["verify-engine", "--dump-dir", self.source(args["dump_dir"], "dump")]
                cmd.extend(self.pipeline_inputs(args))
            else:
                cmd = ["compare-engine", "--old-dump", self.source(args["old_dump"], "dump"),
                       "--new-dump", self.source(args["new_dump"], "dump")]
            cmd.extend(self.engine_options(args))
            files = {k: self.destination(args[k], ext) for k, ext in
                     [("sarif_out", ".sarif"), ("md_out", ".md")] if k in args}
            folder = Path(tempfile.mkdtemp(prefix="engine-", dir=self.output))
            report = folder / "summary.json"
            sarif = files.get("sarif_out", folder / "findings.sarif")
            markdown = files.get("md_out", folder / "findings.md")
            for path in (sarif, markdown):
                path.parent.mkdir(parents=True, exist_ok=True)
            cmd.extend(["--out-dir", folder, "--summary-out", report,
                        "--sarif-out", sarif, "--md-out", markdown])
            paths = {"summary": str(report), "sarif": str(sarif), "markdown": str(markdown)}
        cmd.extend(["--export-smt-dir", folder / "queries"])
        code, output = run_cli(cmd, self.timeout, folder)
        data = {"exit_code": code, "directory": str(folder), "output": output,
                **{key: path for key, path in paths.items() if Path(path).is_file()}}
        if report.is_file():
            doc = read_object(report)
            if name == "verify_wgsl":
                data.update(verdict=doc["verdict"], checks=Counter(
                    ob["verdict"] for ob in doc["obligations"]))
            else:
                data.update(total=doc["total_entries"], unique=doc["unique_verified"],
                            deduplicated=doc["deduplicated"], verdicts=Counter(
                                job.get("verdict", "ERROR") for job in doc["jobs"]))
        else:
            data["error"] = "Verifier did not produce a report"
        return data

    def dispatch(self, request):
        if not isinstance(request, dict):
            return error(None, -32600, "Invalid request")
        method = request.get("method")
        req_id = request.get("id")
        if (request.get("jsonrpc") != "2.0" or not isinstance(method, str)
                or ("id" in request and type(req_id) not in (str, int))):
            return error(None, -32600, "Invalid request")
        params = request.get("params", {})
        if "id" not in request:
            if method == "notifications/initialized" and self.version and isinstance(params, dict):
                self.ready = True
            return None
        if not isinstance(params, dict):
            return error(req_id, -32602, "Expected named parameters")
        if method == "initialize":
            if self.version:
                return error(req_id, -32600, "Already initialized")
            version = params.get("protocolVersion")
            client = params.get("clientInfo")
            if (not isinstance(version, str) or not isinstance(params.get("capabilities"), dict)
                    or not isinstance(client, dict)
                    or any(not isinstance(client.get(k), str) for k in ("name", "version"))):
                return error(req_id, -32602, "Expected protocolVersion, capabilities and clientInfo")
            self.version = version if version in VERSIONS else VERSIONS[0]
            result = {"protocolVersion": self.version, "capabilities": {"tools": {"listChanged": False}},
                      "serverInfo": {"name": "shader-verifier", "version": VERSION}}
        elif method == "ping":
            result = {}
        elif not self.ready:
            return error(req_id, -32002, "Initialization incomplete")
        elif method == "tools/list":
            result = {"tools": TOOLS}
        elif method == "tools/call":
            name = params.get("name")
            if not isinstance(name, str) or name not in SCHEMAS:
                return error(req_id, -32602, "Unknown tool")
            try:
                data = self.execute(name, params.get("arguments", {}))
            except (ValueError, KeyError, AttributeError, TypeError, IndexError, RecursionError) as exc:
                return error(req_id, -32602, str(exc)[:300])
            except (OSError, subprocess.SubprocessError) as exc:
                data = {"error": str(exc)[:500]}
            # A counterexample or an inconclusive verdict is a successful tool
            # call. The verifier's own exit status is always reported separately.
            result = {"content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}],
                      "isError": "error" in data or data.get("exit_code", 0) not in (0, 1, 2)}
            if self.version in VERSIONS[:2]:
                result["structuredContent"] = data
        else:
            return error(req_id, -32601, "Method not found")
        return {"jsonrpc": "2.0", "id": req_id, "result": result}


def error(req_id, code, message):
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def serve(server):
    stream = sys.stdin.buffer
    while line := stream.readline(MAX_LINE + 1):
        try:
            if len(line) > MAX_LINE:
                while line and not line.endswith(b"\n"):
                    line = stream.readline(MAX_LINE + 1)
                raise ValueError("Frame too large")
            reply = server.dispatch(parse(line))
        except (ValueError, RecursionError):
            reply = error(None, -32700, "Parse error")
        if reply is not None:
            print(json.dumps(reply, ensure_ascii=True, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--read-root", action="append", type=Path, default=[])
    parser.add_argument("--output-root", default="target/mcp")
    parser.add_argument("--timeout", type=int, default=120, help="Process tree deadline, in seconds")
    options = parser.parse_args()
    if not 1 <= options.timeout <= 3600 or any(not path.is_dir() for path in options.read_root):
        parser.error("Use existing read roots and a timeout of 1..3600 seconds")
    output = resolve_path(options.output_root, [ROOT / "target"])
    output.mkdir(parents=True, exist_ok=True)
    serve(Server([p.resolve(strict=True) for p in options.read_root], output, options.timeout))


if __name__ == "__main__":
    main()
