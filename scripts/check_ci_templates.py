"""Check the two CI templates with PyYAML, including duplicate keys and gate order."""
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]


class UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep=deep)
        if len(node.value) != len(mapping):
            raise ValueError("Duplicate YAML key")
        return mapping


def load(name):
    text = (ROOT / name).read_text(encoding="utf-8")
    doc = yaml.load(text, Loader=UniqueLoader)
    # Hardware neutrality uses an allowlist, so an unfamiliar device label
    # cannot slip past a list of known products. Check comments as well.
    for line in text.splitlines():
        if "#" in line:
            assert (
                line.strip()
                == "# This job runs native GPU tests. Trigger manually on an isolated, freshly provisioned runner."
            ), name
    assert isinstance(doc, dict)
    print(name, "parsed with PyYAML", yaml.__version__)
    return doc


def gate_commands(linux, raw):
    """Canonical commands, before private stdout/stderr capture."""
    py = "python3" if linux else "python"
    exe = "./target/release/shader-verifier" + ("" if linux else ".exe")
    build = "cargo build --locked --release -p shader-verifier"
    yield "cargo fetch --locked"
    yield f"{py} -B scripts/check_rust_policy.py"
    yield "cargo fmt --all -- --check"
    yield "cargo clippy --locked --workspace --all-targets -- -D warnings"
    if linux:
        yield "python3 -m venv .venv"
        yield ".venv/bin/python -m pip install z3-solver bitwuzla cvc5 PyYAML"
        yield ".venv/bin/python -B scripts/check_ci_templates.py"
        yield "mkdir -p .cache"
        yield ("curl --fail --location --retry 3 https://github.com/tlaplus/tlaplus/releases/"
               "download/v1.8.0/tla2tools.jar -o .cache/tla2tools.jar")
        yield "sha256sum --check"
        yield ("cargo test --locked -p sv_ir -p sv_smt -p sv_wgsl_frontend -p sv_spirv_frontend"
               " -p sv_msl_frontend -p sv_gles_frontend -p sv_protocol")
        yield "cargo test --locked -p shader-verifier --test repro_readback_bridge"
    else:
        yield build
        yield f"{py} -B scripts/ci_hygiene.py doctor --exe {exe}"
        yield "cargo test --locked --workspace"
    for directory in ["engines/ue/tools", "engines/godot/tools"] + ([] if linux else ["tools/mcp"]):
        yield f"{py} -B -m unittest discover -s {directory} -v"
    yield "node --test engines/threejs/tools/test_threejs_capture.mjs"
    yield f"{py} -B -m unittest discover -s scripts -v"
    if linux:
        yield build
    yield (f"{exe} verify-pipeline --capabilities examples/pipeline/threejs_webgpu.capabilities.json"
           " --pipeline-state examples/pipeline/pipeline_state.json --wgsl examples/wgsl/fragment.wgsl"
           f" --entry shade --deterministic --receipt-out {raw}/pipeline-receipt.json")
    yield (f"{exe} verify-variants --space examples/variants/space.json --manifest examples/variants/complete.json"
           f" --deterministic --receipt-out {raw}/variants-receipt.json")
    mode = "explicit" if linux else "induction"
    yield (f"{exe} protocol --template cross_thread_shared_state --mode {mode} --deterministic"
           f" --receipt-out {raw}/protocol-receipt.json --sarif-out {raw}/protocol.sarif"
           f" --md-out {raw}/protocol.md")
    if not linux:
        yield (f"{exe} verify-engine --engine godot --dump-dir examples/godot/project --filter compute/reduce"
               f" --dedup auto --job-timeout-ms 30000 --out-dir {raw} --sarif-out {raw}/findings.sarif"
               f" --md-out {raw}/findings.md")


def job_paths(linux, github):
    if github:
        job = "${{ env.SV_CI_RUN }}"
    else:
        job = "gl-${CI_JOB_ID}" if linux else "gl-$env:CI_JOB_ID"
    return f"target/ci/{job}", f"target/ci-public/{job}"


def gates(linux, github):
    py = "python3" if linux else "python"
    profile = "linux" if linux else "windows"
    wrapper = f"{py} -B scripts/ci_hygiene.py"
    raw, public = job_paths(linux, github)
    yield f"{wrapper} init --src {raw}"
    for cmd in gate_commands(linux, raw):
        for token in cmd.split():
            if token.startswith(("examples/", "scripts/")):
                assert (ROOT / token).exists(), token
        if cmd.startswith(wrapper + " doctor "):
            yield cmd
        elif cmd == "sha256sum --check":
            yield ("echo 'b6cd3c359d6b9f5ee8af6699fb8e0e87606cbbff644954fbe79fd8f4b68da6f7"
                   f"  .cache/tla2tools.jar' | {wrapper} run -- {cmd}")
        else:
            yield f"{wrapper} run -- {cmd}"
    yield f"{wrapper} stage --profile {profile} --src {raw} --dst {public}"


def check_jobs(gh, gl, linux):
    # Require an exact ordered plan, including fresh output paths, strict linting,
    # private child output, real exit propagation and success-only publication.
    artifact = "shader-verification-linux" if linux else "shader-verification"
    profile = "linux" if linux else "windows"
    assert gl["stage"] == "verify" and gl["tags"] == [profile, "shader-verifier"]
    assert gl["timeout"] == ("30m" if linux else "1h")
    assert gl["artifacts"] == {
        "when": "on_success", "expire_in": "14 days", "paths": ["target/ci-public/gl-${CI_JOB_ID}/"]
    }
    gl_keys = {"stage", "tags", "timeout", "rules", "script", "artifacts"}
    gh_keys = {"runs-on", "timeout-minutes", "env", "steps"}
    run_id = profile + "-${{ github.run_id }}-${{ github.run_attempt }}"
    expected_env = {"SV_CI_RUN": run_id}
    expected_steps = [{"uses": "actions/checkout@v4", "with": {"persist-credentials": False}}]
    if linux:
        gl_keys.add("variables")
        gh_keys.add("permissions")
        assert gl["rules"] == [{"if": f'$CI_PIPELINE_SOURCE == "{s}"'} for s in ("merge_request_event", "push", "web")]
        tools = {"SV_PYTHON_BIN": ".venv/bin/python", "SV_Z3_BIN": ".venv/bin/z3",
                 "SV_TLA_JAR": ".cache/tla2tools.jar"}
        expected_env.update(tools)
        assert gl["variables"] == tools
        assert gh["permissions"] == {"contents": "read"}
        assert gh["runs-on"] == "ubuntu-latest" and gh["timeout-minutes"] == 30
        expected_steps.extend([
            {"uses": "actions/setup-python@v5", "with": {"python-version": "3.12"}},
            {"uses": "actions/setup-node@v4", "with": {"node-version": "24"}},
            {"uses": "actions/setup-java@v4", "with": {"distribution": "temurin", "java-version": "21"}},
        ])
    else:
        gh_keys.update({"if", "defaults"})
        assert gl["rules"] == [{"if": '$CI_PIPELINE_SOURCE == "web"', "when": "manual"}]
        assert gh["if"] == "github.event_name == 'workflow_dispatch'"
        assert gh["runs-on"] == ["self-hosted", "Windows", "X64", "shader-verifier"]
        assert gh["timeout-minutes"] == 60 and gh["defaults"] == {"run": {"shell": "pwsh"}}
    assert set(gh) == gh_keys and set(gl) == gl_keys
    assert gh["env"] == expected_env
    expected_gl = list(gates(linux, False))
    if not linux:
        expected_gl.append(f"Get-Content -Raw -Encoding utf8 {job_paths(False, False)[1]}/findings.md")
    assert gl["script"] == expected_gl, f"{profile}: unexpected GitLab script or order"
    *checks, stage = gates(linux, True)
    expected_steps.extend({"run": cmd} for cmd in checks)
    expected_steps.append({"name": "Stage sanitized public reports", "id": "stage", "run": stage})
    publish = "success() && steps.stage.outcome == 'success'"
    public = job_paths(linux, True)[1]
    if not linux:
        expected_steps.extend([
            {"name": "Append the verification report", "if": publish,
             "run": f"Get-Content -Raw -Encoding utf8 {public}/findings.md | Add-Content -Encoding utf8 $env:GITHUB_STEP_SUMMARY\n"},
            {"name": "Publish SARIF 2.1.0", "if": publish,
             "uses": "github/codeql-action/upload-sarif@v3",
             "with": {"sarif_file": f"{public}/findings.sarif", "category": "shader-verifier-godot"}},
        ])
    expected_steps.append({
        "name": "Archive sanitized public reports", "if": publish, "uses": "actions/upload-artifact@v4",
        "with": {"name": artifact, "path": public + "/", "if-no-files-found": "error"},
    })
    assert len(gh["steps"]) == len(expected_steps), f"{profile}: unexpected step count"
    for i, (actual, expected) in enumerate(zip(gh["steps"], expected_steps, strict=True)):
        assert actual == expected, f"{profile}: unexpected GitHub step {i + 1}"
    print(artifact, "verified ordered checks, trigger policy and success-only publication")


def check():
    if not __debug__:
        raise RuntimeError("Run the validator without Python optimization")
    github = load(".github/workflows/shader-verify.yml")
    gitlab = load("examples/ci/gitlab-ci.yml")
    assert set(github) == {"name", "on", "permissions", "jobs"}
    assert github["name"] == "Shader verification"
    assert github["on"] == dict.fromkeys(("push", "pull_request", "workflow_dispatch"))
    assert github["permissions"] == {"contents": "read", "actions": "read", "security-events": "write"}
    assert set(github["jobs"]) == {"verify", "verify-linux"}
    assert set(gitlab) == {"stages", "shader-verification", "shader-verification-linux"}
    assert gitlab["stages"] == ["verify"]
    check_jobs(github["jobs"]["verify"], gitlab["shader-verification"], False)
    check_jobs(github["jobs"]["verify-linux"], gitlab["shader-verification-linux"], True)
    print("Hardware-neutral Windows (manual) and Linux templates, sanitized summary and SARIF upload OK")


if __name__ == "__main__":
    check()
