"""Audit crate roots, Rust production sources and all target dependency trees."""
from pathlib import Path
import json
import re
import subprocess
import tomllib

ROOT = Path(__file__).resolve().parents[1]
TEST_MODULE = re.compile(r"(?m)^#\[cfg\(test\)\]\s*mod \w+\s*\{")
# Match top-level test modules using balanced braces. Ignore embedded shader
# snippets and regular strings when determining the module's closing brace.
TOKEN = re.compile(r"""//[^\n]*|/\*.*?\*/|r(#+)".*?"\1|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])'|[{}]""", re.S)
FORBIDDEN = re.compile(r"\bunsafe\b|\.\s*(?:unwrap|expect)\s*\(|\b(?:panic|unreachable)\s*!\s*[\[({]")


def production(text):
    result = text
    for start in reversed(list(TEST_MODULE.finditer(text))):
        depth = 1
        for token in TOKEN.finditer(text, start.end()):
            depth += (token[0] == "{") - (token[0] == "}")
            if not depth:
                result = result[:start.start()] + result[token.end():]
                break
        if depth:
            raise ValueError("cannot determine end of test module")
    return result


def cargo(*args):
    return subprocess.check_output(["cargo", *args, "--locked", "--offline"],
                                   cwd=ROOT, encoding="utf-8")


def main():
    data = json.loads(cargo("metadata", "--no-deps", "--format-version", "1"))
    roots = [Path(t["src_path"]) for p in data["packages"] for t in p["targets"]
             if t["kind"] in (["lib"], ["bin"])]
    if not len(roots) == len(data["workspace_members"]) == 13:
        raise SystemExit("expected 13 crate roots")
    for root in roots:
        if not root.read_text(encoding="utf-8").startswith("#![forbid(unsafe_code)]"):
            raise SystemExit(f"missing crate prohibition in {root}")
    print(f"crate roots: {len(roots)}/13 forbid(unsafe_code)")
    files = sorted({p for root in roots for p in root.parent.rglob("*.rs")})
    for path in files:
        code = production(path.read_text(encoding="utf-8"))
        if hit := FORBIDDEN.search(code):
            raise SystemExit(f"{path} contains prohibited Rust: {hit[0]}")
    print(f"production Rust: {len(files)} files, 0 unsafe / unwrap / expect / panic! / unreachable!")
    tree = cargo("tree", "--workspace", "--target", "all", "--edges", "all",
                 "--prefix", "none", "--format", "{p}")
    names = {line.split()[0] for line in tree.splitlines() if line.strip()}
    locked = tomllib.loads((ROOT / "Cargo.lock").read_text(encoding="utf-8"))
    names.update(p["name"] for p in locked["package"])
    if bad := sorted(k for k in names if k.endswith("-sys") or k == "tokio"):
        raise SystemExit(f"prohibited dependencies: {bad}")
    print("Cargo.lock + cargo tree --workspace --target all --edges all: 0 *-sys / 0 tokio")


if __name__ == "__main__":
    main()
