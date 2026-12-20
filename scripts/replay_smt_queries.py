"""Replay exported portable SMT2 files independently on all three solvers."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import shutil
import subprocess


def single_bv_query(text):
    """Recognize a one-shot, pure bit-vector file emitted by the exporter."""
    commands = [line.strip() for line in text.splitlines() if line.lstrip().startswith("(")]
    return ("(set-logic QF_BV)" in commands and commands.count("(check-sat)") == 1
            and not any(line.startswith(("(push", "(pop", "(reset", "(set-option",
                                         "(check-sat-assuming")) for line in commands))


def replay(path, timeout):
    import bitwuzla
    import cvc5

    text = path.read_text(encoding="utf-8")
    result = {}
    z3 = os.environ.get("SV_Z3_BIN") or shutil.which("z3")
    run = subprocess.run([z3, "-smt2", str(path)], timeout=timeout / 1000,
                         check=True, capture_output=True, text=True)
    result["z3"] = run.stdout.strip()
    opts = bitwuzla.Options()
    opts.set(bitwuzla.Option.TIME_LIMIT_PER, timeout)
    tm = bitwuzla.TermManager()
    parser = bitwuzla.Parser(tm, opts)
    parser.parse(text, parse_only=True, parse_file=False)
    result["bitwuzla"] = str(parser.bitwuzla().check_sat())
    solver = cvc5.Solver(cvc5.TermManager())
    solver.setOption("tlimit-per", str(timeout))
    solver.setOption("fp-exp", "true")
    # Eager bit-blasting keeps whole-prefix BV checks tractable. Preserve
    # the exact input, requested time limit and strict three-way check.
    if single_bv_query(text):
        solver.setOption("incremental", "false")
        solver.setOption("bitblast", "eager")
    parser = cvc5.InputParser(solver)
    parser.setStringInput(cvc5.InputLanguage.SMT_LIB_2_6, text, path.name)
    while not (cmd := parser.nextCommand()).isNull():
        if str(cmd).strip() == "(check-sat)":
            result["cvc5"] = str(solver.checkSat())
        else:
            error = cmd.invoke(solver, parser.getSymbolManager())
            if error.strip().startswith("(error"):
                raise RuntimeError(error)
    if len(result) != 3 or not set(result.values()) <= {"sat", "unsat"}:
        raise RuntimeError(result)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("report", type=Path)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--timeout-ms", type=int, default=5000)
    args = cli.parse_args()
    files = sorted(args.directory.rglob("*.smt2"))
    report = dict(total=len(files), failures=0, conflicts=0, results={})
    with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
        jobs = [(p, pool.submit(replay, p, args.timeout_ms)) for p in files]
        for path, job in jobs:
            try:
                row = job.result()
                report["conflicts"] += int(len(set(row.values())) > 1)
            except Exception as exc:
                row = {"error": repr(exc)}
                report["failures"] += 1
            report["results"][str(path)] = row
    args.report.write_text(json.dumps(report), encoding="utf-8")
    if not files or report["failures"] or report["conflicts"]:
        raise SystemExit(f"See replay errors in {args.report}")


if __name__ == "__main__":
    main()
