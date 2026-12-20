# Standalone External Python IR Plugin Demo

Demonstrates the process-level external IR plugin protocol (`core_ssa_ir.v1` + `domain_contract.v1` -> `shader-verifier.exe verify-ir` -> `evidence_receipt.v1`) using only the Python standard library.

## Controls Verified by `run_demo.py`
1. **a1_proven**: Safe shared-memory compute kernel under `host_verified=true` contract + `canonical_witness` -> `PROVEN` (exit `0`).
2. **a2_conditional_proven**: Equivalent Pass 4 pair (`x + x` vs `2.0 * x`) under `host_verified=false` contract + `canonical_witness` -> `CONDITIONAL_PROVEN` (exit `0`).
3. **b1_oob_violation & b2_equiv_violation**: Out-of-bounds workgroup store (`tid=63, max_valid=62`, `demo_kernel.dsl:42`) and mutated pixel output (`demo_equiv.dsl:88`) -> `VIOLATION` (exit `1`) with counterexample & source line provenance.
4. **c_opaque_unknown**: `opaque` unmodeled instruction -> fail-closed `UNKNOWN` (exit `2`).
5. **d_contradictory_rejected**: Mutually contradictory contract (`x >= 10.0 && x <= 5.0`) -> rejected (`vacuity_sat=false`, non-zero exit code, never vacuous `PROVEN`).
6. **e_schema_error_exit3**: Invalid `core_ssa_ir.v1` containing forbidden `timestamp_utc` -> schema exit code `3`.

## Run
```powershell
$env:PYTHONDONTWRITEBYTECODE="1"
python -I -B examples/py_plugin_demo/run_demo.py
```
