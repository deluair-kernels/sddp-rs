# Codebase ledger

## 2026-12-31 · Empirical storage and policy evaluation

VERIFIED locally on the main branch. The [manifest](../data/MANIFEST.md)
pins both EIA-930 source hashes and both staged CSV hashes. All 17,520
timestamps, demand and fuel fields were matched against the two 2025
balance files, including decimal interpolation of the 25 missing hours.
The staged extracts have no missing cells after interpolation.

| Area | Finding and verification |
|---|---|
| Training | Identical state and regime pairs caused redundant backward LPs. Deduplication preserves first occurrence. Forward trials omit unused dispatch details and backward solves return only the required gradient and objective. Immediate cost is computed from dispatch to avoid cancellation. |
| Policy | Nonempty terminal pools are rejected. Independent paths estimate nominal cost and standard error. The bounded tree traversal applies the same conditional weights as cut generation. Both three-stage grid cases agree with independent recursion within 1e-10 GWh. |
| Grid | CSV requires contiguous hours. Interior interpolation is opt-in. The CLI can replace hourly demand with net load. Verified the README model, tree budget rejection, a missing hour, an index gap and the 24-season PJM fit locally. |
| PAR | SVD on complete lag windows preserves calendar spacing. The ERCOT check compares coefficients, joint innovations, HC0–HC3, CRV1–CRV3, Bartlett HAC and seeded pairs bootstrap with statsmodels and NumPy. The collinear VRE check reports rank three and skips inference. Transition mass uses compensated summation to accommodate long empirical rows. |
| Storage | The previous synthetic envelope benchmark gave C a dense loop and Rust sparse blocks. The replacement compares rolling max-plus products in Rust, Clang and NumPy with a direct backward recurrence, forward dispatch and six SciPy LPs. SIMD lanes span firm-supply levels. A constructor guard bounds intermediate magnitudes. |
| Release | Local verification includes rustfmt, Clippy, nine Rust release tests, the SciPy extensive form, pinned CSV hashes, elementwise and checksum parity and a tracked-artifact check. [Results](../benchmarks/results.json) record host, toolchains, samples and errors. Rscript was absent from PATH. |

**Open limitations, 2026-12-31.** The timing record covers only the
lossless storage special case. General training rebuilds LPs. No river
observations or field calibration are included. Fitted PAR innovations
can yield negative flows and must be checked before use. Exhaustive policy
evaluation is practical only for small scenario trees.

## 2026-12-30 · Historical release checks (superseded benchmark)

| Module | Responsibility and invariants |
|---|---|
| `crates/sddp-core/src/lib.rs` | Validates the downstream DAG, transition rows and state dimensions. SplitMix64 seeds are assigned before Rayon scheduling. Each backward trial enumerates the conditional law of its visited regime. |
| `dispatch.rs` | HiGHS minimizes immediate cost plus the epigraph of continuation. Fixed input column duals include opening head, queue shifts and PAR history. Pumped volume leaves the source pool. |
| `envelope.rs` | Read-only 16-cut blocks skip all-zero slope rows. Caller supplies the output buffer. Empty pools and padded lanes contribute zero. |
| `crates/sddp-cli/src/main.rs` | JSON model in, policy and a fresh simulation out. State order is volumes, delayed releases and spill in transit, then lag-major inflows. |
| `benchmarks/` | Rust and C use monotonic clocks inside their processes. Python verifies the analytic shortfall sum and compares Rust dispatch with an independently formulated SciPy LP. |

`scripts/verify.sh` runs nine Rust release tests. Coverage includes a head-dependent
support, two-stage travel time, immediate routing, lower-pool conservation,
seasonal conversion losses, spatial PAR(2), regime transitions, nested tail
splitting, invalid inputs, odd packed batches and replay over 104 stages.

The two-stage LP has root costs 3, 4 and 4 at risk weights 0, 0.5 and 1.
The original measurements covered a synthetic cut envelope and were replaced on 2026-12-31.
