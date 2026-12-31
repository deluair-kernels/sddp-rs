# Codebase ledger

## 2026-12-30 · Local release checks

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
The [measurement record](../benchmarks/results.json) contains all nine timed
samples per implementation, toolchain versions and exact checksums. Its scope
is the cut envelope. No field calibration or commercial-system equivalence
has been established.
