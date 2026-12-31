# sddp-rs

Finite-horizon stochastic dual dynamic programming for hydrothermal dispatch,
pumped hydro and seasonal storage. A policy maps stored water, water in transit,
inflow history and a Markov regime to a convex lower approximation of future cost.

## Run

Build with stable Rust (edition 2024), CMake, a C++ compiler and libclang for
HiGHS. The CLI reads a JSON model, iteration count, paths per iteration and
unsigned seed. This dimensionless two-stage calculation also serves as the
independent SciPy parity case.

```sh
cat > model.json <<'JSON'
{
  "basins": [{"capacity":3, "release":2, "planes":[[1,0,0]], "delay":0,
              "charge":0, "efficiency":1, "retention":1}],
  "initial":[1.5], "lags":0, "regime":0, "alpha":0.5, "risk":0.5,
  "stages":[{"demand":1, "shortage":100, "thermal":[[2,4]]},
            {"demand":1.5, "shortage":100, "thermal":[[2,12]]}],
  "seasons":[
    [[{"probability":1, "regime":0, "offset":[0], "ar":[]}]],
    [[{"probability":0.25, "regime":0, "offset":[0], "ar":[]},
      {"probability":0.75, "regime":0, "offset":[1.5], "ar":[]}]]
  ]
}
JSON
cargo run --release --bin sddp -- model.json 5 4 19
```

The final root bound is 4. The first dispatch preserves all 1.5 units of water.
Setting `risk` to zero lowers the bound to 3 and leaves 0.5 units. Output includes
the cuts, bound history and one simulated path. Each dispatch reports immediate
`cost` separately from `value`, which includes estimated continuation cost.

For a Rust client, depend on `crates/sddp-core` and `serde_json`.

```rust
use sddp_core::{Envelope, System};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model: System = serde_json::from_str(&std::fs::read_to_string("model.json")?)?;
    let policy = model.train(5, 4, 19)?;
    let path = model.simulate(&policy, 42)?;
    let first = model.dispatch(&policy, 0, model.regime, 0, &model.initial)?;
    let root = Envelope::new(model.initial.len(), &policy.cuts[0][model.regime])?;
    let mut bound = [0.0];
    root.evaluate(&model.initial, &mut bound)?;
    println!("bound {:?}, first cost {}, stages {}", bound, first.cost, path.len());
    Ok(())
}
```

## Model

All indices start at zero. Choose consistent units for stage energy, stored
quantity and cost. State order is basin volumes, each outgoing delay queue
(earliest arrival first, basin order), then inflow vectors from newest to oldest.

* Each stage minimizes thermal cost plus shortage penalty plus continuation cost.
  Thermal pairs are [energy capacity, marginal cost]. Generation, thermal output
  and shortage supply demand and charging on a single bus.
* End volume equals retained opening volume plus inflow and upstream arrivals
  plus `efficiency × charge`, less turbine release, spill and withdrawals by
  pumps drawing from this basin. Set `lower` to the source pool index for pumping.
  Without it, charge converts electricity into new inventory, as for hydrogen.
  `downstream` receives release and spill after `delay` stages. Omit it at sinks.
* Each plane [a,b,c] imposes g ≤ a q + b v + c for generation g, release q
  and opening volume v. Include a through-origin [a,0,0] cap. The minimum of
  the planes approximates the concave production frontier. Use retention for
  standing losses and the release coefficient for discharge conversion.
* `seasons[t % period][prior_regime]` lists joint outcomes observed before
  dispatch. Each selects the next regime and an inflow vector I = offset + A h.
  The offset includes a joint spatial innovation. For n basins and p lags,
  `ar` stores A as n × (np) row-major coefficients on history h. Supply calibrated
  finite distributions with nonnegative realized inflows. Negative realizations
  make the stage infeasible.

## Policy training

Rayon samples forward paths from the nominal transition law. The backward
pass visits their incoming states in reverse stage order and solves every
conditional outcome with HiGHS. For outcome i, the stage LP gives cost Qᵢ
and subgradient gᵢ from the reduced costs of fixed incoming state columns.
With trial state x, the new cut at y is

```text
sum_i w_i [Q_i(x) + g_i · (y - x)]
w_i = (1 - risk) p_i + risk m_i / (1 - alpha)
```

Allocate mass mᵢ in descending cost order until the upper tail of size
1 − alpha is full, splitting the boundary atom. Applying this conditional
expectation/CVaR mixture at every stage gives nested risk. Continuation is the
maximum of zero and all cuts for the next regime. Terminal value is zero.

The backward pass solves each distinct incoming state and regime once per
iteration. Forward sampling probabilities are unchanged. To assess the policy
after training, run the example model with

```sh
target/release/sddp model.json 5 4 19 256 --tree 3
```

The fifth argument requests fresh paths. `evaluation` reports mean total
cost, its sample standard error and mean total shortage under the nominal
law. Comparing this mean with a risk-adjusted bound does not measure the
optimality gap. For small models, `--tree N` evaluates the frozen policy
under the same nested risk functional as training by exhausting the
scenario tree. It fails if it needs more than N outcome LPs. This example
needs three and returns a policy value of 4.

## CSV and periodic regression

```sh
target/release/sddp grid data/ercot_hourly_2025.csv 0
cut -d, -f4,5 data/pjm_hourly_2025.csv > target/generation.csv
target/release/sddp fit-par target/generation.csv 24 2 3 0 19 > target/fit.json
```

`grid` checks the [six-column format](data/MANIFEST.md), sequential indices,
hourly timestamps and the VRE identity. It can derive missing VRE totals
from wind and solar. The last argument limits the number of consecutive
missing net loads to interpolate between valid hours. Zero rejects gaps.
Leading and trailing gaps always fail. `filled` identifies newly interpolated
indices. The manifest lists hours already filled in the supplied extracts.

To drive dispatch, append a CSV path and zero-based start index after the
evaluation count. For example, `target/release/sddp hourly.json 5 4 19 64 data/pjm_hourly_2025.csv 4176`
replaces each stage demand in your hourly model with one hour of net load
in MWh. Choose compatible capacities and prices. The LP requires
nonnegative net demand.

`fit-par` takes a headered, regularly spaced numeric CSV, period, lag order,
HAC bandwidth, bootstrap count and seed. In the example, each hour of day
gets its own bivariate PAR(2) regression. Wind and solar demonstrate fitting
with observed energy series. Use basin inflows to calibrate a river model.

* Each row represents one time step. Season zero starts at the first row.
  Empty, NA, NaN, N/A, null and dot entries drop affected response
  and lag windows without compressing time. Preserve missing rows in the CSV.
* SVD computes the minimum-norm estimate. `fits` reports sample sizes,
  discarded windows, singular values, rank and per-series RMSE. Coefficients
  and standard errors are grouped by response, with intercept first, then
  lag-major predictors. Rank uses machine epsilon × max(rows, columns) ×
  largest singular value. Singular or saturated fits omit inference.
* HC0–HC3 and Bartlett HAC apply to each regression. HAC lags count cycles
  within the season. A final `cluster` column enables one-way CRV1, CRV2
  and CRV3. CRV1 corrects for clusters and residual degrees of freedom.
  CRV2 uses inverse square-root leverage adjustment. CRV3 scales the sum
  of squared delete-group deviations from the full estimate by (G − 1)/G.
  Adjustments requiring singular inverses are omitted.
* At least two bootstrap draws enable IID pairs resampling within season.
  A singular draw fails the fit. Use HAC or suitable clusters for dependence.
  The `seasons` output gives equal-mass joint residual atoms for one regime.
  Align the forecast start season with the model and check inflow support
  before training. Coefficients are unconstrained.

## 2025 grid observations and storage scenarios

The [EIA-930 extracts](data/MANIFEST.md) contain 8,760 hours each. Net load
subtracts wind and solar generation without integrated batteries from
demand. The extracts include 24 interpolated ERCOT hours and one PJM hour.
The first table summarizes the inputs. The others describe modeled outcomes.

**Rolling weeks.** For each grid, start a lossless store half full in every
complete 168-hour window. Firm power is available up to the indicated
nearest-rank net-load percentile. Storage capacity is four hours times the
difference between P90 and P50. Charge surplus, discharge against deficits
and discard excess. The 16 supply levels run from P50 to P95 in steps of
three percentile points. Weekly means include overlapping windows.
These shortfalls are hypothetical, not reported outages.

**Stochastic dispatch.** For the three hours centered on each net-load
peak, hold observed gross demand fixed. Renewable energy entering storage
comes from the same hour on the peak day or the preceding day. The initial
regime is the peak day. The assumed probability of staying in either
regime is 0.75. Free thermal supply is capped at median net load. Storage
starts half full with capacity equal to one hour at peak net load.
With unit shortage penalty and `alpha = risk = 0.5`, the objective measures
risk-adjusted unserved energy. The independent recursion dispatches
available energy against current deficits and applies the two-point
conditional tail law at each branch.

<!-- timings -->
| Grid | Mean demand (MW) | Mean net load (MW) | Peak net load (MW) | Peak hour start (LST) |
|---|---:|---:|---:|---|
| ERCOT | 55,702.86 | 34,857.06 | 69,167 | 2025-02-20 07:00 |
| PJM | 96,255.03 | 89,771.38 | 150,466 | 2025-06-24 18:00 |

| Grid | P50 firm supply (MW) | Capacity (MWh) | Mean weekly shortfall at P50 (MWh) | At P95 (MWh) |
|---|---:|---:|---:|---:|
| ERCOT | 34,826 | 60,532 | 644,154.72 | 3,189.48 |
| PJM | 87,083 | 103,308 | 1,195,479.48 | 19,956.82 |

| Three-hour scenario | SDDP lower bound (GWh) | Policy tree (GWh) | Independent recursion (GWh) | Max absolute error (GWh) |
|---|---:|---:|---:|---:|
| ERCOT | 55.36881250 | 55.36881250 | 55.36881250 | 1.421e-14 |
| PJM | 109.28240625 | 109.28240625 | 109.28240625 | 1.421e-14 |

### Storage kernel timings

Apple M5 Max, 4 workers for parallel rows. Each median covers 274,976 cases per call. The common checksum is 104,828,585,826.96 MWh.

| Engine | Median (ms) | Time / Rust serial | Time / Rust parallel | Max error (MWh) | Checksum difference (MWh) |
|---|---:|---:|---:|---:|---:|
| Rust serial | 0.210404 | 1.00× | 2.94× | 5.8208e-11 | 0 |
| Rust Rayon | 0.071602 | 0.34× | 1.00× | 5.8208e-11 | 0 |
| Clang serial | 0.248000 | 1.18× | 3.46× | 5.8208e-11 | 0 |
| Clang pthreads | 0.084562 | 0.40× | 1.18× | 5.8208e-11 | 0 |
| Python / NumPy blocks | 2.988297 | 14.20× | 41.74× | 5.8208e-11 | 0 |
| Python / NumPy direct | 58.897766 | 279.93× | 822.58× | 0 | 0 |
<!-- end timings -->

Run `./scripts/verify.sh` locally with Clang, Clippy, rustfmt and uv.
Set `SDDP_PYTHON` to use a Python 3.12 environment with NumPy, SciPy
and statsmodels. The script regenerates [results.json](benchmarks/results.json)
and these tables. Rscript was unavailable on the recorded host.

The timed kernel is **rolling storage shortfall**. Each call covers 8,593
windows per grid and all supply levels. For inventory x, continuation has
the form max(a, b − x). With deficit d and capacity C, one backward step
maps (b, a) to (max(b + d, a), max(b + d − C, a)). Rust, Clang and NumPy
blocks compose these maps over adjacent weeks, joining a suffix and a
prefix per window. Direct NumPy evaluates each window from scratch.
Rust uses SIMD across supply levels. Both native implementations use
persistent worker pools in their parallel runs.

Nine in-process samples follow one warmup. Each sample times 16 calls
and the table reports median time per call. Parsing, setup, startup and
checksums are outside the timer. The reference is direct NumPy, with an
absolute tolerance of 1e-10 MWh on both individual values and the
accurately summed checksum. Verification also compares forward dispatch
and six SciPy storage LPs. The aggregate checksum spans overlapping
scenarios and has no annual-energy interpretation.

## Limits

These timings exclude SDDP training and do not establish speed or feature
parity with commercial solvers. The grid scenarios use observed electric
power and assumed storage parameters. They provide no hydrological
calibration. The rolling calculation assumes unlimited charge and discharge
power. The general LP has explicit limits but allows simultaneous charging
and discharging. It excludes binary commitment, nonlinear hydraulics and
network constraints. Training rebuilds HiGHS models, leaves unvisited
regimes at zero continuation and has no automatic convergence certificate.
Exact policy evaluation grows with the scenario tree.
