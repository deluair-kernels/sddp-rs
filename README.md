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

## Local verification and performance

Run `scripts/verify.sh` with Clang and uv available. It runs release tests,
checks the two-stage extensive form at three risk weights, regenerates
[the timing record](benchmarks/results.json) and table, and rejects hosted CI.
Each median uses nine in-process evaluations after one warmup. No compilation,
process startup, coefficient packing or checksum reduction enters the timer.

<!-- timings -->
Measured on Apple M5 Max. All checksums equal 11910.5625.

| Implementation | Median (ms) | Time / serial Rust | Time / parallel Rust |
|---|---:|---:|---:|
| Rust serial | 1.393333 | 1.00× | 7.39× |
| Rust Rayon (12 threads) | 0.188500 | 0.14× | 1.00× |
| Clang -O3 serial | 2.055000 | 1.47× | 10.90× |
| Python / NumPy | 0.512584 | 0.37× | 2.72× |
| Python / SciPy BLAS | 0.477250 | 0.34× | 2.53× |
<!-- end timings -->

The benchmark evaluates 256 affine supports over 4,096 states with 32 coordinates.
The supports enumerate every active subset of eight shortfalls
max(0, 2 − sum of four consecutive coordinates). A binary grid permits exact
checksums. Rust streams pairs of states through 16-cut blocks, skipping coordinates
whose slopes are all zero within a block. The dense Clang reference processes
one state at a time. Python uses dense matrix multiplication and row maxima.
The verifier requests one BLAS thread. Backend scheduling can vary.

These timings cover batch water-value queries only. Training builds sparse LPs
and allocates solver workspaces. The iteration budget gives no optimality
certificate. Unvisited regimes initially use zero continuation. The continuous
formulation allows simultaneous charging and discharging and excludes binary
commitment, nonlinear hydraulic physics and electrical network constraints.
