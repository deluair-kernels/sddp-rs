"""Independent extensive-form check and matched in-process envelope timings."""
import datetime
import json
import os
import platform
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import linprog
from scipy.linalg.blas import dgemm


def run(*args):
    return subprocess.check_output(args, text=True).strip()


def extensive_form():
    # Variables: saved water, initial thermal, dry and wet thermal,
    # VaR, dry and wet excess cost. Future free disposal is implicit.
    basin = dict(capacity=3, release=2, planes=[[1, 0, 0]], delay=0,
                 charge=0, efficiency=1, retention=1)
    model = dict(basins=[basin], lags=0, initial=[1.5], regime=0, alpha=.5,
                 stages=[dict(demand=1, shortage=100, thermal=[[2, 4]]),
                         dict(demand=1.5, shortage=100, thermal=[[2, 12]])],
                 seasons=[[[dict(probability=1, regime=0, offset=[0], ar=[])]],
                          [[dict(probability=.25, regime=0, offset=[0], ar=[]),
                            dict(probability=.75, regime=0, offset=[1.5], ar=[])]]])
    results = []
    for risk in (0, .5, 1):
        model['risk'] = risk
        lp = linprog([0, 4, 3*(1-risk), 9*(1-risk), risk, .5*risk, 1.5*risk],
                     A_ub=[[1, -1, 0, 0, 0, 0, 0],
                           [-1, 0, -1, 0, 0, 0, 0],
                           [-1, 0, 0, -1, 0, 0, 0],
                           [0, 0, 12, 0, -1, -1, 0],
                           [0, 0, 0, 12, -1, 0, -1]],
                     b_ub=[.5, -1.5, 0, 0, 0],
                     bounds=[(0, 1.5)] + [(0, None)]*6, method='highs')
        assert lp.success
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'case.json'
            path.write_text(json.dumps(model))
            result = json.loads(run('target/release/sddp', path, '5', '4', '19'))
        bounds = result['policy']['bounds']
        np.testing.assert_allclose([bounds[-1], result['path'][0]['next'][0]],
                                   [lp.fun, lp.x[0]], atol=1e-9, rtol=0)
        assert all(a <= b <= lp.fun+1e-9 for a, b in zip(bounds, bounds[1:]))
        results.append(dict(risk=risk, scipy=lp.fun, rust=bounds[-1]))
    return results


def matrix_kernel(use_scipy=False):
    idx = np.arange(4096*32)
    states = (((idx*73 + idx//32*19) % 1024) / 1024.).reshape(-1, 32)
    bits = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype(float)
    slopes = -np.repeat(bits, 4, axis=1).T.copy()
    intercept = 2*bits.sum(axis=1)
    scores = np.empty((4096, 256))
    output = np.empty(4096)
    exact = np.maximum(2-states.reshape(-1, 8, 4).sum(axis=2), 0).sum(axis=1)
    runs = []
    for i in range(10):
        start = time.perf_counter_ns()
        if use_scipy:
            scores = dgemm(1., slopes.T, states.T, c=scores.T, overwrite_c=1).T
        else:
            np.matmul(states, slopes, out=scores)
        scores += intercept
        scores.max(axis=1, out=output)
        elapsed = time.perf_counter_ns()-start
        np.testing.assert_array_equal(output, exact)
        if i:
            runs.append((elapsed, float(output.sum())))
    return runs


def native(*args):
    return [(int(t), float(s)) for t, s in
            (line.split() for line in run(*args).splitlines())]


def main():
    parity = extensive_form()
    samples = dict(rust=native('target/release/kernel'),
                   rust_parallel=native('target/release/kernel', 'parallel'),
                   clang=native('target/reference'), numpy=matrix_kernel(),
                   scipy=matrix_kernel(True))
    checks = {s for rows in samples.values() for _, s in rows}
    assert len(checks) == 1 and all(len(rows) == 9 for rows in samples.values())
    times = {k: [t for t, _ in v] for k, v in samples.items()}
    med = {k: statistics.median(v) for k, v in times.items()}
    cpu = platform.processor()
    if platform.system() == 'Darwin':
        cpu = run('sysctl', '-n', 'machdep.cpu.brand_string')
    report = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  host=platform.platform(), cpu=cpu, rust=run('rustc', '-V'),
                  clang=run('clang', '--version').splitlines()[0],
                  python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                  extensive_form=parity, kernel='4096 states x 256 cuts x 32 coordinates',
                  rayon_threads=int(os.environ["RAYON_NUM_THREADS"]), blas_threads_requested=int(os.environ["OPENBLAS_NUM_THREADS"]), warmups=1, samples_ns=times, median_ns=med,
                  checksum={k: rows[0][1] for k, rows in samples.items()},
                  rust_speedup={k: v/med['rust'] for k, v in med.items()},
                  parallel_speedup={k: v/med['rust_parallel'] for k, v in med.items()})
    Path('benchmarks/results.json').write_text(json.dumps(report, indent=2)+'\n')
    readme = Path("README.md")
    before, rest = readme.read_text().split("<!-- timings -->")
    _, after = rest.split("<!-- end timings -->")
    lines = [f"Measured on {cpu}. All checksums equal {next(iter(checks))}.", "",
             "| Implementation | Median (ms) | Time / serial Rust | Time / parallel Rust |",
             "|---|---:|---:|---:|"]
    for k, name in zip(samples, ("Rust serial", "Rust Rayon (12 threads)", "Clang -O3 serial",
                                 "Python / NumPy", "Python / SciPy BLAS")):
        lines.append(f"| {name} | {med[k]/1e6:.6f} | {med[k]/med['rust']:.2f}× | "
                     f"{med[k]/med['rust_parallel']:.2f}× |")
    readme.write_text(before+"<!-- timings -->\n"+"\n".join(lines)+"\n<!-- end timings -->"+after)
    print(med, report['rust_speedup'], checks)


if __name__ == '__main__':
    main()
