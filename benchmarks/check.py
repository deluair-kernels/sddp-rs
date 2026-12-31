"""Validate stochastic schedules and compare rolling storage kernels on EIA-930 data."""

import csv
import datetime
import hashlib
import itertools
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import tempfile
import time
from decimal import Decimal
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import linprog


def run(*args):
    return subprocess.check_output(args, text=True).strip()


def extensive_form():
    # Variables: saved water, initial thermal, dry and wet thermal,
    # VaR, dry and wet excess cost. Future free disposal is implicit.
    basin = {
        "capacity": 3,
        "release": 2,
        "planes": [[1, 0, 0]],
        "delay": 0,
        "charge": 0,
        "efficiency": 1,
        "retention": 1,
    }
    model = {
        "basins": [basin],
        "lags": 0,
        "initial": [1.5],
        "regime": 0,
        "alpha": 0.5,
        "stages": [
            {"demand": 1, "shortage": 100, "thermal": [[2, 4]]},
            {"demand": 1.5, "shortage": 100, "thermal": [[2, 12]]},
        ],
        "seasons": [
            [[{"probability": 1, "regime": 0, "offset": [0], "ar": []}]],
            [
                [
                    {"probability": 0.25, "regime": 0, "offset": [0], "ar": []},
                    {"probability": 0.75, "regime": 0, "offset": [1.5], "ar": []},
                ]
            ],
        ],
    }
    results = []
    for risk in (0, 0.5, 1):
        model["risk"] = risk
        lp = linprog(
            [0, 4, 3 * (1 - risk), 9 * (1 - risk), risk, 0.5 * risk, 1.5 * risk],
            A_ub=[
                [1, -1, 0, 0, 0, 0, 0],
                [-1, 0, -1, 0, 0, 0, 0],
                [-1, 0, 0, -1, 0, 0, 0],
                [0, 0, 12, 0, -1, -1, 0],
                [0, 0, 0, 12, -1, 0, -1],
            ],
            b_ub=[0.5, -1.5, 0, 0, 0],
            bounds=[(0, 1.5)] + [(0, None)] * 6,
            method="highs",
        )
        assert lp.success
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "case.json"
            path.write_text(json.dumps(model))
            result = json.loads(run("target/release/sddp", path, "5", "4", "19"))
        bounds = result["policy"]["bounds"]
        np.testing.assert_allclose(
            [bounds[-1], result["path"][0]["next"][0]],
            [lp.fun, lp.x[0]],
            atol=1e-10,
            rtol=0,
        )
        assert all(a <= b <= lp.fun + 1e-10 for a, b in itertools.pairwise(bounds))
        results.append({"risk": risk, "scipy": lp.fun, "rust": bounds[-1]})
    return results


FILES = [Path(f"data/{name}_hourly_2025.csv") for name in ("ercot", "pjm")]
CLI = "target/release/sddp"
TOL = 1e-10
HOURS = 168
LEVELS = 16
BATCH = 16


def read_grid(file):
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    (line,) = [
        line
        for line in Path("data/MANIFEST.md").read_text().splitlines()
        if file.name in line
    ]
    assert digest in line
    with file.open() as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == 8760 and len(rows[0]) == 6
    expected = []
    for i, row in enumerate(rows):
        stamp = datetime.datetime(2025, 1, 1) + datetime.timedelta(hours=i)
        assert int(row["hour_idx"]) == i and row["lst_timestamp"] == stamp.strftime(
            "%Y-%m-%d %H:%M"
        )
        d, w, s, v = (
            Decimal(row[name + "_mw"]) for name in ("demand", "wind", "solar", "vre")
        )
        assert v == w + s
        expected.append(d - v)
    data = np.loadtxt(file, delimiter=",", skiprows=1, usecols=[2, 3, 4, 5])
    load = data[:, 0] - data[:, 3]
    np.testing.assert_allclose(load, np.array(expected, float), atol=TOL, rtol=0)
    parsed = json.loads(run(CLI, "grid", file, "0"))
    np.testing.assert_array_equal(parsed["net_mw"], load)
    assert not parsed["filled"]
    ordered = np.sort(load)

    def q(p):
        return ordered[(len(load) * p + 99) // 100 - 1]

    firm = np.array([q(50 + 3 * i) for i in range(LEVELS)])
    capacity = 4 * (q(90) - q(50))
    peak = load.argmax()
    summary = {
        "file": str(file),
        "sha256": digest,
        "rows": len(rows),
        "mean_demand_mw": float(sum(Decimal(r["demand_mw"]) for r in rows) / len(rows)),
        "mean_net_mw": float(sum(expected) / len(rows)),
        "peak_net_mw": load[peak],
        "peak_lst": rows[peak]["lst_timestamp"],
        "firm_mw": firm.tolist(),
        "capacity_mwh": capacity,
        "initial_mwh": capacity / 2,
    }
    return data, load, firm, capacity, summary


def fit_check(data, folder):
    import statsmodels.api as sm

    # Two observed generation series in GW, with weekly clusters.
    path = folder / "generation.csv"
    z = data[: 24 * 56, 1:3] / 1000
    cluster = np.arange(len(z)) // 168
    np.savetxt(
        path,
        np.column_stack((z, cluster)),
        delimiter=",",
        header="wind,solar,cluster",
        comments="",
    )
    fit = json.loads(run(CLI, "fit-par", path, "2", "2", "3", "9", "19"))
    errors = {}

    def compare(key, a, b):
        delta = float(np.max(np.abs(np.asarray(a) - b)))
        assert delta <= TOL, (key, delta)
        errors[key] = max(errors.get(key, 0.0), delta)

    def draws():
        state = 19
        mask = (1 << 64) - 1
        while True:
            state = (state + 0x9E3779B97F4A7C15) & mask
            a = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & mask
            b = ((a ^ (a >> 27)) * 0x94D049BB133111EB) & mask
            yield b ^ (b >> 31)

    rng = draws()
    for season, info in enumerate(fit["fits"]):
        ix = np.arange(2 + season, len(z), 2)
        x = np.column_stack((np.ones(len(ix)), z[ix - 1], z[ix - 2]))
        y = z[ix]
        g = cluster[ix]
        assert info["rank"] == 5 and info["observations"] == len(x)
        coeff = np.reshape(info["coefficients"], (2, -1))
        se = {k: np.reshape(v, (2, -1)) for k, v in info["standard_errors"].items()}
        boot = []
        for _ in range(9):
            indices = [next(rng) * len(x) >> 64 for _ in ix]
            boot.append(np.linalg.lstsq(x[indices], y[indices], rcond=None)[0])
        compare("bootstrap", se["bootstrap"], np.std(boot, axis=0, ddof=1).T)
        atoms = fit["seasons"][season][0]
        compare(
            "innovation_replay",
            np.array([a["offset"] for a in atoms]) + x[:, 1:] @ coeff[:, 1:].T,
            y,
        )
        for j in range(2):
            ols = sm.OLS(y[:, j], x).fit()
            compare("coefficients", coeff[j], ols.params)
            for kind in ("HC0", "HC1", "HC2", "HC3"):
                compare(kind, se[kind][j], ols.get_robustcov_results(cov_type=kind).bse)
            compare(
                "HAC",
                se["HAC"][j],
                ols.get_robustcov_results(cov_type="HAC", maxlags=3).bse,
            )
            compare(
                "CRV1",
                se["CRV1"][j],
                ols.get_robustcov_results(cov_type="cluster", groups=g).bse,
            )
            # Independent observation-space CR2 and delete-cluster CR3.
            pinv = np.linalg.pinv(x)
            cr2, cr3 = [], []
            for label in np.unique(g):
                m = g == label
                h = np.eye(m.sum()) - x[m] @ pinv[:, m]
                w, v = np.linalg.eigh(h)
                cr2.append(pinv[:, m] @ v @ ((v.T @ ols.resid[m]) / np.sqrt(w)))
                cr3.append(np.linalg.lstsq(x[~m], y[~m, j], rcond=None)[0] - ols.params)
            compare("CRV2", se["CRV2"][j], np.linalg.norm(cr2, axis=0))
            compare(
                "CRV3",
                se["CRV3"][j],
                np.linalg.norm(cr3, axis=0) * np.sqrt((len(cr3) - 1) / len(cr3)),
            )
    # Wind + solar = VRE. Missing rows invalidate their own and lagged observations.
    text = ["wind,solar,vre"] + [",".join(map(str, r)) for r in data[:96, 1:4]]
    text[11] = "NaN,,NA"
    path.write_text("\n".join(text))
    singular = json.loads(run(CLI, "fit-par", path, "1", "1", "0", "0", "19"))["fits"][
        0
    ]
    assert (
        singular["rank"] == 3
        and singular["dropped"] == 2
        and not singular["standard_errors"]
    )
    return {
        "max_abs": errors,
        "collinear_rank": singular["rank"],
        "dropped": singular["dropped"],
    }


def stochastic(data, load, folder):
    # The two VRE observations at each hour are today's and yesterday's.
    # For free thermal up to a cap, dispatching inventory against deficits
    # immediately minimizes cumulative shortage on every sample path.
    peak = int(load.argmax())
    demand = data[peak - 1 : peak + 2, 0] / 1000
    supply = (
        np.array([data[peak - 1 : peak + 2, 3], data[peak - 25 : peak - 22, 3]]) / 1000
    )
    firm = np.median(load) / 1000
    capacity = load[peak] / 1000
    initial = capacity / 2
    stages = [{"demand": d, "shortage": 1, "thermal": [[firm, 0]]} for d in demand]
    seasons = [
        [
            [
                {
                    "probability": 0.75 if i == j else 0.25,
                    "regime": j,
                    "offset": [supply[j, t]],
                    "ar": [],
                }
                for j in range(2)
            ]
            for i in range(2)
        ]
        for t in range(3)
    ]
    model = {
        "basins": [
            {
                "capacity": capacity,
                "release": capacity * 2,
                "planes": [[1, 0, 0]],
                "delay": 0,
                "charge": 0,
                "efficiency": 1,
                "retention": 1,
            }
        ],
        "initial": [initial],
        "regime": 0,
        "alpha": 0.5,
        "risk": 0.5,
        "lags": 0,
        "stages": stages,
        "seasons": seasons,
    }

    def oracle(t, state, r):
        if t == 3:
            return 0.0
        values = []
        for j in (r, 1 - r):
            required = demand[t] - firm - supply[j, t]
            values.append(
                max(required - state, 0)
                + oracle(t + 1, min(capacity, max(state - required, 0)), j)
            )
        a, b = values
        tail = max(a, (a + b) / 2)
        return 0.5 * (0.75 * a + 0.25 * b) + 0.5 * tail

    expected = oracle(0, initial, 0)
    path = folder / "case.json"
    path.write_text(json.dumps(model))
    result = json.loads(run(CLI, path, "6", "12", "19", "32", "--tree", "14"))
    bound = result["policy"]["bounds"][-1]
    actual = result["tree_value"]
    delta = max(abs(bound - expected), abs(actual - expected))
    assert delta <= TOL, (expected, bound, actual)
    return {
        "peak_index": peak,
        "firm_gw": firm,
        "capacity_gwh": capacity,
        "oracle_gwh": expected,
        "tree_gwh": actual,
        "bound_gwh": bound,
        "max_abs": delta,
        "nominal": result["evaluation"],
    }


def storage_lp(load, firm, cap):
    # Minimize shed energy subject to end inventory - start inventory
    # minus shedding <= firm supply - load. Free disposal absorbs surplus.
    n = len(load)
    balance = np.eye(n) - np.eye(n, k=-1)
    rhs = firm - load
    rhs[0] += cap / 2
    lp = linprog(
        np.r_[np.zeros(n), np.ones(n)],
        A_ub=np.c_[balance, -np.eye(n)],
        b_ub=rhs,
        bounds=[(0, cap)] * n + [(0, None)] * n,
        method="highs",
    )
    assert lp.success
    return lp.fun


def numpy_kernel(cases):
    shape = (len(cases), len(cases[0][1]) - HOURS + 1, LEVELS)
    base, width, need, extra = [np.empty(shape) for _ in range(4)]
    firm = np.stack([c[2] for c in cases])[:, None, :]
    cap = np.array([c[3] for c in cases])[:, None, None]
    initial = cap / 2
    loads = np.stack([c[1] for c in cases])
    times = []
    for r in range(10):
        start = time.perf_counter_ns()
        for _ in range(BATCH):
            base.fill(0)
            width.fill(0)
            for t in reversed(range(HOURS)):
                np.subtract(loads[:, t : t + shape[1], None], firm, out=need)
                np.add(width, need, out=need)
                np.subtract(need, cap, out=extra)
                np.maximum(extra, 0, out=extra)
                np.add(base, extra, out=base)
                np.clip(need, 0, cap, out=width)
            np.subtract(width, initial, out=need)
            np.maximum(need, 0, out=need)
            np.add(base, need, out=base)
        elapsed = time.perf_counter_ns() - start
        if r:
            times.append(elapsed)
    return times, base


def numpy_blocks(cases):
    # All horizon blocks in parallel, with unused tail windows discarded.
    windows = len(cases[0][1]) - HOURS + 1
    blocks = (windows + HOURS - 1) // HOURS
    shape = (len(cases), blocks, LEVELS)
    firm = np.stack([c[2] for c in cases])[:, None, :]
    cap = np.array([c[3] for c in cases])[:, None, None]
    initial = cap / 2
    load = np.zeros((len(cases), (blocks + 1) * HOURS))
    for i, case in enumerate(cases):
        load[i, : len(case[1])] = case[1]
    load = load.reshape(len(cases), -1, HOURS, 1)
    left, right = np.empty((2, len(cases), blocks, HOURS, LEVELS))
    a, b, c, d, u, v, delta = np.empty((7, *shape))
    times = []
    for r in range(10):
        start = time.perf_counter_ns()
        for _ in range(BATCH):
            for x in (a, d):
                x.fill(0.0)
            for x in (b, c):
                x.fill(-np.inf)
            for j in reversed(range(HOURS)):
                np.subtract(load[:, :-1, j], firm, out=delta)
                np.add(a, delta, out=u)
                np.add(b, delta, out=v)
                np.maximum(u, c, out=a)
                np.maximum(v, d, out=b)
                np.maximum(u - cap, c, out=c)
                np.maximum(v - cap, d, out=d)
                np.maximum(a - initial, c, out=left[:, :, j])
                np.maximum(b - initial, d, out=right[:, :, j])
            for x in (a, d):
                x.fill(0.0)
            for x in (b, c):
                x.fill(-np.inf)
            for j in range(HOURS):
                np.maximum(a, b, out=u)
                np.maximum(c, d, out=v)
                np.maximum(left[:, :, j] + u, right[:, :, j] + v, out=left[:, :, j])
                if j + 1 < HOURS:
                    np.subtract(load[:, 1:, j], firm, out=delta)
                    np.maximum(a, b - cap, out=a)
                    np.maximum(c, d - cap, out=c)
                    a += delta
                    c += delta
                    b[:] = u
                    d[:] = v
        elapsed = time.perf_counter_ns() - start
        if r:
            times.append(elapsed)
    return times, left.reshape(len(cases), -1, LEVELS)[:, :windows].ravel()


def native(path, *args):
    rows = [line.split() for line in run(*args).splitlines()]
    assert len(rows) == 9 and len({float(s) for _, s in rows}) == 1
    return [int(t) for t, _ in rows], np.fromfile(path)


def benchmark(cases, folder, threads):
    source = folder / "cases.bin"
    with source.open("wb") as out:
        for _, load, firm, cap, _ in cases:
            np.r_[load, firm, cap, cap / 2].tofile(out)
    times = {}
    vectors = {}
    path = folder / "result.bin"
    for key, mode in (("rust", "serial"), ("rust_parallel", "parallel")):
        times[key], vectors[key] = native(
            path, "target/release/kernel", mode, path, *FILES
        )
    for key, n in (("clang", 1), ("clang_parallel", threads)):
        times[key], vectors[key] = native(
            path, "target/reference", str(n), source, path
        )
    times["numpy_blocks"], vectors["numpy_blocks"] = numpy_blocks(cases)
    times["numpy"], ref = numpy_kernel(cases)
    vectors["numpy"] = ref.ravel()
    checks = {k: math.fsum(v) for k, v in vectors.items()}
    errors = {k: float(np.abs(v - ref.ravel()).max()) for k, v in vectors.items()}
    diffs = {k: abs(c - checks["numpy"]) for k, c in checks.items()}
    assert max(*errors.values(), *diffs.values()) <= TOL
    assert all(len(sample) == 9 and min(sample) > 0 for sample in times.values())
    med = {k: statistics.median(v) / 1e6 / BATCH for k, v in times.items()}
    for (_, load, firm, cap, summary), rows in zip(cases, ref):
        assert np.all(np.diff(rows, axis=1) <= TOL)
        # All windows and all levels, independently checked by forward dispatch.
        stock = np.full_like(rows, cap / 2)
        lost = np.zeros_like(rows)
        for t in range(HOURS):
            after = stock + (firm - load[t : t + len(rows), None])
            lost += np.maximum(-after, 0)
            stock = np.clip(after, 0, cap)
        summary["forward_max_abs_mwh"] = float(np.max(np.abs(lost - rows)))
        assert summary["forward_max_abs_mwh"] <= TOL
        peak = int(load.argmax())
        lp_checks = []
        for i, j in [(0, 0), (peak - HOURS // 2, 5), (len(rows) - 1, 15)]:
            value = storage_lp(load[i : i + HOURS], firm[j], cap)
            diff = abs(rows[i, j] - value)
            assert diff <= TOL
            lp_checks.append(
                {
                    "start": i,
                    "level": j,
                    "scipy_mwh": value,
                    "kernel_mwh": rows[i, j],
                    "abs_diff": diff,
                }
            )
        summary["scipy_lp"] = lp_checks
        summary["mean_window_shortage_mwh"] = [
            math.fsum(col) / len(rows) for col in rows.T
        ]
    return {
        "kernel": "rolling one-store backward shortfall recursion",
        "horizon_hours": HOURS,
        "windows_per_grid": ref.shape[1],
        "levels": LEVELS,
        "cases": ref.size,
        "window_hours": ref.size * HOURS,
        "warmups": 1,
        "batch_size": BATCH,
        "threads": threads,
        "batch_samples_ns": times,
        "median_ms": med,
        "checksum_mwh": checks,
        "checksum_abs_diff": diffs,
        "max_abs_mwh": errors,
        "rust_speedup": {k: v / med["rust"] for k, v in med.items()},
        "parallel_speedup": {k: v / med["rust_parallel"] for k, v in med.items()},
    }


def grid_dispatch(file, load, folder):
    # An observed day with fixed firm supply and a single initially full store.
    start = int(load.argmax()) // 24 * 24
    window = load[start : start + 24]
    firm = float(np.median(load))
    cap = float(np.max(load))
    model = {
        "basins": [
            {
                "capacity": cap,
                "release": cap,
                "planes": [[1, 0, 0]],
                "delay": 0,
                "charge": 0,
                "efficiency": 1,
                "retention": 1,
            }
        ],
        "lags": 0,
        "initial": [cap],
        "regime": 0,
        "alpha": 0.5,
        "risk": 0,
        "stages": [{"demand": 0, "shortage": 1, "thermal": [[firm, 0]]}] * 24,
        "seasons": [[[{"probability": 1, "regime": 0, "offset": [0], "ar": []}]]],
    }
    path = folder / "grid.json"
    path.write_text(json.dumps(model))
    output = json.loads(
        run(CLI, path, "2", "1", "19", "2", file, str(start), "--tree", "24")
    )
    expected = max(0, math.fsum(np.maximum(window - firm, 0)) - cap)
    cost = output["tree_value"]
    assert abs(cost - expected) <= TOL and output["evaluation"]["standard_error"] == 0
    return {
        "start": start,
        "closed_form_mwh": expected,
        "tree_mwh": cost,
        "abs_diff": abs(cost - expected),
    }


def render(report):
    k = report["benchmark"]
    lines = [
        "| Grid | Mean demand (MW) | Mean net load (MW) | Peak net load (MW) | Peak hour start (LST) |",
        "|---|---:|---:|---:|---|",
    ]
    for area, row in report["grids"].items():
        lines.append(
            f"| {area} | {row['mean_demand_mw']:,.2f} | {row['mean_net_mw']:,.2f} | "
            f"{row['peak_net_mw']:,.0f} | {row['peak_lst']} |"
        )
    lines += [
        "",
        "| Grid | P50 firm supply (MW) | Capacity (MWh) | Mean weekly shortfall at P50 (MWh) | At P95 (MWh) |",
        "|---|---:|---:|---:|---:|",
    ]
    for area, row in report["grids"].items():
        loss = row["mean_window_shortage_mwh"]
        lines.append(
            f"| {area} | {row['firm_mw'][0]:,.0f} | {row['capacity_mwh']:,.0f} | {loss[0]:,.2f} | {loss[-1]:,.2f} |"
        )
    lines += [
        "",
        "| Three-hour scenario | SDDP lower bound (GWh) | Policy tree (GWh) | Independent recursion (GWh) | Max absolute error (GWh) |",
        "|---|---:|---:|---:|---:|",
    ]
    for area, row in report["grids"].items():
        s = row["stochastic"]
        lines.append(
            f"| {area} | {s['bound_gwh']:.8f} | {s['tree_gwh']:.8f} | {s['oracle_gwh']:.8f} | {s['max_abs']:.4g} |"
        )
    lines += [
        "",
        "### Storage kernel timings",
        "",
        (
            f"{report['cpu']}, {k['threads']} workers for parallel rows. Each median covers "
            f"{k['cases']:,} cases per call. The common checksum is {k['checksum_mwh']['numpy']:,.2f} MWh."
        ),
        "",
        "| Engine | Median (ms) | Time / Rust serial | Time / Rust parallel | Max error (MWh) | Checksum difference (MWh) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    names = {
        "rust": "Rust serial",
        "rust_parallel": "Rust Rayon",
        "clang": "Clang serial",
        "clang_parallel": "Clang pthreads",
        "numpy_blocks": "Python / NumPy blocks",
        "numpy": "Python / NumPy direct",
    }
    for key, ms in k["median_ms"].items():
        lines.append(
            f"| {names[key]} | {ms:.6f} | {k['rust_speedup'][key]:.2f}× | {k['parallel_speedup'][key]:.2f}× | "
            f"{k['max_abs_mwh'][key]:.5g} | {k['checksum_abs_diff'][key]:.5g} |"
        )
    readme = Path("README.md")
    before, rest = readme.read_text().split("<!-- timings -->")
    _, after = rest.split("<!-- end timings -->")
    readme.write_text(
        before
        + "<!-- timings -->\n"
        + "\n".join(lines)
        + "\n<!-- end timings -->"
        + after
    )


def main():
    import statsmodels

    threads = int(os.environ["RAYON_NUM_THREADS"])
    cases = [read_grid(p) for p in FILES]
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        parity = extensive_form()
        par = fit_check(cases[0][0], folder)
        for file, (data, load, _, _, summary) in zip(FILES, cases):
            summary["stochastic"] = stochastic(data, load, folder)
            summary["grid_dispatch"] = grid_dispatch(file, load, folder)
        timing = benchmark(cases, folder, threads)
    cpu = platform.processor()
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    physical = None
    if platform.system() == "Darwin":
        cpu = run("sysctl", "-n", "machdep.cpu.brand_string")
        physical = int(run("sysctl", "-n", "hw.physicalcpu"))
        ram = int(run("sysctl", "-n", "hw.memsize"))
    report = {
        "utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "host": platform.platform(),
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "physical_cores": physical,
        "ram_bytes": ram,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "statsmodels": statsmodels.__version__,
        "rust": run("rustc", "-V"),
        "rustflags": os.environ["RUSTFLAGS"],
        "clang": run("clang", "--version").splitlines()[0],
        "clang_flags": os.environ["SDDP_CFLAGS"],
        "blas_threads_requested": int(os.environ["OPENBLAS_NUM_THREADS"]),
        "Rscript": shutil.which("Rscript"),
        "extensive_form": parity,
        "par": par,
        "grids": {
            f.stem.split("_")[0].upper(): case[-1] for f, case in zip(FILES, cases)
        },
        "benchmark": timing,
    }
    results = Path("benchmarks/results.json")
    results.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    render(json.loads(results.read_text()))
    print("Median ms", timing["median_ms"])
    print("Max absolute error (MWh)", timing["max_abs_mwh"])


if __name__ == "__main__":
    main()
