use super::{Outcome, Result, grid::number, splitmix};
use nalgebra::{DMatrix, linalg::SVD};
use serde::Serialize;
use std::collections::BTreeMap;

type Matrix = DMatrix<f64>;
type Estimates = BTreeMap<String, Vec<f64>>;

#[derive(Serialize)]
pub struct SeasonFit {
    pub observations: usize,
    pub dropped: usize,
    pub rank: usize,
    pub singular_values: Vec<f64>,
    pub coefficients: Vec<f64>,
    pub rmse: Vec<f64>,
    pub standard_errors: Estimates,
}
#[derive(Serialize)]
pub struct ParFit {
    pub columns: Vec<String>,
    pub lags: usize,
    pub fits: Vec<SeasonFit>,
    pub seasons: Vec<Vec<Vec<Outcome>>>,
}

fn decompose(x: &Matrix) -> Result<(Matrix, Matrix, Vec<f64>, usize)> {
    let svd =
        SVD::try_new(x.clone(), true, true, f64::EPSILON, 1000).ok_or("SVD did not converge")?;
    let s = svd.singular_values.as_slice().to_vec();
    let tol = f64::EPSILON * x.nrows().max(x.ncols()) as f64 * s[0];
    let rank = s.iter().take_while(|&&v| v > tol).count();
    let u = svd.u.as_ref().unwrap().clone();
    let pinv = svd.pseudo_inverse(tol).map_err(str::to_string)?;
    if !pinv.iter().chain(&s).all(|v| v.is_finite()) {
        return Err("nonfinite SVD".into());
    }
    Ok((pinv, u, s, rank))
}

fn store(se: &mut Estimates, key: &str, variance: Matrix) {
    se.insert(key.into(), variance.iter().map(|v| v.sqrt()).collect());
}

fn clustered(se: &mut Estimates, groups: &[String], u: &Matrix, pinv: &Matrix, residual: &Matrix) {
    let (p, n) = pinv.shape();
    let mut rows = BTreeMap::new();
    for (i, g) in groups.iter().enumerate() {
        rows.entry(g).or_insert_with(Vec::new).push(i)
    }
    let count = rows.len();
    if count < 2 {
        return;
    }
    let mut cr1 = Matrix::zeros(p, residual.ncols());
    let mut cr2 = cr1.clone();
    let mut cr3 = cr1.clone();
    let transform = pinv * u;
    let mut estimable = true;
    for idx in rows.values() {
        let block = u.select_rows(idx.iter());
        let score = block.transpose() * residual.select_rows(idx.iter());
        cr1 += (&transform * &score).map(|v| v * v);
        // Work in parameter space, avoiding a dense observations-by-observations hat matrix.
        let eig = (Matrix::identity(p, p) - block.transpose() * block).symmetric_eigen();
        if eig.eigenvalues.min() <= 1e-12 {
            estimable = false;
            continue;
        }
        let rot = &transform * &eig.eigenvectors;
        let projected = eig.eigenvectors.transpose() * score;
        for (target, power) in [(&mut cr2, 0.5), (&mut cr3, 1.)] {
            let weighted = projected.zip_map(
                &Matrix::from_fn(p, residual.ncols(), |i, _| eig.eigenvalues[i]),
                |v, d| v / d.powf(power),
            );
            *target += (&rot * weighted).map(|v| v * v);
        }
    }
    store(
        se,
        "CRV1",
        cr1 * (count as f64 / (count - 1) as f64 * ((n - 1) as f64 / (n - p) as f64)),
    );
    if estimable {
        store(se, "CRV2", cr2);
        store(se, "CRV3", cr3 * ((count - 1) as f64 / count as f64));
    }
}

fn sandwich(
    pinv: &Matrix,
    u: &Matrix,
    residual: &Matrix,
    ticks: &[usize],
    bandwidth: usize,
) -> Estimates {
    let (p, n) = pinv.shape();
    let mut se = Estimates::new();
    let mut hc0 = Matrix::zeros(p, residual.ncols());
    let mut hc2 = hc0.clone();
    let mut hc3 = hc0.clone();
    let mut hac = hc0.clone();
    let leverage: Vec<_> = u.row_iter().map(|r| 1. - r.norm_squared()).collect();
    for k in 0..residual.ncols() {
        for j in 0..p {
            let scores: Vec<_> = (0..n).map(|i| pinv[(j, i)] * residual[(i, k)]).collect();
            for (i, &z) in scores.iter().enumerate() {
                hc0[(j, k)] += z * z;
                if leverage[i] > 1e-12 {
                    hc2[(j, k)] += z * z / leverage[i];
                    hc3[(j, k)] += (z / leverage[i]).powi(2);
                }
                for l in (0..i).rev() {
                    let lag = ticks[i] - ticks[l];
                    if lag > bandwidth {
                        break;
                    }
                    hac[(j, k)] += 2. * (1. - lag as f64 / (bandwidth as f64 + 1.)) * z * scores[l];
                }
            }
        }
    }
    store(&mut se, "HAC", hac + &hc0);
    store(&mut se, "HC1", &hc0 * (n as f64 / (n - p) as f64));
    store(&mut se, "HC0", hc0);
    if leverage.iter().all(|&h| h > 1e-12) {
        store(&mut se, "HC2", hc2);
        store(&mut se, "HC3", hc3);
    }
    se
}

fn bootstrap(x: &Matrix, y: &Matrix, reps: usize, seed: &mut u64) -> Result<Matrix> {
    let mut mean = Matrix::zeros(x.ncols(), y.ncols());
    let mut m2 = mean.clone();
    for r in 1..=reps {
        let idx: Vec<_> = (0..x.nrows())
            .map(|_| ((splitmix(seed) as u128 * x.nrows() as u128) >> 64) as usize)
            .collect();
        let (pinv, _, _, rank) = decompose(&x.select_rows(idx.iter()))?;
        if rank < x.ncols() {
            return Err("rank-deficient bootstrap draw".into());
        }
        let b = pinv * y.select_rows(idx.iter());
        let delta = &b - &mean;
        mean += &delta / r as f64;
        m2 += delta.component_mul(&(b - &mean));
    }
    Ok(m2 / (reps - 1) as f64)
}

/// Numeric series in chronological order. A missing cell invalidates its entire lag window.
pub fn fit_par(
    reader: impl std::io::Read,
    period: usize,
    lags: usize,
    hac: usize,
    bootstrap_reps: usize,
    mut seed: u64,
) -> Result<ParFit> {
    let mut csv = csv::ReaderBuilder::new()
        .trim(csv::Trim::All)
        .from_reader(reader);
    let mut columns: Vec<_> = csv
        .headers()
        .map_err(|e| e.to_string())?
        .iter()
        .map(String::from)
        .collect();
    let clusters = columns.last().is_some_and(|s| s == "cluster");
    if clusters {
        columns.pop();
    }
    let n = columns.len();
    if n == 0
        || period == 0
        || bootstrap_reps == 1
        || columns
            .iter()
            .enumerate()
            .any(|(i, s)| s.is_empty() || s == "cluster" || columns[..i].contains(s))
    {
        return Err("invalid columns, period or bootstrap count".into());
    }
    let mut data = Vec::new();
    let mut labels = Vec::new();
    for row in csv.records() {
        let row = row.map_err(|e| e.to_string())?;
        let values = row.iter().take(n).map(number).collect::<Result<Vec<_>>>()?;
        data.push(values.into_iter().collect::<Option<Vec<_>>>());
        if clusters {
            if row[n].is_empty() {
                return Err("empty cluster".into());
            }
            labels.push(row[n].to_owned());
        }
    }
    if data.len().saturating_sub(lags) < period {
        return Err("insufficient PAR history".into());
    }
    let p = n * lags + 1;
    let mut fits = Vec::new();
    let mut seasons = Vec::new();
    for season in 0..period {
        let mut idx = Vec::new();
        let mut dropped = 0;
        for t in (season..data.len()).step_by(period).filter(|&t| t >= lags) {
            if data[t - lags..=t].iter().all(Option::is_some) {
                idx.push(t)
            } else {
                dropped += 1
            }
        }
        let m = idx.len();
        if m == 0 {
            return Err(format!("season {season} has no complete window"));
        }
        let x = Matrix::from_fn(m, p, |i, j| {
            if j == 0 {
                1.
            } else {
                data[idx[i] - 1 - (j - 1) / n].as_ref().unwrap()[(j - 1) % n]
            }
        });
        let y = Matrix::from_fn(m, n, |i, j| data[idx[i]].as_ref().unwrap()[j]);
        let (pinv, u, singular_values, rank) = decompose(&x)?;
        let b = &pinv * &y;
        let e = &y - &x * &b;
        if !e.iter().all(|v| v.is_finite()) {
            return Err("nonfinite PAR residual".into());
        }
        let mut se = Estimates::new();
        if rank == p && m > p {
            let ticks: Vec<_> = idx.iter().map(|t| t / period).collect();
            se = sandwich(&pinv, &u, &e, &ticks, hac);
            if clusters {
                let groups: Vec<_> = idx.iter().map(|&t| labels[t].clone()).collect();
                clustered(&mut se, &groups, &u, &pinv, &e);
            }
            if bootstrap_reps > 1 {
                store(
                    &mut se,
                    "bootstrap",
                    bootstrap(&x, &y, bootstrap_reps, &mut seed)?,
                )
            }
        }
        let rmse: Vec<_> = e
            .column_iter()
            .map(|c| c.norm() / (m as f64).sqrt())
            .collect();
        if !b
            .iter()
            .chain(&rmse)
            .chain(se.values().flatten())
            .all(|v| v.is_finite())
        {
            return Err("nonfinite PAR estimate".into());
        }
        let ar: Vec<_> = b
            .as_slice()
            .chunks_exact(p)
            .flat_map(|c| c.iter().skip(1).copied())
            .collect();
        let atoms: Vec<_> = (0..m)
            .map(|i| Outcome {
                probability: 1. / m as f64,
                regime: 0,
                ar: ar.clone(),
                offset: (0..n).map(|j| b[(0, j)] + e[(i, j)]).collect(),
            })
            .collect();
        if !atoms.iter().flat_map(|a| &a.offset).all(|v| v.is_finite()) {
            return Err("nonfinite innovation".into());
        }
        seasons.push(vec![atoms]);
        fits.push(SeasonFit {
            observations: m,
            dropped,
            rank,
            singular_values,
            coefficients: b.as_slice().to_vec(),
            rmse,
            standard_errors: se,
        });
    }
    Ok(ParFit {
        columns,
        lags,
        fits,
        seasons,
    })
}
