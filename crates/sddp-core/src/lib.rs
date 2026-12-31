//! Finite horizon, observation-before-dispatch stochastic scheduling.
mod dispatch;
use dispatch::Need;
mod envelope;
mod grid;
mod par;
pub use envelope::Envelope;
pub use grid::{Grid, StorageScreen};
pub use par::{ParFit, SeasonFit, fit_par};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Basin {
    pub capacity: f64,
    pub release: f64,
    /// [release coefficient, beginning volume coefficient, intercept]
    pub planes: Vec<[f64; 3]>,
    pub downstream: Option<usize>,
    pub delay: usize,
    /// Optional lower pool for reversible pumping. None allows external charging.
    pub lower: Option<usize>,
    pub charge: f64,
    pub efficiency: f64,
    pub retention: f64,
}

#[derive(Serialize, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Outcome {
    pub probability: f64,
    pub regime: usize,
    /// Period and regime dependent intercept plus joint innovation.
    pub offset: Vec<f64>,
    /// Row-major matrix mapping lag-major history into current inflows.
    pub ar: Vec<f64>,
}
#[derive(Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Stage {
    pub demand: f64,
    pub shortage: f64,
    /// [energy limit, marginal cost]
    pub thermal: Vec<[f64; 2]>,
}
#[derive(Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct System {
    pub basins: Vec<Basin>,
    pub stages: Vec<Stage>,
    /// period, prior regime, joint outcomes
    pub seasons: Vec<Vec<Vec<Outcome>>>,
    pub lags: usize,
    pub initial: Vec<f64>,
    pub regime: usize,
    pub alpha: f64,
    pub risk: f64,
}
#[derive(Serialize)]
pub struct Dispatch {
    pub regime: usize,
    pub inflow: Vec<f64>,
    pub next: Vec<f64>,
    pub generation: Vec<f64>,
    pub release: Vec<f64>,
    pub spill: Vec<f64>,
    pub charge: Vec<f64>,
    pub thermal: Vec<f64>,
    pub shortage: f64,
    pub cost: f64,
    pub value: f64,
    pub gradient: Vec<f64>,
}
#[derive(Serialize, Deserialize, Clone, PartialEq)]
pub struct Cut {
    pub intercept: f64,
    pub slope: Vec<f64>,
}
impl Cut {
    pub fn value(&self, x: &[f64]) -> f64 {
        assert_eq!(x.len(), self.slope.len());
        self.slope
            .iter()
            .zip(x)
            .fold(self.intercept, |s, (a, b)| s + a * b)
    }
}
#[derive(Serialize, Deserialize)]
pub struct Policy {
    pub cuts: Vec<Vec<Vec<Cut>>>,
    pub bounds: Vec<f64>,
}
#[derive(Serialize)]
pub struct Evaluation {
    pub paths: usize,
    pub mean_cost: f64,
    pub standard_error: f64,
    pub mean_shortage: f64,
}
type Result<T> = std::result::Result<T, String>;
fn nonnegative(x: f64) -> bool {
    x.is_finite() && x >= 0.0
}
impl System {
    pub fn validate(&self) -> Result<()> {
        let n = self.basins.len();
        let regimes = self.seasons.first().map_or(0, Vec::len);
        if n == 0
            || self.stages.is_empty()
            || self.regime >= regimes
            || !(0.0..1.0).contains(&self.alpha)
            || !(0.0..=1.0).contains(&self.risk)
        {
            return Err("invalid horizon, initial regime or risk parameters".into());
        }
        let dim = self.initial.len();
        let h = n.checked_mul(self.lags).ok_or("lag count overflow")?;
        if self
            .basins
            .iter()
            .try_fold(n.checked_add(h).ok_or("dimension overflow")?, |s, b| {
                s.checked_add(b.delay)
            })
            != Some(dim)
            || !self.initial.iter().copied().all(nonnegative)
        {
            return Err("invalid initial state".into());
        }
        for (i, b) in self.basins.iter().enumerate() {
            if ![b.capacity, b.release, b.charge]
                .into_iter()
                .all(nonnegative)
                || self.initial[i] > b.capacity
                || !(0.0..=1.0).contains(&b.retention)
                || !(0.0..=1.0).contains(&b.efficiency)
                || b.efficiency == 0.0
                || b.lower.is_some_and(|j| j >= n || j == i)
                || b.downstream.is_none() && b.delay != 0
                || b.planes.is_empty()
                || !b.planes.iter().flatten().copied().all(nonnegative)
                || !b.planes.iter().any(|p| p[1] == 0.0 && p[2] == 0.0)
            {
                return Err(format!("invalid basin {i} or missing zero-flow cap"));
            }
            let mut node = Some(i);
            for _ in 0..n {
                let Some(j) = node else { break };
                node = self
                    .basins
                    .get(j)
                    .ok_or("invalid downstream index")?
                    .downstream
            }
            if node.is_some() {
                return Err("cyclic downstream routing".into());
            }
        }
        for s in &self.stages {
            if !nonnegative(s.demand)
                || !nonnegative(s.shortage)
                || !s.thermal.iter().flatten().copied().all(nonnegative)
            {
                return Err("invalid dispatch costs or limits".into());
            }
        }
        for season in &self.seasons {
            if season.len() != regimes {
                return Err("inconsistent regime count".into());
            }
            for row in season {
                // Equal-mass empirical rows can have hundreds of thousands of atoms.
                let (mut total, mut correction) = (0., 0.);
                for outcome in row {
                    let p = outcome.probability - correction;
                    let next = total + p;
                    correction = (next - total) - p;
                    total = next;
                }
                if (total - 1.0).abs() > 1e-12 {
                    return Err("transition probabilities must sum to one".into());
                }
                for o in row {
                    if !(o.probability > 0.0 && o.probability <= 1.0)
                        || o.regime >= regimes
                        || o.offset.len() != n
                        || Some(o.ar.len()) != n.checked_mul(h)
                        || !o.offset.iter().chain(&o.ar).all(|v| v.is_finite())
                    {
                        return Err("invalid joint outcome".into());
                    }
                }
            }
        }
        Ok(())
    }
    fn row(&self, t: usize, r: usize) -> &[Outcome] {
        &self.seasons[t % self.seasons.len()][r]
    }
    fn walk(
        &self,
        p: &Policy,
        mut seed: u64,
        need: Need,
        mut visit: impl FnMut(Dispatch),
    ) -> Result<()> {
        let mut x = self.initial.clone();
        let mut r = self.regime;
        for t in 0..self.stages.len() {
            let row = self.row(t, r);
            let mut u = (splitmix(&mut seed) >> 11) as f64 / (1u64 << 53) as f64;
            let o = row
                .iter()
                .find(|o| {
                    u -= o.probability;
                    u < 0.0
                })
                .unwrap_or(row.last().unwrap());
            let d = self.project(t, &x, o, &p.cuts[t + 1][o.regime], need)?;
            x.clone_from(&d.next);
            visit(d);
            r = o.regime;
        }
        Ok(())
    }
    fn check_policy(&self, p: &Policy) -> Result<()> {
        self.validate()?;
        if p.cuts.len() != self.stages.len() + 1
            || p.cuts.last().unwrap().iter().any(|pool| !pool.is_empty())
            || p.cuts.iter().any(|s| {
                s.len() != self.seasons[0].len()
                    || s.iter().flatten().any(|c| {
                        c.slope.len() != self.initial.len()
                            || !c.intercept.is_finite()
                            || !c.slope.iter().all(|s| s.is_finite())
                    })
            })
        {
            return Err("invalid policy coefficients or dimensions".into());
        }
        Ok(())
    }

    /// Dispatch the indexed joint outcome from the prior regime's transition row.
    pub fn dispatch(
        &self,
        p: &Policy,
        t: usize,
        prior: usize,
        outcome: usize,
        state: &[f64],
    ) -> Result<Dispatch> {
        self.check_policy(p)?;
        if t >= self.stages.len() || prior >= self.seasons[0].len() {
            return Err("invalid stage or regime".into());
        }
        if state.len() != self.initial.len()
            || !state.iter().copied().all(nonnegative)
            || self.basins.iter().zip(state).any(|(b, &v)| v > b.capacity)
        {
            return Err("invalid state".into());
        }
        let o = self.row(t, prior).get(outcome).ok_or("invalid outcome")?;
        self.solve(t, state, o, &p.cuts[t + 1][o.regime])
    }

    /// Simulate the trained policy on a fresh random stream.
    pub fn simulate(&self, p: &Policy, seed: u64) -> Result<Vec<Dispatch>> {
        self.check_policy(p)?;
        let mut path = Vec::with_capacity(self.stages.len());
        self.walk(p, seed, Need::Full, |d| path.push(d))?;
        Ok(path)
    }
    /// Nominal Monte Carlo uncertainty, conditional on the frozen policy.
    pub fn evaluate(&self, p: &Policy, paths: usize, mut seed: u64) -> Result<Evaluation> {
        self.check_policy(p)?;
        if paths < 2 {
            return Err("evaluation needs at least two paths".into());
        }
        let seeds: Vec<_> = (0..paths).map(|_| splitmix(&mut seed)).collect();
        let totals = seeds
            .into_par_iter()
            .map(|s| {
                let (mut cost, mut shortage) = (0., 0.);
                self.walk(p, s, Need::Cost, |d| {
                    cost += d.cost;
                    shortage += d.shortage
                })?;
                Ok((cost, shortage))
            })
            .collect::<Result<Vec<_>>>()?;
        let (mut mean, mut m2, mut shed) = (0., 0., 0.);
        for (i, (cost, shortage)) in totals.into_iter().enumerate() {
            let n = (i + 1) as f64;
            let delta = cost - mean;
            mean += delta / n;
            m2 += delta * (cost - mean);
            shed += (shortage - shed) / n;
        }
        if !mean.is_finite() || !m2.is_finite() || !shed.is_finite() {
            return Err("simulation totals overflow".into());
        }
        Ok(Evaluation {
            paths,
            mean_cost: mean,
            standard_error: (m2 / (paths - 1) as f64 / paths as f64).sqrt(),
            mean_shortage: shed,
        })
    }
    /// Exhaustive policy value under the same nested risk law as the lower bound.
    /// Each joint outcome consumes one LP from the caller's budget.
    pub fn evaluate_tree(&self, p: &Policy, mut budget: usize) -> Result<f64> {
        self.check_policy(p)?;
        struct Node {
            regime: usize,
            state: Vec<f64>,
            cost: f64,
            prob: f64,
            branches: Vec<(f64, f64, ())>,
        }
        let mut stack = vec![Node {
            regime: self.regime,
            state: self.initial.clone(),
            cost: 0.,
            prob: 1.,
            branches: vec![],
        }];
        loop {
            let t = stack.len() - 1;
            let top = stack.last().unwrap();
            if t < self.stages.len()
                && let Some(o) = self.row(t, top.regime).get(top.branches.len())
            {
                budget = budget
                    .checked_sub(1)
                    .ok_or("policy tree exceeds LP budget")?;
                let d = self.project(t, &top.state, o, &p.cuts[t + 1][o.regime], Need::Cost)?;
                stack.push(Node {
                    regime: o.regime,
                    state: d.next,
                    cost: d.cost,
                    prob: o.probability,
                    branches: vec![],
                });
                continue;
            }
            let mut node = stack.pop().unwrap();
            self.risk_weights(&mut node.branches);
            let value = node
                .branches
                .iter()
                .fold(node.cost, |v, (q, w, _)| v + q * w);
            if !value.is_finite() {
                return Err("tree cost overflow".into());
            }
            let Some(parent) = stack.last_mut() else {
                return Ok(value);
            };
            parent.branches.push((value, node.prob, ()));
        }
    }
    fn risk_weights<T>(&self, parts: &mut [(f64, f64, T)]) {
        if self.risk == 0. || self.alpha == 0. {
            return;
        }
        parts.sort_by(|a, b| b.0.total_cmp(&a.0));
        let tail = 1. - self.alpha;
        let mut left = tail;
        for (_, prob, _) in parts {
            let mass = left.min(*prob);
            left -= mass;
            *prob = (1. - self.risk) * *prob + self.risk * (mass / tail);
        }
    }
    fn support(&self, t: usize, r: usize, x: &[f64], p: &Policy) -> Result<Cut> {
        let mut parts = Vec::with_capacity(self.row(t, r).len());
        for o in self.row(t, r) {
            let d = self.project(t, x, o, &p.cuts[t + 1][o.regime], Need::Support)?;
            parts.push((d.value, o.probability, d.gradient));
        }
        self.risk_weights(&mut parts);
        let mut c = Cut {
            intercept: 0.0,
            slope: vec![0.0; x.len()],
        };
        for (value, w, g) in parts {
            c.intercept += w * value;
            for (s, a) in c.slope.iter_mut().zip(g) {
                *s += w * a
            }
        }
        c.intercept -= c.slope.iter().zip(x).map(|(a, b)| a * b).sum::<f64>();
        if !c.intercept.is_finite() || !c.slope.iter().all(|a| a.is_finite()) {
            return Err(format!("stage {t}: nonfinite cut"));
        }
        Ok(c)
    }
    pub fn train(&self, iterations: usize, paths: usize, mut seed: u64) -> Result<Policy> {
        self.validate()?;
        if iterations == 0 || paths == 0 {
            return Err("positive iterations and paths required".into());
        }
        let regimes = self.seasons[0].len();
        let mut policy = Policy {
            cuts: vec![vec![vec![]; regimes]; self.stages.len() + 1],
            bounds: vec![],
        };
        for _ in 0..iterations {
            let seeds: Vec<_> = (0..paths).map(|_| splitmix(&mut seed)).collect();
            let trials = seeds
                .into_par_iter()
                .map(|s| {
                    let mut trial = Vec::with_capacity(self.stages.len());
                    self.walk(&policy, s, Need::State, |d| trial.push((d.regime, d.next)))?;
                    Ok(trial)
                })
                .collect::<Result<Vec<_>>>()?;
            for t in (0..self.stages.len()).rev() {
                // Preserve input order and never pair histories with unvisited regimes.
                let mut states = Vec::new();
                if t == 0 {
                    states.push((self.regime, &self.initial));
                } else {
                    let mut seen = std::collections::HashSet::with_capacity(paths);
                    for path in &trials {
                        let (r, x) = &path[t - 1];
                        let key: Vec<_> = x
                            .iter()
                            .map(|&v| if v == 0. { 0 } else { v.to_bits() })
                            .collect();
                        if seen.insert((*r, key)) {
                            states.push((*r, x))
                        }
                    }
                }
                let new = states
                    .into_par_iter()
                    .map(|(r, x)| self.support(t, r, x, &policy).map(|c| (r, c)))
                    .collect::<Result<Vec<_>>>()?;
                for (r, c) in new {
                    let pool = &mut policy.cuts[t][r];
                    if !pool.contains(&c) {
                        pool.push(c)
                    }
                }
            }
            policy.bounds.push(
                policy.cuts[0][self.regime]
                    .iter()
                    .map(|c| c.value(&self.initial))
                    .fold(0.0, f64::max),
            );
        }
        Ok(policy)
    }
}
fn splitmix(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests;
