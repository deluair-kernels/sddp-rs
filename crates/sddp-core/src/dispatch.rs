use super::*;
use highs::{HighsModelStatus, RowProblem, Sense};

#[derive(PartialEq, Clone, Copy)]
pub(super) enum Need {
    Full,
    State,
    Support,
    Cost,
}

impl System {
    pub(super) fn solve(&self, t: usize, x: &[f64], o: &Outcome, cuts: &[Cut]) -> Result<Dispatch> {
        self.project(t, x, o, cuts, Need::Full)
    }
    pub(super) fn project(
        &self,
        t: usize,
        x: &[f64],
        o: &Outcome,
        cuts: &[Cut],
        need: Need,
    ) -> Result<Dispatch> {
        let s = &self.stages[t];
        let n = self.basins.len();
        let mut lp = RowProblem::new();
        // Fixed columns collect every dependence on incoming state in reduced costs.
        let input: Vec<_> = x.iter().map(|&v| lp.add_column(0., v..=v)).collect();
        let mut next = Vec::with_capacity(x.len());
        let mut balances = Vec::with_capacity(n);
        let mut supply = Vec::with_capacity(2 * n + s.thermal.len() + 1);
        let mut release = Vec::with_capacity(n);
        let mut spill = Vec::with_capacity(n);
        let mut generation = Vec::with_capacity(n);
        let mut charge = Vec::with_capacity(n);
        let mut inflows = Vec::with_capacity(n);
        let h = n * self.lags;
        let history = &input[x.len() - h..];
        for (i, b) in self.basins.iter().enumerate() {
            let v = lp.add_column(0., 0.0..=b.capacity);
            let q = lp.add_column(0., 0.0..=b.release);
            let w = lp.add_column(0., 0.0..);
            let g = lp.add_column(0., 0.0..);
            let c = lp.add_column(0., 0.0..=b.charge);
            let flow = lp.add_column(0., 0.0..);
            inflows.push(flow);
            let mut eq = vec![(flow, 1.)];
            eq.extend(
                history
                    .iter()
                    .zip(&o.ar[i * h..(i + 1) * h])
                    .filter(|(_, a)| **a != 0.)
                    .map(|(&k, &a)| (k, -a)),
            );
            lp.add_row(o.offset[i]..=o.offset[i], eq);
            next.push(v);
            release.push(q);
            spill.push(w);
            generation.push(g);
            charge.push(c);
            balances.push(vec![
                (v, 1.),
                (q, 1.),
                (w, 1.),
                (c, -b.efficiency),
                (input[i], -b.retention),
                (flow, -1.),
            ]);
            supply.extend([(g, 1.), (c, -1.)]);
            for &[a, d, k] in &b.planes {
                lp.add_row(..=k, [(g, 1.), (q, -a), (input[i], -d)]);
            }
        }
        let mut cursor = n;
        for (i, b) in self.basins.iter().enumerate() {
            if let Some(j) = b.lower {
                balances[j].push((charge[i], b.efficiency))
            }
            if let Some(j) = b.downstream {
                let out = [(release[i], -1.), (spill[i], -1.)];
                if b.delay == 0 {
                    balances[j].extend(out)
                } else {
                    balances[j].push((input[cursor], -1.));
                    next.extend_from_slice(&input[cursor + 1..cursor + b.delay]);
                    let end = lp.add_column(0., 0.0..);
                    lp.add_row(0.0..=0.0, [(end, 1.), out[0], out[1]]);
                    next.push(end);
                    cursor += b.delay;
                }
            }
        }
        for row in balances {
            lp.add_row(0.0..=0.0, row)
        }
        if h > 0 {
            for row in &inflows {
                next.push(*row)
            }
            next.extend_from_slice(&history[..h - n]);
        }
        let thermal: Vec<_> = s
            .thermal
            .iter()
            .map(|&[cap, cost]| lp.add_column(cost, 0.0..=cap))
            .collect();
        supply.extend(thermal.iter().map(|&k| (k, 1.)));
        let shed = lp.add_column(s.shortage, 0.0..=s.demand);
        supply.push((shed, 1.));
        lp.add_row(s.demand..=s.demand, supply);
        let theta = lp.add_column(1., 0.0..);
        for cut in cuts {
            let terms = next
                .iter()
                .zip(&cut.slope)
                .filter(|(_, a)| **a != 0.)
                .map(|(&k, &a)| (k, -a));
            lp.add_row(cut.intercept.., std::iter::once((theta, 1.)).chain(terms));
        }
        let mut model = lp
            .try_optimise(Sense::Minimise)
            .map_err(|e| format!("stage {t} model: {e:?}"))?;
        model.make_quiet();
        model.set_threads(std::num::NonZeroU32::MIN);
        model.set_option("primal_feasibility_tolerance", 1e-9);
        model.set_option("dual_feasibility_tolerance", 1e-9);
        let solved = model
            .try_solve()
            .map_err(|e| format!("stage {t} solve: {e:?}"))?;
        if solved.status() != HighsModelStatus::Optimal {
            return Err(format!(
                "stage {t}: {:?}, check inflow support and units",
                solved.status()
            ));
        }
        let sol = solved.get_solution();
        if !solved.objective_value().is_finite()
            || !sol
                .columns()
                .iter()
                .chain(&sol.dual_columns()[..x.len()])
                .all(|v| v.is_finite())
        {
            return Err(format!("stage {t}: nonfinite solution"));
        }
        let cost = thermal
            .iter()
            .zip(&s.thermal)
            .fold(sol.columns()[shed.index()] * s.shortage, |acc, (k, p)| {
                acc + sol.columns()[k.index()] * p[1]
            });
        if !cost.is_finite() {
            return Err(format!("stage {t}: immediate cost overflow"));
        }
        let values =
            |keys: Vec<highs::Col>| keys.into_iter().map(|k| sol.columns()[k.index()]).collect();
        let details = |keys| {
            if need == Need::Full {
                values(keys)
            } else {
                Vec::new()
            }
        };
        let value = solved.objective_value();
        Ok(Dispatch {
            regime: o.regime,
            inflow: details(inflows),
            next: if need == Need::Support {
                vec![]
            } else {
                values(next)
            },
            thermal: details(thermal),
            generation: details(generation),
            release: details(release),
            charge: details(charge),
            spill: details(spill),
            shortage: sol.columns()[shed.index()],
            cost,
            value,
            gradient: if matches!(need, Need::Full | Need::Support) {
                sol.dual_columns()[..x.len()].to_vec()
            } else {
                vec![]
            },
        })
    }
}
