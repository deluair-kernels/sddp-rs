use super::Result;
use chrono::{NaiveDateTime, TimeDelta};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

pub(crate) fn number(cell: &str) -> Result<Option<f64>> {
    let cell = cell.trim();
    if cell.is_empty()
        || ["na", "nan", "null", "n/a", "."]
            .iter()
            .any(|m| cell.eq_ignore_ascii_case(m))
    {
        return Ok(None);
    }
    cell.parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .map(Some)
        .ok_or_else(|| format!("invalid number {cell}"))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Hour {
    hour_idx: usize,
    lst_timestamp: String,
    demand_mw: String,
    wind_mw: String,
    solar_mw: String,
    vre_mw: String,
}

#[derive(Serialize)]
pub struct Grid {
    pub net_mw: Vec<f64>,
    pub filled: Vec<usize>,
}

impl Grid {
    /// Recover missing VRE totals from wind and solar. Interpolate only bounded interior gaps.
    pub fn read(reader: impl std::io::Read, max_gap: usize) -> Result<Self> {
        let mut csv = csv::ReaderBuilder::new()
            .trim(csv::Trim::All)
            .from_reader(reader);
        let mut net = Vec::new();
        let mut filled = Vec::new();
        let mut prev = None;
        let mut gap = 0;
        for (i, item) in csv.deserialize::<Hour>().enumerate() {
            let row = item.map_err(|e| e.to_string())?;
            let time = NaiveDateTime::parse_from_str(&row.lst_timestamp, "%Y-%m-%d %H:%M")
                .map_err(|e| e.to_string())?;
            if i != row.hour_idx || prev.is_some_and(|p| time - p != TimeDelta::hours(1)) {
                return Err(format!("noncontiguous grid hour {i}"));
            }
            prev = Some(time);
            let demand = number(&row.demand_mw)?;
            let wind = number(&row.wind_mw)?;
            let solar = number(&row.solar_mw)?;
            let vre = number(&row.vre_mw)?;
            let sum = wind.zip(solar).map(|(w, s)| w + s);
            if demand.is_some_and(|v| v < 0.)
                || vre.zip(sum).is_some_and(|(a, b)| (a - b).abs() > 1e-8)
            {
                return Err(format!("invalid demand or VRE identity at hour {i}"));
            }
            let Some((d, v)) = demand.zip(vre.or(sum)) else {
                gap += 1;
                if net.is_empty() || gap > max_gap {
                    return Err(format!("missing net load at hour {i}"));
                }
                filled.push(i);
                continue;
            };
            let load = d - v;
            if !load.is_finite() {
                return Err(format!("net load overflow at hour {i}"));
            }
            if gap > 0 {
                let start: f64 = *net.last().unwrap();
                for k in 1..=gap {
                    net.push(start + (load - start) * (k as f64 / (gap + 1) as f64));
                }
                gap = 0;
            }
            net.push(load);
        }
        if gap != 0 || net.is_empty() || net.iter().any(|x| !x.is_finite()) {
            return Err("empty grid, invalid interpolation or trailing gap".into());
        }
        Ok(Self {
            net_mw: net,
            filled,
        })
    }
}

/// Exact rolling Bellman recursion for a lossless store with unlimited power.
/// At each hour future shortfall is max(base, empty - inventory).
pub struct StorageScreen {
    load: Vec<f64>,
    firm: [f64; 16],
    capacity: f64,
    initial: f64,
    horizon: usize,
}
impl StorageScreen {
    pub fn new(
        load: Vec<f64>,
        firm: [f64; 16],
        capacity: f64,
        initial: f64,
        horizon: usize,
    ) -> Result<Self> {
        if horizon == 0
            || horizon > load.len()
            || !capacity.is_finite()
            || !(0.0..=capacity).contains(&initial)
            || !firm.iter().all(|&v| super::nonnegative(v))
            || !load.iter().all(|v| v.is_finite())
        {
            return Err("invalid load, firm supply, storage or horizon".into());
        }
        // Bound every partial max-plus product before entering the SIMD kernel.
        let limit = f64::MAX / (4. * horizon as f64);
        if capacity > limit || firm.iter().chain(&load).any(|v| v.abs() > limit) {
            return Err("rescale storage inputs to avoid overflow".into());
        }
        Ok(Self {
            load,
            firm,
            capacity,
            initial,
            horizon,
        })
    }
    pub fn windows(&self) -> usize {
        self.load.len() - self.horizon + 1
    }
    pub fn evaluate(&self, out: &mut [[f64; 16]], parallel: bool) -> Result<()> {
        if out.len() != self.windows() {
            return Err("invalid window count".into());
        }
        let h = self.horizon;
        use wide::f64x4 as V;
        let firm = self.firm.as_chunks::<4>().0;
        let capacity = V::splat(self.capacity);
        let initial = V::splat(self.initial);
        let block = |scratch: &mut [[V; 2]], i: usize, rows: &mut [[f64; 16]]| {
            let load = &self.load[i * h..];
            // A stage maps [empty, base] through the max-plus matrix
            // [[net deficit, 0], [net deficit - capacity, 0]].
            // Window j joins suffix j..h of this block to prefix 0..j of the next.
            for lane in [0, 2] {
                let mut a = [V::ZERO; 2];
                let mut b = [V::splat(f64::NEG_INFINITY); 2];
                let mut c = b;
                let mut d = a;
                let second = &mut scratch[..rows.len()];
                for j in (0..h).rev() {
                    let mw = load[j];
                    for k in 0..2 {
                        let delta = V::splat(mw) - V::new(firm[lane + k]);
                        let u = a[k] + delta;
                        let v = b[k] + delta;
                        a[k] = u.fast_max(c[k]);
                        b[k] = v.fast_max(d[k]);
                        c[k] = (u - capacity).fast_max(c[k]);
                        d[k] = (v - capacity).fast_max(d[k]);
                    }
                    if j < rows.len() {
                        for k in 0..2 {
                            rows[j].as_chunks_mut::<4>().0[lane + k] =
                                (a[k] - initial).fast_max(c[k]).to_array();
                            second[j][k] = (b[k] - initial).fast_max(d[k]);
                        }
                    }
                }
                a = [V::ZERO; 2];
                b = [V::splat(f64::NEG_INFINITY); 2];
                c = b;
                d = a;
                for j in 0..rows.len() {
                    for k in 0..2 {
                        let value = &mut rows[j].as_chunks_mut::<4>().0[lane + k];
                        *value = (V::new(*value) + a[k].fast_max(b[k]))
                            .fast_max(second[j][k] + c[k].fast_max(d[k]))
                            .to_array();
                    }
                    if j + 1 < rows.len() {
                        let mw = load[h + j];
                        for k in 0..2 {
                            let delta = V::splat(mw) - V::new(firm[lane + k]);
                            let u = a[k].fast_max(b[k] - capacity) + delta;
                            let v = c[k].fast_max(d[k] - capacity) + delta;
                            b[k] = a[k].fast_max(b[k]);
                            d[k] = c[k].fast_max(d[k]);
                            a[k] = u;
                            c[k] = v;
                        }
                    }
                }
            }
        };
        let chunk = |i: usize, rows: &mut [[f64; 16]]| {
            let mut scratch = [[V::ZERO; 2]; 256];
            let mut large;
            let buf = if h <= 256 {
                &mut scratch[..]
            } else {
                large = vec![[V::ZERO; 2]; h.min(rows.len())];
                &mut large[..]
            };
            for (offset, part) in rows.chunks_mut(h).enumerate() {
                block(buf, i + offset, part)
            }
        };
        if parallel {
            let count = self
                .windows()
                .div_ceil(h)
                .div_ceil(rayon::current_num_threads());
            out.par_chunks_mut(h.saturating_mul(count))
                .enumerate()
                .for_each(|(i, rows)| chunk(i * count, rows));
        } else {
            chunk(0, out)
        }
        Ok(())
    }
}
