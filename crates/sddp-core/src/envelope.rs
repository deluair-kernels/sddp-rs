use super::{Cut, Result};
/// Packed, read-only envelope for repeated water-value queries.
pub struct Envelope {
    dim: usize,
    blocks: Vec<Block>,
}
struct Block {
    intercept: [f64; 16],
    indices: Vec<usize>,
    slopes: Vec<[f64; 16]>,
}
impl Envelope {
    pub fn new(dim: usize, cuts: &[Cut]) -> Result<Self> {
        if dim == 0
            || cuts.iter().any(|c| {
                c.slope.len() != dim
                    || !c.intercept.is_finite()
                    || !c.slope.iter().all(|a| a.is_finite())
            })
        {
            return Err("invalid envelope".into());
        }
        let mut blocks = Vec::with_capacity(cuts.len().div_ceil(16));
        for group in cuts.chunks(16) {
            let mut block = Block {
                intercept: [0.; 16],
                indices: Vec::new(),
                slopes: Vec::new(),
            };
            for (k, c) in group.iter().enumerate() {
                block.intercept[k] = c.intercept
            }
            for j in 0..dim {
                let mut a = [0.; 16];
                for (k, c) in group.iter().enumerate() {
                    a[k] = c.slope[j]
                }
                if a.iter().any(|&v| v != 0.) {
                    block.indices.push(j);
                    block.slopes.push(a);
                }
            }
            blocks.push(block);
        }
        Ok(Self { dim, blocks })
    }
    /// One state per row. The zero lower bound also fills unused lanes.
    pub fn evaluate(&self, states: &[f64], out: &mut [f64]) -> Result<()> {
        if states.len() != self.dim.checked_mul(out.len()).ok_or("size overflow")?
            || !states.iter().all(|v| v.is_finite())
        {
            return Err("invalid states".into());
        }
        let pairs = out.len() / 2 * 2;
        self.batch::<2>(&states[..pairs * self.dim], &mut out[..pairs]);
        self.batch::<1>(&states[pairs * self.dim..], &mut out[pairs..]);
        Ok(())
    }
    /// Split independent state rows across the Rayon pool.
    pub fn evaluate_parallel(&self, states: &[f64], out: &mut [f64]) -> Result<()> {
        use rayon::prelude::*;
        if Some(states.len()) != self.dim.checked_mul(out.len()) {
            return Err("invalid states".into());
        }
        if out.len() < 128 {
            return self.evaluate(states, out);
        }
        states
            .par_chunks(64 * self.dim)
            .zip(out.par_chunks_mut(64))
            .try_for_each(|(x, y)| self.evaluate(x, y))
    }
    fn batch<const N: usize>(&self, states: &[f64], out: &mut [f64]) {
        for (x, y) in states
            .chunks_exact(self.dim * N)
            .zip(out.as_chunks_mut::<N>().0.iter_mut())
        {
            let mut best = [[0f64; 16]; N];
            for block in &self.blocks {
                let mut v = [block.intercept; N];
                for (&j, a) in block.indices.iter().zip(&block.slopes) {
                    for i in 0..N {
                        let z = x[i * self.dim + j];
                        for (b, &coef) in v[i].iter_mut().zip(a) {
                            #[cfg(any(target_arch = "aarch64", target_feature = "fma"))]
                            {
                                *b = z.mul_add(coef, *b)
                            }
                            #[cfg(not(any(target_arch = "aarch64", target_feature = "fma")))]
                            {
                                *b += z * coef
                            }
                        }
                    }
                }
                for i in 0..N {
                    for k in 0..16 {
                        best[i][k] = best[i][k].max(v[i][k])
                    }
                }
            }
            for i in 0..N {
                y[i] = best[i].into_iter().fold(0., f64::max)
            }
        }
    }
}
