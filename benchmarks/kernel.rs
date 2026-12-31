use sddp_core::{Cut, Envelope};
use std::{hint::black_box, time::Instant};
fn main() {
    let cuts: Vec<_> = (0usize..256)
        .map(|mask| Cut {
            intercept: mask.count_ones() as f64 * 2.,
            slope: (0..32).map(|i| -(((mask >> (i / 4)) & 1) as f64)).collect(),
        })
        .collect();
    let env = Envelope::new(32, &cuts).unwrap();
    let x: Vec<_> = (0..4096 * 32)
        .map(|i| ((i * 73 + i / 32 * 19) % 1024) as f64 / 1024.)
        .collect();
    let mut out = vec![0.; 4096];
    let parallel = std::env::args().nth(1).as_deref() == Some("parallel");
    for run in 0..10 {
        let now = Instant::now();
        if parallel {
            env.evaluate_parallel(black_box(&x), black_box(&mut out))
                .unwrap()
        } else {
            env.evaluate(black_box(&x), black_box(&mut out)).unwrap()
        }
        let ns = now.elapsed().as_nanos();
        let sum = out.iter().sum::<f64>();
        if run > 0 {
            println!("{ns} {sum}")
        }
    }
}
