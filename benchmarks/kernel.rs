use sddp_core::{Grid, StorageScreen};
use std::{
    fs::File,
    hint::black_box,
    io::{BufWriter, Write},
    time::Instant,
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let parallel = args[1] == "parallel";
    let mut cases = Vec::new();
    for path in &args[3..] {
        let grid = Grid::read(File::open(path)?, 0)?;
        let mut sorted = grid.net_mw.clone();
        sorted.sort_unstable_by(f64::total_cmp);
        let quantile = |p: usize| sorted[(sorted.len() * p).div_ceil(100) - 1];
        let firm = std::array::from_fn(|i| quantile(50 + 3 * i));
        let cap = 4. * (quantile(90) - quantile(50));
        let screen = StorageScreen::new(grid.net_mw, firm, cap, cap / 2., 168)?;
        let out = vec![[0.; 16]; screen.windows()];
        cases.push((screen, out));
    }
    for run in 0..10 {
        let start = Instant::now();
        for _ in 0..16 {
            for (screen, out) in &mut cases {
                black_box(screen).evaluate(black_box(out), parallel)?;
            }
        }
        let ns = start.elapsed().as_nanos();
        let sum: f64 = cases
            .iter()
            .flat_map(|(_, rows)| rows.iter().flatten())
            .sum();
        if run > 0 {
            println!("{ns} {sum}")
        }
    }
    let mut file = BufWriter::new(File::create(&args[2])?);
    for (_, rows) in cases {
        for v in rows.iter().flatten() {
            file.write_all(&v.to_ne_bytes())?
        }
    }
    file.flush()?;
    Ok(())
}
