use sddp_core::{Grid, System, fit_par};
use std::{fs::File, io::stdout};

const USAGE: &str = "usage: sddp MODEL.json ITERATIONS PATHS SEED [EVAL_PATHS [GRID.csv START]] [--tree LP_BUDGET]\n       sddp grid GRID.csv MAX_GAP\n       sddp fit-par SERIES.csv PERIOD LAGS HAC_LAGS BOOTSTRAPS SEED";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args: Vec<_> = std::env::args().collect();
    let budget = if args.len() >= 7 && args[args.len() - 2] == "--tree" {
        let value = args.pop().unwrap().parse::<usize>()?;
        args.pop();
        Some(value)
    } else {
        None
    };
    if matches!(args.get(1).map(String::as_str), Some("fit-par" | "grid")) && budget.is_some() {
        return Err(USAGE.into());
    }
    let out = stdout().lock();
    match args.get(1).map(String::as_str) {
        Some("fit-par") if args.len() == 8 => {
            let fit = fit_par(
                File::open(&args[2])?,
                args[3].parse()?,
                args[4].parse()?,
                args[5].parse()?,
                args[6].parse()?,
                args[7].parse()?,
            )?;
            serde_json::to_writer(out, &fit)?;
        }
        Some("grid") if args.len() == 4 => {
            serde_json::to_writer(out, &Grid::read(File::open(&args[2])?, args[3].parse()?)?)?;
        }
        Some("grid" | "fit-par") => return Err(USAGE.into()),
        Some(_) if [5, 6, 8].contains(&args.len()) => {
            let mut model: System = serde_json::from_reader(File::open(&args[1])?)?;
            let seed: u64 = args[4].parse()?;
            if args.len() == 8 {
                let grid = Grid::read(File::open(&args[6])?, 0)?;
                let start: usize = args[7].parse()?;
                let window = grid
                    .net_mw
                    .get(start..)
                    .and_then(|x| x.get(..model.stages.len()))
                    .ok_or("grid window out of range")?;
                for (stage, &mw) in model.stages.iter_mut().zip(window) {
                    stage.demand = mw
                }
            }
            let policy = model.train(args[2].parse()?, args[3].parse()?, seed)?;
            let path = model.simulate(&policy, !seed)?;
            let mut result = serde_json::json!({"policy":policy,"path":path});
            if let Some(count) = args.get(5) {
                result["evaluation"] = serde_json::to_value(model.evaluate(
                    &policy,
                    count.parse()?,
                    seed ^ 0xd1b54a32d192ed03,
                )?)?;
            }
            if let Some(budget) = budget {
                result["tree_value"] = serde_json::to_value(model.evaluate_tree(&policy, budget)?)?;
            }
            serde_json::to_writer(out, &result)?;
        }
        _ => return Err(USAGE.into()),
    }
    Ok(())
}
