use sddp_core::System;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 5 {
        return Err("usage: sddp MODEL.json ITERATIONS PATHS SEED".into());
    }
    let model: System = serde_json::from_reader(std::fs::File::open(&args[1])?)?;
    let seed: u64 = args[4].parse()?;
    let policy = model.train(args[2].parse()?, args[3].parse()?, seed)?;
    let path = model.simulate(&policy, !seed)?;
    serde_json::to_writer(
        std::io::stdout().lock(),
        &serde_json::json!({"policy":policy,"path":path}),
    )?;
    Ok(())
}
