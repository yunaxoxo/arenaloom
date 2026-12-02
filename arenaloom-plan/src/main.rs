//! `arenaloom plan` and `arenaloom train`. Finished.
//!
//! Standard output: the JSON trace (unless `--out`); `train` also prints one
//! `{"step", "loss"}` line per step to standard error. Exit codes: 0 success,
//! 1 an error (including an unbuilt piece, named), 2 usage.

use std::collections::HashMap;
use std::process::ExitCode;

use arenaloom::arena::Arena;
use arenaloom::exec::train_step;
use arenaloom_plan::data::{Rng, aligned_arena, init_params, write_batch};
use arenaloom_plan::graph::Mlp;
use arenaloom_plan::plan::{Options, Packer, build};
use arenaloom_plan::trace::{Trace, plan_trace};

const USAGE: &str =
    "usage: arenaloom (plan | train) [--widths 8,64,64,64,1] [--batch 16] [--budget BYTES]
       [--lr 0.05] [--steps 300] [--seed 7] [--out FILE]

  plan   plan the step twice (bump allocation, best-fit packing) and print the trace
  train  plan with best-fit packing and train on the toy task, then print the trace";

fn parse() -> Result<(String, HashMap<String, String>), String> {
    let mut it = std::env::args().skip(1);
    let command = it.next().ok_or("missing command")?;
    if command != "plan" && command != "train" {
        return Err(format!("unknown command {command:?}"));
    }
    let mut values = HashMap::new();
    while let Some(flag) = it.next() {
        let name = flag
            .strip_prefix("--")
            .ok_or(format!("unexpected {flag:?}"))?;
        values.insert(
            name.to_string(),
            it.next().ok_or(format!("{flag} needs a value"))?,
        );
    }
    Ok((command, values))
}

fn get<T: std::str::FromStr>(
    v: &HashMap<String, String>,
    name: &str,
    default: T,
) -> Result<T, String> {
    v.get(name).map_or(Ok(default), |s| {
        s.parse().map_err(|_| format!("bad --{name}"))
    })
}

fn run(command: &str, v: &HashMap<String, String>) -> Result<String, String> {
    let widths: Vec<usize> = v
        .get("widths")
        .map_or("8,64,64,64,1", String::as_str)
        .split(',')
        .map(|w| w.trim().parse().map_err(|_| "bad --widths".to_string()))
        .collect::<Result<_, _>>()?;
    let mlp = Mlp::new(get(v, "batch", 16)?, widths)?;
    let budget: Option<usize> = v
        .get("budget")
        .map(|b| b.parse())
        .transpose()
        .map_err(|_| "bad --budget")?;
    let lr = get(v, "lr", 0.05f32)?;
    let options = |packer| Options {
        learning_rate: lr,
        packer,
        budget_bytes: budget,
    };

    let mut plans = Vec::new();
    let mut losses = Vec::new();
    if command == "plan" {
        let bump = build(&mlp, &options(Packer::Bump)).map_err(|e| e.to_string())?;
        plans.push(plan_trace(&bump, "bump"));
    }
    let packed = build(&mlp, &options(Packer::BestFit)).map_err(|e| e.to_string())?;
    plans.push(plan_trace(&packed, "best-fit"));

    if command == "train" {
        let (mut buf, start) = aligned_arena(packed.arena_bytes);
        let bytes = &mut buf[start..start + packed.arena_bytes];
        let mut rng = Rng::new(get(v, "seed", 7u64)?);
        init_params(&packed, bytes, &mut rng);
        let plan = packed.as_plan();
        for step in 0..get(v, "steps", 300usize)? {
            write_batch(&packed, bytes, &mut rng);
            let mut arena = Arena::new(bytes).map_err(|e| format!("{e:?}"))?;
            let loss = train_step(&plan, &mut arena).map_err(|e| format!("{e:?}"))?;
            eprintln!("{{\"step\":{step},\"loss\":{loss}}}");
            losses.push(loss);
        }
    }
    let trace = Trace {
        source: "live",
        mlp,
        budget_bytes: budget,
        plans,
        losses,
    };
    serde_json::to_string(&trace).map_err(|e| e.to_string())
}

fn main() -> ExitCode {
    let (command, values) = match parse() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("arenaloom: {e}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    std::panic::set_hook(Box::new(|_| {}));
    let json = match std::panic::catch_unwind(|| run(&command, &values)) {
        Ok(Ok(json)) => json,
        Ok(Err(e)) => {
            eprintln!("arenaloom: {e}");
            return ExitCode::from(1);
        }
        Err(panic) => {
            let msg = panic
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_else(|| "a panic".into());
            match msg.strip_prefix("not yet implemented: ") {
                Some(stub) => eprintln!("arenaloom: not built yet: {stub}"),
                None => eprintln!("arenaloom: panic: {msg}"),
            }
            return ExitCode::from(1);
        }
    };
    match values.get("out") {
        Some(path) => match std::fs::write(path, json) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("arenaloom: {path}: {e}");
                ExitCode::from(1)
            }
        },
        None => {
            println!("{json}");
            ExitCode::SUCCESS
        }
    }
}
