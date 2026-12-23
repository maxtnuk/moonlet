//! `moonlet compare` and `moonlet time`: systems that are run to see what they compute, or how fast.

use crate::or_print;
use crate::error::Error;
use crate::trial::{compare, time, Inputs};
use super::args;
use std::collections::BTreeMap;

pub fn compare() -> Result<bool, Error> {
    let a = args(&["--inputs", "--random", "--tolerance"])?;
    let [reference, changed] = &a.rest[..] else { return Err(Error::Usage) };
    let read = |t: &String| t.parse().ok().filter(|t| (0.0..1.0).contains(t)).ok_or_else(|| Error::Tolerance { given: t.clone() });
    let tolerance = a.named.get("--tolerance").map(read).transpose()?;
    compare::run([reference, changed], &inputs(&a.named)?, tolerance)
}

pub fn time() -> Result<bool, Error> {
    let a = args(&["--inputs", "--random", "--repeat"])?;
    let [system] = &a.rest[..] else { return Err(Error::Usage) };
    let repeat = a.named.get("--repeat").map_or(Ok(time::RUNS), |n| {
        n.parse().ok().filter(|n| *n > 0).ok_or_else(|| Error::Repeat { given: n.clone() })
    })?;
    let inputs = inputs(&a.named)?;
    if matches!(&inputs, Inputs::Seeds(s) if s.len() != 1) {
        return Err(Error::OneSeed);
    }
    Ok(or_print(time::run(system, &inputs, repeat)).is_some())
}

/// The seeds of `--random 1,2,3`.
fn seeds(text: &str) -> Result<Vec<u64>, Error> {
    let seeds = text.split(',').map(|s| s.parse()).collect::<Result<Vec<u64>, _>>().map_err(|_| Error::Random { given: text.to_string() })?;
    if seeds.iter().enumerate().any(|(k, s)| seeds[..k].contains(s)) {
        return Err(Error::SeedTwice { given: text.to_string() });
    }
    Ok(seeds)
}

fn inputs(named: &BTreeMap<String, String>) -> Result<Inputs, Error> {
    match (named.get("--inputs"), named.get("--random")) {
        (Some(folder), None) => Ok(Inputs::Folder(folder.into())),
        (None, Some(s)) => seeds(s).map(Inputs::Seeds),
        _ => Err(Error::Usage),
    }
}
