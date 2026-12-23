//! `moonlet compare` and `moonlet time`: systems that are run to see what they compute, or how fast.

use crate::or_print;
use crate::error::Error;
use crate::trial::{compare, time, Inputs};
use super::Args;

pub fn compare() -> Result<bool, Error> {
    let a = Args::read(&["--inputs", "--random", "--tolerance"])?;
    let [reference, changed] = &a.rest[..] else { return Err(Error::Usage) };
    let read = |t: &String| t.parse().ok().filter(|t| (0.0..1.0).contains(t)).ok_or_else(|| Error::Tolerance { given: t.clone() });
    let tolerance = a.named.get("--tolerance").map(read).transpose()?;
    compare::run([reference, changed], &a.inputs()?, tolerance)
}

pub fn time() -> Result<bool, Error> {
    let a = Args::read(&["--inputs", "--random", "--repeat"])?;
    let [system] = &a.rest[..] else { return Err(Error::Usage) };
    let repeat = a.named.get("--repeat").map_or(Ok(time::RUNS), |n| {
        n.parse().ok().filter(|n| *n > 0).ok_or_else(|| Error::Repeat { given: n.clone() })
    })?;
    let inputs = a.inputs()?;
    if matches!(&inputs, Inputs::Seeds(s) if s.len() != 1) {
        return Err(Error::OneSeed);
    }
    Ok(or_print(time::run(system, &inputs, repeat)).is_some())
}
