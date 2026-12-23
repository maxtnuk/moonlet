//! The commands. Each reads its arguments, calls what does the work, and prints the answer: `true` if the exit code is 0.

use crate::error::Error;
use std::collections::BTreeMap;

pub mod check;
pub mod compile;
pub mod explain;
pub mod folder;
pub mod follow;
pub mod logical;
pub mod measure;
pub mod run;
pub mod same;

/// A command has at most one of these.
const REPEATED: [&str; 2] = ["--device-program", "--assume"];

/// Named arguments, and the rest.
pub struct Args {
    pub named: BTreeMap<String, String>,
    /// The values of an option that can be given several times.
    pub repeated: Vec<String>,
    pub rest: Vec<String>,
}

pub fn args(allowed: &[&str]) -> Result<Args, Error> {
    let mut a = Args { named: BTreeMap::new(), repeated: vec![], rest: vec![] };
    let mut it = std::env::args().skip(2);
    while let Some(x) = it.next() {
        if !x.starts_with('-') {
            a.rest.push(x);
        } else if !allowed.contains(&x.as_str()) {
            return Err(Error::Usage);
        } else {
            let v = it.next().ok_or(Error::Usage)?;
            if REPEATED.contains(&x.as_str()) {
                a.repeated.push(v);
            } else {
                a.named.insert(x, v);
            }
        }
    }
    Ok(a)
}
