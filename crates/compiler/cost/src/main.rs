//! Prints a table of estimated times per instruction for each system IR file, and a comparison if there are several.

use moonlet_cost::models::{Basic, ConstantsError, Ring};
use moonlet_cost::{facts, json, table, Fact, Loaded};
use moonlet::{ParseError, System};
use std::io::{self, ErrorKind, Write};
use thiserror::Error;

const USAGE: &str = "usage:
  moonlet-cost --constants <constants file> [--loaded] <plan> …
  moonlet-cost --facts <plan> …                       facts only, as JSON
  --loaded: the inputs are on the devices already, so that load takes no time";

/// Every way to fail. The texts are what the user sees.
#[derive(Debug, Error)]
enum Failure {
    #[error("{USAGE}")]
    Usage,
    #[error("{file}: {error}")]
    Read { file: String, error: io::Error },
    #[error(transparent)]
    Parse(#[from] ParseError),
    #[error("{file}: {error}")]
    Facts { file: String, error: moonlet_cost::Error },
    #[error("{file}: {error}")]
    Constants { file: String, error: ConstantsError },
    #[error("cannot write the output: {0}")]
    Write(io::Error),
}

fn read(p: &str) -> Result<String, Failure> {
    std::fs::read_to_string(p).map_err(|error| Failure::Read { file: p.to_string(), error })
}

fn run() -> Result<String, Failure> {
    let (mut constants, mut only_facts, mut loaded, mut names) = (None, false, false, vec![]);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--constants" => constants = args.next(),
            "--facts" => only_facts = true,
            "--loaded" => loaded = true,
            x if x.starts_with('-') => return Err(Failure::Usage),
            _ => names.push(a),
        }
    }
    if names.is_empty() {
        return Err(Failure::Usage);
    }
    let mut files: Vec<(String, Vec<Fact>)> = vec![];
    for name in names {
        let s = System::parse(&name, &read(&name)?)?;
        let f = facts(&s).map_err(|error| Failure::Facts { file: name.clone(), error })?;
        files.push((name, f));
    }
    if only_facts {
        return Ok(json::facts(&files));
    }
    let path = constants.ok_or(Failure::Usage)?;
    let basic = Basic::parse(&read(&path)?).map_err(|error| Failure::Constants { file: path.clone(), error })?;
    let without_load = Loaded(basic.clone());
    let models: &table::Models = &[("basic", if loaded { &without_load } else { &basic }), ("ring", &Ring)];
    let mut out: Vec<_> = files.iter().map(|(name, f)| table::instrs(name, f, models)).collect();
    if files.len() > 1 {
        out.push(table::compare(&files, models));
    }
    Ok(out.join("\n"))
}

/// Output that nobody reads any more, as with `| head -1`, is no error.
fn print(out: String) -> Result<(), Failure> {
    match std::io::stdout().write_all(out.as_bytes()) {
        Err(e) if e.kind() != ErrorKind::BrokenPipe => Err(Failure::Write(e)),
        _ => Ok(()),
    }
}

fn main() {
    match run().and_then(print) {
        Ok(()) => {}
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    }
}
