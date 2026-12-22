//! Prints a table of estimated times per instruction for each system IR file, and a comparison if there are several.

use moonlet_cost::models::{Basic, Constants, Ring};
use moonlet_cost::{facts, json, table, Fact};
use moonlet::System;
use std::io::{ErrorKind, Write};

const USAGE: &str = "usage:
  moonlet-cost --elem-bytes <bytes per element> --constants <constants file> <system file> …
  moonlet-cost --elem-bytes <bytes per element> --facts <system file> …        facts only, as JSON";

fn read(p: &str) -> Result<String, String> {
    std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))
}

fn run() -> Result<String, String> {
    let (mut elem_bytes, mut constants, mut only_facts, mut names) = (None, None, false, vec![]);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--elem-bytes" => elem_bytes = args.next().and_then(|x| x.parse::<u64>().ok()).filter(|n| *n > 0),
            "--constants" => constants = args.next(),
            "--facts" => only_facts = true,
            x if x.starts_with('-') => return Err(USAGE.to_string()),
            _ => names.push(a),
        }
    }
    let elem_bytes = elem_bytes.ok_or(USAGE)?;
    if names.is_empty() {
        return Err(USAGE.to_string());
    }
    let mut files: Vec<(String, Vec<Fact>)> = vec![];
    for name in names {
        let s = System::parse(&name, &read(&name)?).map_err(|e| e.to_string())?;
        let f = facts(&s, elem_bytes).map_err(|e| format!("{name}: {e}"))?;
        files.push((name, f));
    }
    if only_facts {
        return Ok(json::facts(elem_bytes, &files));
    }
    let path = constants.ok_or(USAGE)?;
    let basic = Basic { constants: Constants::parse(&read(&path)?).map_err(|e| format!("{path}: {e}"))? };
    let models: &table::Models = &[("basic", &basic), ("ring", &Ring)];
    let mut out: Vec<_> = files.iter().map(|(name, f)| table::instrs(name, f, models)).collect();
    if files.len() > 1 {
        out.push(table::compare(&files, models));
    }
    Ok(out.join("\n"))
}

/// Output that nobody reads any more, as with `| head -1`, is no error.
fn print(out: String) -> Result<(), String> {
    match std::io::stdout().write_all(out.as_bytes()) {
        Err(e) if e.kind() != ErrorKind::BrokenPipe => Err(format!("cannot write the output: {e}")),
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
