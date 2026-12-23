//! `moonlet follow`.

use crate::error::Error;
use crate::{args, or_print, read};
use moonlet::verify::verify_system;
use moonlet::System;
use moonlet_follow::{follow, Answer};
use std::path::Path;

/// The end of the names of the logs: `rank0.log`.
const LOG: &str = ".log";

pub fn run() -> Result<bool, Error> {
    let a = args(&[])?;
    let [file, folder] = &a.rest[..] else { return Err(Error::Usage) };
    let Some(system) = or_print(System::parse(file, &read(Path::new(file))?).map_err(Error::from)) else { return Ok(false) };
    let broken = verify_system(&system)?.violations;
    if let Some(first) = broken.first() {
        println!("unclear\n{file}: {} violations, so its types say nothing. The first is {first}", broken.len());
        return Ok(false);
    }
    let logs = logs(Path::new(folder))?;
    let (first, says) = match follow(&system, &logs, &moonlet::ops::known()) {
        Ok(Answer::Matches(notes)) => ("matches, if the inputs have the cells that the run says", notes.iter().map(|n| format!("note: {n}")).collect()),
        Ok(Answer::Different(found)) => ("different", found.iter().map(|f| f.to_string()).collect::<Vec<_>>()),
        Ok(Answer::Unclear(found)) => ("unclear", found.iter().map(|f| f.to_string()).collect()),
        Err(e) => ("unclear", vec![e.to_string()]),
    };
    println!("{first}");
    says.iter().for_each(|s| println!("  {s}"));
    Ok(first.starts_with("matches"))
}

/// Name and text of every log in a folder.
fn logs(folder: &Path) -> Result<Vec<(String, String)>, Error> {
    let mut all = vec![];
    for entry in std::fs::read_dir(folder).map_err(Error::io(folder))? {
        let path = entry.map_err(Error::io(folder))?.path();
        if path.to_string_lossy().ends_with(LOG) {
            all.push((path.display().to_string(), read(&path)?));
        }
    }
    if all.is_empty() { Err(Error::NoLogs { folder: folder.into() }) } else { Ok(all) }
}
