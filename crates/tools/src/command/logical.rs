//! `moonlet logical`.

use crate::{or_print, read};
use crate::error::Error;
use crate::model::{mistakes, show};
use moonlet_logical::{flatten, File, Options};
use std::path::Path;

pub fn run() -> Result<bool, Error> {
    let args: Vec<String> = std::env::args().skip(2).collect();
    let (file, format) = match &args[..] {
        [file] if !file.starts_with('-') => (file, false),
        [option, file] | [file, option] if option == "--format" && !file.starts_with('-') => (file, true),
        _ => return Err(Error::Usage),
    };
    let text = read(Path::new(file))?;
    let done = File::parse(&text).and_then(|parsed| {
        if format {
            return Ok(parsed.to_string());
        }
        let (flat, warnings) = flatten(&parsed, Options::default())?;
        if !warnings.is_empty() {
            eprintln!("{}", show(&warnings, file, &text));
        }
        Ok(flat.to_string())
    });
    let done = or_print(done.map_err(|all| mistakes(&all, file, &text)));
    done.iter().for_each(|text| print!("{text}"));
    Ok(done.is_some())
}
