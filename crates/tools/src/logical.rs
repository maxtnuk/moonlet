//! `moonlet logical`.

use crate::{or_print, read, USAGE};
use moonlet_logical::{flatten, File, Options, Problem};
use std::path::Path;

/// More mistakes than this are only counted.
const SHOWN: usize = 20;

/// What to print for them.
pub fn show(all: &[Problem], file: &str, text: &str) -> String {
    show_all(all, |p| p.show(file, text))
}

pub fn show_all<T>(all: &[T], one: impl Fn(&T) -> String) -> String {
    let mut s: String = all.iter().take(SHOWN).map(one).collect();
    if all.len() > SHOWN {
        s += &format!("{} more are not shown\n", all.len() - SHOWN);
    }
    s.trim_end().to_string()
}

pub fn run() -> Result<bool, String> {
    let args: Vec<String> = std::env::args().skip(2).collect();
    let (file, format) = match &args[..] {
        [file] if !file.starts_with('-') => (file, false),
        [option, file] | [file, option] if option == "--format" && !file.starts_with('-') => (file, true),
        _ => return Err(USAGE.to_string()),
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
    let done = or_print(done.map_err(|all| show(&all, file, &text)));
    done.iter().for_each(|text| print!("{text}"));
    Ok(done.is_some())
}
