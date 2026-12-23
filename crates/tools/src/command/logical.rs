//! `moonlet logical`.

use crate::or_print;
use crate::error::Error;
use crate::model::TextFile;
use moonlet_logical::{flatten, File, Options};

pub fn run() -> Result<bool, Error> {
    let args: Vec<String> = std::env::args().skip(2).collect();
    let (file, format) = match &args[..] {
        [file] if !file.starts_with('-') => (file, false),
        [option, file] | [file, option] if option == "--format" && !file.starts_with('-') => (file, true),
        _ => return Err(Error::Usage),
    };
    let file = TextFile::read(file.clone())?;
    let done = File::parse(&file.text).and_then(|parsed| {
        if format {
            return Ok(parsed.to_string());
        }
        let (flat, warnings) = flatten(&parsed, Options::default())?;
        if !warnings.is_empty() {
            eprintln!("{}", file.show(&warnings));
        }
        Ok(flat.to_string())
    });
    let done = or_print(done.map_err(|all| file.mistakes(&all)));
    done.iter().for_each(|text| print!("{text}"));
    Ok(done.is_some())
}
