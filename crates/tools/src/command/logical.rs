//! `moonlet logical`.

use crate::or_print;
use crate::error::Error;
use crate::model::TextFile;
use super::args::{Args, Opt};
use super::Command;
use moonlet_logical::{flatten, File, Options};

pub struct Logical;

impl Command for Logical {
    fn name(&self) -> &'static str {
        "logical"
    }
    fn about(&self) -> &'static str {
        "a model with one computation in each line"
    }
    fn usage(&self) -> &'static [&'static str] {
        &["[--format] <model>"]
    }
    fn options(&self) -> &'static [Opt] {
        const { &[Opt::flag("--format", "the model as it is written, in canonical form")] }
    }
    fn run(&self, a: &Args) -> Result<bool, Error> {
        let [file] = a.files(["model"])?;
        let format = a.has("--format");
        let file = TextFile::read(file.to_string())?;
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
}
