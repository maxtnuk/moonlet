//! `moonlet same`.

use crate::error::Error;
use crate::sources::Sources;
use crate::{args, or_print, read};
use moonlet::verify::verify_system;
use moonlet::System;
use moonlet_same::{same, Answer};
use std::path::Path;

pub fn run() -> Result<bool, Error> {
    let a = args(&[])?;
    let [placement, file] = &a.rest[..] else { return Err(Error::Usage) };
    let Some(sources) = Sources::read(placement)? else { return Ok(false) };
    let text = read(Path::new(file))?;
    // of the placement, only the model and its function are used: the system can be divided in another way
    let (flat, system) = (or_print(sources.flat()), or_print(System::parse(file, &text).map_err(Error::from)));
    let (Some((flat, _)), Some(system)) = (flat, system) else { return Ok(false) };
    let broken = verify_system(&system)?.violations;
    if let Some(first) = broken.first() {
        println!("unclear\n{file}: {} violations, so its types say nothing. The first is {first}", broken.len());
        return Ok(false);
    }
    let answer = same(&flat, sources.placement.function.as_str(), &system, &moonlet::ops::known());
    match &answer {
        Ok(Answer::Same) => println!("same"),
        Ok(Answer::Different(d)) => print!("different\n{}", d.problem.show(&sources.logical, &sources.logical_text)),
        Err(e) => println!("unclear\n{file}: {e}"),
    }
    Ok(answer == Ok(Answer::Same))
}
