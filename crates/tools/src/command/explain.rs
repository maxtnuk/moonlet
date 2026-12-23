//! `moonlet show` and `moonlet why`: a system as text for people.

use crate::{or_print, show, why};
use crate::error::Error;
use crate::model::Sources;
use super::Args;

pub fn show() -> Result<bool, Error> {
    let a = Args::read(&["--device", "--width"])?;
    let [system] = &a.rest[..] else { return Err(Error::Usage) };
    let device = a.named.get("--device").map(|n| n.parse().map_err(|_| Error::DeviceNumber { given: n.clone() })).transpose()?;
    let shown = or_print(show::run(system, device, a.width()?));
    shown.iter().for_each(|text| print!("{text}"));
    Ok(shown.is_some())
}

pub fn why() -> Result<bool, Error> {
    let a = Args::read(&["--place", "--width"])?;
    let [system, id] = &a.rest[..] else { return Err(Error::Usage) };
    let w = a.width()?;
    let placement = match a.named.get("--place") {
        Some(file) => match Sources::read(file)? {
            None => return Ok(false),
            read => read,
        },
        None => None,
    };
    let said = or_print(why::run(system, id, w, placement.as_ref()));
    said.iter().for_each(|text| print!("{text}"));
    Ok(said.is_some())
}
