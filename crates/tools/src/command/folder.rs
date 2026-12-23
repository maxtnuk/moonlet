//! `moonlet split`, `moonlet join` and `moonlet build`: folders of device programs.

use crate::{or_print, read};
use crate::error::Error;
use super::Args;
use moonlet_device::{read_folder, write_folder, Parts};
use std::path::Path;

pub fn split() -> Result<bool, Error> {
    let a = Args::read(&["-o"])?;
    let ([file], Some(out)) = (&a.rest[..], a.named.get("-o")) else { return Err(Error::Usage) };
    let out = Path::new(out);
    if out.exists() {
        return Err(moonlet_device::Error::NotWritten { path: out.into() }.into());
    }
    let Some(files) = or_print(moonlet_split::split(&read(file)?).map_err(Error::file(file))) else { return Ok(false) };
    write_folder(out, &files)?;
    let names: Vec<_> = files.keys().map(|n| n.as_str()).collect();
    println!("{}: {}", out.display(), names.join(" "));
    Ok(true)
}

pub fn join() -> Result<bool, Error> {
    let a = Args::read(&[])?;
    let [dir] = &a.rest[..] else { return Err(Error::Usage) };
    let files = read_folder(dir)?;
    let joined = or_print(moonlet_split::join(&files).map_err(Error::file(dir)));
    joined.iter().for_each(|text| print!("{text}"));
    Ok(joined.is_some())
}

pub fn build() -> Result<bool, Error> {
    let a = Args::read(&["-o", "--moonlet"])?;
    let ([dir], Some(out)) = (&a.rest[..], a.named.get("-o")) else { return Err(Error::Usage) };
    let out = Path::new(out);
    if out.exists() {
        return Err(moonlet_device::Error::NotWritten { path: out.into() }.into());
    }
    let library = moonlet_codegen::Library::find(a.named.get("--moonlet").map(Path::new))?;
    let files = read_folder(dir)?;
    let Some(sources) = or_print(moonlet_codegen::sources(&files).map_err(Error::file(dir))) else { return Ok(false) };
    moonlet_device::Planned::say_imitated(&Parts::read(dir, &files)?.devices);
    let built = or_print(moonlet_codegen::build(&sources, &library, out).map_err(Error::from));
    built.iter().for_each(|names| println!("{}: {}", out.display(), names.join(" ")));
    Ok(built.is_some())
}
