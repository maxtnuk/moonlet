//! `moonlet compile`.

use crate::logical::show;
use crate::{or_print, read, USAGE};
use moonlet::Topology;
use moonlet_compile::{bind, Placement};
use moonlet_logical::{flatten, File, Options};
use std::path::Path;

pub fn run() -> Result<bool, String> {
    let args: Vec<String> = std::env::args().skip(2).collect();
    let file = match &args[..] {
        [file] if !file.starts_with('-') => return Err(format!("moonlet compile cannot write a system file yet. To check the placement: moonlet compile --check {file}")),
        [option, file] | [file, option] if option == "--check" && !file.starts_with('-') => file,
        _ => return Err(USAGE.to_string()),
    };
    let text = read(Path::new(file))?;
    let Some(placement) = or_print(Placement::parse(&text).map_err(|all| show(&all, file, &text))) else { return Ok(false) };
    let Some(uses) = &placement.uses else {
        return Err(format!("{file} does not say what it belongs to. It needs two lines at the top: use <name>.logical.moonlet and use <name>.topo.moonlet"));
    };
    let folder = Path::new(file).parent().unwrap_or(Path::new(""));
    let at = |name: &str| folder.join(name).display().to_string();
    let (logical, topology) = (at(&uses.logical.file), at(&uses.topology.file));
    let (logical_text, topology_text) = (read(Path::new(&logical))?, read(Path::new(&topology))?);

    // mistakes in both files are shown, before the placement is compared with them
    let flat = File::parse(&logical_text).and_then(|f| flatten(&f, Options::default())).map_err(|all| show(&all, &logical, &logical_text));
    let topology = Topology::parse(&topology, &topology_text).map_err(|e| e.to_string());
    let (Some((flat, warnings)), Some(topology)) = (or_print(flat), or_print(topology)) else { return Ok(false) };
    if !warnings.is_empty() {
        eprintln!("{}", show(&warnings, &logical, &logical_text));
    }
    let Some((plan, warnings)) = or_print(bind(&placement, &flat, &topology).map_err(|all| show(&all, file, &text))) else { return Ok(false) };
    if !warnings.is_empty() {
        eprintln!("{}", show(&warnings, file, &text));
    }
    print!("{plan}");
    Ok(true)
}
