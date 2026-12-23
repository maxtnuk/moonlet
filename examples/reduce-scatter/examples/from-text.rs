//! From a text to its result, with an instruction that `moonlet` does not know: splits the system, writes the parts and random
//! inputs to a new folder, and runs all devices.

use moonlet_device::{interpret_with, write_folder, Folders, Parts};
use moonlet_runtime::{npy, Format, Tensor};
use reduce_scatter::{backend, instructions};
use std::error::Error;
use std::path::Path;
use std::process::ExitCode;
use std::time::Duration;

const TEXT: &str = include_str!("../systems/chip-4.system.moonlet");

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let done = match &args[..] {
        // this process is one of the devices
        [first, ..] if first == "run" => return interpret_with(&backend(), &instructions()),
        [folder] => whole(Path::new(folder)),
        _ => Err("usage: from-text <new folder>".into()),
    };
    match done {
        Ok(y) => println!("y has the shape {:?}", y.shape()),
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    }
    ExitCode::SUCCESS
}

fn whole(folder: &Path) -> Result<Tensor, Box<dyn Error>> {
    let (parts, inputs) = (folder.join("parts"), folder.join("inputs"));
    let parts = parts.to_str().ok_or("the name of the folder is not Unicode")?;
    let known = instructions();

    let files = moonlet_split::split_with(TEXT, &known)?;
    write_folder(parts, &files)?;
    std::fs::create_dir(&inputs)?;
    npy::write(&inputs.join("x.npy"), &Tensor::random(&[12, 8], 1), &Format::f64())?;
    npy::write(&inputs.join("W.npy"), &Tensor::random(&[8, 16], 2), &Format::f64())?;

    let folders = Folders { inputs, results: folder.join("results"), record: None, limit: Duration::from_secs(30) };
    let mut results = Parts::read_with(parts, &files, &known)?.run_all(parts, &folders, &backend())?;
    Ok(results.remove(0))
}
