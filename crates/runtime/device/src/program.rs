//! What generated source needs.

use crate::options::named;
use crate::{options, run, Options, Part, DEVICE, SOURCE};
use moonlet::{BinaryName, InstrId, InstrRef, Name};
use moonlet_runtime::{check_inputs, input, npy, Format, Tensor, Transport};
use moonlet_split::Fingerprint;
use std::ops::Range;
use std::path::Path;
use std::process::ExitCode;

/// What a generated executable knows about itself.
pub struct Program {
    /// The fingerprint of the system that it was made from.
    pub source: &'static str,
    /// The number of devices of the system.
    pub devices: usize,
    /// The devices that run this program.
    pub runs: &'static [usize],
    /// The inputs that it reads, with their whole shapes. Those of a named program have its name in front: `train/W`.
    pub loads: &'static [(&'static str, &'static [usize])],
    /// The value that the system returns, also if this program does not have it.
    pub returns: &'static str,
    /// Its element type.
    pub stored: &'static str,
}

/// The device that generated code runs on.
pub struct Device<'a> {
    pub number: usize,
    pub net: &'a mut dyn Transport,
    inputs: &'a Path,
}

impl Device<'_> {
    /// Reads one block of an input that has the given shape and element type.
    pub fn load(&self, value: &str, shape: &[usize], block: &[Range<usize>], dtype: &str) -> Result<Tensor, String> {
        npy::read_block(&input(self.inputs, value), shape, block, &Format::standard(dtype))
    }
}

/// A result, rounded to its element type.
pub fn round(x: Tensor, dtype: &str) -> Result<Tensor, String> {
    Ok(Format::standard(dtype).round(x)?)
}

/// Puts the name of an instruction in front of an error.
pub fn at(instruction: &'static str) -> impl Fn(String) -> String {
    move |e| format!("{instruction}: {e}")
}

/// The name of an instruction, such as `nvswitch:ar1`, `ib:sd1@15` or `train/pcie:mv1`. Panics if it is not one.
pub fn id(text: &str) -> InstrRef {
    let read = || {
        let (section, text) = match text.split_once('/') {
            Some((name, rest)) => (Some(Name::new(name)?), rest),
            None => (None, text),
        };
        let (binary, id) = text.split_once(':')?;
        let (name, layer) = match id.split_once('@') {
            Some((name, layer)) => (name, Some(layer.parse().ok()?)),
            None => (id, None),
        };
        Some(InstrRef { section, binary: BinaryName::new(binary)?, id: InstrId { name: Name::new(name)?, layer } })
    };
    read().unwrap_or_else(|| panic!("not the name of an instruction: {text}"))
}

/// The `main` function of a generated executable: reads the options, checks what can be checked, and runs `lines` as one device.
/// The exit code is 1 if the run fails and 2 for wrong usage.
pub fn main(program: &Program, lines: fn(&mut Device) -> Result<Option<Tensor>, String>) -> ExitCode {
    let mut args = std::env::args();
    let me = args.next().unwrap_or_default();
    let (n, fault) = match read(args, &usage(&me)).and_then(|(o, source)| start(program, lines, o, source)) {
        Err(wrong_usage) => (2, wrong_usage),
        Ok(Err(e)) => (1, e),
        Ok(Ok(())) => return ExitCode::SUCCESS,
    };
    eprintln!("{fault}");
    ExitCode::from(n)
}

fn usage(me: &str) -> String {
    format!(
        "usage:
  {me} --inputs <folder> --results <folder> --device <number> --join <address> [--record <folder>] [--timeout <seconds>] [{SOURCE} <fingerprint>]
  {me} --inputs <folder> --results <folder> --device <number> --replay <recording> [{SOURCE} <fingerprint>]"
    )
}

fn read(args: impl Iterator<Item = String>, usage: &str) -> Result<(Options, Option<String>), String> {
    let mut named = named(args, &[&DEVICE[..], &[SOURCE]].concat(), usage)?;
    let source = named.remove(SOURCE);
    Ok((options(&named, usage)?, source))
}

/// The outer error is wrong usage.
fn start(program: &Program, lines: fn(&mut Device) -> Result<Option<Tensor>, String>, o: Options, expected: Option<String>) -> Result<Result<(), String>, String> {
    let (device, from) = o.device.ok_or("an executable is one device: --device is missing")?;
    let source: Fingerprint = program.source.parse().map_err(|e: moonlet_split::Error| e.to_string())?;
    let checked = || {
        if let Some(e) = expected.filter(|e| e != program.source) {
            return Err(format!("this executable was built from another system: its fingerprint is {source}, expected is {e}"));
        }
        if device >= program.devices {
            return Err(format!("there is no such device; there are {}", program.devices));
        }
        if !program.runs.contains(&device) {
            let runs: Vec<_> = program.runs.iter().map(|d| d.to_string()).collect();
            return Err(format!("this executable is the program of other devices: {}", runs.join(", ")));
        }
        check_inputs(&o.folders.inputs, program.loads.iter().copied())?;
        let part = Part { source, devices: program.devices, device, returns: program.returns, format: Format::standard(program.stored) };
        run(&part, &from, &o.folders, |net| {
            let mut d = Device { number: device, net, inputs: &o.folders.inputs };
            lines(&mut d).inspect_err(|why| d.net.stop(why))
        })
    };
    Ok(checked().map_err(|e| format!("device {device}: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_of_instructions() {
        for text in ["nvswitch:ar1", "sw.node:sr1@15", "train/pcie:mv1"] {
            assert_eq!(id(text).to_string(), text);
        }
    }

    #[test]
    fn options_must_fit_together() {
        let read = |line: &str| read(line.split(' ').map(|s| s.to_string()), "usage").map(|(o, source)| (o.device.map(|d| d.0), source));
        assert_eq!(read("--inputs i --results r --device 1 --join 127.0.0.1:1 --source f"), Ok((Some(1), Some("f".to_string()))));
        assert_eq!(read("--inputs i --results r --device 1 --replay x"), Ok((Some(1), None)));
        for wrong in ["--inputs i", "--inputs i --results r --device 1", "--inputs i --results r --join 127.0.0.1:1", "--inputs", "x", "--inputs i --results r --device 1 --replay x --record y"] {
            assert_eq!(read(wrong), Err("usage".to_string()), "{wrong}");
        }
        assert!(read("--inputs i --results r --device 1 --join here").unwrap_err().contains("not an address"));
    }
}
