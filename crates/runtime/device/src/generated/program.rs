//! What generated source needs.

use crate::one::{exit, named, Ended};
use crate::parts::sized;
use crate::{Bounds, Error, Options, OptionsError, Part, DEVICE, SOURCE};
use moonlet::{BinaryName, InstrId, InstrRef, Layer, Name, Sizes, Type};
use moonlet_runtime::{npy, whole_shape, CodecError, Format, Inputs, NpyError, PlaceError, Reason, Tensor, Transport};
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
    /// The inputs that it reads.
    pub loads: &'static [Load],
    /// The values that it returns, with their element types, in the order in which `lines` gives them.
    pub returns: &'static [(&'static str, &'static str)],
}

/// An input of a generated executable.
pub struct Load {
    /// Its name. In a named program it has that name in front: `train/W`.
    pub value: &'static str,
    /// The whole shape. An axis with an upper bound counts with that; its size is found with [`Bounds`].
    pub shape: &'static [usize],
    /// See [`Inputs::shape`].
    pub padded: Option<&'static [usize]>,
    pub dtype: &'static str,
}

impl Program {
    /// Is the device that the options name, if this is its program.
    fn start(&self, bounds: &Bounds, lines: Lines, o: Options, expected: Option<String>) -> Ended {
        let (device, from) = o.device.ok_or(OptionsError::NoDevice)?;
        let source: Fingerprint = self.source.parse()?;
        let checked = || -> Result<(), Error> {
            if let Some(e) = expected.filter(|e| e != self.source) {
                return Err(Error::OtherSystem { found: source, expected: e });
            }
            if device >= self.devices {
                return Err(Error::NoDevice { devices: self.devices });
            }
            if !self.runs.contains(&device) {
                return Err(Error::OtherDevices { runs: self.runs.to_vec() });
            }
            let sizes = bounds.sizes(&o.folders.inputs)?;
            let inputs = bounds.types().iter().map(|(v, ty)| Ok((*v, sizes.ty(ty)?))).collect::<Result<Vec<_>, Error>>()?;
            let shape = |l: &Load| Ok((l.value, inputs.iter().find(|k| k.0 == l.value).map_or(Ok(l.shape.to_vec()), |(_, ty): &(_, Type)| whole_shape(ty))?));
            let loads = self.loads.iter().map(shape).collect::<Result<Vec<_>, PlaceError>>().map_err(moonlet_runtime::Error::from)?;
            Inputs::check(loads.iter().zip(self.loads).map(|((v, shape), l)| Inputs::shape(&o.folders.inputs, v, shape, l.padded, &Format::standard(l.dtype))))?;
            let returns = self.returns.iter().map(|(value, dtype)| (value.to_string(), Format::standard(dtype))).collect();
            let part = Part { source: sized(source, &sizes), devices: self.devices, device, returns };
            part.run(&from, &o.folders, |net| {
                let mut d = Device { number: device, net, inputs: &o.folders.inputs, loads: self.loads, sizes };
                Ok(lines(&mut d).inspect_err(|why| d.net.stop(&why.to_string()))?)
            })
        };
        Ok(checked().map_err(|e| format!("device {device}: {e}")))
    }
}

/// The device that generated code runs on.
pub struct Device<'a> {
    pub number: usize,
    pub net: &'a mut dyn Transport,
    inputs: &'a Path,
    loads: &'static [Load],
    sizes: Sizes,
}

impl Device<'_> {
    /// The size that the inputs gave to an axis with an upper bound. Panics if there is no such axis.
    pub fn size(&self, axis: &str) -> usize {
        self.sizes.get(axis).unwrap_or_else(|| panic!("no size of the axis {axis}"))
    }

    /// Reads one block of an input that has the given shape and element type.
    pub fn load(&self, value: &str, shape: &[usize], block: &[Range<usize>], dtype: &str) -> Result<Tensor, NpyError> {
        let format = Format::standard(dtype);
        let padded = self.loads.iter().find(|l| l.value == value).and_then(|l| l.padded);
        npy::read_block(&Inputs::file(self.inputs, value), &Inputs::shape(self.inputs, value, shape, padded, &format)?, block, &format)
    }
}

/// A result, rounded to its element type.
pub fn round(x: Tensor, dtype: &str) -> Result<Tensor, CodecError> {
    Format::standard(dtype).round(x)
}

/// Puts the name of an instruction in front of an error.
pub fn at<E: Into<Reason>>(line: &'static str) -> impl Fn(E) -> Error {
    move |e| Error::Line { line, reason: e.into() }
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
            Some((name, layer)) => (name, Some(Layer::Number(layer.parse().ok()?))),
            None => (id, None),
        };
        Some(InstrRef { section, binary: BinaryName::new(binary)?, id: InstrId { name: Name::new(name)?, layer } })
    };
    read().unwrap_or_else(|| panic!("not the name of an instruction: {text}"))
}

/// The instructions of a generated executable.
type Lines = fn(&mut Device) -> Result<Vec<Tensor>, Error>;

/// The `main` function of a generated executable: reads the options, checks what can be checked, and runs `lines` as one device.
/// The exit code is 1 if the run fails and 2 for wrong usage.
pub fn main(program: &Program, lines: Lines) -> ExitCode {
    main_sized(program, &Bounds::NONE, lines)
}

/// Like [`main`], for a program that has axes with an upper bound. Finds their sizes in the inputs before anything else happens.
pub fn main_sized(program: &Program, bounds: &Bounds, lines: Lines) -> ExitCode {
    let mut args = std::env::args();
    let me = args.next().unwrap_or_default();
    exit(read(args, &usage(&me)).and_then(|(o, source)| program.start(bounds, lines, o, source)))
}

fn usage(me: &str) -> String {
    format!(
        "usage:
  {me} --inputs <folder> --results <folder> --device <number> --join <address> [--record <folder>] [--timeout <seconds>] [{SOURCE} <fingerprint>]
  {me} --inputs <folder> --results <folder> --device <number> --replay <recording> [{SOURCE} <fingerprint>]"
    )
}

fn read(args: impl Iterator<Item = String>, usage: &str) -> Result<(Options, Option<String>), OptionsError> {
    let mut named = named(args, &[&DEVICE[..], &[SOURCE]].concat(), usage)?;
    let source = named.remove(SOURCE);
    Ok((Options::read(&named, usage)?, source))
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
            assert_eq!(read(wrong), Err(OptionsError::Usage("usage".to_string())), "{wrong}");
        }
        assert!(read("--inputs i --results r --device 1 --join here").unwrap_err().to_string().contains("not an address"));
    }
}
