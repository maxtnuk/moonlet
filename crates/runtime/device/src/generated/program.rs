//! What generated source needs.

use crate::one::{exit, named, Ended};
use crate::parts::sized;
use crate::{Bounds, Error, Options, OptionsError, Part, DEVICE, SOURCE};
use moonlet::{BinaryName, InstrId, InstrRef, Layer, Name, Sizes, Type};
use moonlet_runtime::{whole_shape, Block, CodecError, Format, Inputs, Padded, PlaceError, Reason, Tensor, Transport};
use moonlet_split::Fingerprint;
use std::ops::Range;
use std::path::Path;
use std::process::ExitCode;

/// What a generated executable knows about itself.
pub struct Program {
    /// The fingerprint of the system that it was made from.
    pub source: &'static str,
    /// How many devices the system has.
    pub devices: usize,
    pub runs: &'static [usize],
    pub loads: &'static [Load],
    /// The names of the returned values and their element types, in the order in which `lines` gives them.
    pub returns: &'static [(&'static str, &'static str)],
}

pub struct Load {
    /// The name of the input. In a named program it has that name in front: `train/W`.
    pub value: &'static str,
    /// An axis with an upper bound counts with that; its size is found with [`Bounds`].
    pub shape: &'static [usize],
    /// The shape with the padding that the program gives the input, if there is any. See [`Padded`].
    pub padded: Option<&'static [usize]>,
    /// Whether the `load` itself has the padding, so that a device looks only at that of its piece, when it reads it.
    pub in_pieces: bool,
    pub dtype: &'static str,
}

impl Load {
    fn padded(&self, own: impl Fn(&[usize]) -> Block) -> Option<Padded> {
        self.padded.map(|p| if self.in_pieces { Padded { shape: p.to_vec(), own: own(p) } } else { Padded::all(p.to_vec()) })
    }
}

impl Program {
    /// An error if this is not the program of the device that the options name.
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
            let shape = |l: &Load| Ok((l.value, inputs.iter().find(|k| k.0 == l.value).map_or(Ok(l.shape.to_vec()), |(_, ty): &(_, Type)| whole_shape(&ty.without_padding()))?));
            let loads = self.loads.iter().map(shape).collect::<Result<Vec<_>, PlaceError>>().map_err(moonlet_runtime::Error::from)?;
            let nothing = |shape: &[usize]| vec![0..0; shape.len()];
            Inputs::check(loads.iter().zip(self.loads).map(|((v, shape), l)| Inputs::shape(&o.folders.inputs, v, shape, l.padded(nothing).as_ref(), &Format::standard(l.dtype))))?;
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

    /// `shape` and `dtype` are those of the whole input, without padding. The cells of `block` after its end are 0.
    pub fn load(&self, value: &str, shape: &[usize], block: &[Range<usize>], dtype: &str) -> Result<Tensor, moonlet_runtime::Error> {
        let padded = self.loads.iter().find(|l| l.value == value).and_then(|l| l.padded(|_| block.to_vec()));
        Inputs::Folder(self.inputs).read(value, (shape, padded.as_ref()), &block.to_vec(), &Format::standard(dtype))
    }
}

/// Rounds every cell to the element type `dtype`.
pub fn round(x: Tensor, dtype: &str) -> Result<Tensor, CodecError> {
    Format::standard(dtype).round(x)
}

/// Puts the name of the instruction in front of an error.
pub fn at<E: Into<Reason>>(line: &'static str) -> impl Fn(E) -> Error {
    move |e| Error::Line { line, reason: e.into() }
}

/// Reads the name of an instruction: `nvswitch:ar1`, `ib:sd1@15` or `train/pcie:mv1`. Panics if it is not one.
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
