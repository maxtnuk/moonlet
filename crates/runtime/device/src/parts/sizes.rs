//! The sizes that are known when a run starts.

use crate::{Error, Parts, Planned};
use moonlet::sizes::{Given, Renamed};
use moonlet::{Name, Sizes, Type, Value};
use moonlet_runtime::{npy, Inputs};
use moonlet_split::Fingerprint;
use std::path::Path;

impl Parts {
    /// The sizes that the inputs in a folder give to the axes with an upper bound, from the heads of the files. Every device that sees the
    /// same files finds the same.
    pub fn sizes(&self, inputs: &Path) -> Result<Sizes, Error> {
        self.sizes_of(|name| Ok(npy::shape(&Inputs::file(inputs, name))?))
    }

    /// The same, and `shape` says the shape of an input.
    pub(crate) fn sizes_of(&self, shape: impl Fn(&str) -> Result<Vec<usize>, Error>) -> Result<Sizes, Error> {
        let bounded = |v: &&Value| v.ty.axes.iter().any(|a| a.size.bound().is_some());
        if !self.devices.iter().flat_map(|d| d.program.instrs()).flat_map(|i| i.outs()).any(|v| bounded(&v)) {
            return Ok(Sizes::default());
        }
        let reads: Vec<_> = self.devices.iter().flat_map(|d| d.program.loads()).collect();
        let mut given: Vec<Given> = vec![];
        for r in &reads {
            if r.ty.axes.iter().any(|a| a.size.bound().is_some()) && given.iter().all(|g| g.name != r.input) {
                given.push(Given { shape: shape(&r.input)?, name: r.input.clone(), ty: &r.ty });
            }
        }
        let instrs: Vec<_> = self.devices.iter().flat_map(|d| d.program.instrs()).collect();
        Ok(Sizes::find(&given, &instrs)?)
    }

    /// What runs if the axes with an upper bound have these sizes. Its fingerprint also covers the sizes. So devices that found
    /// different ones do not meet, and a recording is not replayed with others.
    pub fn with_sizes(&self, sizes: &Sizes) -> Result<Parts, Error> {
        let device = |d: &Planned| Ok(Planned { kind: d.kind.clone(), name: d.name.clone(), program: d.program.with_sizes(sizes)? });
        Ok(Parts {
            source: sized(self.source, sizes),
            devices: self.devices.iter().map(device).collect::<Result<_, Error>>()?,
            returns: self.returns.iter().map(|v| Ok(Value { name: v.name.clone(), ty: sizes.ty(&v.ty)? })).collect::<Result<_, Error>>()?,
        })
    }
}

/// The fingerprint of a system that runs with these sizes.
pub(crate) fn sized(source: Fingerprint, sizes: &Sizes) -> Fingerprint {
    if sizes.is_empty() {
        return source;
    }
    let known = sizes.iter().map(|(a, n): (&Name, usize)| format!(" {a}={n}")).collect::<String>();
    Fingerprint::of(&format!("{source}{known}"))
}

/// What a generated executable knows about the axes with an upper bound. Every program of a system has the same, because all devices
/// have to find the same sizes.
pub struct Bounds {
    /// The inputs of all programs that have such an axis, with their types: `{tok:..10, h:4} f64`.
    pub inputs: &'static [(&'static str, &'static str)],
    /// The axes that get another name: the old one, the new one, and its bound.
    pub renamed: &'static [(&'static str, &'static str, usize)],
}

impl Bounds {
    /// For a program without such an axis.
    pub(crate) const NONE: Bounds = Bounds { inputs: &[], renamed: &[] };

    /// The inputs that have such an axis. Panics if the texts are not those that `moonlet build` writes, as does [`Bounds::sizes`].
    pub(crate) fn types(&self) -> Vec<(&'static str, Type)> {
        self.inputs.iter().map(|(v, ty)| (*v, ty.parse().unwrap_or_else(|e| panic!("not a type: {ty}: {e}")))).collect()
    }

    /// The sizes that the inputs in a folder give, as [`Parts::sizes`] finds them.
    pub(crate) fn sizes(&self, folder: &Path) -> Result<Sizes, Error> {
        let name = |text: &str| Name::new(text).unwrap_or_else(|| panic!("not the name of an axis: {text}"));
        let types = self.types();
        let given = types.iter().map(|(v, ty)| Ok(Given { name: v.to_string(), ty, shape: npy::shape(&Inputs::file(folder, v))? })).collect::<Result<Vec<_>, Error>>()?;
        let renamed: Vec<_> = self.renamed.iter().map(|(from, to, max)| Renamed { from: name(from), to: name(to), max: *max }).collect();
        Ok(Sizes::of_inputs(&given, &renamed)?)
    }
}
