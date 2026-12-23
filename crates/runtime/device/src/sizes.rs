//! The sizes that are known when a run starts.

use crate::{Error, Parts, Planned};
use moonlet::sizes::Given;
use moonlet::{Name, Sizes, Value};
use moonlet_runtime::{input, loads, npy};
use moonlet_split::Fingerprint;
use std::path::Path;

impl Parts {
    /// The sizes that the inputs in a folder give to the axes with an upper bound, from the heads of the files. Every device that sees the
    /// same files finds the same.
    pub fn sizes(&self, inputs: &Path) -> Result<Sizes, Error> {
        let bounded = |v: &&Value| v.ty.axes.iter().any(|a| a.size.bound().is_some());
        if !self.devices.iter().flat_map(|d| d.program.instrs()).flat_map(|i| i.outs()).any(|v| bounded(&v)) {
            return Ok(Sizes::default());
        }
        let mut given: Vec<Given> = vec![];
        for (_, name, ty) in self.devices.iter().flat_map(|d| loads(&d.program)) {
            if ty.axes.iter().any(|a| a.size.bound().is_some()) && given.iter().all(|g| g.name != name) {
                given.push(Given { shape: npy::shape(&input(inputs, &name))?, name, ty });
            }
        }
        let instrs: Vec<_> = self.devices.iter().flat_map(|d| d.program.instrs()).collect();
        Ok(Sizes::find(&given, &instrs)?)
    }

    /// What runs if the axes with an upper bound have these sizes. Its fingerprint also covers the sizes. So devices that found
    /// different ones do not meet, and a recording is not replayed with others.
    pub fn with_sizes(&self, sizes: &Sizes) -> Result<Parts, Error> {
        let device = |d: &Planned| Ok(Planned { kind: d.kind.clone(), name: d.name.clone(), program: d.program.with_sizes(sizes)? });
        let known = sizes.iter().map(|(a, n): (&Name, usize)| format!(" {a}={n}")).collect::<String>();
        Ok(Parts {
            source: if sizes.is_empty() { self.source } else { Fingerprint::of(&format!("{}{known}", self.source)) },
            devices: self.devices.iter().map(device).collect::<Result<_, Error>>()?,
            returns: Value { name: self.returns.name.clone(), ty: sizes.ty(&self.returns.ty)? },
        })
    }
}
